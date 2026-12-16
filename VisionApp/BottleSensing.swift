import ARKit
import CoreML
import Foundation
import Metal
import QuartzCore
import simd

/// A separate session for pickup keeps world-sensing access out of manual hand control.
@MainActor
final class BottleSensing {
    let session = ARKitSession()
    let hands = HandTrackingProvider()
    let world = WorldTrackingProvider()
    let mesh = SceneReconstructionProvider()
    private var objects: ObjectTrackingProvider?
    private var detector: BottleDetector?
    private var pieces: [UUID: (time: TimeInterval, points: [V3])] = [:]
    private var lastAttempt = -Double.infinity
    private var revision = 0

    func start() async throws {
        guard HandTrackingProvider.isSupported, WorldTrackingProvider.isSupported,
              SceneReconstructionProvider.isSupported else { throw Failure.unavailable }
        let permissions = await session.requestAuthorization(for: [.handTracking, .worldSensing])
        guard permissions[.handTracking] == .allowed, permissions[.worldSensing] == .allowed else {
            throw Failure.permission
        }
        try Task.checkCancellation()
        guard let url = Bundle.main.url(forResource: "PointNet40", withExtension: "mlmodelc") else {
            throw Failure.model
        }
        detector = BottleDetector(modelURL: url)
        var providers: [any DataProvider] = [world, hands, mesh]
        // PointNet is the bundled, general-purpose path. A lab with an existing, correctly
        // scaled reference file can additionally use Apple's native pose tracker.
        if ObjectTrackingProvider.isSupported,
           let url = Bundle.main.url(forResource: "Bottle50", withExtension: "referenceobject"),
           let reference = try? await Self.reference(url) {
            let provider = ObjectTrackingProvider(referenceObjects: [reference])
            providers.append(provider)
            objects = provider
        }
        try Task.checkCancellation()
        try await session.run(providers)
    }

    private static func reference(_ url: URL) async throws -> ReferenceObject {
        #if compiler(>=6.4)
        if #available(visionOS 27.0, *) {
            var configuration = ReferenceObject.Configuration()
            configuration.highFrameRateTrackingEnabled = true
            return try await ReferenceObject(from: url, configuration: configuration)
        }
        #endif
        return try await ReferenceObject(from: url)
    }

    enum Failure: LocalizedError {
        case permission, unavailable, model
        var errorDescription: String? {
            switch self {
            case .permission: "Allow Hand Tracking and World Sensing in Settings, then reopen Semi-auto."
            case .unavailable: "Semi-auto needs a Vision Pro with scene reconstruction."
            case .model: "PointNet is missing. Reinstall Robot Lab Hands."
            }
        }
    }

    func reset() {
        pieces.removeAll()
        lastAttempt = -.infinity
        revision &+= 1
    }

    func stop() { reset(); session.stop() }

    func located(at now: TimeInterval) -> Bool {
        world.state == .running && hands.state == .running && mesh.state == .running &&
            world.queryDeviceAnchor(atTimestamp: now)?.isTracked == true
    }

    func handPoints(at now: TimeInterval) -> (tip: V3?, occupied: [V3]) {
        guard hands.state == .running else { return (nil, []) }
        let pair = hands.handAnchors(at: now)
        var tip: V3?, points = [V3]()
        for hand in [pair.rightHand, pair.leftHand].compactMap({ $0 }) where hand.isTracked {
            guard let skeleton = hand.handSkeleton else { continue }
            for name: HandSkeleton.JointName in [.indexFingerTip, .thumbTip, .middleFingerTip, .littleFingerTip,
                                                  .middleFingerKnuckle, .wrist, .forearmArm] {
                let j = skeleton.joint(name)
                guard j.isTracked else { continue }
                let p = (hand.originFromAnchorTransform * j.anchorFromJointTransform).position
                guard p.x.isFinite && p.y.isFinite && p.z.isFinite else { continue }
                if name == .indexFingerTip && tip == nil { tip = p }
                points.append(p)
            }
        }
        return (tip, points)
    }

    func observations(_ pilot: BottlePilot) async {
        await withTaskGroup(of: Void.self) { group in
            group.addTask { await self.consumeMesh(pilot) }
            if let objects { group.addTask { await self.consumeObjects(objects, pilot) } }
            await group.waitForAll()
        }
    }

    private func consumeObjects(_ provider: ObjectTrackingProvider, _ pilot: BottlePilot) async {
        for await update in provider.anchorUpdates {
            guard !Task.isCancelled else { break }
            let anchor = update.anchor
            guard let frame = pilot.frame, pilot.isScanning else { continue }
            guard update.event != .removed, anchor.isTracked else {
                pilot.observe([], source: .reference, time: update.timestamp)
                continue
            }
            let transform = frame.robotFromWorld * anchor.originFromAnchorTransform
            let box = anchor.boundingBox
            let bottom = PickFrame.apply(transform, V3(box.center.x, box.min.y, box.center.z))
            let valid = transform.columns.1.z > 0.99 && (0.193...0.227).contains(box.extent.y)
                && (0.056...0.074).contains(box.extent.x) && (0.056...0.074).contains(box.extent.z)
            pilot.observe(valid ? [bottom] : [], source: .reference, time: update.timestamp)
        }
    }

    private func consumeMesh(_ pilot: BottlePilot) async {
        guard let detector else { return }
        for await update in mesh.anchorUpdates {
            guard !Task.isCancelled else { break }
            guard let frame = pilot.frame, pilot.isScanning else { continue }
            let anchor = update.anchor, time = update.timestamp
            guard CACurrentMediaTime() - time < 1.0 else { continue }
            let previous = pieces.removeValue(forKey: anchor.id)
            if update.event != .removed {
                let points = Self.vertices(anchor, frame: frame)
                if !points.isEmpty { pieces[anchor.id] = (time, points) }
                if points.isEmpty && previous == nil { continue }
            } else if previous == nil { continue }
            pieces = pieces.filter { time - $0.value.time <= 1.0 }
            guard time - lastAttempt >= 0.12 else { continue }
            lastAttempt = time
            let snapshot = revision
            do {
                let cloud = pieces.values.flatMap(\.points)
                let candidates: [V3]
                if let locked = pilot.occludedNeck {
                    candidates = BottleCloud.verifyBody(cloud, locked: locked).map { [$0] } ?? []
                } else {
                    candidates = try await detector.detect(cloud)
                }
                guard !Task.isCancelled, snapshot == revision, pilot.isScanning else { continue }
                pilot.observe(candidates, source: .mesh, time: time)
            } catch {
                pilot.fail("Couldn’t run the object detector. Close and reopen Semi-auto.")
                return
            }
        }
    }

    private static func vertices(_ anchor: MeshAnchor, frame: PickFrame) -> [V3] {
        let vertices = anchor.geometry.vertices
        guard vertices.format == .float3, vertices.stride >= 12, vertices.count > 0,
              vertices.offset + (vertices.count - 1) * vertices.stride + 12 <= vertices.buffer.length else { return [] }
        let buffer = UnsafeRawPointer(vertices.buffer.contents()).advanced(by: vertices.offset)
        let transform = frame.robotFromWorld * anchor.originFromAnchorTransform
        var result = [V3]()
        for i in 0..<vertices.count {
            let v = buffer.advanced(by: i * vertices.stride)
            let local = V3(v.loadUnaligned(as: Float.self), v.loadUnaligned(fromByteOffset: 4, as: Float.self),
                           v.loadUnaligned(fromByteOffset: 8, as: Float.self))
            let point = PickFrame.apply(transform, local)
            // Only keep the table sector and a margin for the observed bottle radius.
            let radial = hypot(point.x - PickFrame.pan.x, point.y)
            if (0.24...0.39).contains(radial), point.x > 0.215, abs(point.y) < 0.28,
               (0.012...0.26).contains(point.z) { result.append(point) }
        }
        return result
    }
}
