import ARKit
import Observation
import QuartzCore
import RealityKit
import SwiftUI
import simd

struct TrackedHand {
    let position: V3
    let orientation: simd_quatf
    let predictedPalm: simd_float4x4?
    let pinch: PinchSample?
    var fingertipDistance: Float? = nil
    var jawOrientation: simd_quatf? = nil
    var wristBend: Float? = nil
    var handTilt: Float? = nil
    let timestamp: TimeInterval
}

/// The workshop uses ARKit updates for games and native predicted anchors while driving a real arm.
@MainActor @Observable
final class AppleHandTracking {
    private(set) var status = "Open the workshop to start hand tracking."
    private(set) var running = false
    @ObservationIgnored private var session: ARKitSession?
    @ObservationIgnored private var world: WorldTrackingProvider?
    @ObservationIgnored private var samples: [RobotSide: TrackedHand] = [:]
    @ObservationIgnored private var pinchFilters: [RobotSide: PinchFilter] = [:]

    @ObservationIgnored private var worker: Task<Void, Never>?
    @ObservationIgnored private var usesNativeAnchors = false
    @ObservationIgnored private var timedProvider: HandTrackingProvider?

    func timedAnchor(side: RobotSide, at time: TimeInterval) -> HandAnchor? {
        guard running, let timedProvider, timedProvider.state == .running else { return nil }
        let pair = timedProvider.handAnchors(at: time)
        return side == .left ? pair.leftHand : pair.rightHand
    }

    /// Stop the old providers and clear their samples before a different source can drive the arm.
    func start(nativeAnchors: Bool) {
        stop()
        let previous = worker
        usesNativeAnchors = nativeAnchors
        worker = Task {
            await previous?.value
            guard !Task.isCancelled else { return }
            await run(nativeAnchors: nativeAnchors)
        }
    }

    func hand(_ side: RobotSide, at time: TimeInterval) -> TrackedHand? {
        guard running, let sample = samples[side], time - sample.timestamp < 0.2 else { return nil }
        return sample
    }

    var deviceTransform: simd_float4x4? {
        guard let world, world.state == .running,
              let anchor = world.queryDeviceAnchor(atTimestamp: CACurrentMediaTime()), anchor.isTracked else { return nil }
        return anchor.originFromAnchorTransform
    }

    private func run(nativeAnchors: Bool) async {
        guard HandTrackingProvider.isSupported, WorldTrackingProvider.isSupported else {
            status = "Hand tracking is unavailable. Try the simulation with manual controls."
            return
        }
        let session = ARKitSession(), world = WorldTrackingProvider()
        self.session = session
        self.world = world
        defer {
            session.stop()
            // An old task finishing after a rapid close/reopen must not stop the new session.
            if self.session === session {
                self.session = nil; self.world = nil; running = false; samples.removeAll(); pinchFilters.removeAll()
            }
        }
        status = "Allow hand tracking on your Vision Pro."
        let permissions = await session.requestAuthorization(for: [.handTracking])
        guard !Task.isCancelled else { return }
        guard permissions[.handTracking] == .allowed else {
            status = "Allow Robot Lab Hands in Settings → Privacy & Security → Hand Tracking, then reopen the controls."
            return
        }
        let spatial = nativeAnchors ? SpatialTrackingSession() : nil
        do {
            if let spatial {
                let missing = await spatial.run(.init(tracking: [.hand]))
                try Task.checkCancellation()
                var unavailable = missing?.anchor.contains(.hand) == true
                #if !targetEnvironment(simulator)
                unavailable = unavailable || missing?.missingAuthorizations.contains(.handTracking) == true
                #endif
                if unavailable {
                    status = "RealityKit hand tracking is unavailable. Check hand tracking access in Settings."
                } else {
                    try await session.run([world])
                    try Task.checkCancellation()
                    running = true
                    status = "SO-101 hand tracking is active."
                    await monitor(session)
                }
            } else {
                let hands = HandTrackingProvider()
                try await session.run([hands, world])
                guard !Task.isCancelled else { return }
                timedProvider = hands
                running = true
                status = "Hand tracking is active. Bring your hands into view."
                await withTaskGroup(of: Void.self) { group in
                    group.addTask { await self.consume(hands, session: session) }
                    group.addTask { await self.monitor(session) }
                    await group.waitForAll()
                }
            }
        } catch {
            if !Task.isCancelled { status = "Hand tracking couldn’t start (\((error as NSError).code))." }
        }
        if let spatial { await spatial.stop() }
    }

    func stop() {
        worker?.cancel()
        usesNativeAnchors = false
        timedProvider = nil
        session?.stop()
        session = nil
        world = nil
        running = false
        samples.removeAll()
        pinchFilters.removeAll()
    }

    private func consume(_ provider: HandTrackingProvider, session: ARKitSession) async {
        for await update in provider.anchorUpdates {
            if Task.isCancelled || self.session !== session { break }
            let anchor = update.anchor
            let side: RobotSide = anchor.chirality == .left ? .left : .right
            guard update.event != .removed, anchor.isTracked else {
                samples.removeValue(forKey: side)
                continue
            }
            // The hand anchor's wrist pose stays usable even when the pinch hides a fingertip.
            let transform = anchor.originFromAnchorTransform
            let position = transform.position
            guard position.x.isFinite, position.y.isFinite, position.z.isFinite else { continue }
            let time = CACurrentMediaTime()
            if let skeleton = anchor.handSkeleton {
                let thumb = skeleton.joint(.thumbTip)
                let index = skeleton.joint(.indexFingerTip)
                if thumb.isTracked && index.isTracked {
                    let distance = simd_distance(thumb.anchorFromJointTransform.position, index.anchorFromJointTransform.position)
                    pinchFilters[side, default: PinchFilter()].update(distance: distance, at: time)
                }
            }
            // Retain the timestamp of the last valid pinch through briefly missing fingertips.
            let pinch = pinchFilters[side]?.latest
            samples[side] = TrackedHand(position: position, orientation: simd_quatf(transform), predictedPalm: nil, pinch: pinch, timestamp: time)
        }
    }

    private func monitor(_ session: ARKitSession) async {
        for await event in session.events {
            if Task.isCancelled || self.session !== session { break }
            switch event {
            case .authorizationChanged(type: .handTracking, status: let authorization):
                if authorization != .allowed {
                    running = false
                    samples.removeAll()
                    status = "Hand tracking permission was revoked. The robot is paused."
                    session.stop()
                }
            case .dataProviderStateChanged(dataProviders: _, newState: let state, error: let error):
                running = state == .running && error == nil
                if !running {
                    samples.removeAll()
                    status = error.map { "Hand tracking was interrupted (\(($0 as NSError).code))." } ?? "Hand tracking is paused. Return to the immersive space."
                } else { status = usesNativeAnchors ? "SO-101 hand tracking is active." : "Hand tracking is active. Bring your hands into view." }
            default: break
            }
        }
    }
}

@MainActor
final class SO101HandRig {
    typealias Joint = AnchoringComponent.Target.HandLocation.HandJoint
    let display: HandDisplay
    let skeleton: SkeletonHand
    let comparison: SkeletonHand?
    let palmAnchor: AnchorEntity?
    private let joints: [Joint: AnchorEntity]
    private static let forearm: [(Joint, HandSkeleton.JointName)] = [
        (.forearmArm, .forearmArm), (.forearmWrist, .forearmWrist)
    ]
    private static let arJoints = Dictionary(uniqueKeysWithValues: SkeletonHand.landmarks + forearm)
    private var palmFromControl: simd_float4x4?
    private var wristFromControl: simd_float4x4?
    private var palmFromJaws: simd_quatf?
    private(set) var timedAnchor: HandAnchor?

    init(side: RobotSide, display: HandDisplay, content: RealityViewContent) {
        self.display = display
        let mode: AnchoringComponent.TrackingMode? = display == .timed ? nil : (display == .continuous ? .continuous : .predicted)
        let overlay = display == .overlay
        skeleton = SkeletonHand(side: side, mode: mode, color: overlay ? .systemOrange : .systemCyan, overlay: overlay)
        comparison = overlay ? SkeletonHand(side: side, mode: .continuous, color: .systemCyan, overlay: true) : nil
        let chirality: AnchoringComponent.Target.Chirality = side == .left ? .left : .right
        var anchors = Dictionary(uniqueKeysWithValues: zip(SkeletonHand.landmarks.map(\.native), skeleton.anchors))
        if let mode {
            // Forearm anchors use the pilot’s tracking mode, independently of the visible 21-point skeleton.
            for (joint, _) in Self.forearm {
                let anchor = AnchorEntity(.hand(chirality, location: .joint(for: joint)), trackingMode: mode,
                                          physicsSimulation: .none)
                anchors[joint] = anchor
                content.add(anchor)
            }
        }
        joints = anchors
        palmAnchor = mode.map { AnchorEntity(.hand(chirality, location: .palm), trackingMode: $0, physicsSimulation: .none) }
        if let palmAnchor { content.add(palmAnchor) }
        for layer in [skeleton, comparison].compactMap({ $0 }) {
            content.add(layer.root)
            for anchor in layer.anchors { content.add(anchor) }
        }
    }

    func draw(ready: Bool, settings: HandRenderSettings, now: TimeInterval) {
        _ = skeleton.draw(anchor: timedAnchor, ready: ready, settings: settings, now: now)
        _ = comparison?.draw(anchor: nil, ready: ready, settings: settings, now: now)
    }

    private func transform(_ entity: AnchorEntity?, at now: TimeInterval) -> simd_float4x4? {
        guard let anchor = entity, anchor.isAnchored else { return nil }
        #if compiler(>=6.2)
        if #available(visionOS 26.0, *),
           let hand = anchor.components[ARKitAnchorComponent.self]?.anchor as? HandAnchor,
           !hand.isTracked || now - hand.timestamp >= 0.2 { return nil }
        #endif
        let transform = anchor.transformMatrix(relativeTo: nil)
        let p = transform.position
        guard p.x.isFinite, p.y.isFinite, p.z.isFinite, simd_length_squared(p) > 1e-8 else { return nil }
        return transform
    }

    func sample(at now: TimeInterval, timed: HandAnchor?, minimumJawGap: Float) -> TrackedHand? {
        timedAnchor = timed
        func jointTransform(_ joint: Joint) -> simd_float4x4? {
            guard display == .timed else { return transform(joints[joint], at: now) }
            guard let timed, timed.isTracked, let name = Self.arJoints[joint], let skeleton = timed.handSkeleton else { return nil }
            let point = skeleton.joint(name)
            return point.isTracked ? timed.originFromAnchorTransform * point.anchorFromJointTransform : nil
        }
        let wrist = jointTransform(.wrist)
        let nativePalm = display == .timed ? (timed?.isTracked == true ? timed?.originFromAnchorTransform : nil)
                                           : transform(palmAnchor, at: now)
        guard let reference = nativePalm ?? wrist else { return nil }
        func point(_ joint: Joint) -> V3? {
            guard let p = jointTransform(joint)?.position, simd_distance(p, reference.position) < 0.30 else { return nil }
            return p
        }

        let index = point(.indexFingerKnuckle), little = point(.littleFingerKnuckle)
        let middle = point(.middleFingerKnuckle)
        var palm: simd_float4x4?
        if let wrist, let index, let little, let middle, let ring = point(.ringFingerKnuckle) {
            palm = Self.palmFrame(wrist: wrist.position, index: index, middle: middle, ring: ring, little: little)
        }
        let measured = palm != nil
        // Keep the robot's anatomical frame on a live rigid anchor when some knuckles disappear.
        // Cache only offsets within the hand, never an old world-space pose.
        if palm == nil, let nativePalm, let palmFromControl { palm = nativePalm * palmFromControl }
        if palm == nil, let wrist, let wristFromControl { palm = wrist * wristFromControl }
        if palm == nil, let wrist, let index, let little {
            let center = (index + little) / 2
            palm = Self.palmFrame(wrist: wrist.position, index: index, middle: center, ring: center, little: little)
        }
        if palm == nil, display != .timed { palm = nativePalm }
        if let palm, measured || wristFromControl == nil {
            if let wrist { wristFromControl = wrist.inverse * palm }
            if let nativePalm { palmFromControl = nativePalm.inverse * palm }
        }
        var distance: Float?
        var jawOrientation: simd_quatf?
        if let thumb = point(.thumbTip), let index = point(.indexFingerTip) {
            distance = simd_distance(thumb, index)
            if let palm, let distance, distance >= minimumJawGap,
               var measured = Self.jawFrame(thumb: thumb, index: index, palm: palm.position) {
                let rotation = simd_quatf(palm)
                if let palmFromJaws {
                    let attached = rotation * palmFromJaws
                    // A line has two equivalent directions. Resolve it before quaternion
                    // filtering, so a fingertip swap never interpolates through half a turn.
                    let up = V3(0, 0, 1)
                    if simd_dot(attached.act(up), measured.act(up)) < 0 {
                        measured = measured * simd_quatf(angle: .pi, axis: [1, 0, 0])
                    }
                    // At contact tiny fingertip errors can swing the axis by many degrees.
                    let trust = min(1, (distance - minimumJawGap) / 0.012)
                    jawOrientation = simd_slerp(attached, measured, trust)
                } else {
                    jawOrientation = measured
                }
                if palmFromJaws == nil || distance >= minimumJawGap + 0.012 {
                    palmFromJaws = rotation.inverse * measured
                }
            }
        }
        if jawOrientation == nil, let palm, let palmFromJaws { jawOrientation = simd_quatf(palm) * palmFromJaws }
        let angles = Self.wristAngles(wrist: wrist?.position, middle: middle, index: index, little: little,
                                      forearm: jointTransform(.forearmArm)?.position,
                                      forearmWrist: jointTransform(.forearmWrist)?.position, side: skeleton.side)
        return TrackedHand(position: reference.position, orientation: simd_quatf(reference), predictedPalm: palm,
                           pinch: nil, fingertipDistance: distance, jawOrientation: jawOrientation,
                           wristBend: angles.bend, handTilt: angles.tilt, timestamp: now)
    }

    // Use the metacarpals so closing the fingertips cannot change the measured wrist angle.
    static func wristAngles(wrist: V3?, middle: V3?, index: V3?, little: V3?, forearm: V3?,
                            forearmWrist: V3?, side: RobotSide) -> (bend: Float?, tilt: Float?) {
        guard let wrist, let middle, (0.02...0.18).contains(simd_distance(middle, wrist)) else { return (nil, nil) }
        let hand = simd_normalize(middle - wrist)
        let tilt = atan2(-hand.y, hypot(hand.x, hand.z))  // world up is +Y, positive pitch points down
        guard let index, let little, let forearm else { return (nil, tilt) }
        let arm = (forearmWrist ?? wrist) - forearm
        let across = (index - little) * (side == .right ? Float(1) : -1)
        let hinge = across - simd_dot(across, hand) * hand
        guard (0.04...0.55).contains(simd_length(arm)), simd_length(hinge) > 0.01 else { return (nil, tilt) }
        // Signed flexion around the knuckles. Both hands have the same sign when bending palm-ward.
        let bend = atan2(simd_dot(simd_cross(simd_normalize(arm), hand), simd_normalize(hinge)),
                         simd_dot(simd_normalize(arm), hand))
        return (abs(bend) <= .pi / 2 ? bend : nil, tilt)
    }

    // Tool +z is the jaw axis toward the thumb; +x approaches the midpoint between the fingertips.
    static func jawFrame(thumb: V3, index: V3, palm: V3) -> simd_quatf? {
        let span = thumb - index
        guard simd_length(span) >= 0.018 else { return nil }
        let z = simd_normalize(span)
        let approach = (thumb + index) / 2 - palm
        let perpendicular = approach - simd_dot(approach, z) * z
        guard simd_length(perpendicular) > 0.015 else { return nil }
        let x = simd_normalize(perpendicular)
        return simd_quatf(simd_float3x3(columns: (x, simd_cross(z, x), z)))
    }

    // SO-101 convention: x points toward the fingers, z toward the index side of the palm.
    private static func palmFrame(wrist: V3, index: V3, middle: V3, ring: V3, little: V3) -> simd_float4x4? {
        let forward = middle - wrist
        guard simd_length(forward) > 0.02 else { return nil }
        let x = simd_normalize(forward)
        let across = index - little
        let perpendicular = across - simd_dot(across, x) * x
        guard simd_length(perpendicular) > 0.01 else { return nil }
        let z = simd_normalize(perpendicular)
        let origin = (wrist + (index + middle + ring + little) / 4) / 2
        return simd_float4x4(columns: (SIMD4(x, 0), SIMD4(simd_cross(z, x), 0), SIMD4(z, 0), SIMD4(origin, 1)))
    }
}
