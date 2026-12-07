import ARKit
import Observation
import QuartzCore
import simd

/// Pose of the palm frame in the world:
/// origin halfway between the wrist and the knuckles, x toward the fingers (wrist → middle knuckle),
/// z toward the index side (little knuckle → index knuckle), y = z × x.
/// Hand held like a handshake (thumb up, fingers forward) = the gripper of the SO-101 at rest, jaws opening up.
struct TrackedHand {
    let position: V3
    let orientation: simd_quatf
    let pinch: PinchSample?
    let timestamp: TimeInterval
}

/// Native visionOS joints only. No video capture, network, MediaPipe or hand-rendering entities.
@MainActor @Observable
final class AppleHandTracking {
    private(set) var status = "Ouvre l’atelier pour activer le suivi Apple."
    private(set) var running = false
    @ObservationIgnored private var session: ARKitSession?
    @ObservationIgnored private var world: WorldTrackingProvider?
    @ObservationIgnored private var samples: [RobotSide: TrackedHand] = [:]
    @ObservationIgnored private var pinchFilters: [RobotSide: PinchFilter] = [:]
    /// Last palm frame seen in hand-anchor space: reused while a knuckle is briefly hidden.
    @ObservationIgnored private var palms: [RobotSide: simd_float4x4] = [:]

    func hand(_ side: RobotSide, at time: TimeInterval) -> TrackedHand? {
        guard running, let sample = samples[side], time - sample.timestamp < 0.2 else { return nil }
        return sample
    }

    var deviceTransform: simd_float4x4? {
        guard let world, world.state == .running,
              let anchor = world.queryDeviceAnchor(atTimestamp: CACurrentMediaTime()), anchor.isTracked else { return nil }
        return anchor.originFromAnchorTransform
    }

    func run() async {
        guard HandTrackingProvider.isSupported, WorldTrackingProvider.isSupported else {
            status = "Suivi des mains indisponible ici. Utilise les commandes manuelles pour essayer la scène."
            return
        }
        let session = ARKitSession(), hands = HandTrackingProvider(), world = WorldTrackingProvider()
        self.session = session
        self.world = world
        defer {
            session.stop()
            // An old task finishing after a rapid close/reopen must not stop the new session.
            if self.session === session {
                self.session = nil; self.world = nil; running = false; samples.removeAll(); pinchFilters.removeAll(); palms.removeAll()
            }
        }
        status = "Autorise le suivi des mains dans le Vision Pro."
        let permissions = await session.requestAuthorization(for: [.handTracking])
        guard !Task.isCancelled else { return }
        guard permissions[.handTracking] == .allowed else {
            status = "Suivi refusé. Autorise Robot Lab dans Réglages → Confidentialité et sécurité → Suivi des mains, puis rouvre l’atelier."
            return
        }
        do {
            try await session.run([hands, world])
            running = true
            status = "Suivi Apple actif · présente tes mains devant toi."
            await withTaskGroup(of: Void.self) { group in
                group.addTask { await self.consume(hands, session: session) }
                group.addTask { await self.monitor(session) }
                await group.waitForAll()
            }
        } catch {
            if !Task.isCancelled { status = "Le suivi Apple n’a pas démarré : \(error.localizedDescription)" }
        }
    }

    func stop() {
        session?.stop()
        session = nil
        world = nil
        running = false
        samples.removeAll()
        pinchFilters.removeAll()
        palms.removeAll()
    }

    /// Palm frame in hand-anchor space (see `TrackedHand`), nil when a needed joint is not tracked.
    private static func palmFrame(_ skeleton: HandSkeleton) -> simd_float4x4? {
        let names: [HandSkeleton.JointName] = [.wrist, .indexFingerKnuckle, .middleFingerKnuckle, .ringFingerKnuckle, .littleFingerKnuckle]
        var points: [V3] = []
        for name in names {
            let joint = skeleton.joint(name)
            guard joint.isTracked else { return nil }
            points.append(joint.anchorFromJointTransform.position)
        }
        let wrist = points[0], index = points[1], middle = points[2], little = points[4]
        let knuckles = (points[1] + points[2] + points[3] + points[4]) / 4
        let forward = middle - wrist
        guard simd_length(forward) > 0.02 else { return nil }
        let x = simd_normalize(forward)
        var z = index - little
        z -= simd_dot(z, x) * x
        guard simd_length(z) > 0.01 else { return nil }
        z = simd_normalize(z)
        let y = simd_cross(z, x)
        let origin = (wrist + knuckles) / 2
        return simd_float4x4(columns: (SIMD4(x, 0), SIMD4(y, 0), SIMD4(z, 0), SIMD4(origin, 1)))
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
            let time = CACurrentMediaTime()
            if let skeleton = anchor.handSkeleton {
                // The knuckles stay visible when the pinch hides a fingertip: the palm frame is built from them.
                if let palm = Self.palmFrame(skeleton) { palms[side] = palm }
                let thumb = skeleton.joint(.thumbTip)
                let index = skeleton.joint(.indexFingerTip)
                if thumb.isTracked && index.isTracked {
                    let distance = simd_distance(thumb.anchorFromJointTransform.position, index.anchorFromJointTransform.position)
                    pinchFilters[side, default: PinchFilter()].update(distance: distance, at: time)
                }
            }
            // No palm seen yet for this hand: no sample rather than a frame with other axes.
            guard let palm = palms[side] else { continue }
            let transform = anchor.originFromAnchorTransform * palm
            let position = transform.position
            guard position.x.isFinite, position.y.isFinite, position.z.isFinite else { continue }
            // Retain the timestamp of the last valid pinch through briefly missing fingertips.
            let pinch = pinchFilters[side]?.latest
            samples[side] = TrackedHand(position: position, orientation: simd_quatf(transform), pinch: pinch, timestamp: time)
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
                    status = "Autorisation de suivi retirée. Le robot est en pause."
                    session.stop()
                }
            case .dataProviderStateChanged(dataProviders: _, newState: let state, error: let error):
                running = state == .running && error == nil
                if !running {
                    samples.removeAll()
                    status = error.map { "Suivi interrompu : \($0.localizedDescription)" } ?? "Suivi en pause · reviens dans l’atelier."
                } else { status = "Suivi Apple actif · présente tes mains devant toi." }
            default: break
            }
        }
    }
}
