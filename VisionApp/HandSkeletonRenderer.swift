import ARKit
import RealityKit
import SwiftUI

@MainActor
final class HandSkeletonRenderer {
    private var display: HandDisplay?
    private var layers: [SkeletonHand] = []
    private var settings: HandRenderSettings?
    private var lastReport = -Double.infinity
    private var lastSummary = ""
    private(set) var gestures: [RobotSide: PlayHandPose] = [:]
    private(set) var revision = 0

    func configure(_ next: HandDisplay, in content: RealityViewContent) {
        guard display != next else { return }
        for layer in layers {
            for anchor in layer.anchors { content.remove(anchor) }
            content.remove(layer.root)
        }
        layers.removeAll()
        display = next
        revision &+= 1
        gestures.removeAll()
        lastReport = -.infinity

        let modes: [AnchoringComponent.TrackingMode?] = switch next {
        case .continuous: [.continuous]
        case .predicted: [.predicted]
        case .overlay: [.continuous, .predicted]
        case .timed: [nil]
        }
        for mode in modes {
            for side in RobotSide.allCases {
                let overlay = next == .overlay
                let color: UIColor = overlay ? (mode == .predicted ? .systemOrange : .systemCyan)
                                             : (side == .left ? .systemCyan : .systemOrange)
                let hand = SkeletonHand(side: side, mode: mode, color: color, overlay: overlay)
                content.add(hand.root)
                for anchor in hand.anchors { content.add(anchor) }
                layers.append(hand)
            }
        }
    }

    func update(_ test: HandTrackingTest, at now: TimeInterval) {
        guard display == test.display else { return }
        let ready = test.access == .ready
        if settings != test.settings {
            for hand in layers { hand.reset() }
            settings = test.settings
            revision &+= 1
        }
        let timed = test.display == .timed
        var sample: (leftHand: HandAnchor?, rightHand: HandAnchor?) = (nil, nil)
        if ready, timed, let provider = test.provider, provider.state == .running {
            sample = provider.handAnchors(at: now + Double(test.settings.horizonMS) / 1000)
        }

        let report = now - lastReport >= 0.5
        var counts: [String] = []
        var boneCounts: [Int] = []
        for (index, hand) in layers.enumerated() {
            let anchor = hand.side == .left ? sample.leftHand : sample.rightHand
            let count = hand.draw(anchor: anchor, ready: ready, settings: test.settings, now: now)
            // In overlay mode the continuous pair drives contact exactly once.
            if index < 2 { gestures[hand.side] = ready && test.objectsVisible ? hand.gesture : nil }
            if report {
                counts.append("\(hand.side == .left ? "L" : "R") \(count.joints)/21")
                boneCounts.append(count.bones)
            }
        }
        guard report else { return }
        lastReport = now
        let text = test.display == .overlay && counts.count == 4
            ? "Continuous  \(counts[0]) · \(counts[1])     Predicted  \(counts[2]) · \(counts[3])"
            : counts.joined(separator: " · ")
        if test.counts != text { test.counts = text }
        let summary = "HandTest \(test.display.rawValue) \(test.access) \(text) bones=\(boneCounts) horizon=\(test.settings.horizonMS) smoothing=\(test.settings.smoothing.rawValue) hold=\(test.settings.holdMS)"
        if summary != lastSummary { print(summary); lastSummary = summary }
    }
}

struct HandJointSample {
    private(set) var position: V3?
    private(set) var live = false
    private var lastSeen = -Double.infinity

    mutating func update(_ raw: V3?, at now: TimeInterval, settings: HandRenderSettings) {
        let age = now - lastSeen
        guard let raw, raw.x.isFinite, raw.y.isFinite, raw.z.isFinite else {
            live = false
            if settings.holdMS == 0 || age > Double(settings.holdMS) / 1000 { position = nil }
            return
        }
        let tau = settings.smoothing.timeConstant
        if live, let previous = position, tau > 0, age >= 0, age < 0.15 {
            position = previous + Float(-expm1(-age / tau)) * (raw - previous)
        } else {
            position = raw
        }
        lastSeen = now
        live = true
    }
}

@MainActor
final class SkeletonHand {
    typealias NativeJoint = AnchoringComponent.Target.HandLocation.HandJoint
    // Same MediaPipe order for the two native APIs.
    static let landmarks: [(native: NativeJoint, ar: HandSkeleton.JointName)] = [
        (.wrist, .wrist),
        (.thumbKnuckle, .thumbKnuckle), (.thumbIntermediateBase, .thumbIntermediateBase),
        (.thumbIntermediateTip, .thumbIntermediateTip), (.thumbTip, .thumbTip),
        (.indexFingerKnuckle, .indexFingerKnuckle), (.indexFingerIntermediateBase, .indexFingerIntermediateBase),
        (.indexFingerIntermediateTip, .indexFingerIntermediateTip), (.indexFingerTip, .indexFingerTip),
        (.middleFingerKnuckle, .middleFingerKnuckle), (.middleFingerIntermediateBase, .middleFingerIntermediateBase),
        (.middleFingerIntermediateTip, .middleFingerIntermediateTip), (.middleFingerTip, .middleFingerTip),
        (.ringFingerKnuckle, .ringFingerKnuckle), (.ringFingerIntermediateBase, .ringFingerIntermediateBase),
        (.ringFingerIntermediateTip, .ringFingerIntermediateTip), (.ringFingerTip, .ringFingerTip),
        (.littleFingerKnuckle, .littleFingerKnuckle), (.littleFingerIntermediateBase, .littleFingerIntermediateBase),
        (.littleFingerIntermediateTip, .littleFingerIntermediateTip), (.littleFingerTip, .littleFingerTip)
    ]
    private static let connections = [
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
    ]

    let side: RobotSide
    let root = Entity()
    let anchors: [AnchorEntity]
    private let dots: [ModelEntity]
    private let bones: [ModelEntity]
    private var points = Array(repeating: HandJointSample(), count: landmarks.count)

    init(side: RobotSide, mode: AnchoringComponent.TrackingMode?, color: UIColor, overlay: Bool) {
        self.side = side
        anchors = mode.map { tracking in
            Self.landmarks.map { joint in
                AnchorEntity(.hand(side == .left ? .left : .right, location: .joint(for: joint.native)),
                             trackingMode: tracking, physicsSimulation: .none)
            }
        } ?? []
        let thin = overlay && mode == .predicted
        let dot = ModelEntity(mesh: .generateSphere(radius: thin ? 0.003 : 0.0045),
                              materials: [UnlitMaterial(color: overlay ? color : .white)])
        let bone = ModelEntity(mesh: .generateCylinder(height: 1, radius: thin ? 0.0013 : 0.002),
                               materials: [UnlitMaterial(color: color)])
        dots = Self.landmarks.map { _ in dot.clone(recursive: false) }
        bones = Self.connections.map { _ in bone.clone(recursive: false) }
        for entity in dots + bones {
            entity.isEnabled = false
            root.addChild(entity)
        }
    }

    func reset() {
        for i in points.indices { points[i] = HandJointSample() }
    }

    var gesture: PlayHandPose {
        func live(_ index: Int) -> V3? { points[index].live ? points[index].position : nil }
        var rotation: simd_quatf?
        if let wrist = live(0), let index = live(5), let little = live(17) {
            let across = index - little
            let normal = simd_cross(across, (index + little) / 2 - wrist)
            if simd_length(across) > 0.01, simd_length(normal) > 1e-5 {
                let x = simd_normalize(across), z = simd_normalize(normal)
                rotation = simd_quatf(simd_float3x3(columns: (x, simd_cross(z, x), z)))
            }
        }
        return PlayHandPose(thumb: live(4), index: live(8), middle: live(12), rotation: rotation)
    }

    func draw(anchor: HandAnchor?, ready: Bool, settings: HandRenderSettings,
              now: TimeInterval) -> (joints: Int, bones: Int) {
        guard ready else {
            reset()
            for entity in dots where entity.isEnabled { entity.isEnabled = false }
            for entity in bones where entity.isEnabled { entity.isEnabled = false }
            return (0, 0)
        }
        let native = !anchors.isEmpty
        let skeleton = anchor?.isTracked == true ? anchor?.handSkeleton : nil
        var live = 0
        for i in points.indices {
            var raw: V3?
            if !anchors.isEmpty {
                if anchors[i].isAnchored {
                    let p = anchors[i].position(relativeTo: nil)
                    if simd_length_squared(p) > 1e-8 { raw = p }
                }
            } else if let anchor, let skeleton {
                let joint = skeleton.joint(Self.landmarks[i].ar)
                if joint.isTracked { raw = (anchor.originFromAnchorTransform * joint.anchorFromJointTransform).position }
            }
            points[i].update(raw, at: now, settings: settings)
            if points[i].live { live += 1 }
            let dot = dots[i]
            guard let p = points[i].position else { dot.isEnabled = false; continue }
            let anchored = native && points[i].live
            let parent = anchored ? anchors[i] : root
            if dot.parent !== parent { parent.addChild(dot) }
            if anchored {
                dot.position = settings.smoothing == .off ? .zero : parent.convert(position: p, from: nil)
            } else {
                dot.position = p
            }
            dot.isEnabled = true
        }
        var drawn = 0
        for (index, edge) in Self.connections.enumerated() {
            let (a, b) = edge
            let bone = bones[index]
            guard let start = points[a].position, let end = points[b].position else { bone.isEnabled = false; continue }
            // Preserve RealityKit's render-time prediction even when the filter adds a local offset.
            let anchored = native && points[a].live && points[b].live
            let parent = anchored ? anchors[a] : root
            let localStart = anchored ? dots[a].position : start
            let localEnd = anchored ? dots[b].position(relativeTo: parent) : end
            let offset = localEnd - localStart
            let length = simd_length(offset)
            guard (0.001...0.16).contains(length) else { bone.isEnabled = false; continue }
            if bone.parent !== parent { parent.addChild(bone) }
            bone.transform = Transform(scale: [1, length, 1],
                                       rotation: simd_quatf(from: [0, 1, 0], to: offset / length),
                                       translation: localStart + offset / 2)
            bone.isEnabled = true
            drawn += 1
        }
        return (live, drawn)
    }
}
