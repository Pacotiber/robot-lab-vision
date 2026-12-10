import RealityKit
import UIKit

enum RobotGame: String, CaseIterable, Identifiable {
    case sorter, stack, handover, targets, orientation, pinch, path
    var id: Self { self }
    var title: String {
        switch self {
        case .sorter: "Shape sorter"
        case .stack: "Stacking"
        case .handover: "Handoff"
        case .targets: "Targets"
        case .orientation: "Orientation"
        case .pinch: "Gripper opening"
        case .path: "Follow the path"
        }
    }
    var symbol: String {
        switch self {
        case .sorter: "square.on.circle"
        case .stack: "square.stack.3d.up"
        case .handover: "arrow.left.arrow.right"
        case .targets: "scope"
        case .orientation: "rotate.3d"
        case .pinch: "arrow.left.and.right"
        case .path: "point.topleft.down.to.point.bottomright.curvepath"
        }
    }
    var instruction: String {
        switch self {
        case .sorter: "Pick up each shape and drop it into the matching hole."
        case .stack: "Stack the four cubes on the green square."
        case .handover: "Pick up the cylinder with the left gripper, pass it to the right, and drop it in the basket."
        case .targets: "Touch the matching targets with each gripper."
        case .orientation: "Match the ghost gripper’s pose and hold for 0.8 seconds."
        case .pinch: "Fit the gripper between the markers and hold for 0.8 seconds."
        case .path: "Keep the gripper within 2.5 cm of the moving ball."
        }
    }
    var duration: Float? {
        switch self {
        case .targets, .pinch: 45
        case .orientation: 60
        case .path: 40
        default: nil
        }
    }
    var goal: Int? {
        switch self { case .sorter, .handover: 5; case .stack: 4; default: nil }
    }
}

@MainActor
final class RobotGames {
    private final class Piece {
        let shape: GameShape, entity: ModelEntity
        var heldBy: RobotSide?
        var offset = Transform()
        var gripOpening: Float = 0
        var leftVisited = false, passed = false, done = false
        init(_ shape: GameShape, _ entity: ModelEntity) { self.shape = shape; self.entity = entity }
    }

    let root = Entity()
    static let table: Float = 0.26
    private(set) var mode: RobotGame = .sorter
    private(set) var score = 0
    private(set) var elapsed: Float = 0
    private(set) var finished = false
    private(set) var detail = ""
    private var pieces: [Piece] = []
    private var targets: [RobotSide: Entity] = [:]
    private var holds: [RobotSide: Float] = [:]
    private var widths: [RobotSide: Float] = [:]
    private var inside: [RobotSide: Float] = [:]
    private var active: [RobotSide: Float] = [:]
    private var stackHold: Float = 0
    private var neutral = simd_quatf()

    var scoreText: String {
        if mode == .path { return "\(score) %" }
        if let goal = mode.goal { return "\(score) / \(goal)" }
        return "\(score)"
    }
    var remaining: Int? { mode.duration.map { max(0, Int(ceil($0 - elapsed))) } }

    func select(_ game: RobotGame, neutral: simd_quatf) throws {
        mode = game
        self.neutral = neutral
        root.children.removeAll()
        pieces.removeAll(); targets.removeAll(); holds.removeAll(); widths.removeAll()
        inside.removeAll(); active.removeAll()
        elapsed = 0; score = 0; stackHold = 0; finished = false; detail = ""
        root.addChild(GameGeometry.box([0.56, 0.70, 0.012], at: [0.09, 0, Self.table - 0.006],
                                       color: UIColor(white: 0.12, alpha: 1), solid: true))
        for side in RobotSide.allCases {
            root.addChild(GameGeometry.box([0.54, 0.003, 0.002], at: [0.09, side.sign * 0.345, Self.table + 0.001], color: side.color))
        }
        switch mode {
        case .sorter:
            try makeSorter()
            for shape in GameShape.shapes { try addPiece(shape) }
        case .stack:
            root.addChild(GameGeometry.box([0.08, 0.08, 0.002], at: [0.14, 0, Self.table + 0.001], color: .systemGreen))
            for shape in GameShape.stack { try addPiece(shape) }
        case .handover:
            makeBasket()
            try addPiece(.baton)
        case .targets:
            for side in RobotSide.allCases {
                let target = GameGeometry.sphere(radius: 0.016, color: side.color)
                targets[side] = target; root.addChild(target); placeTarget(side)
            }
        case .orientation:
            for side in RobotSide.allCases {
                let ghost = GameGeometry.ghost(color: side.color)
                targets[side] = ghost; root.addChild(ghost); placeOrientation(side)
            }
        case .pinch:
            for side in RobotSide.allCases {
                let gauge = Entity()
                for sign: Float in [-1, 1] {
                    gauge.addChild(GameGeometry.box([0.028, 0.002, 0.038], at: [0, sign * 0.024, -0.012], color: side.color))
                }
                root.addChild(gauge); targets[side] = gauge; placeWidth(side)
            }
        case .path:
            for side in RobotSide.allCases {
                let bead = GameGeometry.sphere(radius: 0.013, color: side.color)
                root.addChild(bead); targets[side] = bead
                let dot = GameGeometry.sphere(radius: 0.0016, color: side.color.withAlphaComponent(0.5))
                for i in 0..<100 {
                    let mark = dot.clone(recursive: false)
                    mark.position = path(side, Float(i) * 8 / 100)
                    root.addChild(mark)
                }
                bead.position = path(side, 0)
            }
        }
    }

    private func addPiece(_ shape: GameShape) throws {
        let entity = try GameGeometry.piece(shape)
        entity.name = shape.id
        root.addChild(entity)
        let piece = Piece(shape, entity)
        pieces.append(piece)
        respawn(piece)
    }

    private func makeSorter() throws {
        let wall = UIColor(white: 0.24, alpha: 1)
        for sign: Float in [-1, 1] {
            root.addChild(GameGeometry.box([0.008, 0.22, 0.08], at: [0.10 + sign * 0.084, 0, Self.table + 0.04], color: wall, solid: true))
            root.addChild(GameGeometry.box([0.16, 0.008, 0.08], at: [0.10, sign * 0.114, Self.table + 0.04], color: wall, solid: true))
        }
        for shape in GameShape.shapes {
            let cell = try GameGeometry.holeCell(shape)
            cell.position = [0.10 + shape.hole.x, shape.hole.y, Self.table + 0.08]
            root.addChild(cell)
        }
        root.addChild(GameGeometry.box([0.08, 0.22 / 3, 0.008], at: [0.06, 0, Self.table + 0.08], color: wall, solid: true))
    }

    private func makeBasket() {
        for sign: Float in [-1, 1] {
            root.addChild(GameGeometry.box([0.008, 0.13, 0.06], at: [0.08 + sign * 0.065, -0.20, Self.table + 0.03], color: .systemTeal, solid: true))
            root.addChild(GameGeometry.box([0.13, 0.008, 0.06], at: [0.08, -0.20 + sign * 0.065, Self.table + 0.03], color: .systemTeal, solid: true))
        }
        root.addChild(GameGeometry.box([0.13, 0.13, 0.003], at: [0.08, -0.20, Self.table + 0.0015], color: .systemTeal, solid: true))
    }

    private func respawn(_ p: Piece) {
        p.heldBy = nil; p.leftVisited = false; p.passed = false; p.done = false
        p.entity.position = [p.shape.home.x, p.shape.home.y, Self.table + 0.023]
        p.entity.orientation = simd_quatf(angle: mode == .sorter ? p.shape.hole.z : 0, axis: [0, 0, 1])
        p.entity.physicsBody?.mode = .dynamic
        p.entity.physicsMotion = PhysicsMotionComponent()
    }

    func heldOpening(_ side: RobotSide) -> Float? {
        pieces.first(where: { $0.heldBy == side })?.gripOpening
    }

    func releaseGrasps() {
        for piece in pieces where piece.heldBy != nil { release(piece) }
        holds.removeAll()
        stackHold = 0
    }

    private func release(_ piece: Piece) {
        piece.heldBy = nil
        piece.entity.physicsBody?.mode = .dynamic
        piece.entity.physicsMotion = PhysicsMotionComponent()
    }

    func update(dt: Float, poses: [RobotSide: ToolPose], closedGrips: [RobotSide: Bool]) {
        if poses.isEmpty {
            holds.removeAll()
            return
        }
        // Pieces can still be released after the score is final.
        if mode.goal != nil { updateGrasps(poses, closedGrips: closedGrips) }
        guard !finished else { return }
        elapsed += dt
        if let duration = mode.duration, elapsed >= duration {
            elapsed = duration; finished = true; detail = "Time’s up. Select Play again to restart."
            return
        }
        if mode.goal != nil {
            scorePieces(dt: dt)
        } else { updateSkills(dt: dt, poses: poses) }
    }

    private func updateGrasps(_ poses: [RobotSide: ToolPose], closedGrips: [RobotSide: Bool]) {
        // An unobserved pinch can neither grab nor release. A tracked wrist can still move its piece.
        for p in pieces where !p.done {
            if let side = p.heldBy, closedGrips[side] == false { release(p) }
        }
        for side in RobotSide.allCases {
            guard closedGrips[side] == true, let pose = poses[side],
                  !pieces.contains(where: { $0.heldBy == side }) else { continue }
            let candidates = pieces.filter { p in
                guard !p.done, p.heldBy == nil else { return false }
                let local = pose.orientation.inverse.act(p.entity.position - pose.position)
                return abs(local.x) < p.shape.radius + 0.01 && abs(local.y) < 0.025 && abs(local.z + 0.01) < 0.032
            }
            if let p = candidates.min(by: { simd_distance($0.entity.position, pose.position) < simd_distance($1.entity.position, pose.position) }) {
                p.offset.translation = pose.orientation.inverse.act(p.entity.position - pose.position)
                p.offset.rotation = pose.orientation.inverse * p.entity.orientation
                // Center the object's span between the fingers, including asymmetric shapes.
                let axis = p.offset.rotation.inverse.act([0, 1, 0])
                let projected = p.shape.outline.map { $0.x * axis.x + $0.y * axis.y }
                let low = projected.min() ?? -0.02
                let high = projected.max() ?? 0.02
                p.offset.translation.y = -(low + high) * 0.5
                p.gripOpening = min(0.04, (high - low) * 0.5 + abs(axis.z) * 0.02 + 0.002)
                p.heldBy = side
                if side == .left { p.leftVisited = true }
                if side == .right && p.leftVisited { p.passed = true }
                p.entity.physicsBody?.mode = .kinematic
                p.entity.physicsMotion = PhysicsMotionComponent()
            }
        }
        for p in pieces where !p.done {
            if let side = p.heldBy, let pose = poses[side] {
                p.entity.orientation = pose.orientation * p.offset.rotation
                var position = pose.position + pose.orientation.act(p.offset.translation)
                // Keep the grasped piece above the tabletop; releasing restores dynamic contacts.
                let down = p.entity.orientation.inverse.act([0, 0, -1])
                let extent = (p.shape.outline.map { $0.x * down.x + $0.y * down.y }.max() ?? 0) + abs(down.z) * 0.02
                position.z = max(position.z, Self.table + extent + 0.001)
                p.entity.position = position
            } else if p.heldBy == nil && (p.entity.position.z < Self.table - 0.20 || simd_length(p.entity.position) > 1.5) {
                respawn(p)
            }
        }
    }

    private func scorePieces(dt: Float) {
        switch mode {
        case .sorter:
            for p in pieces where !p.done && p.heldBy == nil {
                let pos = p.entity.position, q = p.entity.orientation
                let xy = simd_distance(V2(pos.x, pos.y), V2(0.10 + p.shape.hole.x, p.shape.hole.y))
                let axis = q.act([1, 0, 0])
                let yaw = atan2(axis.y, axis.x)
                let symmetry = p.shape.symmetry
                let yawError = symmetry == 0 ? 0 : abs((yaw - p.shape.hole.z).remainder(dividingBy: symmetry))
                if xy < 0.012 && pos.z < Self.table + 0.055 && abs(q.act([0, 0, 1]).z) > 0.94 && yawError < .pi / 15 {
                    p.done = true; p.entity.removeFromParent(); score += 1
                }
            }
            if score == 5 { finished = true }
        case .stack:
            let stacked = pieces.filter { p in
                let v = p.entity.position
                return p.heldBy == nil && abs(v.x - 0.14) < 0.035 && abs(v.y) < 0.035 && abs(p.entity.orientation.act([0, 0, 1]).z) > 0.95
            }.sorted { $0.entity.position.z < $1.entity.position.z }
            var count = 0
            for (i, p) in stacked.enumerated() {
                let expected = Self.table + 0.022 + Float(i) * 0.04
                guard abs(p.entity.position.z - expected) < 0.012,
                      simd_length(p.entity.physicsMotion?.linearVelocity ?? .zero) < 0.06 else { break }
                count += 1
            }
            score = count
            stackHold = count == 4 ? stackHold + dt : 0
            if stackHold > 1 { finished = true }
        case .handover:
            guard let p = pieces.first else { return }
            let v = p.entity.position
            if p.heldBy == nil && p.passed && abs(v.x - 0.08) < 0.040 && abs(v.y + 0.20) < 0.040 && v.z < Self.table + 0.045 && simd_length(p.entity.physicsMotion?.linearVelocity ?? .zero) < 0.08 {
                score += 1
                if score >= 5 { finished = true } else { respawn(p) }
            }
        default: break
        }
        if finished { detail = "Complete! Select Play again to restart." }
    }

    private func placeTarget(_ side: RobotSide) {
        targets[side]?.position = [Float.random(in: 0...0.22), side.sign * Float.random(in: 0.05...0.24), Self.table + Float.random(in: 0.05...0.20)]
    }
    private func placeOrientation(_ side: RobotSide) {
        let a = Float.random(in: 0...(2 * .pi))
        let tilt = simd_quatf(angle: Float.random(in: 0.26...0.87), axis: [cos(a), sin(a), 0])
        let yaw = simd_quatf(angle: Float.random(in: -1.4...1.4), axis: [0, 0, 1])
        targets[side]?.position = [0.10, side.sign * 0.14, Self.table + 0.14]
        targets[side]?.orientation = yaw * tilt * neutral
        holds[side] = 0
    }
    private func placeWidth(_ side: RobotSide) {
        let previous = widths[side] ?? 0
        let options = (3...15).map { Float($0) * 0.005 }.filter { abs($0 - previous) > 0.009 }
        widths[side] = options.randomElement() ?? 0.04
        holds[side] = 0
        if let gauge = targets[side], let width = widths[side] {
            for (i, plate) in gauge.children.enumerated() { plate.position.y = (i == 0 ? -1 : 1) * width / 2 }
        }
    }
    private func path(_ side: RobotSide, _ time: Float) -> V3 {
        let t = time * 2 * .pi / 8
        return [0.1 + 0.045 * sin(2 * t), side.sign * (0.15 + 0.07 * sin(t)), Self.table + 0.13 + 0.025 * sin(3 * t)]
    }
    private func updateSkills(dt: Float, poses: [RobotSide: ToolPose]) {
        var messages: [String] = []
        for side in RobotSide.allCases {
            guard let target = targets[side] else { continue }
            if mode == .path { target.position = path(side, elapsed) }
            if mode == .pinch { target.isEnabled = poses[side] != nil }
            guard let pose = poses[side] else { holds[side] = 0; continue }
            switch mode {
            case .targets:
                if simd_distance(pose.position, target.position) < 0.022 { score += 1; placeTarget(side) }
            case .orientation:
                let flipped = target.orientation * simd_quatf(angle: .pi, axis: [0, 0, 1])
                let angle = min(angleBetween(pose.orientation, target.orientation), angleBetween(pose.orientation, flipped))
                let distance = simd_distance(pose.position, target.position)
                let matched = angle < .pi / 15 && distance < 0.03
                holds[side] = matched ? (holds[side] ?? 0) + dt : 0
                messages.append(String(format: "%@ %.0f° · %.0f cm", side.label, angle * 180 / .pi, distance * 100))
                if (holds[side] ?? 0) >= 0.8 { score += 1; placeOrientation(side) }
            case .pinch:
                target.position = pose.position; target.orientation = pose.orientation
                let width = widths[side] ?? 0.04
                let matched = abs(2 * pose.opening - width) < 0.0035
                holds[side] = matched ? (holds[side] ?? 0) + dt : 0
                messages.append(String(format: "%@ %.1f / %.1f cm", side.label, pose.opening * 200, width * 100))
                if (holds[side] ?? 0) >= 0.8 { score += 1; placeWidth(side) }
            case .path:
                active[side, default: 0] += dt
                if simd_distance(pose.position, target.position) < 0.025 { inside[side, default: 0] += dt }
            default: break
            }
        }
        if mode == .path {
            let values = RobotSide.allCases.filter { (active[$0] ?? 0) > 0.5 }.map { (inside[$0] ?? 0) / (active[$0] ?? 1) }
            score = values.isEmpty ? 0 : Int((100 * values.reduce(0, +) / Float(values.count)).rounded())
        }
        detail = messages.joined(separator: "   ·   ")
    }
}
