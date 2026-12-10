import ARKit
import RealityKit
import UIKit

struct PlayHandPose {
    let thumb: V3?
    let index: V3?
    let middle: V3?
    let rotation: simd_quatf?
}

@MainActor
final class HandObjectPlayground {
    let root = Entity()
    private let board: ModelEntity
    private let pieces: [ModelEntity]
    private let starts: [V3] = [[-0.115, 0.045, 0], [0, 0.045, 0], [0.115, 0.035, 0]]
    private let pieceGroup = CollisionGroup(rawValue: 1 << 8)
    private let fingertip = ShapeResource.generateSphere(radius: 0.009)
    private var placedAt: Int?
    private var revision = -1
    private var hands: [RobotSide: HandState] = [:]
    private var lastHit: [ObjectIdentifier: TimeInterval] = [:]

    private struct Grip {
        let object: ModelEntity
        let offset: V3
        let initialOrientation: simd_quatf
        let initialHand: simd_quatf?
        var rotationDelta = simd_quatf()
    }
    private struct HandState {
        var grip: Grip?
        var closed = false
        var opened = false
        var previousIndex: V3?
        var previousMiddle: V3?
        var previousCenter: V3?
        var velocity = V3.zero
        var lastFrame = -Double.infinity
        var lastPinch = -Double.infinity
    }

    init() {
        board = GameGeometry.box([0.60, 0.018, 0.34], at: .zero, color: .darkGray, solid: true)
        let cubeSize = V3(repeating: 0.046)
        let cube = GameGeometry.box(cubeSize, at: .zero, color: .systemYellow)
        GameGeometry.physics(cube, shapes: [.generateBox(size: cubeSize)], mode: .dynamic)
        let ball = ModelEntity(mesh: .generateSphere(radius: 0.026),
                               materials: [SimpleMaterial(color: .systemPink, roughness: 0.35, isMetallic: false)])
        GameGeometry.physics(ball, shapes: [.generateSphere(radius: 0.026)], mode: .dynamic)
        let barSize = V3(0.073, 0.024, 0.032)
        let bar = GameGeometry.box(barSize, at: .zero, color: .systemMint)
        GameGeometry.physics(bar, shapes: [.generateBox(size: barSize)], mode: .dynamic)
        pieces = [cube, ball, bar]
        board.physicsBody?.isContinuousCollisionDetectionEnabled = false
        root.isEnabled = false
        root.addChild(board)
        for piece in pieces {
            piece.collision?.filter = CollisionFilter(group: pieceGroup, mask: .all)
            root.addChild(piece)
        }
    }

    func update(test: HandTrackingTest, hands poses: [RobotSide: PlayHandPose], revision: Int, now: TimeInterval) {
        guard test.objectsVisible else {
            if placedAt != nil {
                clearHands()
                placedAt = nil
                root.isEnabled = false
                test.objectsPlaced = false
            }
            return
        }
        if placedAt != test.placementRequest {
            guard let world = test.world, world.state == .running,
                  let head = world.queryDeviceAnchor(atTimestamp: now), head.isTracked else { return }
            place(at: head.originFromAnchorTransform)
            placedAt = test.placementRequest
            test.objectsPlaced = true
            print("HandTest objects placed: \(pieces.count)")
        }
        if self.revision != revision || test.access != .ready {
            clearHands()
            self.revision = revision
        }
        guard test.access == .ready else { return }
        for side in RobotSide.allCases {
            var state = hands[side] ?? HandState()
            updateHand(poses[side], state: &state, now: now)
            hands[side] = state
        }
        for (i, piece) in pieces.enumerated() where !isHeld(piece) {
            let fromBoard = board.convert(position: piece.position, from: root)
            if fromBoard.y < -0.55 || simd_length(fromBoard) > 1 { reset(piece, at: i) }
        }
    }

    private func place(at head: simd_float4x4) {
        clearHands()
        let forward = -V3(head.columns.2.x, 0, head.columns.2.z)
        let yaw = atan2(-forward.x, -forward.z)
        board.orientation = simd_quatf(angle: yaw, axis: [0, 1, 0])
        board.position = head.position + board.orientation.act([0, -0.31, -0.44])
        for (i, piece) in pieces.enumerated() { reset(piece, at: i) }
        root.isEnabled = true
    }

    private func reset(_ piece: ModelEntity, at index: Int) {
        piece.position = board.position + board.orientation.act(starts[index])
        piece.orientation = board.orientation
        setHeld(false, piece: piece)
        piece.physicsMotion = PhysicsMotionComponent()
    }

    private func isHeld(_ piece: ModelEntity) -> Bool {
        hands.values.contains { $0.grip?.object === piece }
    }

    private func clearHands() {
        for state in hands.values {
            if let grip = state.grip { release(grip, velocity: .zero) }
        }
        hands.removeAll()
        lastHit.removeAll()
    }

    private func updateHand(_ pose: PlayHandPose?, state: inout HandState, now: TimeInterval) {
        let dt = now - state.lastFrame
        let contiguous = dt > 0 && dt < 0.08
        let previousIndex = contiguous ? state.previousIndex : nil
        let previousMiddle = contiguous ? state.previousMiddle : nil
        defer {
            state.lastFrame = now
            state.previousIndex = pose?.index
            state.previousMiddle = pose?.middle
        }
        if let thumb = pose?.thumb, let index = pose?.index {
            let center = (thumb + index) / 2
            let gap = simd_distance(thumb, index)
            let wasClosed = state.closed
            if gap >= 0.038 { state.opened = true; state.closed = false }
            if gap <= 0.026 { state.closed = true }
            if contiguous, let previous = state.previousCenter, now - state.lastPinch < 0.08 {
                let v = limited((center - previous) / Float(dt), to: 2)
                state.velocity += Float(-expm1(-dt / 0.025)) * (v - state.velocity)
            } else { state.velocity = .zero }
            state.previousCenter = center
            state.lastPinch = now

            if !wasClosed && state.closed && state.opened, let piece = nearest(to: center) {
                state.grip = Grip(object: piece, offset: piece.position - center,
                                  initialOrientation: piece.orientation, initialHand: pose?.rotation)
                setHeld(true, piece: piece)
                piece.physicsMotion = PhysicsMotionComponent()
                print("HandTest object grabbed")
            }
            if var grip = state.grip {
                if let initial = grip.initialHand, let current = pose?.rotation {
                    grip.rotationDelta = current * initial.inverse
                }
                grip.object.position = center + grip.rotationDelta.act(grip.offset)
                grip.object.orientation = grip.rotationDelta * grip.initialOrientation
                if state.closed { state.grip = grip }
                else {
                    release(grip, velocity: state.velocity)
                    state.grip = nil
                    lastHit[ObjectIdentifier(grip.object)] = now
                }
                return
            }
        } else {
            state.previousCenter = nil
            if now - state.lastPinch > 0.10 {
                if let grip = state.grip { release(grip, velocity: .zero) }
                state.grip = nil
                state.opened = false
                state.closed = false
            }
        }
        guard state.grip == nil, !state.closed else { return }
        flick(from: previousIndex, to: pose?.index, dt: dt, now: now)
        flick(from: previousMiddle, to: pose?.middle, dt: dt, now: now)
    }

    private func release(_ grip: Grip, velocity: V3) {
        setHeld(false, piece: grip.object)
        grip.object.physicsMotion = PhysicsMotionComponent(linearVelocity: velocity)
    }

    private func setHeld(_ held: Bool, piece: ModelEntity) {
        guard var body = piece.physicsBody else { return }
        body.isContinuousCollisionDetectionEnabled = !held
        body.mode = held ? .kinematic : .dynamic
        piece.physicsBody = body
    }

    private func nearest(to point: V3) -> ModelEntity? {
        var nearest: ModelEntity?
        var best: Float = .infinity
        for piece in pieces where !isHeld(piece) {
            let local = piece.convert(position: point, from: root)
            let extents = piece.visualBounds(relativeTo: piece).extents / 2
            let distance = simd_length(simd_max(abs(local) - extents, .zero))
            if distance < 0.014 && distance < best { best = distance; nearest = piece }
        }
        return nearest
    }

    private func flick(from start: V3?, to end: V3?, dt: TimeInterval, now: TimeInterval) {
        guard let start, let end, dt > 0, let scene = root.scene else { return }
        let delta = end - start
        let speed = simd_length(delta) / Float(dt)
        guard speed > 0.18, simd_length(delta) < 0.15 else { return }
        let hits = scene.convexCast(convexShape: fingertip, fromPosition: start, fromOrientation: simd_quatf(),
                                    toPosition: end, toOrientation: simd_quatf(), query: .nearest,
                                    mask: pieceGroup, relativeTo: root)
        guard let hit = hits.first, let piece = hit.entity as? ModelEntity, !isHeld(piece) else { return }
        let key = ObjectIdentifier(piece)
        guard now - (lastHit[key] ?? -.infinity) > 0.10 else { return }
        lastHit[key] = now
        let impulse = simd_normalize(delta) * min(speed, 2.0) * 0.045
        piece.applyImpulse(impulse, at: hit.position, relativeTo: root)
        print("HandTest object flicked")
    }
}
