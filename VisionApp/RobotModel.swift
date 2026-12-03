import RealityKit
import UIKit

extension RobotSide {
    var color: UIColor { self == .left ? UIColor(red: 0.30, green: 0.80, blue: 1, alpha: 1) : UIColor(red: 1, green: 0.62, blue: 0.25, alpha: 1) }
}

@MainActor
final class RobotAssets {
    let description: RobotDescription
    let meshes: [String: MeshResource]

    init(bundle: Bundle = .main) throws {
        guard let json = bundle.url(forResource: "robot", withExtension: "json", subdirectory: "robot"),
              let binary = bundle.url(forResource: "robot", withExtension: "bin", subdirectory: "robot") else {
            throw CocoaError(.fileNoSuchFile)
        }
        description = try JSONDecoder().decode(RobotDescription.self, from: Data(contentsOf: json))
        let data = try Data(contentsOf: binary)
        var loaded: [String: MeshResource] = [:]
        for (name, info) in description.meshes {
            guard info.vertexOffset >= 0, info.indexOffset >= 0,
                  info.vertexOffset + info.vertexCount * 24 <= data.count,
                  info.indexOffset + info.indexCount * 4 <= data.count else { throw CocoaError(.fileReadCorruptFile) }
            var positions: [V3] = [], normals: [V3] = [], indices: [UInt32] = []
            data.withUnsafeBytes { bytes in
                for i in 0..<info.vertexCount {
                    let offset = info.vertexOffset + i * 24
                    func f(_ k: Int) -> Float { bytes.loadUnaligned(fromByteOffset: offset + k * 4, as: Float.self) }
                    positions.append(V3(f(0), f(1), f(2)))
                    normals.append(V3(f(3), f(4), f(5)))
                }
                for i in 0..<info.indexCount {
                    indices.append(bytes.loadUnaligned(fromByteOffset: info.indexOffset + i * 4, as: UInt32.self))
                }
            }
            guard indices.allSatisfy({ Int($0) < positions.count }) else { throw CocoaError(.fileReadCorruptFile) }
            var mesh = MeshDescriptor(name: name)
            mesh.positions = MeshBuffers.Positions(positions)
            mesh.normals = MeshBuffers.Normals(normals)
            mesh.primitives = .triangles(indices)
            loaded[name] = try MeshResource.generate(from: [mesh])
        }
        meshes = loaded
    }
}

@MainActor
final class RobotArm {
    let root = Entity()
    let side: RobotSide
    let neutral: simd_quatf
    private let bodies: [RobotDescription.Body]
    private var movers: [Entity] = []
    private var kinematics: PandaKinematics
    private var homeAngles: [Float] = []
    private var graspOpening: Float?
    private(set) var opening: Float = 0.04
    private(set) var requestedOpening: Float = 0.04
    var command: ToolPose

    init(side: RobotSide, assets: RobotAssets) {
        self.side = side
        bodies = assets.description.bodies
        kinematics = PandaKinematics(description: assets.description)
        neutral = kinematics.neutral
        command = ToolPose(position: side.home, orientation: neutral)
        root.name = "Panda-\(side.rawValue)"
        root.position = side.base
        var frames: [Entity] = []
        for body in bodies {
            let frame = Entity(), moving = Entity()
            frame.name = body.name
            frame.transform = Transform(matrix: body.local)
            frame.addChild(moving)
            for g in body.geoms {
                guard let mesh = assets.meshes[g.mesh], let rgba = assets.description.materials[g.material] else { continue }
                let accent = g.material == "light_blue" || g.material == "green"
                let color = accent ? side.color : UIColor(red: CGFloat(rgba[0]), green: CGFloat(rgba[1]), blue: CGFloat(rgba[2]), alpha: 1)
                let material = SimpleMaterial(color: color, roughness: 0.4, isMetallic: false)
                moving.addChild(ModelEntity(mesh: mesh, materials: [material]))
            }
            frames.append(frame)
            movers.append(moving)
        }
        for i in bodies.indices { (bodies[i].parent < 0 ? root : movers[bodies[i].parent]).addChild(frames[i]) }
        for _ in 0..<20 { kinematics.solve(position: side.home - side.base, orientation: command.orientation, dt: 1) }
        homeAngles = kinematics.q
        command = pose
        apply()
    }

    var pose: ToolPose {
        var p = kinematics.forward().pose
        p.position += side.base
        p.opening = opening
        return p
    }

    func move(to target: ToolPose, dt: Float) {
        let current = pose.position
        command.position += limited(target.position - command.position, to: 1.2 * dt)
        // Don't let an unreachable target accumulate a large backlog behind the hand movement.
        command.position = current + limited(command.position - current, to: 0.065)
        let wristAngle = angleBetween(neutral, target.orientation)
        let orientation = wristAngle > 1.75 ? simd_slerp(neutral, target.orientation, 1.75 / wristAngle) : target.orientation
        let angle = angleBetween(command.orientation, orientation)
        command.orientation = simd_slerp(command.orientation, orientation, angle < 0.001 ? 1 : min(1, 5 * dt / angle))
        requestedOpening = target.opening
        stepOpening(dt: dt)
        kinematics.solve(position: command.position - side.base, orientation: command.orientation, dt: dt)
        apply()
    }

    func finishGripperMotion(dt: Float) {
        guard opening != requestedOpening else { return }
        stepOpening(dt: dt)
        apply()
    }

    private func stepOpening(dt: Float) {
        let delta = requestedOpening - opening
        let step = 0.25 * dt
        opening = abs(delta) <= step ? requestedOpening : opening + clamp(delta, -step, step)
    }

    func setGraspOpening(_ width: Float?) {
        guard width != graspOpening else { return }
        if width == nil, let previous = graspOpening { opening = max(opening, previous) }
        graspOpening = width
        apply()
    }

    func returnHome(dt: Float) -> Bool {
        // Replay the known home joint angles, even if the last IK target was unreachable.
        let arrived = kinematics.advanceJoints(toward: homeAngles, maxStep: 2.5 * dt)
        requestedOpening = 0.04
        stepOpening(dt: dt)
        apply()
        command = pose
        return arrived && opening >= 0.04
    }

    private func apply() {
        var k = 0
        for i in bodies.indices {
            guard let joint = bodies[i].joint else { continue }
            let axis = V3(joint.axis[0], joint.axis[1], joint.axis[2])
            if joint.type == "hinge" {
                movers[i].orientation = simd_quatf(angle: kinematics.q[k], axis: axis)
                k += 1
            } else if joint.type == "slide" { movers[i].position = axis * max(opening, graspOpening ?? 0) }
        }
    }
}
