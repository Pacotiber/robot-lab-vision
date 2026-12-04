import RealityKit
import UIKit

typealias V2 = SIMD2<Float>

struct GameShape {
    let id: String
    let color: UIColor
    let outline: [V2]
    let home: V2
    let hole: V3 // x, y, yaw relative to the sorter.
    let symmetry: Float
    var radius: Float { outline.map { simd_length($0) }.max() ?? 0.02 }

    static func ring(_ n: Int, _ r: Float, phase: Float = 0) -> [V2] {
        (0..<n).map { i in
            let a = phase + 2 * Float.pi * Float(i) / Float(n)
            return V2(cos(a), sin(a)) * r
        }
    }
    static let square = ring(4, 0.02 * sqrt(2), phase: .pi / 4)
    static let shapes: [GameShape] = [
        .init(id: "cube", color: .systemPink, outline: square, home: [0.02, 0.19], hole: [0.04, 0.07333, 0], symmetry: .pi / 2),
        .init(id: "cylinder", color: .systemYellow, outline: ring(32, 0.021), home: [0.02, -0.19], hole: [0.04, -0.07333, 0], symmetry: 0),
        .init(id: "triangle", color: .systemMint, outline: ring(3, 0.029), home: [0.19, -0.19], hole: [-0.04, -0.07333, 0], symmetry: 2 * .pi / 3),
        .init(id: "star", color: .systemPurple, outline: (0..<10).map { i in
            let a = Float(i) * .pi / 5
            return V2(cos(a), sin(a)) * (i % 2 == 0 ? 0.027 : 0.0125)
        }, home: [0.19, 0.19], hole: [0.04, 0, .pi / 5], symmetry: 2 * .pi / 5),
        .init(id: "hexagon", color: .systemBlue, outline: ring(6, 0.025), home: [-0.05, 0], hole: [-0.04, 0.07333, .pi / 6], symmetry: .pi / 3)
    ]
    static let stack: [GameShape] = [UIColor.systemPink, .systemYellow, .systemMint, .systemBlue].enumerated().map { i, color in
        let homes: [V2] = [[0, 0.16], [0.09, 0.21], [0, -0.16], [0.09, -0.21]]
        return .init(id: "block\(i)", color: color, outline: square, home: homes[i], hole: .zero, symmetry: .pi / 2)
    }
    static let baton = GameShape(id: "baton", color: .systemYellow, outline: ring(24, 0.021), home: [0.06, 0.20], hole: .zero, symmetry: 0)
}

@MainActor
enum GameGeometry {
    static let physicsMaterial = PhysicsMaterialResource.generate(friction: 0.85, restitution: 0.02)

    static func box(_ size: V3, at position: V3, color: UIColor, solid: Bool = false) -> ModelEntity {
        let e = ModelEntity(mesh: .generateBox(size: size), materials: [SimpleMaterial(color: color, roughness: 0.7, isMetallic: false)])
        e.position = position
        if solid { physics(e, shapes: [.generateBox(size: size)], mode: .static) }
        return e
    }

    static func sphere(radius: Float, color: UIColor) -> ModelEntity {
        ModelEntity(mesh: .generateSphere(radius: radius), materials: [UnlitMaterial(color: color)])
    }

    static func physics(_ e: ModelEntity, shapes: [ShapeResource], mode: PhysicsBodyMode) {
        e.components.set(CollisionComponent(shapes: shapes))
        var body = PhysicsBodyComponent(shapes: shapes, mass: 0.05, material: physicsMaterial, mode: mode)
        body.isContinuousCollisionDetectionEnabled = true
        body.linearDamping = 0.3
        body.angularDamping = 0.6
        e.components.set(body)
        e.components.set(PhysicsMotionComponent())
    }

    /// Fan triangulation is valid for all our star-shaped outlines; each face gets its own normal.
    static func prism(_ outline: [V2], height: Float) throws -> MeshResource {
        var positions: [V3] = [], normals: [V3] = []
        func triangle(_ a: V3, _ b: V3, _ c: V3) {
            let cross = simd_cross(b - a, c - a)
            guard simd_length(cross) > 1e-10 else { return }
            positions += [a, b, c]
            normals += Array(repeating: simd_normalize(cross), count: 3)
        }
        let h = height / 2
        for i in outline.indices {
            let a = outline[i], b = outline[(i + 1) % outline.count]
            triangle([0, 0, h], V3(a.x, a.y, h), V3(b.x, b.y, h))
            triangle([0, 0, -h], V3(b.x, b.y, -h), V3(a.x, a.y, -h))
            triangle(V3(a.x, a.y, -h), V3(b.x, b.y, -h), V3(b.x, b.y, h))
            triangle(V3(a.x, a.y, -h), V3(b.x, b.y, h), V3(a.x, a.y, h))
        }
        var mesh = MeshDescriptor(name: "prism")
        mesh.positions = MeshBuffers.Positions(positions)
        mesh.normals = MeshBuffers.Normals(normals)
        mesh.primitives = .triangles((0..<positions.count).map(UInt32.init))
        return try MeshResource.generate(from: [mesh])
    }

    static func convex(_ outline: [V2], height: Float) -> ShapeResource {
        let points = [-height / 2, height / 2].flatMap { z in outline.map { V3($0.x, $0.y, z) } }
        return ShapeResource.generateConvex(from: points)
    }

    static func piece(_ shape: GameShape) throws -> ModelEntity {
        let mesh = try prism(shape.outline, height: 0.04)
        let e = ModelEntity(mesh: mesh, materials: [SimpleMaterial(color: shape.color, roughness: 0.38, isMetallic: false)])
        let collision: [ShapeResource]
        if shape.id == "star" {
            // A convex hull alone fills the valleys and cannot pass through the star-shaped hole.
            let o = shape.outline
            // Split into typed steps: as a single expression it is too slow for the Swift type checker.
            var inner: [V2] = []
            for (index, point) in o.enumerated() where index % 2 == 1 { inner.append(point) }
            var parts: [ShapeResource] = [convex(inner, height: 0.04)]
            for tip in 0..<5 {
                let triangle: [V2] = [o[(2 * tip + 9) % 10], o[2 * tip], o[2 * tip + 1]]
                parts.append(convex(triangle, height: 0.04))
            }
            collision = parts
        } else { collision = [convex(shape.outline, height: 0.04)] }
        physics(e, shapes: collision, mode: .dynamic)
        return e
    }

    /// A cell with a real open hole. Radial strips cover the rectangle minus the polygon.
    /// Include rectangle corners in the angular sweep so the cells meet without gaps.
    static func holeCell(_ shape: GameShape) throws -> Entity {
        let root = Entity()
        let half = V2(0.04, 0.11 / 3)
        let c = cos(shape.hole.z), s = sin(shape.hole.z)
        let hole = shape.outline.map { p -> V2 in
            let grown = p * (1 + 0.004 / simd_length(p))
            return V2(c * grown.x - s * grown.y, s * grown.x + c * grown.y)
        }
        var angles = hole.map { atan2($0.y, $0.x) }
        for x: Float in [-half.x, half.x] { for y: Float in [-half.y, half.y] { angles.append(atan2(y, x)) } }
        angles.sort()
        func cross(_ a: V2, _ b: V2) -> Float { a.x * b.y - a.y * b.x }
        func inner(_ direction: V2) -> V2 {
            var nearest = Float.infinity
            for i in hole.indices {
                let a = hole[i], edge = hole[(i + 1) % hole.count] - a
                let denominator = cross(direction, edge)
                if abs(denominator) < 1e-8 { continue }
                let t = cross(a, edge) / denominator, u = cross(a, direction) / denominator
                if t > 0 && u >= -0.0001 && u <= 1.0001 { nearest = min(nearest, t) }
            }
            return direction * (nearest.isFinite ? nearest : shape.radius + 0.004)
        }
        var innerRing: [V2] = [], outerRing: [V2] = []
        for a in angles {
            let d = V2(cos(a), sin(a))
            innerRing.append(inner(d))
            outerRing.append(d * min(half.x / max(abs(d.x), 1e-6), half.y / max(abs(d.y), 1e-6)))
        }
        // Small convex wedges keep both collision and visible geometry genuinely hollow.
        for i in angles.indices {
            let n = (i + 1) % angles.count
            for tri in [[innerRing[i], outerRing[i], outerRing[n]], [innerRing[i], outerRing[n], innerRing[n]]] {
                let centre = tri.reduce(V2.zero, +) / 3
                let points = tri.map { $0 - centre }
                if abs(cross(points[1] - points[0], points[2] - points[0])) < 1e-8 { continue }
                let mesh = try prism(points, height: 0.008)
                let e = ModelEntity(mesh: mesh, materials: [SimpleMaterial(color: shape.color.withAlphaComponent(0.85), roughness: 0.6, isMetallic: false)])
                e.position = V3(centre.x, centre.y, 0)
                physics(e, shapes: [convex(points, height: 0.008)], mode: .static)
                root.addChild(e)
            }
        }
        return root
    }

    static func ghost(color: UIColor, width: Float = 0.048) -> Entity {
        let e = Entity()
        for sign: Float in [-1, 1] {
            e.addChild(box([0.018, 0.008, 0.05], at: [0, sign * width / 2, -0.017], color: color.withAlphaComponent(0.55)))
        }
        e.addChild(box([0.03, 0.075, 0.03], at: [0, 0, -0.06], color: color.withAlphaComponent(0.4)))
        return e
    }
}
