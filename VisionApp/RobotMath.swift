import Foundation
import simd

typealias V3 = SIMD3<Float>

enum RobotSide: String, CaseIterable, Identifiable {
    case left, right
    var id: Self { self }
    var sign: Float { self == .left ? 1 : -1 }
    var label: String { self == .left ? "Gauche" : "Droite" }
    var base: V3 { [-0.42, sign * 0.24, 0] }
    var home: V3 { [0, sign * 0.14, 0.40] }
}

func clamp(_ x: Float, _ lo: Float, _ hi: Float) -> Float { min(hi, max(lo, x)) }
func limited(_ v: V3, to length: Float) -> V3 {
    let n = simd_length(v)
    return n > length && n > 0 ? v * (length / n) : v
}
func translation(_ p: V3) -> simd_float4x4 {
    var m = matrix_identity_float4x4
    m.columns.3 = SIMD4(p, 1)
    return m
}
extension simd_float4x4 {
    var position: V3 { V3(columns.3.x, columns.3.y, columns.3.z) }
}
func rotationError(_ goal: simd_quatf, _ current: simd_quatf) -> V3 {
    var q = simd_normalize(goal * current.inverse)
    if q.real < 0 { q = simd_quatf(vector: -q.vector) }
    let n = simd_length(q.imag)
    return n < 1e-6 ? .zero : q.imag * (2 * atan2(n, q.real) / n)
}
func angleBetween(_ a: simd_quatf, _ b: simd_quatf) -> Float {
    2 * acos(clamp(abs(simd_dot(a.vector, b.vector)), 0, 1))
}

struct RobotDescription: Decodable {
    struct Mesh: Decodable {
        let vertexOffset: Int, vertexCount: Int, indexOffset: Int, indexCount: Int
    }
    struct Joint: Decodable {
        let name: String, type: String, axis: [Float], range: [Float]
    }
    struct Geometry: Decodable { let mesh: String, material: String }
    struct Body: Decodable {
        let name: String, parent: Int, pos: [Float], quat: [Float]
        let joint: Joint?
        let geoms: [Geometry]
        var local: simd_float4x4 {
            translation(V3(pos[0], pos[1], pos[2])) * simd_float4x4(
                simd_quatf(ix: quat[1], iy: quat[2], iz: quat[3], r: quat[0]))
        }
    }
    let materials: [String: [Float]], meshes: [String: Mesh], bodies: [Body]
}

struct ToolPose {
    var position: V3
    var orientation: simd_quatf
    var opening: Float = 0.04 // Each finger: total gap = 2 × opening.
}

struct PinchSample {
    let opening: Float
    let isClosed: Bool
    let timestamp: TimeInterval
}

struct PinchFilter {
    private static let closeDistance: Float = 0.025
    private static let openDistance: Float = 0.035
    private var distance: Float?
    private var lastUpdate: TimeInterval = 0
    private var closed = false

    var latest: PinchSample? {
        guard let distance else { return nil }
        let opening = 0.04 * clamp((distance - Self.closeDistance) / (0.07 - Self.closeDistance), 0, 1)
        return PinchSample(opening: opening, isClosed: closed, timestamp: lastUpdate)
    }

    mutating func update(distance raw: Float, at time: TimeInterval) {
        guard raw.isFinite else { return }
        let dt = time - lastUpdate
        if raw <= Self.closeDistance {
            // A clear contact may be the last visible sample before the fingertips occlude.
            distance = raw
            closed = true
        } else if let previous = distance, dt > 0, dt < 0.25 {
            distance = previous + (raw - previous) * Float(1 - exp(-dt / 0.035))
        } else {
            distance = raw
        }
        lastUpdate = time
        if raw >= Self.openDistance, let distance, distance >= Self.openDistance { closed = false }
    }
}

/// Same Panda model, TCP and damped least-squares solver as preview/robots.js.
/// Units are metres, frame x forward, y left, z up. No camera coordinates here.
struct PandaKinematics {
    static let ready: [Float] = [0, -0.3, 0, -2.2, 0, 2, 0.785]
    let bodies: [RobotDescription.Body]
    let arm: [RobotDescription.Joint]
    var q = Self.ready

    init(description: RobotDescription) {
        let hand = description.bodies.firstIndex { $0.name == "hand" }!
        bodies = Array(description.bodies[...hand])
        arm = bodies.compactMap(\.joint).filter { $0.type == "hinge" }
    }

    func forward(_ angles: [Float]? = nil) -> (pose: ToolPose, origins: [V3], axes: [V3]) {
        let angles = angles ?? q
        var m = matrix_identity_float4x4, origins: [V3] = [], axes: [V3] = []
        var k = 0
        for body in bodies {
            m = m * body.local
            if let joint = body.joint, joint.type == "hinge" {
                let a = V3(joint.axis[0], joint.axis[1], joint.axis[2])
                origins.append(m.position)
                axes.append(simd_quatf(m).act(a))
                m = m * simd_float4x4(simd_quatf(angle: angles[k], axis: a))
                k += 1
            }
        }
        m = m * translation([0, 0, 0.1034])
        return (ToolPose(position: m.position, orientation: simd_quatf(m)), origins, axes)
    }

    var neutral: simd_quatf {
        var y = forward(Self.ready).pose.orientation.act([0, 1, 0])
        y.z = 0
        y = simd_normalize(y)
        let z = V3(0, 0, -1)
        return simd_quatf(simd_float3x3(columns: (simd_cross(y, z), y, z)))
    }

    mutating func solve(position: V3, orientation: simd_quatf, dt: Float, iterations: Int = 8) {
        let previous = q
        refine(position: position, orientation: orientation, wristWeight: 0.4, iterations: iterations)
        let error = simd_distance(forward().pose.position, position)
        if error > 0.025 {
            // At a wrist limit, prefer reaching with a slightly different angle to getting stuck.
            let candidate = q
            q = previous
            refine(position: position, orientation: orientation, wristWeight: 0.12, iterations: iterations)
            if simd_distance(forward().pose.position, position) >= error - 0.004 { q = candidate }
        }
        let target = q
        q = previous
        advanceJoints(toward: target, maxStep: 3.5 * dt)
    }

    @discardableResult
    mutating func advanceJoints(toward target: [Float], maxStep: Float) -> Bool {
        var arrived = true
        for i in q.indices {
            let delta = target[i] - q[i]
            if abs(delta) > maxStep {
                q[i] += clamp(delta, -maxStep, maxStep)
                arrived = false
            } else {
                q[i] = target[i]
            }
        }
        return arrived
    }

    private mutating func refine(position: V3, orientation: simd_quatf, wristWeight: Float, iterations: Int) {
        for _ in 0..<iterations {
            let f = forward()
            let ep = limited(position - f.pose.position, to: 0.1)
            let er = limited(rotationError(orientation, f.pose.orientation), to: 0.5)
            if simd_length(ep) < 0.0003 && simd_length(er) < 0.002 { break }
            let e = [ep.x, ep.y, ep.z, er.x * wristWeight, er.y * wristWeight, er.z * wristWeight]
            var j = Array(repeating: Array(repeating: Float(0), count: 7), count: 6)
            for c in 0..<7 {
                let lin = simd_cross(f.axes[c], f.pose.position - f.origins[c])
                for r in 0..<3 { j[r][c] = lin[r]; j[r + 3][c] = f.axes[c][r] * wristWeight }
            }
            var a = Array(repeating: Array(repeating: Float(0), count: 6), count: 6)
            for r in 0..<6 { for s in 0..<6 {
                a[r][s] = zip(j[r], j[s]).reduce(Float(0)) { $0 + $1.0 * $1.1 } + (r == s ? 0.0016 : 0)
            } }
            guard let y = solveLinear(a, e) else { break }
            let rest = zip(Self.ready, q).map { ($0 - $1) * 0.08 }
            let jr = j.map { row in zip(row, rest).reduce(Float(0)) { $0 + $1.0 * $1.1 } }
            guard let y2 = solveLinear(a, jr) else { break }
            for c in 0..<7 {
                var dq = rest[c]
                for r in 0..<6 { dq += j[r][c] * (y[r] - y2[r]) }
                q[c] = clamp(q[c] + clamp(dq, -0.25, 0.25), arm[c].range[0], arm[c].range[1])
            }
        }
    }
}

private func solveLinear(_ a: [[Float]], _ b: [Float]) -> [Float]? {
    let n = b.count
    var m = zip(a, b).map { $0 + [$1] }
    for c in 0..<n {
        let pivot = (c..<n).max { abs(m[$0][c]) < abs(m[$1][c]) }!
        guard abs(m[pivot][c]) > 1e-9 else { return nil }
        if pivot != c { m.swapAt(pivot, c) }
        for r in (c + 1)..<n {
            let f = m[r][c] / m[c][c]
            for k in c...n { m[r][k] -= f * m[c][k] }
        }
    }
    var x = Array(repeating: Float(0), count: n)
    for r in (0..<n).reversed() {
        var value = m[r][n]
        for k in (r + 1)..<n { value -= m[r][k] * x[k] }
        x[r] = value / m[r][r]
    }
    return x.allSatisfy(\.isFinite) ? x : nil
}
