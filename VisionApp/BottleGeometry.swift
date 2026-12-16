import CoreML
import Foundation
import simd

/// Rigid transform in metres. Robot +X points forward, +Y left and +Z up.
/// Neither the user's gaze nor the current head pose defines the robot's frame.
struct PickFrame: Sendable {
    static let homeTip = V3(0.25927, -0.000425, 0.13978)
    static let pan = V3(0.0388353, 0, 0)
    static let bottleHeight: Float = 0.210
    static let radius: Float = 0.0325
    let worldFromRobot: simd_float4x4
    let robotFromWorld: simd_float4x4

    init?(front: V3, belowTip: V3) {
        // Fingertip on the table just in front of the centre of the base, then under
        // the stationary fixed finger at home. No scale fitting or reflection.
        let up = V3(0, 1, 0)
        var displacement = belowTip - front
        guard abs(displacement.y) < 0.014 else { return nil }
        displacement.y = 0
        guard (0.171...0.207).contains(simd_length(displacement)) else { return nil }
        let x = simd_normalize(displacement), y = simd_cross(up, x)
        var origin = belowTip - x * Self.homeTip.x - y * Self.homeTip.y
        origin.y = (front.y + belowTip.y) / 2 - 0.006
        let transform = simd_float4x4(columns: (SIMD4(x, 0), SIMD4(y, 0), SIMD4(up, 0), SIMD4(origin, 1)))
        worldFromRobot = transform
        robotFromWorld = transform.inverse
    }

    func world(_ point: V3) -> V3 { Self.apply(worldFromRobot, point) }
    func robot(_ point: V3) -> V3 { Self.apply(robotFromWorld, point) }
    static func apply(_ transform: simd_float4x4, _ point: V3) -> V3 {
        let v = transform * SIMD4(point, 1)
        return V3(v.x, v.y, v.z)
    }
    static func reachable(_ p: V3) -> Bool {
        let u = p - pan
        return abs(p.z) < 0.015 && (0.291...0.339).contains(hypot(u.x, u.y))
            && abs(atan2(u.y, u.x)) < 39.9 * Float.pi / 180
    }
}

struct BottleObservation: Sendable {
    let center: V3  // centre of the bottom of the bottle in the robot frame
    let observed: TimeInterval
    let source: Source
    enum Source: String, Sendable { case mesh = "PointNet", reference = "ARKit" }
}

/// Only distinct observations count. The target stays tied to one small patch of table.
struct StableBottle {
    private var samples: [BottleObservation] = []
    private(set) var target: BottleObservation?

    mutating func clear() { samples.removeAll(keepingCapacity: true); target = nil }

    mutating func observe(_ observation: BottleObservation) {
        guard PickFrame.reachable(observation.center) else { clear(); return }
        if let prior = samples.last {
            guard observation.observed > prior.observed else { return }
            if prior.source != observation.source || observation.observed - prior.observed > 1.2 ||
                simd_distance(samples[0].center, observation.center) > 0.009 { clear() }
        }
        samples.append(observation)
        let limit = observation.source == .reference ? 0.35 : 0.50
        while samples.count > 3 && observation.observed - samples[1].observed > limit {
            samples.removeFirst()
        }
        guard samples.count >= 3, observation.observed - samples[0].observed >= limit else { return }
        let p = samples.reduce(V3.zero) { $0 + $1.center } / Float(samples.count)
        guard samples.allSatisfy({ simd_distance($0.center, p) < 0.007 }) else { target = nil; return }
        target = .init(center: p, observed: observation.observed, source: observation.source)
    }

    mutating func current(at now: TimeInterval) -> BottleObservation? {
        guard let last = samples.last, now - last.observed <= 1.2 else { clear(); return nil }
        guard let target, now - target.observed <= (target.source == .reference ? 0.45 : 1.0) else { return nil }
        return target
    }
}

/// Keep target identities across mesh updates, regardless of the ordering of detections.
struct BottleTracks {
    struct Track {
        var point: V3
        var history = StableBottle()
    }
    private var tracks: [UUID: Track] = [:]
    private var lastTime = -Double.infinity

    mutating func clear() { tracks.removeAll(); lastTime = -.infinity }

    mutating func update(_ points: [V3], source: BottleObservation.Source, time: TimeInterval) {
        guard time > lastTime else { return }
        lastTime = time
        var next = [UUID: Track]()
        for p in points where PickFrame.reachable(p) {
            let nearest = tracks.filter { simd_distance($0.value.point, p) < 0.018 }
                .min { simd_distance($0.value.point, p) < simd_distance($1.value.point, p) }
            let id = nearest?.key ?? UUID()
            var track = tracks.removeValue(forKey: id) ?? Track(point: p)
            track.point = p
            track.history.observe(.init(center: p, observed: time, source: source))
            next[id] = track
        }
        tracks = next
    }

    mutating func current(at now: TimeInterval) -> [UUID: V3] {
        var result = [UUID: V3]()
        for id in Array(tracks.keys) {
            guard let detection = tracks[id]?.history.current(at: now) else { continue }
            // Leave room for BOTH jaws and the side approach. A close neighbour
            // invalidates a choice even when the neighbour hasn't settled yet.
            guard !tracks.contains(where: {
                $0.key != id && simd_distance(detection.center, $0.value.point) < 0.155
            }) else { continue }
            result[id] = detection.center
        }
        return result
    }
}

/// PointNet expects one centred shape, not a room. Extract possible round objects from
/// the small working area, then classify each observed profile with the 40-class model.
struct BottleCloud {
    typealias XY = SIMD2<Float>
    static let radius = PickFrame.radius
    static let grid: Float = 0.006
    static let offsets: [XY] = (0..<40).map {
        let a = Float($0) * .pi / 20
        return XY(cos(a), sin(a)) * radius
    }

    static func proposals(_ cloud: [V3]) -> [XY] {
        var votes: [SIMD2<Int32>: Int] = [:]
        for p in cloud where (0.025...0.148).contains(p.z) {
            for offset in offsets {
                let v = (XY(p.x, p.y) + offset) / grid
                let cell = SIMD2<Int32>(Int32(v.x.rounded()), Int32(v.y.rounded()))
                votes[cell, default: 0] += 1
            }
        }
        var centers = [XY]()
        for (cell, _) in votes.filter({ $0.value >= 6 }).sorted(by: {
            if $0.value != $1.value { return $0.value > $1.value }
            if $0.key.x != $1.key.x { return $0.key.x < $1.key.x }
            return $0.key.y < $1.key.y
        }) {
            let c = XY(Float(cell.x), Float(cell.y)) * grid
            guard PickFrame.reachable(V3(c.x, c.y, 0)),
                  !centers.contains(where: { simd_distance($0, c) < 0.048 }) else { continue }
            centers.append(c)
            if centers.count == 6 { break }
        }
        return centers
    }

    static func bodyCenter(_ points: [V3], seed: XY) -> V3? {
        var center = seed
        // Robust least squares over the visible arc, with the supplied 65 mm body diameter.
        for _ in 0..<4 {
            var a: Float = 0, b: Float = 0, c: Float = 0, u: Float = 0, v: Float = 0
            var count = 0
            for point in points where (0.025...0.148).contains(point.z) {
                let d = XY(point.x, point.y) - center
                let r = simd_length(d), error = r - radius
                guard abs(error) < 0.011 else { continue }
                let unit = d / r, w = min(1, 0.004 / max(abs(error), 0.0001))
                a += w * unit.x * unit.x; b += w * unit.x * unit.y; c += w * unit.y * unit.y
                u += w * unit.x * error; v += w * unit.y * error
                count += 1
            }
            let det = a * c - b * b
            guard count >= 10, det > 0.06 * (a + c) * (a + c) else { return nil }
            center += XY(c * u - b * v, a * v - b * u) / det
        }
        let base = V3(center.x, center.y, 0)
        guard PickFrame.reachable(base), simd_distance(seed, center) < 0.014 else { return nil }
        return base
    }

    static func fit(_ points: [V3], seed: XY) -> (center: V3, profile: [XY])? {
        guard let base = bodyCenter(points, seed: seed) else { return nil }
        let center = XY(base.x, base.y)
        var bands = [[XY]](repeating: [], count: 15)
        var body = [Float](), neck = [Float]()
        var top: Float = 0, bottom: Float = 1
        for p in points where p.z > 0.012 {
            let r = simd_distance(XY(p.x, p.y), center)
            guard r < 0.049 else { continue }
            guard p.z < 0.227 else { return nil }
            top = max(p.z, top); bottom = min(p.z, bottom)
            bands[min(14, Int(p.z / 0.015))].append(XY(p.z, r))
            if p.z < 0.148 { body.append(r) }
            if p.z > 0.181 { neck.append(r) }
        }
        guard top > 0.194, bottom < 0.050, body.count >= 10, neck.count >= 2 else { return nil }
        func median(_ values: [Float]) -> Float { values.sorted()[values.count / 2] }
        let width = median(body), cap = median(neck)
        guard abs(width - radius) < 0.005, (0.009...0.022).contains(cap),
              median(body.map { abs($0 - width) }) < 0.005 else { return nil }
        let profile: [XY] = bands.compactMap { band in
            guard !band.isEmpty else { return nil }
            return XY(median(band.map(\.x)), median(band.map(\.y)))
        }
        guard profile.count >= 9 else { return nil }
        let low = profile.filter { $0.x < 0.066 }.map(\.y)
        let high = profile.filter { (0.095...0.145).contains($0.x) }.map(\.y)
        guard low.count >= 2, high.count >= 2, abs(median(low) - median(high)) < 0.005 else { return nil }
        return (base, profile)
    }

    /// During the approach the gripper can mask the cap. Only maintain an existing
    /// classification with fresh evidence from the still-visible lower half.
    static func verifyBody(_ points: [V3], locked: V3) -> V3? {
        guard let p = bodyCenter(points, seed: XY(locked.x, locked.y)), simd_distance(p, locked) < 0.008 else {
            return nil
        }
        let body = points.filter { point in
            let r = hypot(point.x - p.x, point.y - p.y)
            return (0.02...0.145).contains(point.z) && abs(r - radius) < 0.007
        }
        guard body.count >= 10, body.contains(where: { $0.z < 0.06 }),
              body.contains(where: { $0.z > 0.105 }) else { return nil }
        return p
    }

    static func normalized(_ profile: [XY]) -> [V3] {
        // Revolve the measured radii to fill the unseen back. Never assume a neck or add
        // a template to the classifier input. PointNet expects Y up and a unit sphere.
        var points = [V3]()
        let height = profile.last!.x
        var state: UInt32 = 0x4125
        func sample() -> Float {
            state = 1664525 &* state &+ 1013904223
            return Float(state >> 8) / 16777216
        }
        for _ in 0..<1024 {
            let h = height * sample(), angle = 2 * Float.pi * sample()
            var r = profile[0].y
            for k in 1..<profile.count where h > profile[k - 1].x {
                let a = profile[k - 1], b = profile[k]
                let t = min(1, (h - a.x) / max(0.0001, b.x - a.x))
                r = a.y + t * (b.y - a.y)
            }
            points.append(V3(r * cos(angle), h, r * sin(angle)))
        }
        let mean = points.reduce(.zero, +) / Float(points.count)
        let scale = points.reduce(Float(0)) { max($0, simd_distance($1, mean)) }
        return points.map { ($0 - mean) / scale }
    }
}

actor BottleDetector {
    private var model: MLModel?
    let modelURL: URL
    init(modelURL: URL) { self.modelURL = modelURL }

    func confidence(_ cloud: [V3]) throws -> Double {
        if model == nil { model = try MLModel(contentsOf: modelURL) }
        guard cloud.count == 1024 else { return 0 }
        let array = try MLMultiArray(shape: [1, 3, 1024], dataType: .float32)
        let storage = array.dataPointer.assumingMemoryBound(to: Float.self)
        for (i,p) in cloud.enumerated() {
            storage[i] = p.x; storage[i + 1024] = p.y; storage[i + 2048] = p.z
        }
        let input = try MLDictionaryFeatureProvider(dictionary: ["points": array])
        guard let scores = try model?.prediction(from: input).featureValue(for: "scores")?.multiArrayValue,
              scores.count == 40 else { return 0 }
        return scores[5].doubleValue
    }

    func detect(_ cloud: [V3]) throws -> [V3] {
        var result = [V3]()
        for seed in BottleCloud.proposals(cloud) {
            guard let measurement = BottleCloud.fit(cloud, seed: seed) else { continue }
            let score = try confidence(BottleCloud.normalized(measurement.profile))
            if score >= 0.65 { result.append(measurement.center) }
        }
        return result
    }
}
