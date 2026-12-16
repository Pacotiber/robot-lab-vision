import Foundation
import Observation
import simd

struct SO101Calibration: Codable, Equatable {
    let reach: Float
    let openGap: Float
    let closedGap: Float

    var valid: Bool {
        (0.08...1.1).contains(reach) && (0.025...0.25).contains(openGap) &&
            (0...openGap).contains(closedGap) && openGap - closedGap >= 0.015
    }

    func grip(_ gap: Float) -> Float {
        min(1, max(0, (gap - closedGap) / (openGap - closedGap)))
    }
}

/// One steady spread after Start provides the opening for this operator only.
struct SO101OpenHand {
    private var start = 0.0
    private var lastTime = -Double.infinity
    private var origin = V3.zero
    private var initialGap: Float = 0
    private var initialRotation = simd_quatf()
    private var gaps: [Float] = []
    private(set) var progress: Double = 0

    mutating func observe(position: V3, rotation: simd_quatf, gap: Float?, saved: SO101Calibration?,
                          at now: TimeInterval) -> SO101Calibration? {
        guard let gap, gap.isFinite, gap <= 0.25,
              saved.map({ $0.grip(gap) >= 0.7 }) ?? (gap >= 0.04) else {
            self = SO101OpenHand()
            return nil
        }
        let turned = abs(simd_dot(rotation.vector, initialRotation.vector)) < cos(Float.pi / 18)  // 20° of wrist rotation
        if gaps.isEmpty || now - lastTime > 0.10 || simd_distance(position, origin) > 0.025 ||
            abs(gap - initialGap) > 0.015 || turned {
            origin = position
            start = now
            initialGap = gap
            initialRotation = rotation
            gaps.removeAll(keepingCapacity: true)
        }
        lastTime = now
        gaps.append(gap)
        progress = min(1, (now - start) / 0.35)
        guard progress >= 1, gaps.count >= 6 else { return nil }
        // The guest preset uses a 40 cm forward stroke. Only custom calibration persists.
        return saved ?? SO101Calibration(reach: 0.40, openGap: gaps.sorted()[gaps.count / 2], closedGap: 0.022)
    }
}

@MainActor @Observable
final class SO101CalibrationGuide {
    enum Step: Int {
        case rest = 1, reach, open, close, complete

        var title: String {
            switch self {
            case .rest: "Bend your elbow"
            case .reach: "Reach forward"
            case .open: "Spread your fingers"
            case .close: "Pinch your fingers"
            case .complete: "Hand calibrated"
            }
        }

        var instruction: String {
            switch self {
            case .rest: "Hold your hand comfortably in front of you."
            case .reach: "Extend your arm as far as you can without leaning forward."
            case .open: "Bring your hand back. Spread your thumb and index finger wide."
            case .close: "Touch your thumb to your index finger. Keep both fingertips in view."
            case .complete: "Calibration complete."
            }
        }
    }

    private(set) var step = Step.rest
    private(set) var recording = false
    private(set) var feedback = ""
    private(set) var profile: SO101Calibration?
    @ObservationIgnored private var start = 0.0
    @ObservationIgnored private var firstStable = 0.0
    @ObservationIgnored private var lastSample = 0.0
    @ObservationIgnored private var values: [Float] = []
    @ObservationIgnored private var rest: Float = 0
    @ObservationIgnored private var reach: Float = 0
    @ObservationIgnored private var openGap: Float = 0

    func reset() {
        cancelCapture()
        profile = nil
        step = .rest
    }

    func cancelCapture() {
        recording = false
        values.removeAll(keepingCapacity: true)
        feedback = ""
    }

    func begin(at now: TimeInterval) {
        guard step != .complete, !recording else { return }
        cancelCapture()
        start = now + 2
        feedback = "Get into position… 2 s"
        recording = true
    }

    func observe(forward: Float?, gap: Float?, at now: TimeInterval) {
        guard recording else { return }
        if now < start {
            let text = "Get into position… \(Int(ceil(start - now))) s"
            if text != feedback { feedback = text }
            return
        }
        if now - start > 8 {
            cancelCapture()
            feedback = "Measurement timed out. Get into position and try again."
            return
        }
        let arm = step == .rest || step == .reach
        guard let value = arm ? forward : gap, value.isFinite else {
            values.removeAll(keepingCapacity: true)
            if feedback != "Bring your hand into view." { feedback = "Bring your hand into view." }
            return
        }
        if let first = values.first, now - lastSample > 0.10 || abs(first - value) > (arm ? 0.012 : 0.004) {
            values.removeAll(keepingCapacity: true)
        }
        if values.isEmpty { firstStable = now }
        if feedback != "Hold still for a moment." { feedback = "Hold still for a moment." }
        values.append(value)
        lastSample = now
        guard now - firstStable >= 0.45, values.count >= 6 else { return }
        let median = values.sorted()[values.count / 2]
        cancelCapture()
        switch step {
        case .rest:
            rest = median
            step = .reach
        case .reach:
            let travel = median - rest
            guard (0.08...1.1).contains(travel) else {
                feedback = "Move your hand at least 8 cm forward from its resting position. Look straight ahead."
                return
            }
            reach = travel
            step = .open
        case .open:
            guard (0.025...0.25).contains(median) else {
                feedback = "Couldn’t measure your open grip. Spread your fingers and try again."
                return
            }
            openGap = median
            step = .close
        case .close:
            let result = SO101Calibration(reach: reach, openGap: openGap, closedGap: median)
            guard result.valid else {
                feedback = "The open and closed measurements are too close. Pinch your fingers together and try again."
                return
            }
            profile = result
            step = .complete
        case .complete: break
        }
    }
}
