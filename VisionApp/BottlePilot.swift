import Foundation
import Observation
import QuartzCore
import SwiftUI
import simd

@MainActor @Observable
final class BottlePilot {
    enum Step { case front, tip, check, scan, grasp, release, stopped }
    let link: RealRobotLink
    private(set) var isOpen = false
    private(set) var online = false
    private(set) var located = false
    private(set) var step = Step.front
    private(set) var frame: PickFrame?
    private(set) var targets: [UUID: V3] = [:]
    private(set) var source = ""
    private(set) var occupied = false
    private(set) var problem = ""
    private(set) var message = ""
    private(set) var countdown: Int?
    @ObservationIgnored private var sensing: BottleSensing?
    @ObservationIgnored private var active = false
    @ObservationIgnored private var epoch = 0
    @ObservationIgnored private var captureTime: TimeInterval?
    @ObservationIgnored private var contacts = [V3]()
    @ObservationIgnored private var front: V3?
    @ObservationIgnored private var tracks = BottleTracks()
    @ObservationIgnored private var selectedID: UUID?
    @ObservationIgnored private var lastReference = -Double.infinity
    @ObservationIgnored private var lastClear = -Double.infinity
    @ObservationIgnored private var locked: V3?
    @ObservationIgnored private var ticket: String?
    @ObservationIgnored private var lastCommand: RealRobotLink.Pick?
    @ObservationIgnored private var captureStarted = 0.0

    init(link: RealRobotLink) { self.link = link }
    var isScanning: Bool { step == .scan || step == .grasp }
    var busy: Bool { step == .grasp || step == .release }
    var occludedNeck: V3? {
        guard step == .grasp, source == BottleObservation.Source.mesh.rawValue,
              ["approach", "seat", "closing"].contains(link.pickStatus?.phase ?? "") else { return nil }
        return locked
    }
    var held: Bool {
        guard let ticket, ticket == link.pickStatus?.ticket else { return false }
        return ["closed", "contact"].contains(link.pickStatus?.phase ?? "") && step == .grasp
    }
    var released: Bool { step == .release && link.pickStatus?.phase == "released" }
    var ready: Bool {
        guard let status = link.pickStatus else { return false }
        return online && located && status.enabled && status.home && status.phase == "ready" && !status.ticket.isEmpty
    }
    var selectable: Bool { ready && step == .scan && !targets.isEmpty && !occupied && problem.isEmpty }

    func run() async {
        let sensors = BottleSensing()
        sensing = sensors
        isOpen = true
        epoch &+= 1
        problem = ""
        reset()
        defer { sensors.stop() }
        do {
            try await sensors.start()
            guard !Task.isCancelled, self.sensing === sensors else { return }
            await sensors.observations(self)
        } catch {
            if !Task.isCancelled && self.sensing === sensors { fail(error.localizedDescription) }
        }
    }

    func leave() {
        stop("Pickup stopped.")
        sensing?.stop()
        sensing = nil
        link.close()
        isOpen = false
        online = false
        located = false
    }

    func scene(_ phase: ScenePhase) {
        active = phase == .active
        if !active && isOpen {
            if busy || frame != nil { stop("Tracking interrupted. Check alignment before selecting again.") }
            else { cancelCapture(); front = nil; step = .front }
        }
    }

    func fail(_ reason: String) {
        stop(reason)
        problem = reason
    }

    func reset() {
        cancelCapture()
        sensing?.reset()
        frame = nil; front = nil; targets = [:]; selectedID = nil; locked = nil; ticket = nil
        lastCommand = nil
        step = .front
        lastReference = -.infinity
        tracks.clear()
        message = ""
        occupied = false
    }

    func capture() {
        guard ready, step == .front || step == .tip, captureTime == nil else { return }
        captureTime = CACurrentMediaTime() + 2
        countdown = 2
        message = ""
        contacts.removeAll()
    }

    private func cancelCapture() { captureTime = nil; countdown = nil; contacts.removeAll() }

    private func measure(_ point: V3?, at now: TimeInterval) {
        guard let start = captureTime else { return }
        guard ready else { cancelCapture(); return }
        if now < start { countdown = Int(ceil(start - now)); return }
        countdown = 0
        if now - start > 7 {
            cancelCapture()
            message = "Couldn’t measure your index finger. Try again."
            return
        }
        guard let point else { contacts.removeAll(); return }
        if let first = contacts.first, simd_distance(first, point) > 0.008 { contacts.removeAll() }
        if contacts.isEmpty { captureStarted = now }
        contacts.append(point)
        guard contacts.count >= 8 && now - captureStarted > 0.35 else { return }
        let measured = contacts.reduce(V3.zero, +) / Float(contacts.count)
        cancelCapture()
        if step == .front {
            front = measured
            step = .tip
        } else if let front, let frame = PickFrame(front: front, belowTip: measured) {
            self.frame = frame
            step = .check
        } else {
            reset()
            message = "The two points didn’t match the arm. Keep it at Home and touch the same table surface."
        }
    }

    func confirmAlignment() {
        guard ready, step == .check, frame != nil else { return }
        tracks.clear()
        sensing?.reset()
        step = .scan
        lastClear = CACurrentMediaTime()
    }

    func observe(_ points: [V3], source: BottleObservation.Source, time: TimeInterval) {
        guard isScanning, active, located, !held else { return }
        if source == .mesh && time - lastReference < 0.5 { return }
        if source == .reference && !points.isEmpty { lastReference = time }
        if source == .reference && points.isEmpty && self.source != source.rawValue { return }
        tracks.update(points, source: source, time: time)
        self.source = source.rawValue
        message = points.contains(where: { a in
            points.contains(where: { b in a != b && simd_distance(a, b) < 0.155 })
        }) ? "Space the bottles at least 16 cm apart." : ""
        if let locked, let selectedID {
            guard points.contains(where: { simd_distance(locked, $0) < 0.010 }),
                  let observed = tracks.current(at: time)[selectedID],
                  simd_distance(locked, observed) < 0.010 else {
                stop("The bottle moved or tracking was lost.")
                return
            }
        }
    }

    /// The gesture must land on the rendered bottle, never on a neighbouring window or a stale target.
    func select(id: UUID, rendered: V3) {
        let now = CACurrentMediaTime()
        guard selectable, let frame, let candidate = tracks.current(at: now)[id], let status = link.pickStatus,
              let sensing, sensing.located(at: now), link.responsive(at: now),
              now - lastClear > 0.35,
              simd_distance(frame.world(candidate), rendered) < 0.008,
              !handsInWay(sensing.handPoints(at: now).occupied) else { return }
        locked = candidate
        selectedID = id
        ticket = status.ticket
        let p = candidate
        lastCommand = .init(action: "grasp", ticket: status.ticket, center: [p.x, p.y, p.z])
        step = .grasp
        transmit(at: now)
    }

    func release() {
        guard held, let ticket, !ticket.isEmpty, online, !occupied, link.pickStatus?.ticket == ticket else { return }
        step = .release
        lastCommand = .init(action: "release", ticket: ticket)
        transmit(at: CACurrentMediaTime())
    }

    func stop(_ text: String) {
        cancelCapture()
        tracks.clear()
        message = text
        targets = [:]; selectedID = nil; locked = nil; ticket = nil
        step = .stopped
        lastCommand = .init(action: "stop")
        if isOpen { transmit(at: CACurrentMediaTime()) }
    }

    private func handsInWay(_ points: [V3]) -> Bool {
        guard let frame else { return false }
        return points.contains {
            let p = frame.robot($0)
            return (-0.045...0.46).contains(p.x) && abs(p.y) < 0.32 && (-0.02...0.39).contains(p.z)
        }
    }

    func tick(at now: TimeInterval) {
        guard isOpen, let sensing else { return }
        let connected = link.responsive(at: now)
        if online != connected { online = connected }
        let tracked = active && sensing.located(at: now)
        if located != tracked { located = tracked }
        if frame != nil && (!tracked || !connected) && step != .stopped {
            stop(connected ? "Tracking interrupted. Check alignment again." : "Bridge unavailable. Pickup stopped.")
        }
        let hands = sensing.handPoints(at: now)
        let blocked = handsInWay(hands.occupied)
        if blocked { lastClear = now }
        let waiting = blocked || now - lastClear < 0.35
        if occupied != waiting { occupied = waiting }
        measure(hands.tip, at: now)
        if isScanning && !held {
            let current = tracks.current(at: now)
            if targets != current { targets = current }
        }
        if busy, !held, !released {
            if link.pickStatus?.phase == "stopped" || ticket != link.pickStatus?.ticket {
                stop(Self.failure(link.pickStatus?.reason))
            } else if blocked {
                stop("Hand in the robot workspace. Clear the table and try again.")
            } else if step == .grasp, let selectedID, targets[selectedID] == nil {
                stop("Lost the selected bottle.")
            }
        }
        transmit(at: now)
    }

    private func transmit(at time: TimeInterval) {
        let command = lastCommand ?? .init(action: "scan")
        link.send(epoch: epoch, home: false, profile: nil, hand: .init(side: "right", active: false),
                  trackingGapCount: nil, display: .timed, smoothing: .off, pick: command, at: time)
    }

    static func failure(_ code: String?) -> String {
        switch code {
        case "home": "Return the arm to Home in Manual mode first."
        case "outside", "unreachable", "clearance": "The pickup path is out of reach. Reposition the bottle."
        case "lag", "fault": "The arm couldn’t follow the path. Check the bridge and clear the area."
        case "timeout": "The bridge timed out. Select again when ready."
        default: "Pickup stopped. Check the arm before trying again."
        }
    }
}
