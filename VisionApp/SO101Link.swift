import Foundation
import Network
import Observation
import QuartzCore

@MainActor @Observable
final class RealRobotLink {
    struct Hand: Encodable {
        let side: String
        let active: Bool
        var p: [Float]? = nil      // palm centre, metres, workshop frame: x forward, y left, z up
        var q: [Float]? = nil      // gripper quaternion (x, y, z, w): tool +z toward the thumb, +x toward the pinch
        var grip: Float? = nil     // 0 = pinched … 1 = open; absent when the fingertips are not seen
        var closed: Bool? = nil
    }
    private struct Packet: Encodable {
        let v = 1
        let trackingMode: String
        let speed: Float
        let smoothingMS: Int
        let seq: Int
        let t: Double
        let epoch: Int
        let trackingGapCount: Int?  // present only while armed, including frames with no tracked hand
        let home: Bool
        let scale: Float
        let controlHand: String
        let armSpan: Float?
        let hands: [Hand]
    }
    private struct Reply: Decodable {
        let ok: Bool
        let state: String
        let msg: String
        let jointSpeedLimit: Double?
    }

    var speed: Double = (UserDefaults.standard.object(forKey: "so101.speedPercent") as? Double)
        .map { min(100, max(5, $0)) } ?? 100 {
        didSet { UserDefaults.standard.set(speed, forKey: "so101.speedPercent") }
    }
    private(set) var ceiling: Double?
    var host = UserDefaults.standard.string(forKey: "so101.host") ?? ""
    var port = UserDefaults.standard.string(forKey: "so101.port") ?? "8765"
    private(set) var status = "Enter the computer’s IP address and the port shown by so101_bridge.py."
    private(set) var fault = false

    @ObservationIgnored private var connection: NWConnection?
    @ObservationIgnored private var target = ""
    @ObservationIgnored private var seq = 0
    @ObservationIgnored private var nextSend: TimeInterval = 0
    @ObservationIgnored private var lastReply: TimeInterval = 0
    @ObservationIgnored private var retryAfter: TimeInterval = 0
    @ObservationIgnored private let encoder = JSONEncoder()

    func save() {
        UserDefaults.standard.set(host, forKey: "so101.host")
        UserDefaults.standard.set(port, forKey: "so101.port")
    }

    func responsive(at time: TimeInterval) -> Bool {
        connection != nil && lastReply > 0 && time - lastReply < 1.5 && !fault
    }

    var hasEndpoint: Bool {
        !host.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
            (UInt16(port.trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0) > 0
    }

    func send(epoch: Int, home: Bool, profile: SO101Calibration?, hand: Hand, trackingGapCount: Int?,
              display: HandDisplay, smoothing: HandSmoothing, at now: TimeInterval) {
        guard now + 0.0003 >= nextSend else { return }
        nextSend = max(nextSend + 1.0 / 60, now + 1.0 / 60 - 0.0003)
        guard let live = openConnection(at: now) else { return }
        seq += 1
        // Older bridges use scale. New bridges calculate forward travel from their own model.
        let mode = display == .timed ? "arkit" : (display == .continuous ? "continuous" : "predicted")
        let packet = Packet(trackingMode: mode, speed: Float(speed / 100), smoothingMS: Int((smoothing.timeConstant * 1000).rounded()),
                            seq: seq, t: now, epoch: epoch, trackingGapCount: trackingGapCount, home: home,
                            scale: profile.map { 0.179 / $0.reach } ?? 1, controlHand: hand.side,
                            armSpan: profile?.reach, hands: [hand])
        guard let data = try? encoder.encode(packet) else { return }
        live.send(content: data, completion: .contentProcessed { _ in })
        if now - lastReply > 2, case .ready = live.state {
            if fault { fault = false }
            setStatus("No reply from \(target). Check that so101_bridge.py is running.")
        }
    }

    func close() {
        connection?.cancel()
        connection = nil
        lastReply = 0
        ceiling = nil
        retryAfter = 0
    }

    private func setStatus(_ text: String) {
        if status != text { status = text }
    }

    private func openConnection(at now: TimeInterval) -> NWConnection? {
        let name = host.trimmingCharacters(in: .whitespaces)
        let number = port.trimmingCharacters(in: .whitespaces)
        let wanted = "\(name):\(number)"
        if wanted != target {
            close()
            target = wanted
        }
        if let existing = self.connection { return existing }
        guard now >= retryAfter else { return nil }
        guard !name.isEmpty, let value = UInt16(number), value > 0, let endpointPort = NWEndpoint.Port(rawValue: value) else {
            fault = false
            setStatus("Enter the computer’s IP address and the port shown by so101_bridge.py.")
            return nil
        }
        let fresh = NWConnection(host: NWEndpoint.Host(name), port: endpointPort, using: .udp)
        self.connection = fresh
        lastReply = 0
        fault = false
        setStatus("Connecting to \(wanted)…")
        fresh.stateUpdateHandler = { [weak self, weak fresh] state in
            Task { @MainActor [weak self, weak fresh] in
                guard let self, let fresh else { return }
                self.stateChanged(state, of: fresh)
            }
        }
        fresh.start(queue: .main)
        receive(on: fresh)
        return fresh
    }

    private func receive(on source: NWConnection) {
        source.receiveMessage { [weak self, weak source] data, _, _, error in
            Task { @MainActor [weak self, weak source] in
                guard let self, let source, self.connection === source else { return }
                if let data, let reply = try? JSONDecoder().decode(Reply.self, from: data) { self.handle(reply) }
                if let error {
                    self.drop("The bridge is unreachable (\(error)).")
                } else {
                    self.receive(on: source)
                }
            }
        }
    }

    private func stateChanged(_ state: NWConnection.State, of source: NWConnection) {
        guard self.connection === source else { return }
        switch state {
        case .waiting(let error):
            setStatus("Local network unavailable (\(error)). Check Wi-Fi and allow Robot Lab Hands to use the local network.")
        case .failed(let error):
            drop("Connection failed (\(error)).")
        default:
            break
        }
    }

    /// Forget a dead connection; `send` opens a new one two seconds later (the PC program may start late).
    private func drop(_ reason: String) {
        connection?.cancel()
        connection = nil
        retryAfter = CACurrentMediaTime() + 2
        fault = false
        setStatus(reason + " Retrying…")
    }

    private func handle(_ reply: Reply) {
        lastReply = CACurrentMediaTime()
        if ceiling != reply.jointSpeedLimit { ceiling = reply.jointSpeedLimit }
        var text: String
        switch reply.state {
        case "follow": text = "SO-101 following your hand"
        case "hold": text = "SO-101 holding position"
        case "resuming": text = "SO-101 returning to your hand’s position"
        case "wait": text = "SO-101 connected · waiting for your hand"
        case "home": text = "SO-101 returning home"
        case "fault": text = "SO-101 motor fault"
        default: text = "SO-101 connected"
        }
        if let detail = Self.bridgeDetail(reply.msg) { text += " · " + detail }
        fault = !reply.ok
        setStatus(text)
    }

    // The bridge also serves a French command-line client. Translate its wire messages at the UI boundary.
    private static func bridgeDetail(_ message: String) -> String? {
        switch message {
        case "", "retour à la pose de départ": return nil
        case "pas de données du casque": return "No fresh data from the headset"
        case "main left absente ou en pause": return "Left hand unavailable or paused"
        case "main right absente ou en pause": return "Right hand unavailable or paused"
        case "pose de départ non atteinte": return "Couldn’t reach the home position"
        case "défaut effacé : fais « Recaler » (ou pause puis reprise) pour repartir":
            return "Fault cleared. Pause, then select Start to resume."
        case "nouvelle référence de la main": return "Hand reference set"
        case "saut de la main : j'attends qu'il se confirme": return "Checking a sudden change in hand position"
        case "hors d'atteinte": return "Target out of reach"
        default: break
        }
        if message.hasPrefix("liaison avec le bras perdue") { return "The bridge lost its connection to the arm" }
        if message.hasPrefix("Hors de la plage calibrée : ") {
            return message.replacingOccurrences(of: "Hors de la plage calibrée : ", with: "Outside the calibrated range · ")
                .replacingOccurrences(of: ", plage ", with: ", range ")
        }
        let faults = ["tension hors limites": "voltage out of range", "capteur d'angle": "angle sensor fault",
                      "surchauffe": "overheating", "surintensité": "overcurrent", "surcharge": "overload"]
        var details: [String] = []
        for issue in message.components(separatedBy: " ; ") {
            let parts = issue.components(separatedBy: " : ")
            guard parts.count == 2 else { return "See the bridge console for details" }
            let errors = parts[1].components(separatedBy: ", ")
            let translated = errors.compactMap { faults[$0] }
            guard translated.count == errors.count else { return "See the bridge console for details" }
            details.append(parts[0].replacingOccurrences(of: "_", with: " ") + " · " + translated.joined(separator: ", "))
        }
        return details.joined(separator: " / ")
    }
}
