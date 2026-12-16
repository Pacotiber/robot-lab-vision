import Foundation
import Network
import Observation
import QuartzCore
import UIKit

@MainActor @Observable
final class RealRobotLink {
    struct Hand: Encodable {
        let side: String
        let active: Bool
        var p: [Float]? = nil      // palm centre, metres, workshop frame: x forward, y left, z up
        var q: [Float]? = nil      // gripper quaternion (x, y, z, w): tool +z toward the thumb, +x toward the pinch
        var grip: Float? = nil     // 0 = pinched … 1 = open; absent when the fingertips are not seen
        var closed: Bool? = nil
        var wristMode: String? = nil
        var wristAngle: Float? = nil   // radians, positive flexion or downward tilt
        var palmQ: [Float]? = nil      // anatomical palm rotation for end-on finger orientations
        var reverseRoll: Bool? = nil
    }
    struct Pick: Encodable {
        let action: String
        var ticket: String? = nil
        var center: [Float]? = nil
    }
    struct PickStatus: Decodable, Equatable {
        let enabled: Bool
        let dryRun: Bool
        let home: Bool
        let phase: String
        let reason: String
        let ticket: String
    }
    private struct Packet: Encodable {
        let v = 1
        let trackingMode: String
        let speed: Float
        let gripperSpeed: Float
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
        let pick: Pick?
    }
    private struct Reply: Decodable {
        let ok: Bool
        let pick: PickStatus?
        let state: String
        let msg: String
        let jointSpeedLimit: Double?
        let speedReason: String?
        let tableLimited: Bool?
        let palmRollControl: Bool?
        let wristControl: Bool?
        let gripperSpeedControl: Bool?
        let videoPort: Int?  // so101_bridge.py started with the camera: raw RealSense video on this TCP port
    }

    var speed: Double = (UserDefaults.standard.object(forKey: "so101.speedPercent") as? Double)
        .map { min(100, max(5, $0)) } ?? 100 {
        didSet { UserDefaults.standard.set(speed, forKey: "so101.speedPercent") }
    }
    var gripperSpeed: Double = (UserDefaults.standard.object(forKey: "so101.gripperSpeedPercent") as? Double)
        .map { min(100, max(5, $0)) } ?? 100 {
        didSet { UserDefaults.standard.set(gripperSpeed, forKey: "so101.gripperSpeedPercent") }
    }
    private(set) var gripperSpeedControl = false
    private(set) var ceiling: Double?
    private(set) var speedReason = ""
    private(set) var tableLimited = false
    private(set) var palmRollControl = false
    private(set) var wristControl: Bool?
    /// Port of the raw RealSense video (realsense_stream.py) announced by the bridge, nil without a camera.
    private(set) var videoPort: Int?
    var videoURL: URL? {
        let name = host.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let videoPort, !name.isEmpty else { return nil }
        return URL(string: "http://\(name.contains(":") ? "[\(name)]" : name):\(videoPort)/video.mjpg")
    }
    private(set) var host = UserDefaults.standard.string(forKey: "so101.host") ?? ""
    private(set) var port = UserDefaults.standard.string(forKey: "so101.port") ?? "8765"
    private(set) var status = "Connecting to the robot…"
    private(set) var bridgeState = ""
    private(set) var pickStatus: PickStatus?
    private(set) var fault = false

    @ObservationIgnored private var connection: NWConnection?
    @ObservationIgnored private var target = ""
    @ObservationIgnored private var seq = 0
    @ObservationIgnored private var nextSend: TimeInterval = 0
    @ObservationIgnored private var lastReply: TimeInterval = 0
    @ObservationIgnored private var retryAfter: TimeInterval = 0
    @ObservationIgnored private let encoder = JSONEncoder()

    func setEndpoint(host: String, port: String) {
        guard Self.validEndpoint(host: host, port: port) else { return }
        close()
        self.host = host
        self.port = port
        UserDefaults.standard.set(host, forKey: "so101.host")
        UserDefaults.standard.set(port, forKey: "so101.port")
    }

    func responsive(at time: TimeInterval) -> Bool {
        connection != nil && lastReply > 0 && time - lastReply < 1.5 && !fault
    }

    var hasEndpoint: Bool {
        Self.validEndpoint(host: host.trimmingCharacters(in: .whitespacesAndNewlines),
                           port: port.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    static func validEndpoint(host: String, port: String) -> Bool {
        guard !host.isEmpty, (UInt16(port) ?? 0) > 0 else { return false }
        if IPv6Address(host) != nil || IPv4Address(host) != nil { return true }
        let name = host.hasSuffix(".") ? String(host.dropLast()) : host
        return name.contains(where: { $0.isLetter }) && name.count <= 253 &&
            name.split(separator: ".", omittingEmptySubsequences: false).allSatisfy { part in
                (1...63).contains(part.count) && part.first != "-" && part.last != "-" &&
                    part.allSatisfy { $0.isLetter || $0.isNumber || $0 == "-" }
            }
    }

    func send(epoch: Int, home: Bool, profile: SO101Calibration?, hand: Hand, trackingGapCount: Int?,
              display: HandDisplay, smoothing: HandSmoothing, pick: Pick? = nil, at now: TimeInterval) {
        guard pick?.action == "stop" || now + 0.0003 >= nextSend else { return }
        nextSend = max(nextSend + 1.0 / 60, now + 1.0 / 60 - 0.0003)
        guard let live = openConnection(at: now) else { return }
        seq += 1
        // Older bridges use scale. New bridges calculate forward travel from their own model.
        let mode = pick != nil ? "object" : (display == .timed ? "arkit" : (display == .continuous ? "continuous" : "predicted"))
        let packet = Packet(trackingMode: mode, speed: Float(speed / 100), gripperSpeed: Float(gripperSpeed / 100),
                            smoothingMS: Int((smoothing.timeConstant * 1000).rounded()),
                            seq: seq, t: now, epoch: epoch, trackingGapCount: trackingGapCount, home: home,
                            scale: profile.map { 0.179 / $0.reach } ?? 1, controlHand: hand.side,
                            armSpan: profile?.reach, hands: [hand], pick: pick)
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
        fault = false
        bridgeState = ""
        pickStatus = nil
        status = "Connecting to the robot…"
        ceiling = nil
        speedReason = ""
        tableLimited = false
        palmRollControl = false
        wristControl = nil
        gripperSpeedControl = false
        videoPort = nil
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
        if pickStatus != reply.pick { pickStatus = reply.pick }
        if bridgeState != reply.state { bridgeState = reply.state }
        if gripperSpeedControl != (reply.gripperSpeedControl == true) { gripperSpeedControl = reply.gripperSpeedControl == true }
        if wristControl != reply.wristControl { wristControl = reply.wristControl }
        if speedReason != (reply.speedReason ?? "") { speedReason = reply.speedReason ?? "" }
        if tableLimited != (reply.tableLimited == true) { tableLimited = reply.tableLimited == true }
        if palmRollControl != (reply.palmRollControl == true) { palmRollControl = reply.palmRollControl == true }
        if ceiling != reply.jointSpeedLimit { ceiling = reply.jointSpeedLimit }
        if videoPort != reply.videoPort { videoPort = reply.videoPort }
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

// MARK: - Raw RealSense video

/// Raw video of the RealSense wired to the bridge computer: realsense_stream.py serves it as MJPEG over HTTP
/// (multipart/x-mixed-replace, one JPEG per part). Shown in its own window while the arm is driven.
@MainActor @Observable
final class MJPEGStream {
    private(set) var image: UIImage?
    private(set) var status = "Waiting for the bridge…"
    private(set) var fps: Double = 0

    @ObservationIgnored private var reader: MJPEGReader?
    @ObservationIgnored private var url: URL?
    @ObservationIgnored private var retry: Task<Void, Never>?
    @ObservationIgnored private var counted = 0
    @ObservationIgnored private var countSince: TimeInterval = 0

    func start(_ url: URL) {
        if url == self.url, reader != nil || retry != nil { return }
        stop()
        self.url = url
        status = "Connecting to \(url.host ?? "the bridge")…"
        let reader = MJPEGReader(frame: { [weak self] data in
            Task { @MainActor in self?.received(data) }
        }, ended: { [weak self] message in
            Task { @MainActor in self?.ended(message) }
        })
        self.reader = reader
        reader.start(url)
    }

    func stop() {
        retry?.cancel()
        retry = nil
        reader?.cancel()
        reader = nil
        url = nil
        image = nil
        fps = 0
        counted = 0
        countSince = 0
        status = "Waiting for the bridge…"
    }

    private func received(_ data: Data) {
        defer { reader?.ready() }
        guard reader != nil, let frame = UIImage(data: data) else { return }
        image = frame
        status = "Live"
        let now = CACurrentMediaTime()
        counted += 1
        if countSince == 0 { countSince = now }
        if now - countSince >= 1 {
            fps = Double(counted) / (now - countSince)
            counted = 0
            countSince = now
        }
    }

    /// The stream stopped (bridge closed, Wi-Fi lost, camera unplugged): try again every two seconds.
    private func ended(_ message: String) {
        guard let url, reader != nil else { return }
        reader = nil
        fps = 0
        status = message + " Retrying…"
        retry = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 2_000_000_000)
            guard !Task.isCancelled, let self, self.url == url else { return }
            self.retry = nil
            self.url = nil
            self.start(url)
        }
    }
}

/// Reads the MJPEG stream on a background queue and hands over complete JPEG images, one at a time: while the
/// main actor is still busy with the previous one, newer images replace it (the video never lags behind).
final class MJPEGReader: NSObject, URLSessionDataDelegate {
    private let frame: (Data) -> Void
    private let ended: (String) -> Void
    private let lock = NSLock()
    private var session: URLSession?
    private var buffer = Data()
    private var busy = false
    private var waiting: Data?
    /// Offset of the first JPEG marker FF `code` at or after `from` (D8 = start of image, D9 = end of image).
    private static func find(_ code: UInt8, in data: Data, from: Int) -> Int? {
        data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) -> Int? in
            var i = from
            while i + 1 < bytes.count {
                if bytes[i] == 0xFF && bytes[i + 1] == code { return i }
                i += 1
            }
            return nil
        }
    }

    init(frame: @escaping (Data) -> Void, ended: @escaping (String) -> Void) {
        self.frame = frame
        self.ended = ended
    }

    func start(_ url: URL) {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 5  // nothing for 5 s: the stream is dead
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        let session = URLSession(configuration: configuration, delegate: self, delegateQueue: queue)
        self.session = session
        session.dataTask(with: url).resume()
    }

    func cancel() {
        session?.invalidateAndCancel()
        session = nil
    }

    /// The main actor is done with the last image: send the one that arrived meanwhile, if any.
    func ready() {
        lock.lock()
        let next = waiting
        waiting = nil
        busy = next != nil
        lock.unlock()
        if let next { frame(next) }
    }

    private func deliver(_ image: Data) {
        lock.lock()
        if busy {
            waiting = image
            lock.unlock()
            return
        }
        busy = true
        lock.unlock()
        frame(image)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        if let http = response as? HTTPURLResponse, http.statusCode != 200 {
            completionHandler(.cancel)
            ended("The video server answered \(http.statusCode).")
            return
        }
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        buffer.append(data)
        // Each part is one JPEG, from its start marker to its end marker: keep only the newest complete one.
        var newest: Data?
        while let first = Self.find(0xD8, in: buffer, from: 0),
              let last = Self.find(0xD9, in: buffer, from: first + 2) {
            newest = buffer.subdata(in: buffer.startIndex + first..<buffer.startIndex + last + 2)
            buffer = buffer.subdata(in: buffer.startIndex + last + 2..<buffer.endIndex)
        }
        if buffer.count > 8_000_000 { buffer.removeAll() }  // never a JPEG: drop it rather than grow
        if let newest { deliver(newest) }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error = error as? URLError, error.code == .cancelled { return }
        ended(error.map { "Video lost (\($0.localizedDescription))." } ?? "Video stopped.")
    }
}
