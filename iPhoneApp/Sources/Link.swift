import Foundation
import Network

/// Sends to the PC: the landmarks over UDP (newest only, nothing is resent) and the video over TCP,
/// as [length UInt32 big endian][seq UInt32][JPEG]. Reconnects on its own: the PC program may start later.
final class Link {
    enum State: Equatable { case off, connecting, ready, failed(String) }

    private let queue = DispatchQueue(label: "handcam.link")
    private var host = ""
    private var udpPort: UInt16 = 8766
    private var videoPort: UInt16 = 8767
    private var udp: NWConnection?
    private var tcp: NWConnection?
    private var videoBusy = false
    private var sendFailed = false
    private var running = false
    var onState: ((State) -> Void)?

    func start(host: String, udpPort: UInt16 = 8766, videoPort: UInt16 = 8767) {
        queue.async {
            self.stopLocked()
            self.host = host
            self.udpPort = udpPort
            self.videoPort = videoPort
            self.running = true
            self.openUDP()
            self.openTCP()
        }
    }

    func stop() {
        queue.async { self.stopLocked() }
    }

    func send(frame data: Data) {
        queue.async {
            guard let udp = self.udp, udp.state == .ready else { return }
            udp.send(content: data, completion: .contentProcessed { [weak self] error in
                self?.queue.async {
                    guard let self else { return }
                    let failed = error != nil
                    if failed != self.sendFailed {  // report only changes, not every frame
                        self.sendFailed = failed
                        self.report(error.map { State.failed("envoi : \($0.localizedDescription)") } ?? .ready)
                    }
                }
            })
        }
    }

    /// Dropped when the previous frame is still on its way: the video must never lag behind.
    func send(jpeg: Data, seq: UInt32) {
        queue.async {
            guard let tcp = self.tcp, tcp.state == .ready, !self.videoBusy else { return }
            var header = Data(count: 8)
            header.withUnsafeMutableBytes { raw in
                raw.storeBytes(of: UInt32(jpeg.count).bigEndian, toByteOffset: 0, as: UInt32.self)
                raw.storeBytes(of: seq.bigEndian, toByteOffset: 4, as: UInt32.self)
            }
            self.videoBusy = true
            tcp.send(content: header + jpeg, completion: .contentProcessed { [weak self] error in
                self?.queue.async {
                    self?.videoBusy = false
                    if error != nil { self?.restartTCP() }
                }
            })
        }
    }

    private func stopLocked() {
        running = false
        udp?.cancel()
        tcp?.cancel()
        udp = nil
        tcp = nil
        videoBusy = false
        report(.off)
    }

    private func endpoint(_ port: UInt16) -> (NWEndpoint.Host, NWEndpoint.Port)? {
        guard !host.isEmpty, let p = NWEndpoint.Port(rawValue: port) else { return nil }
        return (NWEndpoint.Host(host), p)
    }

    private func openUDP() {
        guard running, let target = endpoint(udpPort) else { return }
        let (h, p) = target
        let connection = NWConnection(host: h, port: p, using: .udp)
        connection.stateUpdateHandler = { [weak self, weak connection] state in
            guard let self, let connection, connection === self.udp else { return }
            switch state {
            case .ready: self.report(.ready)
            case .waiting(let error), .failed(let error):
                self.report(.failed(error.localizedDescription))
                connection.cancel()
                self.udp = nil
                self.queue.asyncAfter(deadline: .now() + 1) { if self.udp == nil { self.openUDP() } }
            default: break
            }
        }
        udp = connection
        report(.connecting)
        connection.start(queue: queue)
    }

    private func openTCP() {
        guard running, let target = endpoint(videoPort) else { return }
        let (h, p) = target
        let params = NWParameters.tcp
        if let options = params.defaultProtocolStack.transportProtocol as? NWProtocolTCP.Options {
            options.noDelay = true
        }
        let connection = NWConnection(host: h, port: p, using: params)
        connection.stateUpdateHandler = { [weak self, weak connection] state in
            guard let self, let connection, connection === self.tcp else { return }
            switch state {
            case .waiting, .failed: self.restartTCP()
            default: break
            }
        }
        tcp = connection
        connection.start(queue: queue)
    }

    private func restartTCP() {
        tcp?.cancel()
        tcp = nil
        videoBusy = false
        queue.asyncAfter(deadline: .now() + 1) { if self.tcp == nil { self.openTCP() } }
    }

    private func report(_ state: State) {
        let callback = onState
        DispatchQueue.main.async { callback?(state) }
    }
}
