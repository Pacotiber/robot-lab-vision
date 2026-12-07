import Foundation
import Network
import Observation
import QuartzCore
import RealityKit

@MainActor @Observable
final class ManualArmControl {
    var x: Float
    var y: Float
    var z: Float
    var pitch: Float = 0
    var roll: Float = 0
    var yaw: Float = 0
    var opening: Float = 0.04
    private let side: RobotSide
    init(side: RobotSide) { self.side = side; x = side.home.x; y = side.home.y; z = side.home.z }
    func reset() {
        x = side.home.x; y = side.home.y; z = side.home.z
        pitch = 0; roll = 0; yaw = 0; opening = 0.04
    }
    func pose(neutral: simd_quatf) -> ToolPose {
        let rotation = simd_quatf(angle: yaw, axis: [0, 0, 1]) * simd_quatf(angle: pitch, axis: [0, 1, 0]) * simd_quatf(angle: roll, axis: [1, 0, 0])
        return ToolPose(position: [x, y, z], orientation: rotation * neutral, opening: opening)
    }
}

@MainActor @Observable
final class RobotLabModel {
    let tracking = AppleHandTracking()
    let link = RealRobotLink()
    var hideVirtual = false
    var immersed = false
    var transitioning = false
    var paused = false
    var game: RobotGame = .sorter
    var sensitivity: Float = 1
    var manualMode = false
    var manualSide: RobotSide = .right
    let manualControls = Dictionary(uniqueKeysWithValues: RobotSide.allCases.map { ($0, ManualArmControl(side: $0)) })
    private(set) var score = "0 / 5"
    private(set) var remaining: Int?
    private(set) var detail = ""
    private(set) var finished = false
    private(set) var leftTracked = false
    private(set) var rightTracked = false
    private(set) var sceneReady = false
    private(set) var returningHome = false
    private var awaitingOpen: Set<RobotSide> = []
    var error: String?

    @ObservationIgnored let stage = Entity()
    @ObservationIgnored let panelAnchor = Entity()
    @ObservationIgnored private var assets: RobotAssets?
    @ObservationIgnored private var robots: [RobotSide: RobotArm] = [:]
    @ObservationIgnored private let games = RobotGames()
    @ObservationIgnored private var references: [RobotSide: Reference] = [:]
    @ObservationIgnored private var needsPlacement = true
    @ObservationIgnored private var lastHUD: TimeInterval = 0
    /// Changes each time the hands must be re-referenced; the real robot then takes a new reference too.
    @ObservationIgnored private var epoch = 0

    private struct Reference {
        let handPosition: V3
        let handOrientation: simd_quatf
        let tool: ToolPose
    }

    var controlStatus: String {
        if returningHome { return "Retour des bras au départ…" }
        if paused { return "En pause · replace tes mains, puis reprends." }
        if manualMode { return "Commandes manuelles" }
        if awaitingOpen.count == RobotSide.allCases.count { return "Ouvre une main pour reprendre le contrôle." }
        if leftTracked || rightTracked { return "Suivi Apple · \(leftTracked && rightTracked ? "2 mains" : "1 main")" }
        return tracking.status
    }

    func prepare() throws {
        if sceneReady { return }
        let assets = try RobotAssets()
        self.assets = assets
        stage.name = "Robot workspace"
        for side in RobotSide.allCases {
            let robot = RobotArm(side: side, assets: assets)
            robots[side] = robot
            stage.addChild(robot.root)
        }
        stage.addChild(games.root)
        let light = DirectionalLight()
        light.light.intensity = 1500
        light.orientation = simd_quatf(angle: -.pi / 4, axis: [1, 0, 0])
        panelAnchor.addChild(light)
        // Fallback placement also makes the complete scene available to a simulator/manual session.
        place(head: translation([0, 1.6, 0]))
        try games.select(game, neutral: robots[.left]!.neutral)
        refreshHUD()
        sceneReady = true
    }

    func selectGame(_ value: RobotGame) {
        game = value
        guard let robot = robots[.left] else { return }
        do {
            try games.select(value, neutral: robot.neutral)
            for arm in robots.values { arm.setGraspOpening(nil) }
            refreshHUD()
        } catch { self.error = "Impossible de préparer le jeu : \(error.localizedDescription)" }
    }

    func recalibrate() {
        references.removeAll()
        for robot in robots.values { robot.command = robot.pose }
        epoch &+= 1
    }

    func applyVisibility() {
        for robot in robots.values { robot.root.isEnabled = !hideVirtual }
        games.root.isEnabled = !hideVirtual
    }

    /// Sends the tracked hands to the PC that drives the real SO-101. Does nothing while the link is off.
    /// A hand is "active" only when it would also drive a virtual arm (not paused, no manual mode...).
    private func streamHands(now: TimeInterval) {
        guard link.enabled else { link.close(); return }
        let driving = !paused && !manualMode && !returningHome
        let stageOrientation = stage.orientation(relativeTo: nil)
        var hands: [RealRobotLink.Hand] = []
        for side in RobotSide.allCases {
            guard driving, !awaitingOpen.contains(side), let hand = tracking.hand(side, at: now) else {
                hands.append(RealRobotLink.Hand(side: side.rawValue, active: false))
                continue
            }
            // Same frame as the virtual arms: x forward, y left, z up, where the workshop was placed.
            let p = stage.convert(position: hand.position, from: nil)
            let q = (stageOrientation.inverse * hand.orientation).vector
            let pinch = hand.pinch.flatMap { now - $0.timestamp <= 0.06 ? $0 : nil }
            hands.append(RealRobotLink.Hand(side: side.rawValue, active: true, p: [p.x, p.y, p.z], q: [q.x, q.y, q.z, q.w],
                                            grip: pinch.map { $0.opening / 0.04 }, closed: pinch?.isClosed))
        }
        link.send(epoch: epoch, home: returningHome, scale: sensitivity, hands: hands, at: now)
    }

    func returnToStart() {
        guard sceneReady, !returningHome else { return }
        games.releaseGrasps()
        for arm in robots.values { arm.setGraspOpening(nil) }
        for control in manualControls.values { control.reset() }
        recalibrate()
        // Ignore the system pinch used to press the reset button until the user opens the hand.
        awaitingOpen = Set(RobotSide.allCases)
        returningHome = true
    }

    func recenter() {
        if let head = tracking.deviceTransform {
            place(head: head)
            needsPlacement = false
            selectGame(game)
        } else { needsPlacement = true }
        recalibrate()
    }

    private func place(head: simd_float4x4) {
        let forward = simd_quatf(head).act([0, 0, -1])
        let yaw = atan2(-forward.x, -forward.z)
        let facing = simd_quatf(angle: yaw, axis: [0, 1, 0])
        // MuJoCo x forward, y left, z up -> RealityKit x right, y up, -z forward.
        let basis = simd_quatf(simd_float3x3(columns: (V3(0, 0, -1), V3(-1, 0, 0), V3(0, 1, 0))))
        stage.orientation = facing * basis
        stage.position = head.position + facing.act([0, -0.55 - RobotGames.table, -0.50])
        panelAnchor.orientation = facing
        panelAnchor.position = head.position + facing.act([0, 0.03, -1.15])
    }

    func update(dt rawDT: Float) {
        guard sceneReady, immersed else { return }
        let now = CACurrentMediaTime(), dt = min(max(rawDT, 0), 1 / 30)
        if needsPlacement, let head = tracking.deviceTransform {
            place(head: head)
            needsPlacement = false
            recalibrate()
        }
        streamHands(now: now)
        if returningHome {
            var arrived = true
            for arm in robots.values {
                if !arm.returnHome(dt: dt) { arrived = false }
            }
            returningHome = !arrived
            return
        }
        var poses: [RobotSide: ToolPose] = [:]
        var closedGrips: [RobotSide: Bool] = [:]
        var present: Set<RobotSide> = []
        for side in RobotSide.allCases {
            guard let robot = robots[side] else { continue }
            let hand = tracking.hand(side, at: now)
            if hand != nil { present.insert(side) }
            if paused { references.removeValue(forKey: side); continue }
            if manualMode {
                robot.move(to: manualControls[side]!.pose(neutral: robot.neutral), dt: dt)
                poses[side] = robot.pose
                if robot.opening < 0.012 { closedGrips[side] = true }
                if robot.opening > 0.023 { closedGrips[side] = false }
                continue
            }
            guard let hand else {
                references.removeValue(forKey: side)
                robot.finishGripperMotion(dt: dt)
                continue
            }
            // Consume recent gestures even if a later wrist update briefly missed the tips.
            // Older samples must not start a grab or release a piece.
            let pinch = hand.pinch.flatMap { now - $0.timestamp <= 0.06 ? $0 : nil }
            if awaitingOpen.contains(side) {
                guard pinch?.isClosed == false else { continue }
                awaitingOpen.remove(side)
            }
            let handPosition = stage.convert(position: hand.position, from: nil)
            let handOrientation = stage.orientation(relativeTo: nil).inverse * hand.orientation
            if references[side] == nil {
                // Reacquiring a hand never teleports the robot or reuses a stale reference.
                robot.command = robot.pose
                references[side] = Reference(handPosition: handPosition, handOrientation: handOrientation, tool: robot.pose)
            }
            guard let reference = references[side] else { continue }
            var goal = reference.tool.position + (handPosition - reference.handPosition) * sensitivity
            goal = V3(clamp(goal.x, -0.16, 0.33), clamp(goal.y, -0.31, 0.31), clamp(goal.z, RobotGames.table + 0.012, 0.65))
            let orientation = handOrientation * reference.handOrientation.inverse * reference.tool.orientation
            var opening = robot.requestedOpening
            if let pinch {
                closedGrips[side] = pinch.isClosed
                // Object games use a definite grip. The opening challenge keeps proportional control.
                opening = game.goal != nil ? (pinch.isClosed ? 0 : 0.04) : pinch.opening
            }
            robot.move(to: ToolPose(position: goal, orientation: orientation, opening: opening), dt: dt)
            poses[side] = robot.pose
        }
        games.update(dt: dt, poses: poses, closedGrips: closedGrips)
        for (side, robot) in robots { robot.setGraspOpening(games.heldOpening(side)) }
        if now - lastHUD > 0.10 {
            lastHUD = now
            leftTracked = present.contains(.left); rightTracked = present.contains(.right)
            refreshHUD()
        }
    }

    private func refreshHUD() {
        score = games.scoreText; remaining = games.remaining; detail = games.detail; finished = games.finished
    }

    func leave() {
        tracking.stop()
        link.close()
        recalibrate()
        immersed = false; transitioning = false; leftTracked = false; rightTracked = false
        needsPlacement = true
    }
}

// MARK: - Liaison avec un SO-101 réel

/// Streams the tracked hands to a PC on the local network (UDP, JSON, 60 Hz at most).
/// The PC runs `so101/so101_bridge.py`, which makes a real SO-101 follower arm follow one hand.
/// Off at every launch: nothing leaves the headset unless the user switches it on and types an address.
/// The packet format must stay in step with `parse_packet` in so101_bridge.py and `make_packet` in fake_vision.py.
@MainActor @Observable
final class RealRobotLink {
    struct Hand: Encodable {
        let side: String
        let active: Bool
        var p: [Float]? = nil      // palm centre, metres, workshop frame: x forward, y left, z up
        var q: [Float]? = nil      // palm frame (x, y, z, w), same frame: x toward the fingers, z toward the index side
        var grip: Float? = nil     // 0 = pinched … 1 = open; absent when the fingertips are not seen
        var closed: Bool? = nil
    }
    private struct Packet: Encodable {
        let v = 1
        let seq: Int
        let t: Double
        let epoch: Int
        let home: Bool
        let scale: Float
        let hands: [Hand]
    }
    private struct Reply: Decodable {
        let ok: Bool
        let state: String
        let msg: String
    }

    var enabled = false
    var host = UserDefaults.standard.string(forKey: "so101.host") ?? ""
    var port = UserDefaults.standard.string(forKey: "so101.port") ?? "8765"
    private(set) var status = "Entre l’adresse IP du PC et le port affichés par so101_bridge.py."
    private(set) var fault = false

    @ObservationIgnored private var connection: NWConnection?
    @ObservationIgnored private var target = ""
    @ObservationIgnored private var seq = 0
    @ObservationIgnored private var lastSend: TimeInterval = 0
    @ObservationIgnored private var lastReply: TimeInterval = 0
    @ObservationIgnored private var retryAfter: TimeInterval = 0
    @ObservationIgnored private let encoder = JSONEncoder()

    func save() {
        UserDefaults.standard.set(host, forKey: "so101.host")
        UserDefaults.standard.set(port, forKey: "so101.port")
    }

    func send(epoch: Int, home: Bool, scale: Float, hands: [Hand], at now: TimeInterval) {
        guard enabled else { close(); return }
        guard now - lastSend >= 1.0 / 60 else { return }
        lastSend = now
        guard let live = openConnection(at: now) else { return }
        seq += 1
        let packet = Packet(seq: seq, t: now, epoch: epoch, home: home, scale: scale, hands: hands)
        guard let data = try? encoder.encode(packet) else { return }
        live.send(content: data, completion: .contentProcessed { _ in })
        if now - lastReply > 2, case .ready = live.state {
            if fault { fault = false }
            setStatus("Envoi vers \(target) · pas de réponse du PC. Le programme so101_bridge.py est-il lancé ?")
        }
    }

    func close() {
        connection?.cancel()
        connection = nil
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
            setStatus("Entre l’adresse IP du PC et le port affichés par so101_bridge.py.")
            return nil
        }
        let fresh = NWConnection(host: NWEndpoint.Host(name), port: endpointPort, using: .udp)
        self.connection = fresh
        lastReply = now
        fault = false
        setStatus("Connexion à \(wanted)…")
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
                    self.drop("PC injoignable : \(error.localizedDescription).")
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
            setStatus("Réseau local indisponible : \(error.localizedDescription). Vérifie le Wi-Fi et l’autorisation « Réseau local » de Robot Lab.")
        case .failed(let error):
            drop("Connexion impossible : \(error.localizedDescription).")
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
        setStatus(reason + " Nouvel essai…")
    }

    private func handle(_ reply: Reply) {
        lastReply = CACurrentMediaTime()
        var text: String
        switch reply.state {
        case "follow": text = "SO-101 : le bras suit ta main"
        case "wait": text = "SO-101 connecté · en attente de ta main"
        case "home": text = "SO-101 : retour à la pose de départ"
        case "fault": text = "SO-101 : défaut"
        default: text = "SO-101 connecté"
        }
        if !reply.msg.isEmpty { text += " · " + reply.msg }
        fault = !reply.ok
        setStatus(text)
    }
}
