import Foundation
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

    private struct Reference {
        let handPosition: V3
        let handOrientation: simd_quatf
        let tool: ToolPose
    }

    var controlStatus: String {
        if returningHome { return "Returning the arms to their starting positions…" }
        if paused { return "Paused. Reposition your hands, then select Resume." }
        if manualMode { return "Manual controls" }
        if awaitingOpen.count == RobotSide.allCases.count { return "Open one hand to resume control." }
        if leftTracked || rightTracked {
            return "Hand tracking · \(leftTracked && rightTracked ? "2 hands" : "1 hand")"
        }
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
        } catch { self.error = "Couldn’t start the game (\((error as NSError).code))." }
    }

    func recalibrate() {
        references.removeAll()
        for robot in robots.values { robot.command = robot.pose }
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
        recalibrate()
        immersed = false; transitioning = false; leftTracked = false; rightTracked = false
        needsPlacement = true
    }
}
