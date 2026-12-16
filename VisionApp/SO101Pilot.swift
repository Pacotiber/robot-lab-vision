import Observation
import QuartzCore
import RealityKit
import SwiftUI
import UIKit

enum SO101WristMode: String {
    case forearm, table, fingers
}

struct SO101PoseFilter {
    private var lastTime: TimeInterval?
    private var position = V3.zero
    private var rotation = simd_quatf()
    private var distance: Float?
    private var angle: Float?
    private var mode: SO101WristMode?

    mutating func apply(_ p: V3, _ q: simd_quatf, gap: Float?, wrist: Float?, wristMode: SO101WristMode,
                        smoothing: HandSmoothing, now: TimeInterval) -> (V3, simd_quatf, Float?, Float?) {
        let dt = lastTime.map { now - $0 } ?? .infinity
        let blend: Float = smoothing == .off || dt <= 0 || dt > 0.15
            ? 1 : Float(-expm1(-dt / smoothing.timeConstant))
        position += blend * (p - position)
        rotation = blend == 1 ? q : simd_slerp(rotation, q, blend)
        if let gap { distance = distance.map { $0 + blend * (gap - $0) } ?? gap }
        else { distance = nil }
        if mode != wristMode { angle = nil; mode = wristMode }
        if let wrist { angle = angle.map { $0 + blend * (wrist - $0) } ?? wrist }
        else { angle = nil }
        lastTime = now
        return (position, rotation, distance, angle)
    }
}

/// Only complete a short, already observed close/open when one fingertip disappears.
struct SO101Grip {
    private var endpoint: Float?
    private var seen = -Double.infinity
    private var waitForGesture = false
    private var baseline: Float?
    private var lastCommand: Float?
    private(set) var closed = false

    mutating func suspend() {
        endpoint = nil
        baseline = nil
        waitForGesture = true
    }

    mutating func lostHand() {
        endpoint = nil
        baseline = nil
    }

    mutating func command(raw: Float?, filtered: Float?, at now: TimeInterval) -> Float? {
        guard let raw, let filtered else { return now - seen <= 0.18 ? endpoint : nil }
        if waitForGesture {
            if baseline == nil { baseline = raw }
            // Never drop a held object simply because Done was tapped with a pinch.
            if let lastCommand, lastCommand < 0.2 {
                guard raw <= 0.2 else { return nil }
            } else {
                guard let baseline, abs(baseline - raw) >= 0.12 else { return nil }
            }
            waitForGesture = false
        }
        seen = now
        if raw <= 0.10 { closed = true }
        if raw >= 0.19 { closed = false }
        if closed { endpoint = 0 }
        else if raw >= 0.94 { endpoint = 1 }
        else { endpoint = nil }
        lastCommand = endpoint ?? filtered
        return lastCommand
    }
}

@MainActor @Observable
final class SO101Pilot {
    enum Drive { case stopped, waitingForOpenHand, following, holding }
    let tracking = AppleHandTracking()
    let link: RealRobotLink
    let picker: BottlePilot

    init() {
        let link = RealRobotLink()
        self.link = link
        picker = BottlePilot(link: link)
    }

    let calibration = SO101CalibrationGuide()
    var display = HandDisplay.predicted
    var wristMode = SO101WristMode(rawValue: UserDefaults.standard.string(forKey: "so101.wristMode") ?? "") ?? .forearm {
        didSet { UserDefaults.standard.set(wristMode.rawValue, forKey: "so101.wristMode") }
    }
    var reverseRoll = UserDefaults.standard.bool(forKey: "so101.reverseRoll") {
        didSet { UserDefaults.standard.set(reverseRoll, forKey: "so101.reverseRoll") }
    }
    private(set) var wristDegrees: Int?
    @ObservationIgnored private var nextReading: TimeInterval = 0
    var settings = HandRenderSettings(smoothing: .off, holdMS: 100, horizonMS: 0)
    @ObservationIgnored var rig: SO101HandRig?
    @ObservationIgnored private var filter = SO101PoseFilter()
    @ObservationIgnored private var trackingGapCount = 0
    @ObservationIgnored private var sceneActive = true
    @ObservationIgnored private var checkHeading = false
    var side = RobotSide(rawValue: UserDefaults.standard.string(forKey: "so101.controlHand") ?? "") ?? .right
    private(set) var isOpen = false
    private(set) var drive = Drive.stopped
    private(set) var connected = false
    private(set) var handVisible = false
    private(set) var tipsVisible = false
    @ObservationIgnored private var frame: simd_float4x4?
    @ObservationIgnored private var epoch = 0
    @ObservationIgnored private var openHand = SO101OpenHand()
    @ObservationIgnored private var activeProfile: SO101Calibration?
    @ObservationIgnored var startOnEntry = false
    private(set) var progress: Double = 0
    private(set) var savedProfile: SO101Calibration?
    private(set) var calibrating = false
    private(set) var useSavedProfile = false
    private(set) var returningHome = false
    @ObservationIgnored private var homeUntil = 0.0
    enum PanelInput: Hashable { case settings, touch, slider }
    @ObservationIgnored private var inputs = Set<PanelInput>()
    @ObservationIgnored private var resumeAfter = 0.0
    @ObservationIgnored private var fingers = SO101Grip()
    private(set) var controlsHeld = false
    private var profileKey: String { "so101.handCalibration.v1.\(side.rawValue)" }

    func enter() {
        frame = nil
        isOpen = true
        UserDefaults.standard.set(side.rawValue, forKey: "so101.controlHand")
        let data = UserDefaults.standard.data(forKey: profileKey)
        let saved = data.flatMap { try? JSONDecoder().decode(SO101Calibration.self, from: $0) }
        savedProfile = saved?.valid == true ? saved : nil
        useSavedProfile = false
        calibrating = false
        pause()
        if startOnEntry && link.hasEndpoint { drive = .waitingForOpenHand }
        startOnEntry = false
        tracking.start(nativeAnchors: display != .timed)
    }

    func leave() {
        pause()
        isOpen = false
        tracking.stop()
        link.close()
        connected = false
        handVisible = false
        tipsVisible = false
        frame = nil
    }

    func pause() {
        drive = .stopped
        resetOpening()
        activeProfile = nil
        inputs.removeAll()
        resumeAfter = 0
        controlsHeld = false
        fingers = SO101Grip()
        checkHeading = false
        trackingGapCount = 0
        filter = SO101PoseFilter()
        homeUntil = 0
        epoch &+= 1
        calibration.cancelCapture()
    }

    func panel(_ input: PanelInput, active: Bool, at now: TimeInterval = CACurrentMediaTime()) {
        guard drive == .following || drive == .holding else { return }
        if active {
            inputs.insert(input)
            guard !controlsHeld else { return }
            controlsHeld = true
            // A new clutch absorbs all hand motion while interacting with the window.
            epoch &+= 1
            fingers.suspend()
            filter = SO101PoseFilter()
        } else if inputs.remove(input) != nil && inputs.isEmpty {
            resumeAfter = now + 0.28
        }
    }

    func beginCalibration() {
        pause()
        calibration.reset()
        calibrating = true
        frame = nil
    }

    func cancelCalibration() {
        calibration.cancelCapture()
        calibrating = false
    }

    func selectProfile(saved: Bool) {
        guard drive == .stopped else { return }
        useSavedProfile = saved && savedProfile != nil
    }

    func arm() {
        guard isOpen, connected, !calibrating, !returningHome else { return }
        pause()
        drive = .waitingForOpenHand
    }

    func returnHome() {
        guard isOpen, connected, !calibrating, !returningHome else { return }
        pause()
        homeUntil = CACurrentMediaTime() + 0.4
        returningHome = true
    }

    func changedSource(from old: HandDisplay) {
        epoch &+= 1
        resetOpening()
        filter = SO101PoseFilter()
        calibration.cancelCapture()
        if (old == .timed) != (display == .timed) { tracking.start(nativeAnchors: display != .timed) }
    }

    private func resetOpening() {
        openHand = SO101OpenHand()
        if progress != 0 { progress = 0 }
    }

    private func holdForTracking() {
        resetOpening()
        guard drive == .following else { return }
        drive = .holding
        fingers.lostHand()
        trackingGapCount += 1
        filter = SO101PoseFilter()
    }

    func setScenePhase(_ phase: ScenePhase) {
        sceneActive = phase == .active
        if phase == .background { pause() }
        else if !sceneActive {
            checkHeading = drive == .following || drive == .holding
            holdForTracking()
            calibration.cancelCapture()
        }
    }

    private func controlFrame() -> simd_float4x4? {
        guard let head = tracking.deviceTransform else { return nil }
        let forward = -V3(head.columns.2.x, 0, head.columns.2.z)
        guard simd_length(forward) > 0.1 else { return nil }
        let x = simd_normalize(forward), z = V3(0, 1, 0)
        return simd_float4x4(columns: (SIMD4(x, 0), SIMD4(simd_cross(z, x), 0), SIMD4(z, 0), head.columns.3))
    }

    func update(at now: TimeInterval) {
        guard isOpen else { return }
        let online = link.responsive(at: now)
        if connected != online { connected = online }
        let homing = now < homeUntil || (online && link.bridgeState == "home")
        if returningHome != homing { returningHome = homing }
        // Once started, never stop by itself: a motor fault, a low-voltage episode or a brief network loss only
        // holds the arm (see holdForTracking below), and it follows again as soon as the bridge answers.
        // A new wearer may face a different way than the person who opened the space.
        // Settle the heading with the open hand, then freeze it for the entire drive.
        if frame == nil || drive == .waitingForOpenHand { frame = controlFrame() }
        if !tracking.running && (drive == .following || drive == .holding) { checkHeading = true }
        let timed = display == .timed ? tracking.timedAnchor(side: side, at: now + Double(settings.horizonMS) / 1000) : nil
        let minimumGap = activeProfile.map { max(0.024, $0.closedGap + 0.22 * ($0.openGap - $0.closedGap)) } ?? 0.024
        let sample = sceneActive && tracking.running && rig?.display == display
            ? rig?.sample(at: now, timed: timed, minimumJawGap: minimumGap) : nil
        if checkHeading, let previous = frame, sample?.predictedPalm != nil, let current = controlFrame() {
            // A headset interruption can replace the world frame. Never blend across reversed axes.
            // A hand-only occlusion or a head turn during control keeps the original mapping.
            if simd_dot(previous.columns.0, current.columns.0) < 0 {
                frame = current
                epoch &+= 1
                filter = SO101PoseFilter()
            }
            checkHeading = false
        }
        let palm = checkHeading ? nil : frame.flatMap { axes in sample?.predictedPalm.map { axes.inverse * $0 } }
        if handVisible != (palm != nil) { handVisible = palm != nil }
        // The finger-priority mode is optional on older bridges.
        let mode = wristMode == .fingers && !link.palmRollControl ? SO101WristMode.table : wristMode
        let wrist: Float? = switch mode {
        case .forearm: sample?.wristBend
        case .table: sample?.handTilt
        case .fingers: nil
        }
        if now >= nextReading {
            let degrees = wrist.map { Int(($0 * 180 / .pi).rounded()) }
            if wristDegrees != degrees { wristDegrees = degrees }
            nextReading = now + 0.1
        }
        let gap = sample?.fingertipDistance
        if tipsVisible != (gap != nil) { tipsVisible = gap != nil }
        if calibrating {
            calibration.observe(forward: palm?.position.x, gap: gap, at: now)
            if let profile = calibration.profile, let data = try? JSONEncoder().encode(profile) {
                UserDefaults.standard.set(data, forKey: profileKey)
                savedProfile = profile
                useSavedProfile = true
                calibrating = false
            }
        }

        var hand = RealRobotLink.Hand(side: side.rawValue, active: false)
        if controlsHeld && inputs.isEmpty && now >= resumeAfter { controlsHeld = false }
        if controlsHeld {
            link.send(epoch: epoch, home: false, profile: nil, hand: hand, trackingGapCount: nil,
                      display: display, smoothing: settings.smoothing, at: now)
            return
        }
        if drive != .stopped, let palm, let orientation = sample?.jawOrientation, let frame, online {
            if drive == .waitingForOpenHand {
                activeProfile = openHand.observe(position: palm.position, rotation: orientation, gap: gap,
                                                 saved: useSavedProfile ? savedProfile : nil, at: now)
                if openHand.progress != progress { progress = openHand.progress }
            }
            if let profile = activeProfile {
                if drive != .following { drive = .following }
                let (position, rotation, filteredGap, angle) = filter.apply(
                    palm.position, simd_quatf(frame).inverse * orientation, gap: gap, wrist: wrist,
                    wristMode: mode, smoothing: settings.smoothing, now: now)
                let grip = fingers.command(raw: gap.map(profile.grip), filtered: filteredGap.map(profile.grip), at: now)
                let p = position, q = rotation.vector, palmQ = simd_quatf(palm).vector
                hand = .init(side: side.rawValue, active: true, p: [p.x, p.y, p.z],
                             q: [q.x, q.y, q.z, q.w], grip: grip, closed: grip == nil ? nil : fingers.closed,
                             wristMode: mode.rawValue, wristAngle: angle,
                             palmQ: [palmQ.x, palmQ.y, palmQ.z, palmQ.w], reverseRoll: reverseRoll)
            }
        } else if drive != .stopped {
            holdForTracking()
        }
        if link.hasEndpoint {
            let gapCount = drive == .following || drive == .holding ? trackingGapCount : nil
            link.send(epoch: epoch, home: now < homeUntil, profile: activeProfile, hand: hand,
                      trackingGapCount: gapCount, display: display, smoothing: settings.smoothing, at: now)
        } else { link.close() }
    }
}

struct SO101Space: View {
    let pilot: SO101Pilot
    @Environment(\.scenePhase) private var phase

    var body: some View {
        ZStack { SO101Skeleton(pilot: pilot, display: pilot.display).id(pilot.display) }
        .task {
            // Control ticks continue even when the virtual skeleton is outside the rendered viewport.
            let clock = ContinuousClock()
            var next = clock.now
            while !Task.isCancelled {
                pilot.update(at: CACurrentMediaTime())
                next += .nanoseconds(16_666_667)
                if next < clock.now { next = clock.now + .nanoseconds(16_666_667) }
                do { try await clock.sleep(until: next) } catch { break }
            }
        }
        .onChange(of: pilot.display) { old, _ in pilot.changedSource(from: old) }
        .onAppear { pilot.enter(); pilot.setScenePhase(phase) }
        .onChange(of: phase) { _, value in pilot.setScenePhase(value) }
        .onDisappear {
            pilot.leave()
            pilot.rig = nil
        }
    }
}

private struct SO101Skeleton: View {
    let pilot: SO101Pilot
    let display: HandDisplay
    @State private var updates: EventSubscription?

    var body: some View {
        RealityView { content in
            let hand = SO101HandRig(side: pilot.side, display: display, content: content)
            pilot.rig = hand
            updates = content.subscribe(to: SceneEvents.Update.self) { _ in
                hand.draw(ready: pilot.tracking.running, settings: pilot.settings, now: CACurrentMediaTime())
            }
        }
        .onDisappear { updates?.cancel(); updates = nil }
    }
}

struct SO101ConnectionView: View {
    let link: RealRobotLink
    @Environment(\.dismiss) private var dismiss
    @State private var address: String
    @State private var port: String

    init(link: RealRobotLink) {
        self.link = link
        _address = State(initialValue: link.host)
        _port = State(initialValue: link.port)
    }

    private var hostname: String { address.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var portNumber: String { port.trimmingCharacters(in: .whitespacesAndNewlines) }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("Robot connection").font(.title.bold())
            Text("Use the address shown on the computer connected to the arm. Both devices need the same local network.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            VStack(alignment: .leading, spacing: 8) {
                Text("Computer address").font(.headline)
                TextField("IP address or hostname", text: $address)
                    .textInputAutocapitalization(.never).autocorrectionDisabled().keyboardType(.URL)
            }
            HStack {
                Text("UDP port").font(.headline)
                Spacer()
                TextField("8765", text: $port).keyboardType(.numberPad).frame(width: 124).accessibilityLabel("UDP port")
            }
            HStack {
                Button("Cancel") { dismiss() }
                Spacer()
                Button("Save connection") {
                    link.setEndpoint(host: hostname, port: portNumber)
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .tint(.blue)
                .disabled(!RealRobotLink.validEndpoint(host: hostname, port: portNumber))
            }
        }
        .textFieldStyle(.roundedBorder)
        .padding(32).frame(width: 510)
    }
}

struct SO101Controls: View {
    @Bindable var pilot: SO101Pilot
    @Environment(\.dismissImmersiveSpace) private var dismiss
    @Environment(\.openWindow) private var openWindow
    @State private var showSettings = false
    @GestureState private var touchingPanel = false
    @State private var settingsPage = PilotSettingsPage.tracking
    @State private var showConnection = false

    var body: some View {
        VStack(spacing: 18) {
            HStack(spacing: 16) {
                if pilot.calibrating {
                    Text("\(pilot.side.label) hand setup").font(.title.bold())
                    Spacer()
                    Text("Step \(pilot.calibration.step.rawValue) of 4").foregroundStyle(.secondary)
                } else if showSettings {
                    Picker("Settings", selection: $settingsPage) {
                        Text("Tracking").tag(PilotSettingsPage.tracking)
                        Text("Hand & robot").tag(PilotSettingsPage.setup)
                    }.pickerStyle(.segmented)
                    Button("Done") { showSettings = false }
                } else {
                    Text("SO-101").font(.title.bold())
                    Text("\(pilot.side.label) hand").foregroundStyle(.secondary)
                    Spacer()
                    if pilot.link.videoURL != nil {
                        Button("Show camera", systemImage: "video") { openWindow(id: SO101CameraWindow.id) }
                            .labelStyle(.iconOnly)
                    }
                    Button("Settings", systemImage: "gearshape") {
                        if pilot.drive == .waitingForOpenHand { pilot.pause() }
                        pilot.panel(.settings, active: true)
                        settingsPage = .tracking
                        showSettings = true
                    }
                        .labelStyle(.iconOnly)
                    Button("Exit") {
                        pilot.pause()
                        Task { await dismiss() }
                    }
                }
            }
            if pilot.calibrating {
                SO101CalibrationSteps(pilot: pilot)
            } else {
                if showSettings {
                    if pilot.controlsHeld {
                        Label("Arm and gripper held. Tap Done to resume.", systemImage: "pause.circle")
                            .font(.callout).foregroundStyle(.secondary)
                    }
                    ScrollView {
                        SO101Settings(pilot: pilot, page: settingsPage, showConnection: $showConnection)
                    }
                    .frame(height: pilot.controlsHeld ? 340 : 380)
                } else {
                    SO101Guidance(pilot: pilot, showConnection: $showConnection)
                    SO101Speed(link: pilot.link) { pilot.panel(.slider, active: $0) }
                }
                controls
            }
        }
        .padding(28).frame(width: 560)
        .simultaneousGesture(SpatialEventGesture().updating($touchingPanel) { events, touching, _ in
            touching = events.contains { $0.phase == .active }
        })
        .onChange(of: touchingPanel) { _, active in pilot.panel(.touch, active: active) }
        .onChange(of: showSettings) { _, visible in pilot.panel(.settings, active: visible) }
        .sheet(isPresented: $showConnection) { SO101ConnectionView(link: pilot.link) }
        .onChange(of: pilot.calibrating) { _, _ in showSettings = false }
    }

    private var controls: some View {
        HStack(spacing: 16) {
            if pilot.drive == .stopped {
                Button {
                    pilot.arm()
                    showSettings = false
                } label: {
                    Label("Start", systemImage: "play.fill").frame(maxWidth: .infinity, minHeight: 40)
                }
                .buttonStyle(.borderedProminent)
                .tint(.blue)
                .disabled(!pilot.connected || !pilot.tracking.running || pilot.returningHome)
                Button("Return home", systemImage: "house") { pilot.returnHome() }
                    .disabled(!pilot.connected || pilot.returningHome)
            } else {
                Button {
                    pilot.pause()
                } label: {
                    Label("Pause", systemImage: "pause.fill")
                        .foregroundStyle(.black).frame(maxWidth: .infinity, minHeight: 40)
                }
                .buttonStyle(.borderedProminent)
                .tint(.orange)
            }
        }.font(.headline)
    }
}

private struct SO101Guidance: View {
    let pilot: SO101Pilot
    @Binding var showConnection: Bool

    var body: some View {
        VStack(spacing: 10) {
            if !pilot.tracking.running {
                prompt("hand.raised", "Hand tracking", pilot.tracking.status)
            } else if pilot.link.fault {
                prompt("exclamationmark.triangle", "Arm on hold", pilot.link.status)
            } else if !pilot.connected {
                prompt("wifi", "Connecting to SO-101", pilot.link.status)
                Button("Edit connection") {
                    pilot.pause()
                    showConnection = true
                }
            } else if pilot.controlsHeld {
                prompt("pause.circle", "Holding position", "Finish adjusting the controls to resume.")
            } else if pilot.returningHome {
                prompt("house", "Returning home", "Wait for the arm to stop before starting again.")
            } else {
                switch pilot.drive {
                case .stopped:
                    if pilot.useSavedProfile {
                        prompt("hand.raised", "Custom setup ready", "Press Start, then open your \(pilot.side.rawValue) hand.")
                    } else {
                        prompt("pause.circle", "Arm paused", "You can pass the headset now. Press Start when you’re ready.")
                    }
                case .waitingForOpenHand:
                    if !pilot.handVisible {
                        prompt("hand.raised", "Show your \(pilot.side.rawValue) hand", "Hold it comfortably in front of you, elbow bent.")
                    } else {
                        prompt("hand.raised.fingers.spread", "Open your \(pilot.side.rawValue) hand", "Look straight ahead. Spread your thumb and index finger and hold still.")
                        ProgressView(value: pilot.progress).frame(width: 190)
                            .accessibilityLabel("Hand ready")
                    }
                case .holding:
                    prompt("hand.raised", "Holding position", "Bring your \(pilot.side.rawValue) hand back into view to continue.")
                case .following:
                    if pilot.link.bridgeState == "hold" || pilot.link.bridgeState == "resuming" {
                        prompt("hand.raised", pilot.link.status, "Keep your hand in view.")
                    } else if pilot.link.tableLimited {
                        prompt("arrow.up", "Table limit", "Lift your hand to move away from the table.")
                    } else if !pilot.tipsVisible {
                        prompt("hand.raised", "Show your fingertips", "The arm follows your hand. Keep both fingertips visible to use the gripper.")
                    } else {
                        prompt("hand.pinch", "Move your hand to steer", "Pinch to grab. Spread your fingers to release.")
                    }
                }
            }
        }
        .multilineTextAlignment(.center)
        .frame(maxWidth: .infinity, minHeight: 165)
    }

    private func prompt(_ symbol: String, _ title: String, _ detail: String) -> some View {
        Group {
            Image(systemName: symbol).font(.system(size: 44, weight: .medium))
                .foregroundStyle(pilot.link.fault ? Color.orange : .cyan)
                .accessibilityHidden(true)
            Text(title).font(.title2.bold())
            Text(detail).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }
}

private enum PilotSettingsPage { case tracking, setup }

private struct SO101Settings: View {
    @Bindable var pilot: SO101Pilot
    let page: PilotSettingsPage
    @Binding var showConnection: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if page == .setup { setup } else { tracking }
        }
        .pickerStyle(.segmented)
        .padding(.vertical, 8)
    }

    private var wristHelp: String {
        if pilot.connected && pilot.link.wristControl == nil { return "Update the SO-101 bridge to enable wrist control." }
        if pilot.connected && pilot.link.wristControl == false { return "Start the bridge without --rotation relative to use these settings." }
        if pilot.wristMode == .fingers {
            return pilot.link.palmRollControl
                ? "Use both wrist axes to align the jaws with your thumb and index finger."
                : "This bridge uses Hand tilt. Update it for Finger line."
        }
        if pilot.handVisible && pilot.wristDegrees == nil && pilot.wristMode == .forearm {
            return "Bring your forearm into view or use Hand tilt. The wrist holds its angle."
        }
        return pilot.wristMode == .forearm
            ? "Match the bend between your forearm and your hand."
            : "Match the angle of your hand above or below horizontal."
    }

    @ViewBuilder private var setup: some View {
        @Bindable var link = pilot.link
        HStack {
            Text("Wrist angle").font(.headline)
            Spacer()
            if let degrees = pilot.wristDegrees {
                Text("Your hand  \(degrees)°").font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
        Picker("Wrist angle", selection: $pilot.wristMode) {
            Text("Wrist bend").tag(SO101WristMode.forearm)
            Text("Hand tilt").tag(SO101WristMode.table)
            if pilot.link.palmRollControl || pilot.wristMode == .fingers {
                Text("Finger line").tag(SO101WristMode.fingers)
            }
        }
        .disabled(pilot.connected && pilot.link.wristControl != true)
        Text(wristHelp).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        if pilot.link.palmRollControl {
            Toggle("Reverse wrist rotation", isOn: $pilot.reverseRoll)
                .disabled(pilot.link.wristControl == false)
        }
        Divider()
        HStack {
            Text("Gripper speed").font(.headline)
            Spacer()
            Text("\(Int(link.gripperSpeed))%").monospacedDigit()
        }
        Slider(value: $link.gripperSpeed, in: 5...100, step: 1)
            .accessibilityLabel("Gripper speed").accessibilityValue("\(Int(link.gripperSpeed)) percent")
            .disabled(pilot.connected && !link.gripperSpeedControl)
        Text(pilot.connected && !link.gripperSpeedControl
             ? "Update the bridge to set gripper speed."
             : "Open and close the jaws independently of arm speed.")
            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        Divider()
        Text("Hand setup").font(.headline)
        if let profile = pilot.savedProfile {
            Picker("Hand setup", selection: Binding(get: { pilot.useSavedProfile },
                                                    set: { pilot.selectProfile(saved: $0) })) {
                Text("Automatic").tag(false)
                Text("Saved for \(pilot.side.rawValue) hand").tag(true)
            }
            .disabled(pilot.drive != .stopped)
            if pilot.useSavedProfile {
                Text(String(format: "Reach %.1f cm · fingertip gap %.1f–%.1f cm",
                            profile.reach * 100, profile.closedGap * 100, profile.openGap * 100))
                    .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
        if pilot.drive == .stopped {
            Text("Automatic setup adapts to your grip each time you start. Calibrate for a custom reach.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Button("Calibrate hand", systemImage: "hand.raised") { pilot.beginCalibration() }
        } else {
            Text("Pause to change hand setup or connection.").font(.callout).foregroundStyle(.secondary)
        }
        Divider()
        Button("Edit connection", systemImage: "wifi") { showConnection = true }
            .disabled(pilot.drive != .stopped)
        Text(pilot.link.status).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        if pilot.link.videoURL == nil {
            Text("Start the bridge with --camera to view RealSense video.").font(.callout).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder private var tracking: some View {
        Text("Tracking mode").font(.headline)
        Picker("Tracking mode", selection: $pilot.display) {
            ForEach(HandDisplay.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }
        if pilot.display == .overlay {
            Text("Orange controls the arm. Cyan shows continuous tracking.").font(.callout).foregroundStyle(.secondary)
        }
        if pilot.display == .timed {
            Text("ARKit prediction horizon").font(.headline)
            Picker("Horizon", selection: $pilot.settings.horizonMS) {
                ForEach([0, 10, 20], id: \.self) { Text("+\($0) ms").tag($0) }
            }
        }
        Text("Command smoothing").font(.headline)
        Picker("Smoothing", selection: $pilot.settings.smoothing) {
            ForEach(HandSmoothing.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }
        Text("Keep lost joints visible").font(.headline)
        Picker("Skeleton hold time", selection: $pilot.settings.holdMS) {
            ForEach([0, 50, 100], id: \.self) { Text("\($0) ms").tag($0) }
        }
    }
}

private struct SO101CalibrationSteps: View {
    let pilot: SO101Pilot
    private var guide: SO101CalibrationGuide { pilot.calibration }

    var body: some View {
        VStack(spacing: 14) {
            ProgressView(value: Double(guide.step.rawValue), total: 4).frame(width: 200)
            Text(guide.step.title).font(.title2.bold())
            Text(guide.step.instruction).fixedSize(horizontal: false, vertical: true)
            Text(guide.feedback.isEmpty ? "Select Measure. You’ll have two seconds to get ready." : guide.feedback)
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 16) {
                Button("Cancel") { pilot.cancelCalibration() }
                Button("Measure") { guide.begin(at: CACurrentMediaTime()) }
                    .buttonStyle(.borderedProminent).tint(.blue).disabled(guide.recording || !pilot.tracking.running)
            }
        }.multilineTextAlignment(.center)
    }
}

/// Raw video of the RealSense next to the arm (so101_bridge.py started with the camera), in its own window so it
/// can be placed beside the real arm.
struct SO101CameraWindow: View {
    static let id = "so101-camera"
    let link: RealRobotLink
    @State private var stream = MJPEGStream()

    var body: some View {
        VStack(spacing: 10) {
            if let image = stream.image {
                Image(uiImage: image).resizable().aspectRatio(contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
            } else {
                ContentUnavailableView {
                    Label("RealSense camera", systemImage: "video.slash")
                } description: {
                    Text(link.videoURL == nil
                         ? "Start so101_bridge.py with the camera (answer “o” to its question, or add --camera), then open the physical SO-101 space."
                         : stream.status)
                }
            }
            HStack {
                Text(link.videoURL == nil ? "No camera" : stream.status)
                Spacer()
                if stream.fps > 0 { Text(String(format: "%.0f fps", stream.fps)).monospacedDigit() }
            }
            .font(.caption).foregroundStyle(.secondary)
        }
        .padding(18)
        .task(id: link.videoURL) {
            if let url = link.videoURL { stream.start(url) } else { stream.stop() }
        }
        .onDisappear { stream.stop() }
    }
}

private struct SO101Speed: View {
    @Bindable var link: RealRobotLink
    let editing: (Bool) -> Void
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Arm speed")
                Spacer()
                if let ceiling = link.ceiling {
                    Text("\(Int((ceiling * link.speed / 100).rounded())) °/s").foregroundStyle(.secondary)
                }
                Text("\(Int(link.speed))%").monospacedDigit()
            }
            if let reason = ["load": "Motor load", "voltage": "Supply voltage", "recovery": "Motor recovery"][link.speedReason] {
                Text("Speed limited · " + reason).font(.callout).foregroundStyle(.orange)
            }
            Slider(value: $link.speed, in: 5...100, step: 1, onEditingChanged: editing)
                .accessibilityLabel("SO-101 speed").accessibilityValue("\(Int(link.speed)) percent")
        }
    }
}
