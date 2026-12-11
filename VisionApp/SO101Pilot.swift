import Observation
import QuartzCore
import RealityKit
import SwiftUI
import UIKit

struct SO101PoseFilter {
    private var lastTime: TimeInterval?
    private var position = V3.zero
    private var rotation = simd_quatf()
    private var distance: Float?

    mutating func apply(_ p: V3, _ q: simd_quatf, gap: Float?, smoothing: HandSmoothing,
                        now: TimeInterval) -> (V3, simd_quatf, Float?) {
        let dt = lastTime.map { now - $0 } ?? .infinity
        let blend: Float = smoothing == .off || dt <= 0 || dt > 0.15
            ? 1 : Float(-expm1(-dt / smoothing.timeConstant))
        position += blend * (p - position)
        rotation = blend == 1 ? q : simd_slerp(rotation, q, blend)
        if let gap { distance = distance.map { $0 + blend * (gap - $0) } ?? gap }
        else { distance = nil }
        lastTime = now
        return (position, rotation, distance)
    }
}

@MainActor @Observable
final class SO101Pilot {
    enum Drive { case stopped, waitingForOpenHand, following, holding }
    let tracking = AppleHandTracking()
    let link = RealRobotLink()
    let calibration = SO101CalibrationGuide()
    var display = HandDisplay.predicted
    var settings = HandRenderSettings(smoothing: .off, holdMS: 100, horizonMS: 0)
    @ObservationIgnored var rig: SO101HandRig?
    @ObservationIgnored private var filter = SO101PoseFilter()
    @ObservationIgnored private var trackingGapCount = 0
    @ObservationIgnored private var sceneActive = true
    var side = RobotSide(rawValue: UserDefaults.standard.string(forKey: "so101.controlHand") ?? "") ?? .right
    private(set) var isOpen = false
    private(set) var drive = Drive.stopped
    private(set) var connected = false
    private(set) var handVisible = false
    private(set) var tipsVisible = false
    @ObservationIgnored private var frame: simd_float4x4?
    @ObservationIgnored private var epoch = 0
    @ObservationIgnored private var openSince: TimeInterval?
    @ObservationIgnored private var homeUntil = 0.0
    @ObservationIgnored private var closed = false
    private var profileKey: String { "so101.handCalibration.v1.\(side.rawValue)" }

    func enter() {
        frame = nil
        isOpen = true
        UserDefaults.standard.set(side.rawValue, forKey: "so101.controlHand")
        let data = UserDefaults.standard.data(forKey: profileKey)
        calibration.load(data.flatMap { try? JSONDecoder().decode(SO101Calibration.self, from: $0) })
        pause()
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
        openSince = nil
        trackingGapCount = 0
        filter = SO101PoseFilter()
        homeUntil = 0
        epoch &+= 1
        calibration.cancelCapture()
    }

    func recalibrate() {
        pause()
        UserDefaults.standard.removeObject(forKey: profileKey)
        calibration.load(nil)
        frame = nil
    }

    func arm() {
        guard isOpen, connected, calibration.profile != nil else { return }
        pause()
        drive = .waitingForOpenHand
    }

    func returnHome() {
        guard connected, calibration.profile != nil else { return }
        pause()
        homeUntil = CACurrentMediaTime() + 0.4
    }

    func changedSource(from old: HandDisplay) {
        epoch &+= 1
        filter = SO101PoseFilter()
        calibration.cancelCapture()
        if (old == .timed) != (display == .timed) { tracking.start(nativeAnchors: display != .timed) }
    }

    private func holdForTracking() {
        openSince = nil
        guard drive == .following else { return }
        drive = .holding
        trackingGapCount += 1
        filter = SO101PoseFilter()
    }

    func setScenePhase(_ phase: ScenePhase) {
        sceneActive = phase == .active
        if phase == .background { pause() }
        else if !sceneActive {
            holdForTracking()
            calibration.cancelCapture()
        }
    }

    func update(at now: TimeInterval) {
        guard isOpen else { return }
        let online = link.responsive(at: now)
        if connected != online { connected = online }
        // Once started, never stop by itself: a motor fault, a low-voltage episode or a brief network loss only
        // holds the arm (see holdForTracking below), and it follows again as soon as the bridge answers.
        if frame == nil, let head = tracking.deviceTransform {
            let forward = -V3(head.columns.2.x, 0, head.columns.2.z)
            if simd_length(forward) > 0.1 {
                let x = simd_normalize(forward), z = V3(0, 1, 0)
                frame = simd_float4x4(columns: (SIMD4(x, 0), SIMD4(simd_cross(z, x), 0), SIMD4(z, 0), head.columns.3))
            }
        }
        let timed = display == .timed ? tracking.timedAnchor(side: side, at: now + Double(settings.horizonMS) / 1000) : nil
        let sample = sceneActive && tracking.running && rig?.display == display
            ? rig?.sample(at: now, timed: timed, minimumJawGap: calibration.profile.map { max(0.018, $0.closedGap + 0.1 * ($0.openGap - $0.closedGap)) } ?? 0.018) : nil
        let palm = frame.flatMap { axes in sample?.predictedPalm.map { axes.inverse * $0 } }
        if handVisible != (palm != nil) { handVisible = palm != nil }
        let gap = sample?.fingertipDistance
        if tipsVisible != (gap != nil) { tipsVisible = gap != nil }
        let measuring = calibration.recording
        calibration.observe(forward: palm?.position.x, gap: gap, at: now)
        if measuring, !calibration.recording, let profile = calibration.profile,
           let data = try? JSONEncoder().encode(profile) {
            UserDefaults.standard.set(data, forKey: profileKey)
        }

        var hand = RealRobotLink.Hand(side: side.rawValue, active: false)
        if let profile = calibration.profile, let palm, let orientation = sample?.jawOrientation, let frame, online {
            let (position, rotation, filteredGap) = filter.apply(palm.position, simd_quatf(frame).inverse * orientation,
                                                                 gap: gap, smoothing: settings.smoothing, now: now)
            let grip = filteredGap.map(profile.grip)
            if drive == .holding {
                drive = .following
            } else if drive == .waitingForOpenHand {
                if let grip, grip >= 0.7 {
                    if openSince == nil { openSince = now }
                    if let openSince, now - openSince >= 0.3 { drive = .following }
                } else { openSince = nil }
            }
            if drive == .following {
                let p = position, q = rotation.vector
                if let grip {
                    if grip <= 0.10 { closed = true }
                    if grip >= 0.20 { closed = false }
                }
                hand = .init(side: side.rawValue, active: true, p: [p.x, p.y, p.z],
                             q: [q.x, q.y, q.z, q.w], grip: grip, closed: grip == nil ? nil : closed)
            }
        } else {
            holdForTracking()
        }
        if link.hasEndpoint {
            let gapCount = drive == .following || drive == .holding ? trackingGapCount : nil
            link.send(epoch: epoch, home: now < homeUntil, profile: calibration.profile, hand: hand,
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

struct SO101Address: View {
    @Bindable var link: RealRobotLink
    var body: some View {
        HStack {
            TextField("Bridge IP address", text: $link.host)
                .textInputAutocapitalization(.never).autocorrectionDisabled()
            TextField("UDP port", text: $link.port).frame(width: 94)
        }
        .textFieldStyle(.roundedBorder)
        .onChange(of: link.host) { link.save() }
        .onChange(of: link.port) { link.save() }
    }
}

struct SO101Controls: View {
    @Bindable var pilot: SO101Pilot
    @State private var showTracking = false
    @Environment(\.dismissImmersiveSpace) private var dismiss
    @Environment(\.openWindow) private var openWindow
    var body: some View {
        ScrollView {
        VStack(alignment: .leading, spacing: 15) {
            HStack {
                Text("Physical SO-101").font(.title.bold())
                Spacer()
                Button("Exit") {
                    pilot.pause()
                    Task { await dismiss() }
                }
            }
            Label("\(pilot.side.label) hand · \(pilot.display == .overlay ? ".predicted" : pilot.display.rawValue)", systemImage: "hand.raised")
            Text(pilot.handVisible ? (pilot.tipsVisible ? "Hand and fingertips tracked" : "Hand tracked · fingertips hidden") : "Waiting for your hand")
                .font(.callout).foregroundStyle(.secondary)
            if let profile = pilot.calibration.profile {
                Text(String(format: "Reach %.1f cm · fingertip gap %.1f–%.1f cm",
                            profile.reach * 100, profile.closedGap * 100, profile.openGap * 100))
                    .font(.callout.monospacedDigit())
                switch pilot.drive {
                case .stopped: Text("Return your hand to its resting position before starting.")
                case .waitingForOpenHand: Text("Spread your thumb and index finger to take control.")
                case .following: Text("The arm is following your hand.").foregroundStyle(.green)
                case .holding: Text("Holding position. Tracking resumes as soon as your hand returns.")
                }
                HStack {
                    if pilot.drive == .stopped {
                        Button("Start", systemImage: "play.fill") { pilot.arm() }
                            .buttonStyle(.borderedProminent).disabled(!pilot.connected || !pilot.handVisible)
                    } else {
                        Button("Pause", systemImage: "pause.fill") { pilot.pause() }.buttonStyle(.borderedProminent)
                    }
                    Button("Return arm home") { pilot.returnHome() }.disabled(!pilot.connected)
                    Button("Recalibrate") { pilot.recalibrate() }
                }
            } else {
                Text("Calibration · \(pilot.calibration.step.rawValue)/4").font(.headline)
                Text(pilot.calibration.step.instruction).font(.title3)
                Text(pilot.calibration.feedback.isEmpty
                     ? "Select Measure. You’ll have two seconds to get into position."
                     : pilot.calibration.feedback).foregroundStyle(.secondary)
                Button("Measure") { pilot.calibration.begin(at: CACurrentMediaTime()) }
                    .buttonStyle(.borderedProminent).disabled(pilot.calibration.recording || !pilot.tracking.running)
            }
            if !pilot.tracking.running { Text(pilot.tracking.status).font(.callout) }
            SO101Speed(link: pilot.link)
            HStack {
                Button("Show camera", systemImage: "video") { openWindow(id: SO101CameraWindow.id) }
                Text(pilot.link.videoURL == nil ? "No camera announced by the bridge" : "RealSense video available")
                    .font(.callout).foregroundStyle(.secondary)
            }
            DisclosureGroup("Tracking settings", isExpanded: $showTracking) {
                VStack(alignment: .leading, spacing: 10) {
                    Picker("Tracking mode", selection: $pilot.display) {
                        ForEach(HandDisplay.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }
                    if pilot.display == .overlay {
                        Text("Orange (.predicted) controls the arm. Cyan (.continuous) shows the comparison.").font(.caption)
                    }
                    if pilot.display == .timed {
                        Text("ARKit prediction horizon")
                        Picker("Horizon", selection: $pilot.settings.horizonMS) {
                            ForEach([0, 10, 20], id: \.self) { Text("+\($0) ms").tag($0) }
                        }
                    }
                    Text("Command smoothing")
                    Picker("Smoothing", selection: $pilot.settings.smoothing) {
                        ForEach(HandSmoothing.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }
                    Text("Keep lost joints visible")
                    Picker("Skeleton hold time", selection: $pilot.settings.holdMS) {
                        ForEach([0, 50, 100], id: \.self) { Text("\($0) ms").tag($0) }
                    }
                }.pickerStyle(.segmented).padding(.top, 8)
            }
            SO101Address(link: pilot.link).disabled(pilot.drive != .stopped)
            Text(pilot.link.status).font(.callout).foregroundStyle(pilot.link.fault ? Color.red : Color.secondary)
        }
        .padding(28)
        }.frame(width: 590, height: showTracking ? 650 : 500)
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
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Arm speed")
                Spacer()
                if let ceiling = link.ceiling {
                    Text("\(Int((ceiling * link.speed / 100).rounded())) °/s").foregroundStyle(.secondary)
                }
                Text("\(Int(link.speed)) %").monospacedDigit()
            }
            Slider(value: $link.speed, in: 5...100, step: 1)
                .accessibilityLabel("SO-101 speed").accessibilityValue("\(Int(link.speed)) percent")
        }
    }
}
