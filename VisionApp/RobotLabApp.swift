import SwiftUI
import RealityKit

private enum LabSpace: String {
    case real = "so101-real"
    case pick = "so101-pick"
    case workshop = "robot-workshop"
    case handTest = "hand-tracking-test"
}

@main
struct RobotLabApp: App {
    @State private var model = RobotLabModel()
    @State private var pilot = SO101Pilot()
    @State private var handTest = HandTrackingTest()
    var body: some SwiftUI.Scene {
        WindowGroup(id: "launcher") {
            if pilot.picker.isOpen {
                BottleControls(pilot: pilot.picker)
            } else if pilot.isOpen {
                SO101Controls(pilot: pilot)
            } else if handTest.isOpen {
                HandTrackingTestControls(test: handTest)
            } else {
                LauncherView(model: model, handTest: handTest, pilot: pilot)
            }
        }
        .defaultSize(width: 680, height: 620)
        .windowResizability(.contentSize)

        WindowGroup(id: SO101CameraWindow.id) { SO101CameraWindow(link: pilot.link) }
        .defaultSize(width: 680, height: 560)

        ImmersiveSpace(id: LabSpace.real.rawValue) { SO101Space(pilot: pilot).upperLimbVisibility(.hidden) }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)

        ImmersiveSpace(id: LabSpace.pick.rawValue) {
            BottleSpace(pilot: pilot.picker).upperLimbVisibility(.visible)
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)

        ImmersiveSpace(id: LabSpace.workshop.rawValue) {
            RobotImmersiveView(model: model)
                .upperLimbVisibility(.hidden)
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)

        ImmersiveSpace(id: LabSpace.handTest.rawValue) {
            HandTrackingTestSpace(test: handTest)
                .upperLimbVisibility(.hidden)
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)
    }
}

struct LauncherView: View {
    @Bindable var model: RobotLabModel
    let handTest: HandTrackingTest
    @Bindable var pilot: SO101Pilot
    @State private var showGames = false
    @State private var semiAuto = false
    @State private var showConnection = false
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.openImmersiveSpace) private var openImmersiveSpace
    @Environment(\.dismissWindow) private var dismissWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 24) {
            if showGames {
                HStack {
                    Button("Back", systemImage: "chevron.left") { showGames = false }
                    Text("3D simulation").font(.title.bold())
                }
                GamePicker(model: model)
                Text(model.game.instruction).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Button { open(.workshop) } label: {
                    Label("Start simulation", systemImage: "cube.transparent").frame(maxWidth: .infinity)
                }.buttonStyle(.borderedProminent).tint(.blue)
            } else {
                HStack {
                    Text("Robot Lab").font(.largeTitle.bold())
                    Spacer()
                    if pilot.link.hasEndpoint {
                        Button("Connection", systemImage: "wifi") { showConnection = true }
                    }
                }
                Picker("SO-101 control", selection: $semiAuto) {
                    Text("Manual").tag(false)
                    Text("Semi-auto").tag(true)
                }.pickerStyle(.segmented)
                if semiAuto {
                    Label("Pick a 500 mL bottle", systemImage: "waterbottle")
                        .font(.title2.bold())
                } else {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Which hand will you use?").font(.headline)
                        Picker("Control hand", selection: $pilot.side) {
                            ForEach(RobotSide.allCases) { Text($0.label).tag($0) }
                        }.pickerStyle(.segmented)
                    }
                }
                VStack(spacing: 12) {
                    Button {
                        if pilot.link.hasEndpoint { open(semiAuto ? .pick : .real) } else { showConnection = true }
                    } label: {
                        Label(pilot.link.hasEndpoint ? (semiAuto ? "Set up pickup" : "Start SO-101") : "Connect SO-101",
                              systemImage: pilot.link.hasEndpoint ? (semiAuto ? "scope" : "hand.raised.fill") : "wifi")
                            .font(.headline).frame(maxWidth: .infinity, minHeight: 44)
                    }
                    .buttonStyle(.borderedProminent).tint(.blue)
                    Text(pilot.link.hasEndpoint
                         ? (semiAuto ? "Align the arm, then look at the bottle and pinch to pick it up."
                                     : "Open your hand to start moving the arm. Pinch to grab.")
                         : "Set up the robot connection once on this headset.")
                        .font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
                }
                HStack(spacing: 16) {
                    Button { showGames = true } label: {
                        Label("3D simulation", systemImage: "cube.transparent").frame(maxWidth: .infinity)
                    }
                    Button { open(.handTest) } label: {
                        Label("Hand tracking", systemImage: "hand.raised").frame(maxWidth: .infinity)
                    }
                }
            }
            if let error = model.error { Text(error).font(.callout).foregroundStyle(.red) }
        }
        .disabled(model.transitioning || model.immersed)
        .padding(32).frame(width: showGames ? 660 : 560)
        .sheet(isPresented: $showConnection) { SO101ConnectionView(link: pilot.link) }
        .task(id: scenePhase) {
            if scenePhase == .active, handTest.openOnLaunch {
                handTest.openOnLaunch = false
                open(.handTest)
            }
        }
    }

    private func open(_ space: LabSpace) {
        model.transitioning = true
        model.error = nil
        pilot.startOnEntry = space == .real
        Task { @MainActor in
            defer { model.transitioning = false }
            switch await openImmersiveSpace(id: space.rawValue) {
            case .opened:
                if space == .workshop {
                    model.immersed = true
                    dismissWindow(id: "launcher")
                }
            case .userCancelled: pilot.startOnEntry = false
            case .error:
                pilot.startOnEntry = false
                model.error = "Close other immersive spaces and try again."
            @unknown default:
                pilot.startOnEntry = false
                model.error = "The immersive space is unavailable."
            }
        }
    }
}

struct GamePicker: View {
    @Bindable var model: RobotLabModel
    var body: some View {
        LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 16), count: 4), spacing: 16) {
            ForEach(RobotGame.allCases) { game in
                Button { model.selectGame(game) } label: {
                    VStack(spacing: 7) {
                        Image(systemName: game.symbol).font(.title3)
                        Text(game.title).font(.caption)
                    }.frame(maxWidth: .infinity, minHeight: 55)
                }
                .tint(model.game == game ? .blue : nil)
                .buttonStyle(.bordered)
                .accessibilityAddTraits(model.game == game ? .isSelected : [])
            }
        }
    }
}

struct WorkshopControls: View {
    @Bindable var model: RobotLabModel
    @Environment(\.dismissImmersiveSpace) private var dismissImmersiveSpace
    @State private var showManual = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Robot Lab").font(.title2.bold())
                Spacer()
                Text(model.score).font(.title2.monospacedDigit().bold()).foregroundStyle(model.finished ? .green : .cyan)
                if let remaining = model.remaining { Text("\(remaining) s").font(.headline.monospacedDigit()).foregroundStyle(.secondary) }
            }
            GamePicker(model: model)
            Text(model.game.instruction).font(.callout).fixedSize(horizontal: false, vertical: true)
            if !model.detail.isEmpty { Text(model.detail).font(.caption.monospacedDigit()).foregroundStyle(.secondary) }
            HStack(spacing: 16) {
                handIndicator("Left", active: model.leftTracked, color: .cyan)
                handIndicator("Right", active: model.rightTracked, color: .orange)
                Spacer()
                if !model.manualMode && !model.leftTracked && !model.rightTracked { Text("Bring your hands into view").font(.caption) }
            }
            Text(model.controlStatus).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let error = model.error { Text(error).foregroundStyle(.red).font(.caption) }
            HStack {
                Button(model.paused ? "Resume" : "Pause", systemImage: model.paused ? "play.fill" : "pause.fill") {
                    model.recalibrate(); model.paused.toggle()
                }
                Button("Recenter", systemImage: "hand.raised") { model.recalibrate() }
                    .help("Hold the robot in place and choose a new resting position for your hands.")
                Button("Home", systemImage: "house") { model.returnToStart() }
                    .help("Release the pieces and return both arms to their starting positions.")
                    .disabled(model.returningHome || !model.sceneReady)
                Button("Play again", systemImage: "arrow.counterclockwise") { model.selectGame(model.game) }
                Button("Exit", systemImage: "xmark") { Task { await dismissImmersiveSpace() } }
            }.font(.callout)
            DisclosureGroup("Settings", isExpanded: $showManual) {
                VStack(spacing: 12) {
                    HStack {
                        Text("Motion scale").font(.caption)
                        Slider(value: $model.sensitivity, in: 0.5...1.5).onChange(of: model.sensitivity) { model.recalibrate() }
                        Text(String(format: "× %.1f", model.sensitivity)).font(.caption.monospacedDigit())
                    }
                    Button("Move workshop in front of me") { model.recenter() }
                    Toggle("Manual controls", isOn: $model.manualMode).onChange(of: model.manualMode) { model.recalibrate() }
                    if model.manualMode {
                        Picker("Arm", selection: $model.manualSide) {
                            ForEach(RobotSide.allCases) { side in Text(side.label).tag(side) }
                        }.pickerStyle(.segmented)
                        ManualControls(control: model.manualControls[model.manualSide]!)
                    }
                }.padding(.top, 10)
            }.font(.callout)
        }
        .padding(24).frame(width: 630)
        .glassBackgroundEffect()
    }
    private func handIndicator(_ label: String, active: Bool, color: Color) -> some View {
        HStack(spacing: 6) { Circle().fill(active ? color : .gray).frame(width: 8, height: 8); Text(label).font(.caption) }
    }
}

struct ManualControls: View {
    @Bindable var control: ManualArmControl
    var body: some View {
        VStack(spacing: 5) {
            row("Forward / back", value: $control.x, range: -0.16...0.33)
            row("Left / right", value: $control.y, range: -0.31...0.31)
            row("Height", value: $control.z, range: 0.275...0.65)
            row("Yaw", value: $control.yaw, range: -1.5...1.5)
            row("Pitch", value: $control.pitch, range: -0.9...0.9)
            row("Roll", value: $control.roll, range: -0.9...0.9)
            row("Gripper opening", value: $control.opening, range: 0...0.04)
        }
    }
    private func row(_ name: String, value: Binding<Float>, range: ClosedRange<Float>) -> some View {
        HStack { Text(name).font(.caption).frame(width: 100, alignment: .leading); Slider(value: value, in: range) }
    }
}

struct RobotImmersiveView: View {
    @Bindable var model: RobotLabModel
    @Environment(\.openWindow) private var openWindow
    @Environment(\.scenePhase) private var scenePhase
    @State private var subscription: EventSubscription?

    var body: some View {
        RealityView { content, attachments in
            // Keep the exit/settings panel available even if a bundled model cannot be loaded.
            model.panelAnchor.position = [0, 1.6, -1.15]
            content.add(model.panelAnchor)
            if let panel = attachments.entity(for: "controls") { model.panelAnchor.addChild(panel) }
            do {
                try model.prepare()
                content.add(model.stage)
                subscription = content.subscribe(to: SceneEvents.Update.self) { event in
                    model.update(dt: Float(event.deltaTime))
                }
            } catch { model.error = "Couldn’t load the robot model (\((error as NSError).code))." }
        } attachments: {
            Attachment(id: "controls") { WorkshopControls(model: model) }
        }
        .onAppear {
            model.immersed = true
            model.tracking.start(nativeAnchors: false)
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { model.paused = true; model.recalibrate() }
        }
        .onDisappear {
            subscription?.cancel(); subscription = nil
            model.leave()
            openWindow(id: "launcher")
        }
    }
}
