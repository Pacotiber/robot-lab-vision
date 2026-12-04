import SwiftUI
import RealityKit

@main
struct RobotLabApp: App {
    @State private var model = RobotLabModel()
    var body: some SwiftUI.Scene {
        WindowGroup(id: "launcher") {
            LauncherView(model: model)
        }
        .defaultSize(width: 680, height: 620)
        .windowResizability(.contentSize)

        ImmersiveSpace(id: "robot-workshop") {
            RobotImmersiveView(model: model)
                .upperLimbVisibility(.hidden)
        }
        .immersionStyle(selection: .constant(.mixed), in: .mixed)
    }
}

struct LauncherView: View {
    @Bindable var model: RobotLabModel
    @Environment(\.openImmersiveSpace) private var openImmersiveSpace
    @Environment(\.dismissWindow) private var dismissWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 24) {
            HStack(spacing: 18) {
                Image(systemName: "cube.transparent").font(.system(size: 52, weight: .light)).foregroundStyle(.cyan)
                VStack(alignment: .leading, spacing: 6) {
                    Text("Robot Lab").font(.largeTitle.bold())
                    Text("Deux bras. Tes gestes. Sept jeux.").font(.title3).foregroundStyle(.secondary)
                }
            }
            Text("Déplace tes mains pour guider les pinces, tourne les poignets pour les orienter et rapproche pouce et index pour saisir les objets.")
                .fixedSize(horizontal: false, vertical: true)
            GamePicker(model: model)
            Text(model.game.instruction).foregroundStyle(.secondary).frame(minHeight: 45, alignment: .leading)
            RealRobotSettings(link: model.link)
            Label(model.link.enabled
                  ? "Les positions de tes mains sont envoyées au PC indiqué, sur le réseau local."
                  : "Tout fonctionne directement dans le casque, même hors ligne.",
                  systemImage: model.link.enabled ? "antenna.radiowaves.left.and.right" : "checkmark.circle")
                .font(.callout).foregroundStyle(.secondary)
            if let error = model.error { Text(error).foregroundStyle(.red).font(.callout) }
            Button {
                model.transitioning = true
                model.error = nil
                Task { @MainActor in
                    switch await openImmersiveSpace(id: "robot-workshop") {
                    case .opened:
                        model.immersed = true
                        dismissWindow(id: "launcher")
                    case .userCancelled: break
                    case .error: model.error = "L’atelier n’a pas pu s’ouvrir. Ferme les autres espaces immersifs, puis réessaie."
                    @unknown default: model.error = "L’atelier n’est pas disponible pour le moment."
                    }
                    model.transitioning = false
                }
            } label: {
                Label(model.transitioning ? "Ouverture…" : "Ouvrir l’atelier", systemImage: "vision.pro")
                    .font(.headline).frame(maxWidth: .infinity).padding(.vertical, 8)
            }
            .buttonStyle(.borderedProminent).tint(.cyan)
            .disabled(model.transitioning || model.immersed)
        }
        .padding(36).frame(width: 680)
    }
}

struct GamePicker: View {
    @Bindable var model: RobotLabModel
    var body: some View {
        LazyVGrid(columns: Array(repeating: GridItem(.flexible()), count: 4), spacing: 10) {
            ForEach(RobotGame.allCases) { game in
                Button { model.selectGame(game) } label: {
                    VStack(spacing: 7) {
                        Image(systemName: game.symbol).font(.title3)
                        Text(game.title).font(.caption)
                    }.frame(maxWidth: .infinity, minHeight: 55)
                }
                .tint(model.game == game ? .cyan : .white)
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
                handIndicator("Gauche", active: model.leftTracked, color: .cyan)
                handIndicator("Droite", active: model.rightTracked, color: .orange)
                Spacer()
                if !model.manualMode && !model.leftTracked && !model.rightTracked { Text("Présente tes mains").font(.caption) }
            }
            Text(model.controlStatus).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if model.link.enabled {
                Label(model.link.status, systemImage: "antenna.radiowaves.left.and.right")
                    .font(.caption).foregroundStyle(model.link.fault ? Color.red : Color.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let error = model.error { Text(error).foregroundStyle(.red).font(.caption) }
            HStack {
                Button(model.paused ? "Reprendre" : "Pause", systemImage: model.paused ? "play.fill" : "pause.fill") {
                    model.recalibrate(); model.paused.toggle()
                }
                Button("Recaler", systemImage: "hand.raised") { model.recalibrate() }
                    .help("Garde la pose actuelle du robot et prends une nouvelle position confortable des mains.")
                Button("Départ", systemImage: "house") { model.returnToStart() }
                    .help("Relâche les pièces et ramène les deux bras à leur position de départ.")
                    .disabled(model.returningHome || !model.sceneReady)
                Button("Rejouer", systemImage: "arrow.counterclockwise") { model.selectGame(model.game) }
                Button("Quitter", systemImage: "xmark") { Task { await dismissImmersiveSpace() } }
            }.font(.callout)
            DisclosureGroup("Réglages", isExpanded: $showManual) {
                VStack(spacing: 12) {
                    HStack {
                        Text("Amplitude").font(.caption)
                        Slider(value: $model.sensitivity, in: 0.5...1.5).onChange(of: model.sensitivity) { model.recalibrate() }
                        Text(String(format: "× %.1f", model.sensitivity)).font(.caption.monospacedDigit())
                    }
                    Button("Replacer l’atelier devant moi") { model.recenter() }
                    RealRobotSettings(link: model.link)
                    Toggle("Masquer les bras virtuels", isOn: $model.hideVirtual).onChange(of: model.hideVirtual) { model.applyVisibility() }
                    Toggle("Commandes manuelles", isOn: $model.manualMode).onChange(of: model.manualMode) { model.recalibrate() }
                    if model.manualMode {
                        Picker("Bras", selection: $model.manualSide) {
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

/// Switch and address of the PC that drives a real SO-101 (see so101/so101_bridge.py).
struct RealRobotSettings: View {
    @Bindable var link: RealRobotLink
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Toggle("Piloter un SO-101 réel", isOn: $link.enabled)
            if link.enabled {
                HStack {
                    TextField("Adresse IP du PC", text: $link.host)
                        .textFieldStyle(.roundedBorder)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                    TextField("Port", text: $link.port)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 110)
                }
                Text("Sur le PC relié au bras, lance so101_bridge.py : il affiche l’adresse et le port à entrer ici. Tu es assis derrière le bras, tourné dans le même sens que lui.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
        .onChange(of: link.host) { link.save() }
        .onChange(of: link.port) { link.save() }
    }
}

struct ManualControls: View {
    @Bindable var control: ManualArmControl
    var body: some View {
        VStack(spacing: 5) {
            row("Avant / arrière", value: $control.x, range: -0.16...0.33)
            row("Gauche / droite", value: $control.y, range: -0.31...0.31)
            row("Hauteur", value: $control.z, range: 0.275...0.65)
            row("Rotation", value: $control.yaw, range: -1.5...1.5)
            row("Inclinaison", value: $control.pitch, range: -0.9...0.9)
            row("Roulis", value: $control.roll, range: -0.9...0.9)
            row("Ouverture", value: $control.opening, range: 0...0.04)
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
                    Task { @MainActor in model.update(dt: Float(event.deltaTime)) }
                }
            } catch { model.error = "Chargement du robot impossible : \(error.localizedDescription)" }
        } attachments: {
            Attachment(id: "controls") { WorkshopControls(model: model) }
        }
        .task {
            model.immersed = true
            await model.tracking.run()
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
