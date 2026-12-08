import AVFoundation
import SwiftUI
import UIKit

@main
struct HandCamApp: App {
    @StateObject private var model = HandCamModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
        }
    }
}

@MainActor
final class HandCamModel: ObservableObject {
    @Published var host: String = UserDefaults.standard.string(forKey: "host") ?? ""
    @Published var camera: CameraChoice =
        CameraChoice(rawValue: UserDefaults.standard.string(forKey: "camera") ?? "") ?? .backDual
    @Published private(set) var running = false
    @Published private(set) var link: Link.State = .off
    @Published private(set) var status = PipelineStatus()
    @Published private(set) var permission: String?

    private let sender = Link()
    let pipeline: CameraPipeline

    init() {
        pipeline = CameraPipeline(link: sender)
        sender.onState = { [weak self] state in self?.link = state }
        pipeline.onStatus = { [weak self] status in self?.status = status }
    }

    /// Starts right away when the PC address is known: the phone then just has to be put down.
    func onAppear() {
        if !host.isEmpty { start() }
    }

    func start() {
        let address = host.trimmingCharacters(in: .whitespaces)
        guard !address.isEmpty else { return }
        UserDefaults.standard.set(address, forKey: "host")
        UserDefaults.standard.set(camera.rawValue, forKey: "camera")
        AVCaptureDevice.requestAccess(for: .video) { granted in
            Task { @MainActor in
                guard granted else {
                    self.permission = "Caméra refusée : Réglages > HandCam > Caméra"
                    return
                }
                self.permission = nil
                self.sender.start(host: address)
                self.pipeline.start(self.camera)
                self.running = true
                UIApplication.shared.isIdleTimerDisabled = true
            }
        }
    }

    func stop() {
        pipeline.stop()
        sender.stop()
        running = false
        UIApplication.shared.isIdleTimerDisabled = false
    }

    var linkText: String {
        switch link {
        case .off: return "arrêté"
        case .connecting: return "connexion…"
        case .ready: return "envoi vers \(host)"
        case .failed(let reason): return "réseau : \(reason)"
        }
    }
}

struct ContentView: View {
    @EnvironmentObject var model: HandCamModel
    @FocusState private var editing: Bool

    var body: some View {
        NavigationStack {
            Form {
                Section("Ordinateur") {
                    TextField("Adresse IP du PC (ex. 192.168.1.20)", text: $model.host)
                        .keyboardType(.numbersAndPunctuation)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .focused($editing)
                        .disabled(model.running)
                    Text("L'adresse est affichée par so101/phone_hand.py au démarrage.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                Section("Caméra") {
                    Picker("Caméra", selection: $model.camera) {
                        ForEach(CameraChoice.allCases) { Text($0.title).tag($0) }
                    }
                    .disabled(model.running)
                    Text(model.camera == .front
                         ? "Téléphone posé écran vers le haut, la main au-dessus."
                         : "Téléphone posé à plat écran contre la table, caméras vers le plafond, la main au-dessus.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                Section {
                    Button(model.running ? "Arrêter" : "Démarrer") {
                        editing = false
                        model.running ? model.stop() : model.start()
                    }
                    .disabled(model.host.trimmingCharacters(in: .whitespaces).isEmpty)
                }
                Section("État") {
                    row("Réseau", model.linkText)
                    row("Caméra", "\(model.status.camera) · \(model.status.size)")
                    row("Profondeur", model.status.depth)
                    row("Images/s", String(format: "%.0f", model.status.fps))
                    row("Mains vues", "\(model.status.hands)")
                    if let error = model.status.error ?? model.permission {
                        Text(error).foregroundStyle(.red)
                    }
                }
                if model.running {
                    Section("Aperçu") {
                        CameraPreview(session: model.pipeline.session)
                            .frame(height: 240)
                            .listRowInsets(EdgeInsets())
                    }
                }
            }
            .navigationTitle("HandCam")
        }
        .onAppear { model.onAppear() }
    }

    private func row(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text(value).foregroundStyle(.secondary).multilineTextAlignment(.trailing)
        }
    }
}

/// The camera image on the phone, only to aim; the PC dashboard shows the same picture with the landmarks.
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var preview: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.preview.session = session
        view.preview.videoGravity = .resizeAspect
        view.backgroundColor = .black
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}
