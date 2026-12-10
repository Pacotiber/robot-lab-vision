import ARKit
import QuartzCore
import RealityKit
import SwiftUI

enum HandDisplay: String, CaseIterable {
    case continuous = ".continuous"
    case predicted = ".predicted"
    case overlay = "Overlay"
    case timed = "ARKit"
}

enum HandSmoothing: String, CaseIterable {
    case off = "Off"
    case light = "Light"
    case strong = "Strong"

    var timeConstant: Double {
        switch self {
        case .off: 0
        case .light: 0.025
        case .strong: 0.080
        }
    }
}

struct HandRenderSettings: Equatable {
    var smoothing: HandSmoothing = .off
    var holdMS = 0
    var horizonMS = 0
}

@MainActor @Observable
final class HandTrackingTest {
    var isOpen = false
    var display = HandDisplay.continuous
    var settings = HandRenderSettings()
    var objectsVisible = true
    var placementRequest = 0
    var objectsPlaced = false
    var access = Access.requesting
    var counts = ""
    var openOnLaunch = ProcessInfo.processInfo.arguments.contains("--hand-tracking-test")

    @ObservationIgnored private var spatialSession: SpatialTrackingSession?
    @ObservationIgnored private var arSession: ARKitSession?
    @ObservationIgnored private(set) var provider: HandTrackingProvider?
    @ObservationIgnored private(set) var world: WorldTrackingProvider?
    @ObservationIgnored private var transition: Task<Void, Never>?

    enum Access {
        case requesting, ready, unavailable, unsupported

        var message: String {
            switch self {
            case .requesting: "Starting hand tracking…"
            case .ready: "Move your fingers, then stop your hand quickly to compare the modes."
            case .unavailable: "Hand tracking is unavailable. Allow Robot Lab Hands in Settings → Privacy & Security → Hand Tracking, then reopen the test."
            case .unsupported: "Hand tracking requires Apple Vision Pro."
            }
        }
    }

    // Serialize backend changes so a late stop cannot tear down a newly started session.
    func switchSession(toARKit: Bool?) {
        access = .requesting
        counts = ""
        let previous = transition
        previous?.cancel()
        transition = Task {
            await previous?.value
            guard !Task.isCancelled else { return }
            provider = nil
            world = nil
            arSession?.stop()
            arSession = nil
            if let spatialSession { await spatialSession.stop() }
            spatialSession = nil
            guard !Task.isCancelled, let toARKit else { return }
            guard HandTrackingProvider.isSupported else { access = .unsupported; return }

            let session = ARKitSession()
            let world = WorldTrackingProvider()
            arSession = session
            if toARKit {
                let hands = HandTrackingProvider()
                let authorization = await session.requestAuthorization(for: [.handTracking])
                guard !Task.isCancelled else { return }
                guard authorization[.handTracking] == .allowed else { access = .unavailable; return }
                do {
                    try await session.run([hands, world])
                    guard !Task.isCancelled else { return }
                    provider = hands
                    self.world = world
                    access = .ready
                } catch {
                    if !Task.isCancelled { access = .unavailable }
                }
            } else {
                let spatial = SpatialTrackingSession()
                spatialSession = spatial
                let missing = await spatial.run(.init(tracking: [.hand]))
                guard !Task.isCancelled else { return }
                access = missing?.anchor.contains(.hand) == true ? .unavailable : .ready
                do {
                    try await session.run([world])
                    if !Task.isCancelled { self.world = world }
                } catch {
                    print("HandTest placement unavailable: \(error.localizedDescription)")
                }
            }
        }
    }
}

struct HandTrackingTestControls: View {
    @Bindable var test: HandTrackingTest
    @Environment(\.dismissImmersiveSpace) private var dismissImmersiveSpace

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Hand tracking").font(.title.bold())
                Spacer()
                Button("Exit test") { Task { await dismissImmersiveSpace() } }
            }
            Picker("Display mode", selection: $test.display) {
                ForEach(HandDisplay.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            if test.display == .overlay {
                HStack(spacing: 18) {
                    Label(".continuous", systemImage: "circle.fill").foregroundStyle(.cyan)
                    Label(".predicted", systemImage: "circle.fill").foregroundStyle(.orange)
                }.font(.callout)
            }
            if test.display == .timed {
                Text("Prediction horizon").font(.headline)
                Picker("Prediction horizon", selection: $test.settings.horizonMS) {
                    Text("0 ms").tag(0)
                    Text("+10 ms").tag(10)
                    Text("+20 ms").tag(20)
                }
            }
            Text("Smoothing").font(.headline)
            Picker("Smoothing", selection: $test.settings.smoothing) {
                ForEach(HandSmoothing.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            Text("Keep lost joints visible").font(.headline)
            Picker("Keep lost joints visible", selection: $test.settings.holdMS) {
                Text("Hide").tag(0)
                Text("50 ms").tag(50)
                Text("100 ms").tag(100)
            }
            Text(test.access == .ready && !test.counts.isEmpty ? test.counts : test.access.message)
                .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            HStack {
                Toggle("3D objects", isOn: $test.objectsVisible).fixedSize()
                Spacer()
                Button("Place in front of me") { test.placementRequest &+= 1 }
                    .disabled(!test.objectsVisible)
            }
            if test.objectsVisible {
                Text(test.objectsPlaced ? "Pinch an object to grab it. Flick it with your index or middle finger to push it." : "Placing the tray in front of you…")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
        .pickerStyle(.segmented)
        .padding(28).frame(width: 580)
    }
}

struct HandTrackingTestSpace: View {
    let test: HandTrackingTest
    @State private var renderer: HandSkeletonRenderer?
    @State private var updates: EventSubscription?

    var body: some View {
        RealityView { content in
            let renderer = HandSkeletonRenderer()
            let objects = HandObjectPlayground()
            content.add(objects.root)
            renderer.configure(test.display, in: content)
            self.renderer = renderer
            updates = content.subscribe(to: SceneEvents.Update.self) { _ in
                let now = CACurrentMediaTime()
                renderer.update(test, at: now)
                objects.update(test: test, hands: renderer.gestures, revision: renderer.revision, now: now)
            }
        } update: { content in
            renderer?.configure(test.display, in: content)
        }
        .onAppear {
            test.objectsPlaced = false
            test.isOpen = true
            test.switchSession(toARKit: test.display == .timed)
        }
        .onChange(of: test.display == .timed) { _, timed in
            test.switchSession(toARKit: timed)
        }
        .onDisappear {
            updates?.cancel()
            updates = nil
            renderer = nil
            test.switchSession(toARKit: nil)
            test.isOpen = false
        }
    }
}
