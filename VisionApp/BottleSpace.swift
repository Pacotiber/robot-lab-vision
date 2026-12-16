import RealityKit
import SwiftUI
import QuartzCore

struct BottleSpace: View {
    let pilot: BottlePilot
    @Environment(\.scenePhase) private var phase

    var body: some View {
        RealityView { content in
            let guides = Entity()
            guides.name = "Pickup guides"
            guides.isEnabled = false
            content.add(guides)
            // Calibrate against the pan axis and the fixed fingertip, not the moving jaw.
            for p in [PickFrame.pan + V3(0, 0, 0.0624), PickFrame.homeTip] {
                let dot = ModelEntity(mesh: .generateSphere(radius: 0.008),
                                      materials: [UnlitMaterial(color: .systemOrange)])
                dot.position = p
                guides.addChild(dot)
            }
            if let mesh = Self.zone() {
                let strip = ModelEntity(mesh: mesh, materials: [UnlitMaterial(color: .systemCyan)])
                strip.components.set(OpacityComponent(opacity: 0.32))
                guides.addChild(strip)
            }

            let targets = Entity()
            targets.name = "Bottle targets"
            content.add(targets)
        } update: { content in
            guard let guides = content.entities.first(where: { $0.name == "Pickup guides" }),
                  let targets = content.entities.first(where: { $0.name == "Bottle targets" }) else { return }
            guides.isEnabled = pilot.step == .check || pilot.step == .scan
            if let frame = pilot.frame { guides.transform = Transform(matrix: frame.worldFromRobot) }
            let points = pilot.selectable ? pilot.targets : [:]
            for child in Array(targets.children) {
                guard let id = UUID(uuidString: child.name), points[id] != nil else {
                    child.removeFromParent()
                    continue
                }
            }
            if let frame = pilot.frame {
                for (id, center) in points {
                    let bottle = targets.findEntity(named: id.uuidString) ?? Self.target(id)
                    bottle.position = frame.world(center) + [0, PickFrame.bottleHeight / 2, 0]
                    if bottle.parent == nil { targets.addChild(bottle) }
                }
            }
        }
        .gesture(SpatialTapGesture().targetedToAnyEntity().onEnded { value in
            guard let id = UUID(uuidString: value.entity.name), value.entity.parent != nil else { return }
            pilot.select(id: id, rendered: value.entity.position(relativeTo: nil) - V3(0, PickFrame.bottleHeight / 2, 0))
        })
        .task { await pilot.run() }
        .task {
            while !Task.isCancelled {
                pilot.tick(at: CACurrentMediaTime())
                do { try await Task.sleep(for: .milliseconds(32)) } catch { break }
            }
        }
        .onAppear { pilot.scene(phase) }
        .onChange(of: phase) { _, value in pilot.scene(value) }
        .onDisappear { pilot.leave() }
    }

    private static func target(_ id: UUID) -> ModelEntity {
        // Indirect input is the system look-and-pinch gesture. The app never samples gaze.
        let bottle = ModelEntity(mesh: .generateCylinder(height: PickFrame.bottleHeight, radius: 0.036),
                                 materials: [UnlitMaterial(color: .systemCyan)])
        bottle.components.set(OpacityComponent(opacity: 0.24))
        bottle.components.set(InputTargetComponent(allowedInputTypes: .indirect))
        bottle.components.set(CollisionComponent(shapes: [.generateBox(size: [0.074, 0.21, 0.074])]))
        bottle.components.set(HoverEffectComponent())
        bottle.name = id.uuidString
        return bottle
    }

    private static func zone() -> MeshResource? {
        var positions = [V3](), indices = [UInt32]()
        for i in 0...48 {
            let a = (-39 + 78 * Float(i) / 48) * .pi / 180
            for r: Float in [0.291, 0.339] {
                positions.append(PickFrame.pan + V3(r * cos(a), r * sin(a), 0.006))
            }
            if i > 0 {
                let n = UInt32(2 * i)
                indices += [n-2, n-1, n, n, n-1, n+1]
            }
        }
        var mesh = MeshDescriptor(name: "Bottle placement")
        mesh.positions = MeshBuffers.Positions(positions)
        mesh.primitives = .triangles(indices)
        return try? .generate(from: [mesh])
    }
}

struct BottleControls: View {
    let pilot: BottlePilot
    @Environment(\.dismissImmersiveSpace) private var dismiss
    @State private var showConnection = false

    var body: some View {
        VStack(spacing: 18) {
            HStack {
                Label("Semi-auto", systemImage: "scope").font(.title2.bold())
                Spacer()
                if pilot.online, let bridge = pilot.link.pickStatus {
                    Text(bridge.dryRun ? "Simulation" : "Physical arm").foregroundStyle(.secondary)
                }
                Button("Exit") {
                    pilot.stop("Pickup stopped.")
                    Task { await dismiss() }
                }
            }
            Divider()
            VStack(spacing: 14) { guidance }
                .multilineTextAlignment(.center)
                .frame(maxWidth: .infinity, minHeight: 180)
            if pilot.busy && !pilot.released {
                Button {
                    pilot.stop("Pickup stopped. Check the gripper before continuing.")
                } label: {
                    Label("Stop", systemImage: "stop.fill").frame(maxWidth: .infinity, minHeight: 40)
                }
                .buttonStyle(.borderedProminent).tint(.red)
            }
        }
        .padding(28).frame(width: 560)
        .sheet(isPresented: $showConnection) { SO101ConnectionView(link: pilot.link) }
    }

    @ViewBuilder private var guidance: some View {
        if !pilot.problem.isEmpty {
            prompt("exclamationmark.triangle", "Tracking unavailable", pilot.problem)
        } else if pilot.link.fault {
            prompt("exclamationmark.triangle", "Arm on hold", pilot.link.status)
        } else if !pilot.online {
            prompt("wifi", "Connecting to SO-101", pilot.link.status)
            Button("Edit connection") { showConnection = true }
        } else if let bridge = pilot.link.pickStatus {
            if !bridge.enabled {
                prompt("lock", "Enable pickup on the bridge", "Restart the bridge with --allow-pick or use --dry-run to simulate.")
            } else if pilot.step == .stopped {
                prompt("pause.circle", "Stopped", pilot.message)
                Button("Set up again") { pilot.reset() }
            } else if !pilot.located {
                prompt("viewfinder", "Locating your table", "Allow World Sensing and Hand Tracking, then look at the robot.")
            } else if !pilot.busy && !bridge.home {
                prompt("house", "Start at Home", "Clear the table. Exit and use Return home in Manual mode before aligning.")
            } else {
                steps(bridge)
            }
        } else {
            prompt("arrow.down.circle", "Update the bridge", "Install the latest SO-101 bridge, then start it with --allow-pick.")
        }
    }

    @ViewBuilder private func steps(_ bridge: RealRobotLink.PickStatus) -> some View {
        switch pilot.step {
        case .front, .tip:
            let first = pilot.step == .front
            prompt("hand.point.down", first ? "1 of 2  ·  Front of base" : "2 of 2  ·  Under the gripper",
                   first ? "Tap Measure. Rest your right index fingertip on the table just in front of the centre of the base."
                         : "Tap Measure. Touch the table directly below the tip of the fixed lower jaw. Keep the arm still.")
            if !pilot.message.isEmpty { Text(pilot.message).font(.callout).foregroundStyle(.orange) }
            if let count = pilot.countdown {
                Text(count > 0 ? "Get ready  ·  \(count) s" : "Hold your finger still").font(.headline)
            } else {
                Button("Measure", systemImage: "ruler") { pilot.capture() }
                    .buttonStyle(.borderedProminent).disabled(!pilot.ready)
            }
        case .check:
            prompt("checkmark.circle", "Check the two orange dots",
                   "They must line up with the base pivot and the fixed jaw tip. Move your hands away before continuing.")
            HStack {
                Button("Redo") { pilot.reset() }
                Button("They line up") { pilot.confirmAlignment() }
                    .buttonStyle(.borderedProminent).disabled(!pilot.ready || pilot.occupied)
            }
        case .scan:
            if pilot.occupied {
                prompt("hand.raised", "Keep hands clear", "Select the bottle from outside the robot workspace.")
            } else if pilot.selectable {
                prompt("hand.pinch", "Look at a highlighted bottle",
                       "Pinch once to start the arm. It will close around the neck and hold the bottle in place.")
                Text(pilot.source).font(.caption).foregroundStyle(.secondary)
            } else {
                prompt("waterbottle", "Find a 500 mL bottle", pilot.message.isEmpty
                       ? "Stand one empty, capped bottle in the blue strip. Look at it from two angles. Keep the rest of the table clear."
                       : pilot.message)
            }
            Button("Realign") { pilot.reset() }
        case .grasp, .release:
            if pilot.released {
                prompt("checkmark.circle", "Gripper open", "Remove the bottle. Return the arm home in Manual mode before the next pickup.")
            } else if pilot.held {
                prompt("hand.raised", bridge.phase == "contact" ? "Resistance detected" : "Gripper closed",
                       "Check the grip visually. The arm is holding position.")
                Button("Open gripper") { pilot.release() }.disabled(pilot.occupied)
            } else {
                let names = ["opening": "Opening gripper", "align": "Aligning wrist", "approach": "Approaching bottle",
                             "seat": "Positioning jaws", "closing": "Closing gently", "releasing": "Opening gripper"]
                prompt("scope", names[bridge.phase] ?? "Checking pickup", "Keep the bottle in view and keep your hands clear.")
            }
        case .stopped:
            EmptyView()
        }
    }

    private func prompt(_ icon: String, _ title: String, _ detail: String) -> some View {
        Group {
            Image(systemName: icon).font(.system(size: 38, weight: .medium)).foregroundStyle(.cyan)
            Text(title).font(.title2.bold())
            Text(detail).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }
}
