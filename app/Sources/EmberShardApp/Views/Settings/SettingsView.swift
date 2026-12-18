import SwiftUI
import EmberShardBridge

struct SettingsView: View {
    enum Tab: String, CaseIterable, Identifiable {
        case display   = "Display"
        case inference = "Inference"
        case models    = "Models"
        case skills    = "Skills"
        case hardware  = "Hardware"
        var id: String { rawValue }
        var icon: String {
            switch self {
            case .display:   return "paintbrush"
            case .inference: return "bolt"
            case .models:    return "square.and.arrow.down"
            case .skills:    return "brain"
            case .hardware:  return "memorychip"
            }
        }
    }

    @State private var tab: Tab

    init(tab: Tab = .display) { _tab = State(initialValue: tab) }

    var body: some View {
        TabView(selection: $tab) {
            DisplaySettingsView()
                .tabItem { Label(Tab.display.rawValue, systemImage: Tab.display.icon) }
                .tag(Tab.display)

            ModelBrowserView()
                .tabItem { Label(Tab.models.rawValue, systemImage: Tab.models.icon) }
                .tag(Tab.models)

            InferenceSettingsView()
                .tabItem { Label(Tab.inference.rawValue, systemImage: Tab.inference.icon) }
                .tag(Tab.inference)

            SkillsSettingsView()
                .tabItem { Label(Tab.skills.rawValue, systemImage: Tab.skills.icon) }
                .tag(Tab.skills)

            HardwareScanView()
                .tabItem { Label(Tab.hardware.rawValue, systemImage: Tab.hardware.icon) }
                .tag(Tab.hardware)
        }
    }
}

// MARK: - Display

private struct DisplaySettingsView: View {
    @AppStorage("es_appearance") private var appearance: String = "system"
    @AppStorage("es_show_token_info") private var showTokenInfo: Bool = true
    @EnvironmentObject var appState: AppState

    var body: some View {
        Form {
            Section("Appearance") {
                Picker(selection: $appearance) {
                    Text("System").tag("system")
                    Text("Light").tag("light")
                    Text("Dark").tag("dark")
                } label: {
                    Label("Theme", systemImage: "paintbrush")
                }
                .pickerStyle(.segmented)
                .onChange(of: appearance) { _, value in applyAppearance(value) }

                HStack(spacing: Theme.Space.s) {
                    Label("Accent color", systemImage: "paintpalette")
                    Spacer()
                    ForEach(Theme.accentPresets, id: \.name) { preset in
                        AccentSwatch(name: preset.name, color: preset.color,
                                     selected: appState.accentColor.matches(preset.color)) {
                            appState.accentColor = preset.color
                        }
                    }
                    ColorPicker("Custom accent color", selection: Binding(
                        get: { appState.accentColor },
                        set: { appState.accentColor = $0 }
                    ), supportsOpacity: false)
                    .labelsHidden()
                    .help("Custom color")
                }
            }

            Section("Chat") {
                Toggle(isOn: $showTokenInfo) {
                    Label("Show token count and context usage", systemImage: "number")
                }
            }

            Section("About") {
                HStack {
                    Label("Version", systemImage: "info.circle")
                    Spacer()
                    Text(Self.appVersion).foregroundStyle(.secondary).monospacedDigit()
                }
            }
        }
        .formStyle(.grouped)
        .onAppear { applyAppearance(appearance) }
    }

    // The packaged app's version; a build run from the source tree has none.
    static var appVersion: String {
        let info = Bundle.main.infoDictionary
        guard info?["CFBundleIdentifier"] as? String == "com.embershard.app",
              let v = info?["CFBundleShortVersionString"] as? String else { return "Development build" }
        let b = info?["CFBundleVersion"] as? String
        return b.map { "\(v) (\($0))" } ?? v
    }

    private func applyAppearance(_ mode: String) {
        switch mode {
        case "light": NSApp.appearance = NSAppearance(named: .aqua)
        case "dark":  NSApp.appearance = NSAppearance(named: .darkAqua)
        default:      NSApp.appearance = nil
        }
    }
}

// MARK: - Inference

private struct InferenceSettingsView: View {
    @AppStorage("es_temperature") private var temperature: Double = 0.7
    @AppStorage("es_top_p") private var topP: Double = 0.95
    @AppStorage("es_top_k") private var topK: Int = 40
    @AppStorage("es_min_p") private var minP: Double = 0.05
    @AppStorage("es_repeat_penalty") private var repeatPenalty: Double = 1.1
    @AppStorage("es_repeat_last_n") private var repeatLastN: Int = 64
    @AppStorage("es_seed") private var seed: Int = 0
    @AppStorage("es_ctx_size") private var contextSize: Int = 8192
    @AppStorage("es_max_tokens") private var maxTokens: Int = 2048
    @AppStorage("es_gpu_layers") private var gpuLayers: Int = -1
    @AppStorage("es_threads") private var threads: Int = 0
    @AppStorage("es_batch_size") private var batchSize: Int = 512
    @AppStorage("es_kv_quant") private var kvQuant: Int = 0
    @AppStorage("es_flash_attn") private var flashAttn: Bool = true
    @AppStorage("es_use_mmap") private var useMmap: Bool = true

    private func slider(_ title: String, _ icon: String, _ value: Binding<Double>,
                        _ range: ClosedRange<Double>, _ step: Double, _ fmt: String) -> some View {
        HStack {
            Label(title, systemImage: icon)
            Spacer()
            Slider(value: value, in: range, step: step).frame(width: 150)
            Text(String(format: fmt, value.wrappedValue))
                .monospacedDigit().foregroundStyle(.secondary)
                .frame(width: 40, alignment: .trailing)
        }
    }

    var body: some View {
        Form {
            Section("Sampling") {
                slider("Temperature", "thermometer.medium", $temperature, 0...2, 0.05, "%.2f")
                slider("Top-P", "chart.bar", $topP, 0...1, 0.05, "%.2f")
                HStack {
                    Label("Top-K", systemImage: "list.number")
                    Spacer()
                    TextField("", value: $topK, format: .number).frame(width: 60)
                        .multilineTextAlignment(.trailing)
                    Text("0 = off").font(.caption).foregroundStyle(.tertiary)
                }
                slider("Min-P", "chart.bar.xaxis", $minP, 0...0.5, 0.01, "%.2f")
                slider("Repeat penalty", "repeat", $repeatPenalty, 1...2, 0.05, "%.2f")
                HStack {
                    Label("Repeat last-N", systemImage: "arrow.uturn.backward")
                    Spacer()
                    TextField("", value: $repeatLastN, format: .number).frame(width: 60)
                        .multilineTextAlignment(.trailing)
                }
                HStack {
                    Label("Seed", systemImage: "dice")
                    Spacer()
                    TextField("", value: $seed, format: .number).frame(width: 90)
                        .multilineTextAlignment(.trailing)
                    Text("0 = fixed").font(.caption).foregroundStyle(.tertiary)
                }
            }

            Section("Context") {
                Picker(selection: $contextSize) {
                    Text("2048").tag(2048)
                    Text("4096").tag(4096)
                    Text("8192").tag(8192)
                    Text("16384").tag(16384)
                    Text("32768").tag(32768)
                    Text("65536").tag(65536)
                } label: {
                    Label("Context size", systemImage: "text.alignleft")
                }
                .pickerStyle(.menu)

                Picker(selection: $maxTokens) {
                    Text("256").tag(256)
                    Text("512").tag(512)
                    Text("1024").tag(1024)
                    Text("2048").tag(2048)
                    Text("4096").tag(4096)
                } label: {
                    Label("Max tokens per response", systemImage: "text.word.spacing")
                }
                .pickerStyle(.menu)
            }

            Section("Compute") {
                HStack {
                    Label("GPU layers", systemImage: "rectangle.3.group.fill")
                    Spacer()
                    TextField("", value: $gpuLayers, format: .number)
                        .frame(width: 60)
                        .multilineTextAlignment(.trailing)
                    Text("-1 = all")
                        .font(.caption)
                        .foregroundStyle(.tertiary)
                }

                HStack {
                    Label("CPU threads", systemImage: "cpu")
                    Spacer()
                    TextField("", value: $threads, format: .number)
                        .frame(width: 60)
                        .multilineTextAlignment(.trailing)
                    Text("0 = auto")
                        .font(.caption)
                        .foregroundStyle(.tertiary)
                }

                HStack {
                    Label("Batch size", systemImage: "square.grid.3x3")
                    Spacer()
                    Picker("", selection: $batchSize) {
                        Text("128").tag(128)
                        Text("256").tag(256)
                        Text("512").tag(512)
                        Text("1024").tag(1024)
                        Text("2048").tag(2048)
                    }
                    .pickerStyle(.menu)
                    .frame(width: 100)
                }
            }

            Section("Memory") {
                Picker(selection: $kvQuant) {
                    Text("F16 (full)").tag(0)
                    Text("Q8_0 (~50% savings)").tag(1)
                    Text("Q4_0 (~75% savings)").tag(2)
                } label: {
                    Label("KV cache quantization", systemImage: "memorychip")
                }
                .pickerStyle(.menu)

                Toggle(isOn: $flashAttn) {
                    Label("Flash attention", systemImage: "bolt.circle")
                }

                Toggle(isOn: $useMmap) {
                    Label("Memory-mapped loading (mmap)", systemImage: "doc.on.doc")
                }
            }

            Section("Engine") {
                HStack {
                    Label("Inference engine", systemImage: "cpu.fill")
                    Spacer()
                    Text("Embershard native (es_gx)").foregroundStyle(.secondary)
                }
                Text("Chat runs entirely on our own ggml forward pass, resident KV cache, and native tokenizer. llama.cpp is not used at inference time.")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
            }

            Section {
                Text("Changes take effect on next model load.")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
            }
        }
        .formStyle(.grouped)
    }
}

// MARK: - Accent swatch

private struct AccentSwatch: View {
    let name: String
    let color: Color
    let selected: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Circle()
                .fill(color)
                .frame(width: 18, height: 18)
                .overlay(Circle().strokeBorder(Color.primary.opacity(0.15), lineWidth: 1))
                .padding(3)
                .overlay(Circle().strokeBorder(selected ? color : .clear, lineWidth: 2))
        }
        .buttonStyle(.plain)
        .help(name)
        .accessibilityLabel("\(name) accent")
        .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
    }
}

extension Color {
    /// Same sRGB color, within rounding (saved accents go through a string).
    func matches(_ other: Color) -> Bool {
        guard let a = NSColor(self).usingColorSpace(.sRGB),
              let b = NSColor(other).usingColorSpace(.sRGB) else { return false }
        return abs(a.redComponent - b.redComponent) < 0.01
            && abs(a.greenComponent - b.greenComponent) < 0.01
            && abs(a.blueComponent - b.blueComponent) < 0.01
    }
}
