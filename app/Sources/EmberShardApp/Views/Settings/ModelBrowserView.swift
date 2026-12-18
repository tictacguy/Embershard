import SwiftUI
import AppKit

// Settings > Models: what is installed, what fits this Mac, and search on
// Hugging Face. Only this screen talks to huggingface.co, and it says so.
struct ModelBrowserView: View {
    @EnvironmentObject var modelStore: LocalModelStore
    @EnvironmentObject private var scanner: HardwareScanner
    @StateObject private var downloader = ModelDownloader.shared
    @StateObject private var hf         = HuggingFaceService.shared

    @AppStorage("es_hf_notice_dismissed") private var noticeDismissed = false
    @State private var searchText = ""
    @State private var showFilePicker = false
    @State private var modelToDelete: LocalModel?

    private var maxModelSizeGB: Double {
        guard let info = scanner.info else { return 8.0 }
        return max(2.0, Double(info.totalRAMGB) * 0.7)
    }

    var body: some View {
        VStack(spacing: 0) {
            searchBar
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: Theme.Space.xl) {
                    if !noticeDismissed { HFNotice { noticeDismissed = true } }
                    if !modelStore.models.isEmpty { installedSection }
                    catalogSection
                }
                .padding(Theme.Space.xl)
            }
        }
        .onAppear {
            if scanner.info == nil { scanner.scan() }
            searchText = ""          // a reopened Settings starts from the catalog
            hf.resetToCurated()
        }
        .fileImporter(isPresented: $showFilePicker,
                      allowedContentTypes: [.init(filenameExtension: "gguf")!]) { result in
            if case .success(let url) = result { addLocalFile(url) }
        }
        .confirmationDialog("Delete \(modelToDelete?.name ?? "model")?",
                            isPresented: Binding(get: { modelToDelete != nil },
                                                 set: { if !$0 { modelToDelete = nil } }),
                            titleVisibility: .visible) {
            Button("Delete", role: .destructive) {
                if let m = modelToDelete { modelStore.remove(m) }
                modelToDelete = nil
            }
            Button("Cancel", role: .cancel) { modelToDelete = nil }
        } message: {
            Text("This removes the \(modelToDelete?.sizeString ?? "") file from this Mac. Your chats are kept.")
        }
    }

    // MARK: Search

    private var searchBar: some View {
        HStack(spacing: Theme.Space.s) {
            HStack(spacing: Theme.Space.s) {
                Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                    .accessibilityHidden(true)
                TextField("Search Hugging Face for a model", text: $searchText)
                    .textFieldStyle(.plain)
                    .accessibilityLabel("Search Hugging Face")
                    .onSubmit { Task { await hf.search(query: searchText, maxSizeGB: maxModelSizeGB) } }
            }
            .padding(.horizontal, Theme.Space.m)
            .padding(.vertical, Theme.Space.s)
            .background(Theme.fill, in: RoundedRectangle(cornerRadius: Theme.Radius.m, style: .continuous))

            Button { showFilePicker = true } label: {
                Label("Add File…", systemImage: "plus")
            }
            .help("Add a .gguf model file that is already on this Mac")
        }
        .padding(.horizontal, Theme.Space.xl)
        .padding(.vertical, Theme.Space.m)
    }

    // MARK: Installed

    private var installedSection: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s) {
            SectionTitle("Installed")
            VStack(spacing: 0) {
                ForEach(Array(modelStore.models.enumerated()), id: \.element.id) { i, model in
                    if i > 0 { Divider().padding(.leading, 52) }
                    InstalledRow(model: model,
                                 isActive: model.path == modelStore.activeModelPath,
                                 onUse: { modelStore.setActive(model) },
                                 onDelete: { modelToDelete = model })
                }
            }
            .card(radius: Theme.Radius.m)
        }
    }

    // MARK: Catalog

    private var catalogSection: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s) {
            HStack(alignment: .firstTextBaseline) {
                SectionTitle(searchText.isEmpty ? "Suggested" : "Results")
                Spacer()
                if let info = scanner.info {
                    Label("\(info.chipName), \(info.totalRAMGB) GB memory: up to \(info.recommendedTier.rawValue)",
                          systemImage: "memorychip")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            }

            if hf.isFetching {
                HStack(spacing: Theme.Space.s) {
                    ProgressView().controlSize(.small)
                    Text("Searching Hugging Face…").foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, Theme.Space.xl)
            } else if sortedCatalog.isEmpty {
                ContentUnavailableView {
                    Label(searchText.isEmpty ? "Search for a model" : "No GGUF found for “\(searchText)”",
                          systemImage: "magnifyingglass")
                } description: {
                    Text("The engine runs GGUF builds of Llama and Qwen 2 models. Try a name like “qwen” or a repo id.")
                }
                .padding(.vertical, Theme.Space.l)
            } else {
                VStack(spacing: Theme.Space.s) {
                    ForEach(sortedCatalog) { entry in
                        CatalogRow(model: entry, ramGB: scanner.info?.totalRAMGB ?? 999,
                                   installed: modelStore.installed(entry) != nil,
                                   state: downloader.states[entry.id] ?? .idle,
                                   onDownload: { downloader.download(entry) },
                                   onCancel: { downloader.cancel(entry) })
                    }
                }
            }
        }
    }

    // Runnable here first, then too big, then unsupported; catalog order otherwise.
    private var sortedCatalog: [HFModelEntry] {
        let ram = scanner.info?.totalRAMGB ?? 999
        func rank(_ m: HFModelEntry) -> Int {
            switch m.availability(ramGB: ram) {
            case .available: return 0
            case .tooBig: return 1
            case .unsupported: return 2
            case .noBuild: return 3
            }
        }
        return hf.models.enumerated().sorted { a, b in
            let (ra, rb) = (rank(a.element), rank(b.element))
            if ra != rb { return ra < rb }
            if a.element.downloads != b.element.downloads { return a.element.downloads > b.element.downloads }
            return a.offset < b.offset
        }.map(\.element)
    }

    private func addLocalFile(_ url: URL) {
        guard url.startAccessingSecurityScopedResource() else { return }
        defer { url.stopAccessingSecurityScopedResource() }
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        let lm = LocalModel(name: url.deletingPathExtension().lastPathComponent,
                            path: url.path,
                            sizeBytes: (attrs?[.size] as? Int64) ?? 0,
                            quantization: ModelDownloader.parseQuantization(from: url.lastPathComponent))
        modelStore.add(lm)
        if modelStore.activeModelPath.isEmpty { modelStore.setActive(lm) }
    }
}

// MARK: - Pieces

private struct SectionTitle: View {
    let text: String
    init(_ text: String) { self.text = text }
    var body: some View {
        Text(text).font(.headline).accessibilityAddTraits(.isHeader)
    }
}

// Says what this screen sends to huggingface.co; can be dismissed for good.
private struct HFNotice: View {
    let onDismiss: () -> Void
    var body: some View {
        HStack(alignment: .top, spacing: Theme.Space.m) {
            Image(systemName: "network")
                .font(.title3)
                .foregroundStyle(.secondary)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: Theme.Space.xs) {
                Text("This screen connects to Hugging Face").font(.body.weight(.medium))
                Text("Searching, downloading and showing publisher logos contact huggingface.co. Your chats are never sent anywhere.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: Theme.Space.s)
            Button("Don’t Show Again", action: onDismiss)
                .controlSize(.small)
        }
        .padding(Theme.Space.l)
        .background(Theme.fill, in: RoundedRectangle(cornerRadius: Theme.Radius.m, style: .continuous))
        .accessibilityElement(children: .contain)
    }
}

private struct QuantBadge: View {
    let text: String
    var body: some View {
        Text(text)
            .font(.caption.weight(.medium).monospaced())
            .padding(.horizontal, Theme.Space.s - 2).padding(.vertical, 1)
            .background(Theme.fill, in: RoundedRectangle(cornerRadius: Theme.Radius.s - 2))
            .foregroundStyle(.secondary)
            .accessibilityLabel("Quantization \(text)")
    }
}

private struct InstalledRow: View {
    let model: LocalModel
    let isActive: Bool
    let onUse: () -> Void
    let onDelete: () -> Void
    @EnvironmentObject var modelStore: LocalModelStore
    @EnvironmentObject var appState: AppState

    var body: some View {
        let archOK = modelStore.isCompatible(model.path)
        let complete = modelStore.shardsComplete(model.path)
        HStack(spacing: Theme.Space.m) {
            ProviderIconView(modelName: model.name, size: 28)
                .frame(width: 28)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: Theme.Space.xxs) {
                HStack(spacing: Theme.Space.s) {
                    Text(model.name).font(.body.weight(.medium)).lineLimit(1)
                    if !model.quantization.isEmpty { QuantBadge(text: model.quantization) }
                }
                if !archOK {
                    Label("This architecture is not supported by the engine", systemImage: "exclamationmark.triangle.fill")
                        .font(.callout).foregroundStyle(.orange)
                } else if !complete {
                    Label("Some parts of this model are missing", systemImage: "exclamationmark.triangle.fill")
                        .font(.callout).foregroundStyle(.orange)
                } else {
                    Text(model.sizeString).font(.callout).foregroundStyle(.secondary)
                }
            }
            Spacer()
            if isActive {
                Label("In Use", systemImage: "checkmark.circle.fill")
                    .font(.callout.weight(.medium))
                    .foregroundStyle(appState.accentColor)
            } else if archOK && complete {
                Button("Use", action: onUse).controlSize(.small)
                    .accessibilityLabel("Use \(model.name)")
            }
            Button(action: onDelete) {
                Image(systemName: "trash").foregroundStyle(.secondary)
            }
            .buttonStyle(.borderless)
            .help("Delete this model from this Mac")
            .accessibilityLabel("Delete \(model.name)")
        }
        .padding(.horizontal, Theme.Space.m)
        .padding(.vertical, Theme.Space.s + 2)
    }
}

private struct CatalogRow: View {
    let model: HFModelEntry
    let ramGB: Int
    let installed: Bool
    let state: DownloadState
    let onDownload: () -> Void
    let onCancel: () -> Void

    private var availability: HFModelEntry.Availability { model.availability(ramGB: ramGB) }
    private var dimmed: Bool { availability != .available && !installed }

    var body: some View {
        HStack(spacing: Theme.Space.m) {
            HFAvatarView(repoId: model.repoId, size: 32)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: Theme.Space.xxs) {
                HStack(spacing: Theme.Space.s) {
                    Text(model.name).font(.body.weight(.medium)).lineLimit(1)
                    if !model.quantization.isEmpty { QuantBadge(text: model.quantization) }
                }
                HStack(spacing: Theme.Space.xs) {
                    if model.isOfficial {
                        Image(systemName: "checkmark.seal.fill").foregroundStyle(.secondary)
                            .accessibilityLabel("Official")
                    }
                    Text(details).lineLimit(1).truncationMode(.middle)
                }
                .font(.callout)
                .foregroundStyle(.secondary)
                availabilityNote
            }
            Spacer(minLength: Theme.Space.m)
            action
        }
        .padding(Theme.Space.m)
        .card(radius: Theme.Radius.m)
        .opacity(dimmed ? 0.7 : 1)
        .accessibilityElement(children: .contain)
    }

    // "Qwen · 4.7 GB · 60K downloads": counts only when Hugging Face reported them.
    private var details: String {
        var parts = [model.repoId]
        if model.sizeGB > 0 { parts.append(String(format: "%.1f GB", model.sizeGB)) }
        if model.downloads > 0 { parts.append("\(model.downloads.abbreviated) downloads") }
        return parts.joined(separator: " · ")
    }

    @ViewBuilder
    private var availabilityNote: some View {
        switch availability {
        case .available: EmptyView()
        case .tooBig(let need):
            Label("Needs about \(need) GB of memory", systemImage: "memorychip")
                .font(.callout).foregroundStyle(.orange)
        case .unsupported:
            Label("Architecture not supported by the engine", systemImage: "nosign")
                .font(.callout).foregroundStyle(.secondary)
        case .noBuild:
            Label("No GGUF build published", systemImage: "questionmark.circle")
                .font(.callout).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    private var action: some View {
        switch state {
        case .downloading(let p):
            HStack(spacing: Theme.Space.s) {
                ProgressView(value: p).frame(width: 90)
                Text("\(Int(p * 100))%").font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                    .frame(width: 40, alignment: .trailing)
                Button("Cancel", action: onCancel).controlSize(.small)
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel("Downloading, \(Int(p * 100)) percent")
        case .failed(let reason):
            VStack(alignment: .trailing, spacing: Theme.Space.xxs) {
                Button("Retry", action: onDownload).controlSize(.small)
                Text("Download failed").font(.caption).foregroundStyle(.red)
            }
            .help(reason)
        case .done:
            installedLabel
        case .idle:
            if installed {
                installedLabel
            } else if model.isPlaceholder {
                Button("Open Page") { NSWorkspace.shared.open(model.pageURL) }
                    .controlSize(.small)
                    .help("There is no GGUF build to download. Opens the model page on Hugging Face.")
            } else if availability == .available {
                Button(action: onDownload) { Label("Download", systemImage: "arrow.down.circle") }
                    .controlSize(.small)
                    .accessibilityLabel("Download \(model.name)")
            }
        }
    }

    private var installedLabel: some View {
        Label("Installed", systemImage: "checkmark.circle.fill")
            .font(.callout)
            .foregroundStyle(.secondary)
    }
}

// MARK: - Number formatting

private extension Int {
    var abbreviated: String {
        if self >= 1_000_000 { return "\(self / 1_000_000)M" }
        if self >= 1_000 { return "\(self / 1_000)K" }
        return "\(self)"
    }
}
