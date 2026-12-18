import SwiftUI
import AppKit

// Pomme, a macOS assistant (beta). Deliberately simple and predictable: the
// model does ONE thing per turn, picking the right tool for your request, and
// everything else is plain Swift. Any change to your files is shown as a preview
// you accept, decline, or adjust. One tool per message keeps it stable: for a
// follow-up, just ask again. Deletes go to the Trash.
struct MacHelperChatView: View {
    let chatId: UUID

    @EnvironmentObject var chatStore: ChatStore
    @EnvironmentObject var modelStore: LocalModelStore
    @EnvironmentObject var appState: AppState

    @State private var input = ""
    @State private var busy = false
    @State private var loadingModel = false
    @State private var warmup = ""
    @State private var task: Task<Void, Never>?
    @State private var preview: PreviewInfo?
    @State private var decisionCont: CheckedContinuation<Decision, Never>?
    @State private var showTools = false
    @State private var attachments: [URL] = []
    @AppStorage("es_show_token_info") private var showTokenInfo: Bool = true

    enum Decision { case accept, decline }
    struct PreviewInfo: Identifiable { let id = UUID(); let plan: MacActionPlan }

    static let appIcon = "apple.logo"

    private var chat: Chat? { chatStore.chat(id: chatId) }
    private var messages: [Message] { chat?.messages ?? [] }
    private var modelPath: String {
        let p = chat?.modelPath ?? ""; return p.isEmpty ? modelStore.activeModelPath : p
    }
    private var modelName: String { modelStore.models.first { $0.path == modelPath }?.name ?? "Model" }

    var body: some View {
        VStack(spacing: 0) {
            if messages.isEmpty {
                capabilities
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: Theme.Space.l) {
                            ForEach(messages) { msg in messageView(msg) }
                            Color.clear.frame(height: 1).id("bottom")
                        }
                        .frame(maxWidth: Theme.readingWidth)
                        .padding(.horizontal, Theme.Space.xl)
                        .padding(.vertical, Theme.Space.l)
                        .frame(maxWidth: .infinity)
                    }
                    .onChange(of: messages.count) { _, _ in withAnimation { proxy.scrollTo("bottom", anchor: .bottom) } }
                }
            }
            Group {
                if !attachments.isEmpty { attachmentBar }
                inputBar
            }
            .frame(maxWidth: Theme.readingWidth + 2 * Theme.Space.xl)
            .frame(maxWidth: .infinity)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.canvas)
        .sheet(isPresented: $showTools) { toolsSheet }
        .onDisappear { cancel() }
    }

    // ── Empty state ──────────────────────────────────────────────────────────
    // Requests that show what Pomme is for; a tap fills the box, nothing runs.
    private static let examples: [(tool: MacToolID, title: String, prompt: String)] = [
        (.tidyDesktop, "Tidy my Desktop", "Tidy my desktop"),
        (.folderSizes, "What is using space", "What's taking space in my home folder?"),
        (.findFiles, "Find a file", "Find files called "),
        (.cleanOldDownloads, "Clean old downloads", "Clean up downloads older than 30 days"),
    ]

    private var capabilities: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: Theme.Space.xl) {
                VStack(alignment: .leading, spacing: Theme.Space.s) {
                    HStack(alignment: .firstTextBaseline, spacing: Theme.Space.s) {
                        Image(systemName: Self.appIcon)
                            .font(.title2)
                            .foregroundStyle(appState.accentColor)
                            .accessibilityHidden(true)
                        Text("Pomme").font(.title2.weight(.semibold))
                        PommeBadge(text: "Beta")
                    }
                    Text("Describe one thing you want done on your Mac. Pomme picks the right tool, and anything that changes your files is shown to you first. Deleted files go to the Trash.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                LazyVGrid(columns: [GridItem(.flexible(), spacing: Theme.Space.s),
                                    GridItem(.flexible(), spacing: Theme.Space.s)], spacing: Theme.Space.s) {
                    ForEach(Self.examples, id: \.title) { e in
                        SuggestionButton(icon: MacTool.by(e.tool).icon, title: e.title) { input = e.prompt }
                    }
                }

                VStack(alignment: .leading, spacing: Theme.Space.s) {
                    Text("What Pomme can do")
                        .font(.headline)
                        .accessibilityAddTraits(.isHeader)
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 260), spacing: Theme.Space.s)],
                              spacing: Theme.Space.s) {
                        ForEach(MacTool.all) { tool in PommeToolRow(tool: tool, accent: appState.accentColor) }
                    }
                }
            }
            .frame(maxWidth: Theme.readingWidth, alignment: .leading)
            .padding(.horizontal, Theme.Space.xl)
            .padding(.vertical, Theme.Space.xxl)
            .frame(maxWidth: .infinity)
        }
    }

    // ── Messages ───────────────────────────────────────────────────────────────
    @ViewBuilder
    private func messageView(_ msg: Message) -> some View {
        if msg.role == "user" {
            HStack {
                Spacer(minLength: 96)
                VStack(alignment: .trailing, spacing: Theme.Space.s) {
                    if !msg.fileResults.isEmpty {
                        HStack(spacing: Theme.Space.s) {
                            ForEach(msg.fileResults, id: \.self) { path in FileChip(path: path) }
                        }
                    }
                    if !msg.content.isEmpty {
                        Text(msg.content)
                            .font(.body)
                            .textSelection(.enabled)
                            .padding(.horizontal, Theme.Space.l)
                            .padding(.vertical, Theme.Space.s + 2)
                            .background(appState.accentColor,
                                        in: RoundedRectangle(cornerRadius: Theme.Radius.xl, style: .continuous))
                            .foregroundStyle(appState.accentColor.readableForeground)
                            .accessibilityLabel("You: \(msg.content)")
                    }
                }
            }
        } else {
            VStack(alignment: .leading, spacing: Theme.Space.s) {
                HStack(spacing: Theme.Space.s) {
                    ProviderIconView(modelName: msg.modelName, size: 18)
                        .accessibilityHidden(true)
                    Text(msg.modelName.isEmpty ? "Model" : msg.modelName)
                        .font(.subheadline.weight(.semibold))
                    Text(msg.timestamp, format: .dateTime.hour().minute())
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                if msg.content.isEmpty && msg.isStreaming && preview == nil && msg.error.isEmpty {
                    HStack(spacing: Theme.Space.s) {
                        TypingIndicator()
                        Text(loadingModel ? warmup : "Thinking…").font(.callout).foregroundStyle(.secondary)
                    }
                    .padding(.vertical, Theme.Space.xs)
                    .accessibilityElement(children: .combine)
                }
                if !msg.agentSteps.isEmpty {
                    AgentStepsView(steps: msg.agentSteps, activeStage: msg.isStreaming ? msg.agentStageName : nil)
                }
                if !msg.content.isEmpty { MarkdownText(msg.content).textSelection(.enabled) }
                if !msg.error.isEmpty { ErrorCallout(text: msg.error, onRetry: nil) }
                if !msg.fileResults.isEmpty { FileResults(paths: msg.fileResults, accent: appState.accentColor) }
                if msg.isStreaming, let p = preview {
                    PommeReviewCard(plan: p.plan, accent: appState.accentColor,
                                    onDecline: { resolve(.decline) }, onAccept: { resolve(.accept) })
                }
                if !msg.isStreaming && showTokenInfo && msg.tokenCount > 0 {
                    ContextUsageBadge(tokenCount: msg.tokenCount, contextFraction: msg.contextFraction)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func resolve(_ d: Decision) {
        preview = nil
        let c = decisionCont; decisionCont = nil
        c?.resume(returning: d)
    }

    // ── Attachments ──────────────────────────────────────────────────────────
    private var attachmentBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: Theme.Space.s) {
                ForEach(attachments, id: \.self) { url in
                    HStack(spacing: Theme.Space.xs + 2) {
                        FileIconView(path: url.path, size: 16)
                        Text(url.lastPathComponent).font(.caption).lineLimit(1)
                        Button { attachments.removeAll { $0 == url } } label: {
                            Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Remove \(url.lastPathComponent)")
                    }
                    .padding(.horizontal, Theme.Space.s)
                    .padding(.vertical, Theme.Space.xs + 1)
                    .background(Theme.fill, in: Capsule())
                }
            }
            .padding(.horizontal, Theme.Space.xl)
            .padding(.top, Theme.Space.s)
        }
    }

    private func attachPath() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true; panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.message = "Link a file or folder for Pomme"
        guard panel.runModal() == .OK else { return }
        for u in panel.urls where !attachments.contains(u) { attachments.append(u) }
    }

    // ── Input ──────────────────────────────────────────────────────────────────
    private var inputBar: some View {
        ChatInputView(
            text: $input,
            isGenerating: busy,
            models: modelStore.compatibleModels,
            activeModelPath: modelPath,
            skills: [],
            activeSkillId: nil,
            onModelChange: { m in
                modelStore.setActive(m)
                if var c = chat { c.modelPath = m.path; chatStore.updateChat(c) }
            },
            onSkillChange: { _ in },
            onSend: { if !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { send() } },
            onCancel: cancel,
            showSkillPicker: false,
            onShowTools: messages.isEmpty ? nil : { showTools = true },
            onAttach: { attachPath() }
        )
    }

    // ── Turn: route → run one tool → preview/apply (deterministic) ──────────────
    private func send() {
        guard !busy else { return }
        let request = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !request.isEmpty else { return }
        let attached = attachments
        input = ""; attachments = []

        var um = Message(role: "user", content: request)
        um.fileResults = attached.map(\.path)
        chatStore.addMessage(um, toChatId: chatId)
        if chat?.title == "New chat" { chatStore.setChatTitle(id: chatId, title: String(request.prefix(40))) }
        let msgId = startAssistant()
        busy = true; loadingModel = true
        warmup = EngineUI.warmupMessages.randomElement() ?? "Warming up the engine..."

        let path = modelPath
        let nCtx = Int32(UserDefaults.standard.integer(forKey: "es_ctx_size").nonZeroOr(8192))
        let kvQuant = Int32(UserDefaults.standard.integer(forKey: "es_kv_quant"))
        let attachCtx = attached.isEmpty ? "" : "Attached: " + attached.map(\.path).joined(separator: ", ") + "\n"

        task = Task { @MainActor in
            let loaded = await NativeEngine.shared.ensureLoaded(path: path, nCtx: nCtx, kvQuant: kvQuant)
            loadingModel = false
            guard loaded else {
                chatStore.setMessageError(id: msgId, inChatId: chatId,
                                          error: EngineError.modelLoadFailed.localizedDescription)
                chatStore.finishMessage(id: msgId, inChatId: chatId)
                busy = false
                return
            }

            // ONE model call: which tool?
            let raw = await NativeEngine.shared.complete(system: MacAgent.resolveSystem(),
                                                         user: attachCtx + "Request: \(request)", maxTokens: 110)
            if Task.isCancelled { endTurn(msgId); return }

            switch MacAgent.parse(raw) {
            case .action(let toolId, var args):
                fillFromAttachment(&args, toolId: toolId, attached: attached)
                await runOneTool(toolId, args, msgId: msgId)
            case .final:
                // No tool needed → a short conversational reply (only place the model writes prose).
                _ = await streamReply(into: msgId, user: "User: \(request)")
            }
            endTurn(msgId)
        }
    }

    private func runOneTool(_ toolId: MacToolID, _ args: MacAgent.Args, msgId: UUID) async {
        let tool = MacTool.by(toolId)
        chatStore.beginAgentStep(msgId: msgId, inChatId: chatId, title: tool.title, icon: tool.icon)
        chatStore.setAgentStage(msgId: msgId, inChatId: chatId, stageName: tool.title)

        let result: MacToolResult
        do { result = try await compute(toolId, args, msgId: msgId) }
        catch {
            chatStore.setAgentStepContent(msgId: msgId, inChatId: chatId, content: "Stopped: \(error.localizedDescription)")
            chatStore.setAgentStage(msgId: msgId, inChatId: chatId, stageName: nil)
            chatStore.setMessageError(id: msgId, inChatId: chatId, error: error.localizedDescription)
            return
        }
        chatStore.setAgentStepContent(msgId: msgId, inChatId: chatId, content: result.summary)
        chatStore.setAgentStage(msgId: msgId, inChatId: chatId, stageName: nil)

        guard let plan = result.plan else {
            // Read-only: deterministic summary + collapsible results. No model prose.
            chatStore.appendToMessage(id: msgId, inChatId: chatId, piece: result.summary)
            chatStore.setMessageFileResults(msgId: msgId, inChatId: chatId, paths: result.files.map(\.path))
            return
        }

        switch await askDecision(plan) {
        case .accept:
            chatStore.beginAgentStep(msgId: msgId, inChatId: chatId,
                                     title: plan.kind == .trash ? "Moving to Trash" : "Applying",
                                     icon: plan.kind == .trash ? "trash" : "folder")
            chatStore.setAgentStage(msgId: msgId, inChatId: chatId, stageName: plan.kind == .trash ? "Moving to Trash" : "Applying")
            let n = await apply(plan, msgId: msgId)
            chatStore.setAgentStage(msgId: msgId, inChatId: chatId, stageName: nil)
            chatStore.appendToMessage(id: msgId, inChatId: chatId, piece: "Done. \(applied(plan, n))")
        case .decline:
            chatStore.appendToMessage(id: msgId, inChatId: chatId, piece: "Okay, I won't make that change.")
        }
    }

    // If the tool needs a path/source and the model left it empty, use an attachment.
    private func fillFromAttachment(_ a: inout MacAgent.Args, toolId: MacToolID, attached: [URL]) {
        guard let first = attached.first?.path else { return }
        switch toolId {
        case .tidyFolder, .organizeByDate, .largestFiles, .folderSizes, .findDuplicates, .recentFiles:
            if a.path.isEmpty { a.path = first }
        case .moveItem:
            if a.source.isEmpty { a.source = first }
        case .createFolder:
            if a.path.isEmpty { a.path = first }
        default: break
        }
    }

    private func endTurn(_ msgId: UUID) {
        Task { @MainActor in
            let used = await NativeEngine.shared.contextUsed
            let cap = await NativeEngine.shared.contextMax
            chatStore.finishMessage(id: msgId, inChatId: chatId,
                                    tokenCount: used, contextFraction: cap > 0 ? Double(used) / Double(cap) : 0)
            busy = false
        }
    }

    // Stream a short conversational reply into the message body.
    @discardableResult
    private func streamReply(into msgId: UUID, user: String) async -> String {
        var acc = ""
        do {
            for try await piece in await NativeEngine.shared.completeStream(system: MacAgent.chatSystem(), user: user, maxTokens: 220) {
                if Task.isCancelled { break }
                acc += piece
                chatStore.appendToMessage(id: msgId, inChatId: chatId, piece: piece)
            }
        } catch {}
        return acc
    }

    // ── Tool execution (off the main actor, cancellable) ────────────────────────
    private func compute(_ id: MacToolID, _ a: MacAgent.Args, msgId: UUID) async throws -> MacToolResult {
        let prog: @Sendable (String) -> Void = { line in
            DispatchQueue.main.async { chatStore.setAgentStepContent(msgId: msgId, inChatId: chatId, content: line) }
        }
        if id == .quitApp { return try MacToolbox.quitApp(name: a.name) }
        let home = MacToolbox.home
        let worker = Task.detached(priority: .userInitiated) { () throws -> MacToolResult in
            switch id {
            case .findFiles:
                let roots = a.path.isEmpty ? [home] : [MacToolbox.expand(a.path)]
                return try MacToolbox.find(query: a.query.isEmpty ? a.name : a.query, roots: roots, progress: prog)
            case .largestFiles:    return try MacToolbox.largest(root: a.path.isEmpty ? home : MacToolbox.expand(a.path), progress: prog)
            case .largestOnMac:    return try MacToolbox.largestEverywhere(progress: prog)
            case .folderSizes:     return try MacToolbox.folderSizes(root: a.path.isEmpty ? home : MacToolbox.expand(a.path), progress: prog)
            case .recentFiles:     return try MacToolbox.recent(root: a.path.isEmpty ? home : MacToolbox.expand(a.path), days: a.days ?? 7, progress: prog)
            case .scanThreats:     return try MacToolbox.scanThreats(progress: prog)
            case .heaviestApps:    return try MacToolbox.heaviestApps(progress: prog)
            case .tidyDesktop:     return try MacToolbox.tidy(folder: home.appendingPathComponent("Desktop"), progress: prog)
            case .tidyFolder:      return try MacToolbox.tidy(folder: MacToolbox.expand(a.path), progress: prog)
            case .organizeByDate:  return try MacToolbox.organizeByDate(folder: MacToolbox.expand(a.path), progress: prog)
            case .findDuplicates:  return try MacToolbox.duplicates(root: a.path.isEmpty ? home : MacToolbox.expand(a.path), progress: prog)
            case .cleanOldDownloads: return try MacToolbox.cleanOldDownloads(days: a.days ?? 30, progress: prog)
            case .moveItem:        return try MacToolbox.moveItem(source: a.source, destination: a.destination)
            case .createFolder:    return try MacToolbox.createFolder(path: a.path)
            case .quitApp:         return MacToolResult(summary: "")
            }
        }
        // Propagate cancellation so a long scan stops when the user hits Stop.
        return try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
    }

    private func apply(_ plan: MacActionPlan, msgId: UUID) async -> Int {
        let prog: @Sendable (String) -> Void = { line in
            DispatchQueue.main.async { chatStore.setAgentStepContent(msgId: msgId, inChatId: chatId, content: line) }
        }
        switch plan.kind {
        case .quitApp: return await MacToolbox.quitRunning(named: plan.appName) ? 1 : 0
        case .mkdir:   return MacToolbox.mkdir(plan.mkdirPath) ? 1 : 0
        case .move:    return await Task.detached(priority: .userInitiated) { MacToolbox.applyMoves(plan.moves, progress: prog) }.value
        case .trash:   return await Task.detached(priority: .userInitiated) { MacToolbox.trash(plan.trashPaths, progress: prog) }.value
        }
    }

    private func applied(_ plan: MacActionPlan, _ n: Int) -> String {
        switch plan.kind {
        case .trash:   return "Moved \(MacToolbox.count(n, "item", "items")) to the Trash."
        case .mkdir:   return "Created the folder."
        case .quitApp: return "Quit \(plan.appName)."
        case .move:    return "Moved \(MacToolbox.count(n, "file", "files"))."
        }
    }

    private func askDecision(_ plan: MacActionPlan) async -> Decision {
        await withCheckedContinuation { cont in decisionCont = cont; preview = PreviewInfo(plan: plan) }
    }

    // ── Tools sheet ──────────────────────────────────────────────────────────
    private var toolsSheet: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("What Pomme can do").font(.headline)
                Spacer()
                Button("Done") { showTools = false }.keyboardShortcut(.cancelAction)
            }
            .padding(Theme.Space.l)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: Theme.Space.s) {
                    ForEach(MacTool.all) { tool in PommeToolRow(tool: tool, accent: appState.accentColor) }
                }
                .padding(Theme.Space.l)
            }
        }
        .frame(width: 480, height: 540)
        .background(Theme.canvas)
    }

    // ── Helpers ──────────────────────────────────────────────────────────────
    private func addMessage(role: String, content: String) {
        chatStore.addMessage(Message(role: role, content: content), toChatId: chatId)
        if chat?.title == "New chat", role == "user" {
            chatStore.setChatTitle(id: chatId, title: String(content.prefix(40)))
        }
    }
    private func startAssistant() -> UUID {
        var m = Message(role: "assistant", modelName: modelName); m.isStreaming = true
        chatStore.addMessage(m, toChatId: chatId)
        return m.id
    }
    private func cancel() {
        task?.cancel()
        decisionCont?.resume(returning: .decline); decisionCont = nil; preview = nil
        NativeEngine.shared.requestCancel()
        busy = false; loadingModel = false
    }
}

// Collapsed-by-default list of read-only file results (so it never feels bulky).
// Read-only results shown as a compact table: File · Size · Created · Type · Actions.
private struct FileResults: View {
    let paths: [String]
    let accent: Color
    @State private var expanded = false

    private struct Meta { let size: String; let created: String; let ext: String }
    private static func meta(for path: String) -> Meta {
        let url = URL(fileURLWithPath: path)
        let v = try? url.resourceValues(forKeys: [.fileSizeKey, .creationDateKey, .isDirectoryKey])
        let isDir = v?.isDirectory == true
        let size = isDir ? "–" : (v?.fileSize).map { ByteCountFormatter.string(fromByteCount: Int64($0), countStyle: .file) } ?? "–"
        var created = "–"
        if let d = v?.creationDate { let df = DateFormatter(); df.dateStyle = .medium; df.timeStyle = .none; created = df.string(from: d) }
        let e = (path as NSString).pathExtension
        let ext = isDir ? "Folder" : (e.isEmpty ? "–" : e.uppercased())
        return Meta(size: size, created: created, ext: ext)
    }

    private func cell<V: View>(_ width: CGFloat?, _ align: Alignment = .leading, @ViewBuilder _ c: () -> V) -> some View {
        c().frame(width: width, alignment: align)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button { withAnimation(.easeInOut(duration: 0.15)) { expanded.toggle() } } label: {
                HStack(spacing: 6) {
                    Image(systemName: "chevron.right").font(.system(size: 10, weight: .semibold))
                        .rotationEffect(.degrees(expanded ? 90 : 0))
                    Text("\(paths.count) result\(paths.count == 1 ? "" : "s")").font(.subheadline.weight(.medium))
                    Spacer()
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain).foregroundStyle(.secondary)
            .padding(.horizontal, 10).padding(.vertical, 8)

            if expanded {
                // Header
                HStack(spacing: 12) {
                    Text("File").frame(maxWidth: .infinity, alignment: .leading)
                    cell(72, .trailing) { Text("Size") }
                    cell(104) { Text("Created") }
                    cell(56) { Text("Type") }
                    cell(120, .center) { Text("Actions") }
                }
                .font(.caption2.weight(.semibold)).foregroundStyle(.secondary)
                .padding(.horizontal, 12).padding(.vertical, 6)
                .background(Color.primary.opacity(0.04))
                Divider().opacity(0.4)

                ScrollView {
                    VStack(spacing: 0) {
                        ForEach(Array(paths.prefix(200)), id: \.self) { path in
                            let m = Self.meta(for: path)
                            HStack(spacing: 12) {
                                HStack(spacing: 7) {
                                    FileIconView(path: path, size: 20)
                                    Text((path as NSString).lastPathComponent).lineLimit(1).truncationMode(.middle)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                                cell(72, .trailing) { Text(m.size).monospacedDigit() }
                                cell(104) { Text(m.created) }
                                cell(56) { Text(m.ext) }
                                cell(120, .center) { RevealInFinderButton(path: path) }
                            }
                            .font(.caption)
                            .padding(.horizontal, 12).padding(.vertical, 5)
                            Divider().opacity(0.25)
                        }
                    }
                }
                .frame(maxHeight: paths.count > 8 ? 280 : .infinity)
                if paths.count > 200 {
                    Text("+ \(paths.count - 200) more").font(.caption2).foregroundStyle(.secondary)
                        .padding(.horizontal, 12).padding(.vertical, 5)
                }
            }
        }
        .card(radius: Theme.Radius.m)
    }
}

// MARK: - Pieces

/// A small grey label, e.g. "Beta" or "Asks first". Text, not only color, so it
/// reads the same in VoiceOver and for color-blind users.
struct PommeBadge: View {
    let text: String
    var body: some View {
        Text(text)
            .font(.caption.weight(.semibold))
            .foregroundStyle(.secondary)
            .padding(.horizontal, Theme.Space.s - 2)
            .padding(.vertical, Theme.Space.xxs)
            .background(Theme.fill, in: Capsule())
    }
}

/// One tool in the capabilities list and the tools sheet.
struct PommeToolRow: View {
    let tool: MacTool
    let accent: Color
    var body: some View {
        HStack(alignment: .top, spacing: Theme.Space.m) {
            Image(systemName: tool.icon)
                .font(.system(size: 17))
                .foregroundStyle(accent)
                .frame(width: 24)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: Theme.Space.xxs) {
                HStack(spacing: Theme.Space.s) {
                    Text(tool.title).font(.callout.weight(.medium))
                    if tool.destructive { PommeBadge(text: "Asks first") }
                }
                Text(tool.blurb)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(Theme.Space.m)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.fill, in: RoundedRectangle(cornerRadius: Theme.Radius.m, style: .continuous))
        .accessibilityElement(children: .combine)
    }
}

/// A linked file shown above the user's message.
private struct FileChip: View {
    let path: String
    var body: some View {
        HStack(spacing: Theme.Space.xs + 1) {
            FileIconView(path: path, size: 15)
            Text((path as NSString).lastPathComponent).font(.caption).lineLimit(1)
        }
        .padding(.horizontal, Theme.Space.s)
        .padding(.vertical, Theme.Space.xs + 1)
        .background(Theme.fill, in: Capsule())
    }
}

/// The proposed change, shown before anything happens to the user's files.
/// The main button says exactly what it does.
struct PommeReviewCard: View {
    let plan: MacActionPlan
    let accent: Color
    let onDecline: () -> Void
    let onAccept: () -> Void

    private var acceptTitle: String {
        switch plan.kind {
        case .trash:   return "Move to Trash"
        case .move:    return plan.count == 1 ? "Move File" : "Move Files"
        case .mkdir:   return "Create Folder"
        case .quitApp: return "Quit \(plan.appName)"
        }
    }

    private struct Row { let iconPath: String; let name: String; let dest: String? }
    private var rows: [Row] {
        switch plan.kind {
        case .move:
            return plan.moves.map { Row(iconPath: $0.from, name: ($0.from as NSString).lastPathComponent,
                                        dest: ($0.to as NSString).deletingLastPathComponent) }
        case .trash:
            return plan.trashPaths.map { Row(iconPath: $0, name: ($0 as NSString).lastPathComponent, dest: "Trash") }
        case .mkdir:
            return [Row(iconPath: plan.mkdirPath, name: (plan.mkdirPath as NSString).lastPathComponent,
                        dest: (plan.mkdirPath as NSString).deletingLastPathComponent)]
        case .quitApp:
            return []
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.m) {
            HStack(spacing: Theme.Space.s) {
                Image(systemName: "checklist")
                    .foregroundStyle(accent)
                    .accessibilityHidden(true)
                Text("Review before anything changes").font(.headline)
            }
            Text(plan.confirmText)
                .font(.body)
                .fixedSize(horizontal: false, vertical: true)

            if !rows.isEmpty {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(rows.prefix(40).enumerated()), id: \.offset) { i, r in
                        if i > 0 { Divider().opacity(0.5) }
                        HStack(spacing: Theme.Space.s) {
                            FileIconView(path: r.iconPath, size: 20)
                            Text(r.name).font(.callout).lineLimit(1).truncationMode(.middle)
                            if let dest = r.dest {
                                Image(systemName: "arrow.right").font(.caption).foregroundStyle(.secondary)
                                    .accessibilityLabel("to")
                                if dest == "Trash" {
                                    Image(systemName: "trash").font(.callout).foregroundStyle(.secondary)
                                        .accessibilityHidden(true)
                                } else {
                                    FileIconView(path: dest, size: 16)
                                }
                                Text(dest).font(.callout).foregroundStyle(.secondary)
                                    .lineLimit(1).truncationMode(.middle)
                            }
                            Spacer(minLength: 0)
                            if FileManager.default.fileExists(atPath: r.iconPath) {
                                RevealInFinderButton(path: r.iconPath)
                            }
                        }
                        .padding(.horizontal, Theme.Space.m)
                        .padding(.vertical, Theme.Space.s - 2)
                        .accessibilityElement(children: .combine)
                    }
                    if rows.count > 40 {
                        Text("+ \(rows.count - 40) more").font(.caption).foregroundStyle(.secondary)
                            .padding(.horizontal, Theme.Space.m).padding(.vertical, Theme.Space.s - 2)
                    }
                }
                .background(Theme.canvas, in: RoundedRectangle(cornerRadius: Theme.Radius.m, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: Theme.Radius.m, style: .continuous)
                    .strokeBorder(Theme.hairline.opacity(0.6), lineWidth: 1))
            }

            HStack(spacing: Theme.Space.s) {
                Text(plan.kind == .trash ? "You can put items back from the Trash." : "Nothing happens until you choose.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Decline", action: onDecline).controlSize(.large)
                Button(acceptTitle, action: onAccept)
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
            }
        }
        .padding(Theme.Space.l)
        .card(radius: Theme.Radius.l)
        .overlay(RoundedRectangle(cornerRadius: Theme.Radius.l, style: .continuous)
            .strokeBorder(accent.opacity(0.5), lineWidth: 1.5))
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Proposed change")
    }
}

