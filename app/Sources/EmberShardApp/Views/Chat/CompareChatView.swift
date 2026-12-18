import SwiftUI
import EmberShardBridge

// Arena mode: ask one question to up to 4 models and see the answers side by
// side. Each model has its own resident es_gx instance and they all generate
// concurrently (separate Metal backends and KV caches). Markdown is rendered.
// Memory-bound: the picked models stay loaded together, so they must fit.
struct CompareChatView: View {
    let chatId: UUID

    @EnvironmentObject var chatStore: ChatStore
    @EnvironmentObject var modelStore: LocalModelStore
    @EnvironmentObject var appState: AppState
    @EnvironmentObject var skillsStore: SkillsStore

    @AppStorage("es_show_token_info") private var showTokenInfo: Bool = true

    @State private var input = ""
    @State private var turns: [CompareTurn] = []
    @State private var busy = false
    @State private var loadingModels = false
    @State private var warmupPhrase = ""
    @State private var task: Task<Void, Never>?
    @State private var runner = CompareRunner()

    private var chat: Chat? { chatStore.chat(id: chatId) }
    private var modelPaths: [String] { chat?.compareModels ?? [] }
    private func name(_ path: String) -> String {
        modelStore.models.first { $0.path == path }?.name
            ?? (path as NSString).lastPathComponent
    }

    var body: some View {
        VStack(spacing: 0) {
            if turns.isEmpty {
                Spacer()
                VStack(spacing: Theme.Space.xl) {
                    emptyTitle
                    inputBar
                    lineup
                }
                .frame(maxWidth: Theme.readingWidth)
                .padding(.horizontal, Theme.Space.xl)
                Spacer()
                Spacer()
            } else {
                ScrollView {
                    LazyVStack(spacing: Theme.Space.xl) {
                        ForEach(turns) { turn in turnView(turn) }
                    }
                    .padding(.horizontal, Theme.Space.xl)
                    .padding(.vertical, Theme.Space.l)
                }
                inputBar
                    .frame(maxWidth: Theme.readingWidth + 2 * Theme.Space.xl)
                    .frame(maxWidth: .infinity)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.canvas)
        .onAppear { if turns.isEmpty { turns = chat?.compareTurns ?? [] } }
        .onDisappear { task?.cancel(); runner.cancelAll(); runner.freeAll() }
    }

    // MARK: Empty state

    private var emptyTitle: some View {
        VStack(spacing: Theme.Space.s) {
            Image(systemName: "rectangle.split.3x1")
                .font(.system(size: 30, weight: .regular))
                .foregroundStyle(appState.accentColor)
                .accessibilityHidden(true)
            Text("Arena")
                .font(.title2.weight(.semibold))
            Text("Ask once and compare how \(modelPaths.count) models answer. They run on this Mac, side by side.")
                .font(.callout)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
    }

    /// The models taking part, and what that means for memory.
    private var lineup: some View {
        VStack(spacing: Theme.Space.m) {
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 200), spacing: Theme.Space.s)],
                      spacing: Theme.Space.s) {
                ForEach(modelPaths, id: \.self) { path in
                    HStack(spacing: Theme.Space.s) {
                        ProviderIconView(modelName: name(path), size: 18)
                            .accessibilityHidden(true)
                        VStack(alignment: .leading, spacing: Theme.Space.xxs) {
                            Text(name(path)).font(.callout.weight(.medium)).lineLimit(1)
                            if let m = modelStore.models.first(where: { $0.path == path }) {
                                Text(m.sizeString).font(.caption).foregroundStyle(.secondary)
                            }
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, Theme.Space.m)
                    .padding(.vertical, Theme.Space.s + 2)
                    .background(Theme.fill, in: RoundedRectangle(cornerRadius: Theme.Radius.m, style: .continuous))
                    .accessibilityElement(children: .combine)
                }
            }
            Label("All \(modelPaths.count) models stay loaded at the same time, so together they need to fit in memory.",
                  systemImage: "memorychip")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(.horizontal, Theme.Space.l)
    }

    // MARK: Turns

    private func turnView(_ turn: CompareTurn) -> some View {
        VStack(alignment: .leading, spacing: Theme.Space.m) {
            HStack {
                Spacer(minLength: 96)
                Text(turn.prompt)
                    .font(.body)
                    .textSelection(.enabled)
                    .padding(.horizontal, Theme.Space.l)
                    .padding(.vertical, Theme.Space.s + 2)
                    .background(appState.accentColor,
                                in: RoundedRectangle(cornerRadius: Theme.Radius.xl, style: .continuous))
                    .foregroundStyle(appState.accentColor.readableForeground)
                    .accessibilityLabel("You: \(turn.prompt)")
            }
            HStack(alignment: .top, spacing: Theme.Space.m) {
                ForEach(turn.answers) { ans in
                    AnswerColumn(answer: ans,
                                 waitingText: loadingModels ? warmupPhrase : "Writing…",
                                 showTokenInfo: showTokenInfo)
                }
            }
        }
    }

    private var inputBar: some View {
        ChatInputView(
            text: $input,
            isGenerating: busy,
            models: [],
            activeModelPath: "",
            skills: skillsStore.skills,
            activeSkillId: chat?.skillId,
            onModelChange: { _ in },
            onSkillChange: { skillId in
                guard var c = chat else { return }
                c.skillId = skillId
                chatStore.updateChat(c)
            },
            onSend: { if canSend { send() } },
            onCancel: cancel,
            showModelPicker: false,
            toggleActive: chat?.agentMode ?? false,
            toggleLabel: "Agent",
            toggleIcon: "wand.and.stars",
            onToggle: {
                guard var c = chat else { return }
                c.agentMode.toggle()
                chatStore.updateChat(c)
            },
            placeholder: "Ask all \(modelPaths.count) models"
        )
    }

    private static let agentSystem =
        "Work like an agent: briefly outline a plan as numbered steps, then carry it "
      + "out and give the final answer. Be concise."

    private var canSend: Bool { busy || !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    private func cancel() {
        task?.cancel()
        runner.cancelAll()
        busy = false
    }

    private func send() {
        let prompt = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !busy, !modelPaths.isEmpty else { return }
        input = ""

        let paths = modelPaths
        let priorTurns = turns
        let answers = paths.map { CompareAnswer(modelPath: $0, modelName: name($0), text: "", done: false) }
        turns.append(CompareTurn(prompt: prompt, answers: answers))
        let turnIdx = turns.count - 1
        busy = true

        if turnIdx == 0, chat?.title == "New chat" {
            chatStore.setChatTitle(id: chatId, title: "Arena: " + String(prompt.prefix(28)))
            chatStore.setChatIcon(id: chatId, icon: "rectangle.split.3x1.fill")
        }

        let ctxSize = Int32(UserDefaults.standard.integer(forKey: "es_ctx_size").nonZeroOr(8192))
        let kvQuant = Int32(UserDefaults.standard.integer(forKey: "es_kv_quant"))
        let maxTokens = Int32(UserDefaults.standard.integer(forKey: "es_max_tokens").nonZeroOr(2048))
        let samp = nativeSamplingFromSettings()
        let runner = self.runner
        // Optional skill + agent mode form the system prompt applied to every model.
        let skillSys = chat?.skillId.flatMap { skillsStore.skill(id: $0)?.systemPrompt }
        let parts = [(chat?.agentMode ?? false) ? Self.agentSystem : nil, skillSys].compactMap { $0 }
        let system: String? = parts.isEmpty ? nil : parts.joined(separator: "\n\n")

        loadingModels = true
        warmupPhrase = EngineUI.warmupMessages.randomElement() ?? "Warming up the engine..."

        task = Task {
            // Free the standard chat's resident model so the arena models have room.
            await NativeEngine.shared.unload()

            let ok = await runner.ensureLoaded(paths: paths, nCtx: ctxSize, kvQuant: kvQuant)
            await MainActor.run { loadingModels = false }
            for (col, path) in paths.enumerated() where !ok.contains(path) {
                await MainActor.run {
                    setAnswer(turnIdx, col, append: "", done: true,
                              error: "This model could not be loaded. It may be damaged, or the models may not fit in memory together.")
                }
            }
            if Task.isCancelled { await MainActor.run { busy = false }; return }

            await withTaskGroup(of: Void.self) { group in
                for (col, path) in paths.enumerated() where ok.contains(path) {
                    // Per-model conversation history from prior turns.
                    var history: [NativeTurn] = []
                    for t in priorTurns {
                        history.append(NativeTurn(role: "user", content: t.prompt))
                        if let a = t.answers.first(where: { $0.modelPath == path }) {
                            history.append(NativeTurn(role: "assistant", content: a.text))
                        }
                    }
                    group.addTask {
                        let stats = await runner.generate(path: path, prompt: prompt, history: history,
                                                          system: system, sampling: samp, maxTokens: maxTokens) { piece in
                            DispatchQueue.main.async { setAnswer(turnIdx, col, append: piece, done: false) }
                        }
                        await MainActor.run {
                            setAnswer(turnIdx, col, append: "", done: true,
                                      tokens: stats.tokens, fraction: stats.contextFraction)
                        }
                    }
                }
            }
            await MainActor.run {
                busy = false
                chatStore.setCompareTurns(id: chatId, turns: turns)
            }
        }
    }

    private func setAnswer(_ turn: Int, _ col: Int, append: String, done: Bool,
                           tokens: Int = 0, fraction: Double = 0, error: String? = nil) {
        guard turn < turns.count, col < turns[turn].answers.count else { return }
        turns[turn].answers[col].text += append
        if let error { turns[turn].answers[col].error = error }
        if done {
            turns[turn].answers[col].done = true
            if tokens > 0 { turns[turn].answers[col].tokenCount = tokens }
            if fraction > 0 { turns[turn].answers[col].contextFraction = fraction }
        }
    }
}

struct CompareTurn: Identifiable, Codable {
    var id = UUID()
    let prompt: String
    var answers: [CompareAnswer]
}
struct CompareAnswer: Identifiable, Codable {
    var id = UUID()
    let modelPath: String
    let modelName: String
    var text: String
    var done: Bool
    var tokenCount: Int = 0
    var contextFraction: Double = 0
    var error: String? = nil   // optional, so turns saved before it existed still decode
}

// One model's answer in a turn: a card with the model's name, the answer and
// its state (waiting, written, failed).
private struct AnswerColumn: View {
    let answer: CompareAnswer
    let waitingText: String
    let showTokenInfo: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.s) {
            HStack(spacing: Theme.Space.s) {
                ProviderIconView(modelName: answer.modelName, size: 16)
                    .accessibilityHidden(true)
                Text(answer.modelName)
                    .font(.subheadline.weight(.semibold))
                    .lineLimit(1)
                Spacer(minLength: Theme.Space.s)
                if answer.done && !answer.text.isEmpty {
                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(answer.text, forType: .string)
                    } label: {
                        Image(systemName: "doc.on.doc").font(.callout).foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .help("Copy")
                    .accessibilityLabel("Copy the answer from \(answer.modelName)")
                }
            }
            Divider().opacity(0.6)

            if let error = answer.error, !error.isEmpty {
                ErrorCallout(text: error, onRetry: nil)
            } else if answer.text.isEmpty && !answer.done {
                HStack(spacing: Theme.Space.s) {
                    TypingIndicator()
                    Text(waitingText).font(.callout).foregroundStyle(.secondary)
                }
                .padding(.vertical, Theme.Space.xs)
                .accessibilityElement(children: .combine)
            } else if answer.text.isEmpty {
                Text("No answer.").font(.callout).foregroundStyle(.secondary)
            } else {
                MarkdownText(answer.text)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            if answer.done && showTokenInfo && answer.tokenCount > 0 {
                ContextUsageBadge(tokenCount: answer.tokenCount, contextFraction: answer.contextFraction)
            }
        }
        .padding(Theme.Space.m)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .card(radius: Theme.Radius.l)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Answer from \(answer.modelName)")
    }
}

// Holds one resident es_gx model per path. Models are loaded sequentially
// (Metal residency-set mutation is serialized) but generate concurrently on
// independent backends + KV caches.
final class CompareRunner: @unchecked Sendable {
    private var models: [String: OpaquePointer] = [:]
    private let lock = NSLock()
    private let loadQueue = DispatchQueue(label: "embershard.arena.load")

    func ensureLoaded(paths: [String], nCtx: Int32, kvQuant: Int32) async -> Set<String> {
        await withCheckedContinuation { cont in
            loadQueue.async {
                var ok = Set<String>()
                for p in paths {
                    self.lock.lock(); let existing = self.models[p]; self.lock.unlock()
                    if existing != nil { ok.insert(p); continue }
                    if let m = p.withCString({ es_gx_load($0, nCtx, kvQuant) }) {
                        self.lock.lock(); self.models[p] = m; self.lock.unlock()
                        ok.insert(p)
                    }
                }
                cont.resume(returning: ok)
            }
        }
    }

    func generate(path: String, prompt: String, history: [NativeTurn], system: String?,
                  sampling: es_gx_sampling, maxTokens: Int32,
                  onPiece: @escaping @Sendable (String) -> Void) async -> (tokens: Int, contextFraction: Double) {
        lock.lock(); let model = models[path]; lock.unlock()
        guard let m = model else { return (0, 0) }
        return await withCheckedContinuation { (cont: CheckedContinuation<(Int, Double), Never>) in
            DispatchQueue.global(qos: .userInitiated).async {
                es_gx_set_sampling(m, sampling)
                let isSPM = es_gx_is_spm(m)
                let isQwen = es_gx_get_arch(m) == ES_GX_ARCH_QWEN2
                let p = gxChatPrompt(isSPM: isSPM, isQwen: isQwen, system: system,
                                     history: history, user: prompt, continuation: false)
                es_gx_reset(m)
                let ingested = p.withCString { es_gx_ingest(m, $0, false, true) == 0 }
                if !ingested { cont.resume(returning: (0, 0)); return }

                let box = PieceBox(onPiece)
                let ud = Unmanaged.passRetained(box).toOpaque()
                let cb: @convention(c) (UnsafePointer<CChar>?, UnsafeMutableRawPointer?) -> Void = { piece, ud in
                    guard let piece, let ud else { return }
                    Unmanaged<PieceBox>.fromOpaque(ud).takeUnretainedValue().fn(String(cString: piece))
                }
                let produced = Int(es_gx_generate_stream(m, maxTokens, cb, ud))
                Unmanaged<PieceBox>.fromOpaque(ud).release()
                let past = Int(es_gx_n_past(m)), cap = Int(es_gx_n_ctx(m))
                let frac = cap > 0 ? Double(past) / Double(cap) : 0
                cont.resume(returning: (produced, frac))
            }
        }
    }

    func cancelAll() {
        lock.lock(); let ms = Array(models.values); lock.unlock()
        for m in ms { es_gx_cancel(m) }
    }

    func freeAll() {
        lock.lock(); let ms = Array(models.values); models.removeAll(); lock.unlock()
        for m in ms { es_gx_free(m) }
    }
}

private final class PieceBox {
    let fn: (String) -> Void
    init(_ f: @escaping (String) -> Void) { fn = f }
}
