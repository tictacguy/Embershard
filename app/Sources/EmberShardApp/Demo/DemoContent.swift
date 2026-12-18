#if DEBUG
import Foundation

// Sample content for previews and the README screenshots. Everything here is
// made up and lives in memory: nothing reads the user's chats, models or
// hardware, and nothing touches the network.
@MainActor
enum DemoContent {
    static let qwen7b = LocalModel(name: "Qwen2.5 7B Instruct",
                                   path: "/Demo/qwen2.5-7b-instruct-q4_k_m.gguf",
                                   sizeBytes: 4_683_074_240, quantization: "Q4_K_M")
    static let llama3b = LocalModel(name: "Llama 3.2 3B Instruct",
                                    path: "/Demo/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
                                    sizeBytes: 2_019_377_696, quantization: "Q4_K_M")
    static let smol = LocalModel(name: "SmolLM2 1.7B Instruct",
                                 path: "/Demo/smollm2-1.7b-instruct-q4_k_m.gguf",
                                 sizeBytes: 1_055_609_824, quantization: "Q4_K_M")

    static let hardware = HardwareInfo(chipName: "Apple M3 Pro", totalRAMGB: 36, availableRAMGB: 24,
                                       cpuCores: 12, recommendedTier: .large)

    static func modelStore(empty: Bool = false) -> LocalModelStore {
        let models = empty ? [] : [qwen7b, llama3b, smol]
        return LocalModelStore(models: models,
                               archs: Dictionary(uniqueKeysWithValues: models.map {
                                   ($0.path, $0.path.contains("qwen") ? "qwen2" : "llama")
                               }),
                               activePath: models.first?.path ?? "")
    }

    /// A chat store in a fresh temporary folder, filled with sample chats.
    static func chatStore(empty: Bool = false) -> (ChatStore, selected: UUID?) {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("embershard-demo-\(UUID().uuidString)", isDirectory: true)
        let store = ChatStore(archive: ChatArchive(directory: dir))
        guard !empty else { return (store, nil) }

        let trip = Project(name: "Lisbon trip", icon: "globe")
        let thesis = Project(name: "Thesis", icon: "graduationcap")
        store.addProject(thesis)
        store.addProject(trip)

        func chat(_ title: String, _ icon: String, project: Project? = nil,
                  _ turns: [(String, String)] = []) -> Chat {
            var c = Chat(modelPath: qwen7b.path, projectId: project?.id)
            c.title = title
            c.icon = icon
            var t = Date(timeIntervalSince1970: 1_797_000_000)
            for (q, a) in turns {
                var u = Message(role: "user", content: q); u.timestamp = t
                t += 40
                var r = Message(role: "assistant", content: a, modelName: qwen7b.name)
                r.timestamp = t; r.tokenCount = a.split(separator: " ").count * 4 / 3; r.contextFraction = 0.18
                t += 60
                c.messages += [u, r]
            }
            return c
        }

        let main = chat("Explain KV cache quantization", "memorychip", [(
            "What does quantizing the KV cache actually save, and what does it cost?",
            """
            The KV cache stores the keys and values of every token the model has already seen, so \
            each new token can attend to them without recomputing anything. It grows linearly with \
            the context length.

            **What you save.** Storing the cache in 8-bit instead of 16-bit roughly halves its memory. \
            On long contexts that is often the difference between fitting in memory or not.

            **What it costs.**
            - A small loss of precision in attention, usually invisible in normal chat.
            - Some extra work per token to convert values back before use.

            A quick way to see the memory side:

            ```python
            def kv_bytes(layers, kv_heads, head_dim, ctx, bytes_per_value):
                return 2 * layers * kv_heads * head_dim * ctx * bytes_per_value
            ```

            If you mostly chat with short prompts, keep the default. Turn it on when you need a long \
            context on a smaller Mac.
            """
        )])
        store.addChat(main)
        store.addChat(chat("Refactor a Swift actor", "swift"))
        store.addChat(chat("Summarize meeting notes", "doc.text"))
        store.addChat(chat("Regex for ISO dates", "textformat"))
        store.addChat(chat("Three-day itinerary", "map", project: trip))
        store.addChat(chat("Pastéis de nata recipe", "fork.knife", project: trip))
        store.addChat(chat("Related work outline", "books.vertical", project: thesis))
        return (store, main.id)
    }

    /// One chat, selected: either empty, or a question whose reply failed.
    static func singleChat(failed: Bool) -> (ChatStore, selected: UUID) {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("embershard-demo-\(UUID().uuidString)", isDirectory: true)
        let store = ChatStore(archive: ChatArchive(directory: dir))
        var c = Chat(modelPath: qwen7b.path)
        if failed {
            c.title = "Regex for ISO dates"
            c.icon = "textformat"
            var t = Date(timeIntervalSince1970: 1_797_000_000)
            var u = Message(role: "user", content: "Write a regex that matches ISO 8601 dates like 2026-12-18.")
            u.timestamp = t; t += 5
            var r = Message(role: "assistant", content: "", modelName: qwen7b.name)
            r.timestamp = t
            r.error = EngineError.modelLoadFailed.localizedDescription
            c.messages = [u, r]
        }
        store.addChat(c)
        return (store, c.id)
    }

    /// The sample chats plus an Arena chat with three models, selected.
    static func arenaChat(answered: Bool = true) -> (ChatStore, selected: UUID) {
        let (store, _) = chatStore()
        let models = [qwen7b, llama3b, smol]
        var c = Chat(kind: .compare, compareModels: models.map(\.path))
        c.icon = "rectangle.split.3x1.fill"
        if answered {
            c.title = "Arena: Explain recursion"
            let answers = [
                "Recursion is when you solve a big problem by solving a smaller copy of the same problem, "
                    + "again and again, until it is so small the answer is obvious. It is like opening "
                    + "nesting dolls: you keep opening the next one until you reach the tiny doll that "
                    + "does not open.",
                "Imagine standing in a long line and wanting to know your place, so you ask the person "
                    + "in front of you, who asks the person in front of them, and so on. When the first "
                    + "person says \"I'm number one\", everyone adds one and passes the answer back. "
                    + "That is recursion.",
                "Recursion means a function calls itself to solve a smaller part of a problem. It keeps "
                    + "going until it reaches a case simple enough to answer right away.",
            ]
            c.compareTurns = [CompareTurn(
                prompt: "Explain recursion to a ten-year-old in two sentences.",
                answers: zip(models, answers).map { m, text in
                    CompareAnswer(modelPath: m.path, modelName: m.name, text: text, done: true,
                                  tokenCount: text.split(separator: " ").count * 4 / 3, contextFraction: 0.01)
                })]
        }
        store.addChat(c)
        return (store, c.id)
    }

    /// The sample chats plus a Pomme chat, selected: empty, or one finished
    /// read-only request with its results.
    static func pommeChat(empty: Bool) -> (ChatStore, selected: UUID) {
        let (store, _) = chatStore()
        var c = Chat(modelPath: qwen7b.path, kind: .macos)
        c.icon = MacHelperChatView.appIcon
        if !empty {
            c.title = "Biggest files in Downloads"
            var t = Date(timeIntervalSince1970: 1_797_003_600)
            var u = Message(role: "user", content: "What are the biggest files in my Downloads folder?")
            u.timestamp = t; t += 12
            let tool = MacTool.by(.largestFiles)
            var r = Message(role: "assistant", content: "Top 6 files under Downloads total 9.4 GB.",
                            modelName: qwen7b.name)
            r.timestamp = t
            r.agentSteps = [AgentStep(title: tool.title, icon: tool.icon,
                                      content: "Top 6 files under Downloads total 9.4 GB.")]
            r.fileResults = ["Xcode_26.dmg", "holiday-2026.mov", "ubuntu-24.04-arm64.iso",
                             "dataset-backup.zip", "keynote-recording.mp4", "fonts.pkg"]
                .map { "/Demo/Downloads/" + $0 }
            r.tokenCount = 64; r.contextFraction = 0.01
            c.messages = [u, r]
        }
        store.addChat(c)
        return (store, c.id)
    }

    /// What Pomme shows before moving old downloads to the Trash.
    static let reviewPlan = MacActionPlan(
        kind: .trash,
        trashPaths: ["Zoom_6.2.pkg", "invoice-2026-03.pdf", "IMG_4031.heic", "old-slides.key"]
            .map { "/Demo/Downloads/" + $0 },
        confirmText: "Move 4 old Downloads to the Trash (~3.1 GB freed).")

    static func appState(selecting chatId: UUID?) -> AppState {
        let s = AppState(defaults: nil)
        if let chatId { s.openTab(chatId: chatId) }
        return s
    }
}
#endif
