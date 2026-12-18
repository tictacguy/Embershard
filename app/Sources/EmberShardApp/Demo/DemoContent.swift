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

    static func appState(selecting chatId: UUID?) -> AppState {
        let s = AppState(defaults: nil)
        if let chatId { s.openTab(chatId: chatId) }
        return s
    }
}
#endif
