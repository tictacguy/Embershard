import XCTest
@testable import EmberShardApp

final class ChatArchiveTests: XCTestCase {
    private var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ChatArchiveTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: dir)
    }

    private func chat(_ title: String, messages: [String]) -> Chat {
        var c = Chat()
        c.title = title
        c.messages = messages.map { Message(role: "user", content: $0) }
        return c
    }

    private func snapshot(_ chats: [Chat]) -> ChatArchive.Snapshot {
        ChatArchive.Snapshot(projects: [Project(name: "P")], chats: chats)
    }

    /// Saves through one archive (one "launch") and waits for the write.
    private func saveAndFlush(_ snap: ChatArchive.Snapshot) {
        let a = ChatArchive(directory: dir)
        a.save(snap)
        a.flush()
    }

    private func json(_ snap: ChatArchive.Snapshot) throws -> [String: Any] {
        let data = try JSONEncoder().encode(snap)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    private func writeRaw(_ obj: Any) throws {
        let data = try JSONSerialization.data(withJSONObject: obj)
        try data.write(to: dir.appendingPathComponent("chats.json"))
    }

    private func setAsideFiles() -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? [])
            .filter { $0.hasPrefix("chats.") && $0 != "chats.json" }
    }

    func testFreshDirectory() {
        guard case .fresh = ChatArchive(directory: dir).load() else { return XCTFail("expected fresh") }
    }

    func testRoundTrip() {
        saveAndFlush(snapshot([chat("a", messages: ["1", "2"]), chat("b", messages: ["3"])]))
        guard case .loaded(let snap) = ChatArchive(directory: dir).load() else { return XCTFail("expected loaded") }
        XCTAssertEqual(snap.chats.map(\.title), ["a", "b"])
        XCTAssertEqual(snap.chats[0].messages.map(\.content), ["1", "2"])
        XCTAssertEqual(snap.projects.count, 1)
    }

    func testDeletingEveryChatIsSaved() {
        saveAndFlush(snapshot([chat("a", messages: ["1"])]))
        saveAndFlush(ChatArchive.Snapshot(projects: [], chats: []))
        guard case .loaded(let snap) = ChatArchive(directory: dir).load() else { return XCTFail("expected loaded") }
        XCTAssertTrue(snap.chats.isEmpty)
    }

    func testOneBadMessageDoesNotEmptyTheChat() throws {
        var obj = try json(snapshot([chat("a", messages: ["keep 1", "bad", "keep 2"])]))
        var chats = try XCTUnwrap(obj["chats"] as? [[String: Any]])
        var messages = try XCTUnwrap(chats[0]["messages"] as? [[String: Any]])
        messages[1].removeValue(forKey: "role")          // required field
        chats[0]["messages"] = messages
        obj["chats"] = chats
        try writeRaw(obj)

        guard case .partial(let snap, let skipped, let kept) = ChatArchive(directory: dir).load() else {
            return XCTFail("expected partial")
        }
        XCTAssertEqual(skipped, 1)
        XCTAssertEqual(snap.chats[0].messages.map(\.content), ["keep 1", "keep 2"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: kept.path), "original kept aside")
    }

    func testOneBadChatDoesNotLoseTheOthers() throws {
        var obj = try json(snapshot([chat("a", messages: ["1"]), chat("b", messages: ["2"])]))
        var chats = try XCTUnwrap(obj["chats"] as? [[String: Any]])
        chats[0]["id"] = "not a uuid"
        obj["chats"] = chats
        try writeRaw(obj)

        guard case .partial(let snap, let skipped, _) = ChatArchive(directory: dir).load() else {
            return XCTFail("expected partial")
        }
        XCTAssertEqual(skipped, 1)
        XCTAssertEqual(snap.chats.map(\.title), ["b"])
    }

    func testUnreadableFileFallsBackToBackupAndIsKept() throws {
        saveAndFlush(snapshot([chat("first", messages: ["1"])]))
        saveAndFlush(snapshot([chat("second", messages: ["2"])]))   // backs up "first"
        try Data("{ this is not json".utf8).write(to: dir.appendingPathComponent("chats.json"))

        guard case .recovered(let snap, _, let kept) = ChatArchive(directory: dir).load() else {
            return XCTFail("expected recovered")
        }
        XCTAssertEqual(snap.chats.map(\.title), ["first"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: kept.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: dir.appendingPathComponent("chats.json").path),
                       "the unreadable file is moved aside, so the next save cannot overwrite it")
    }

    func testWriteCutOffHalfwayFallsBackToBackup() throws {
        saveAndFlush(snapshot([chat("first", messages: ["1"])]))
        saveAndFlush(snapshot([chat("second", messages: ["2"])]))   // backs up "first"
        let file = dir.appendingPathComponent("chats.json")
        let full = try Data(contentsOf: file)
        try full.prefix(full.count / 2).write(to: file)              // as if the write stopped midway

        guard case .recovered(let snap, _, let kept) = ChatArchive(directory: dir).load() else {
            return XCTFail("expected recovered")
        }
        XCTAssertEqual(snap.chats.map(\.title), ["first"])
        XCTAssertEqual(try Data(contentsOf: kept), full.prefix(full.count / 2), "the cut-off file is kept as it was")
    }

    func testLastQueuedSaveWins() {
        let a = ChatArchive(directory: dir)
        for i in 0..<50 { a.save(snapshot([chat("v\(i)", messages: ["\(i)"])])) }
        a.flush()
        guard case .loaded(let snap) = ChatArchive(directory: dir).load() else { return XCTFail("expected loaded") }
        XCTAssertEqual(snap.chats.map(\.title), ["v49"])
    }

    func testLargeHistoryRoundTrip() {
        let text = String(repeating: "Some reply text with ünïcödé and emoji 🙂. ", count: 5)
        let chats = (0..<100).map { c in chat("chat \(c)", messages: (0..<500).map { "\($0) \(text)" }) }
        saveAndFlush(snapshot(chats))
        guard case .loaded(let snap) = ChatArchive(directory: dir).load() else { return XCTFail("expected loaded") }
        XCTAssertEqual(snap.chats.count, 100)
        XCTAssertEqual(snap.chats.reduce(0) { $0 + $1.messages.count }, 50_000)
        XCTAssertEqual(snap.chats[99].messages[499].content, "499 \(text)")
    }

    func testChatsThatAreNotAnArrayAreNotTreatedAsEmpty() throws {
        try writeRaw(["projects": [], "chats": "oops"])
        guard case .unreadable(let kept) = ChatArchive(directory: dir).load() else {
            return XCTFail("expected unreadable")
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: kept.path))
        XCTAssertEqual(setAsideFiles().count, 1)
    }

    func testBackupsAreRotated() {
        for i in 0..<(ChatArchive.keepBackups + 3) {
            saveAndFlush(snapshot([chat("v\(i)", messages: [])]))
            Thread.sleep(forTimeInterval: 0.002)   // distinct timestamps
        }
        XCTAssertEqual(ChatArchive(directory: dir).backups().count, ChatArchive.keepBackups)
    }
}
