import Foundation

// On-disk storage for chats and projects (chats.json), built so that a bad file
// or an interrupted write never costs the user their history:
//
// - writes are atomic (temporary file, then rename) and happen on a serial
//   background queue, so the UI never waits on the disk;
// - before the first write of each launch, the current file is copied into
//   backups/, keeping the newest `keepBackups` copies;
// - a file that cannot be read is moved aside under a dated name, never
//   overwritten, and the newest readable backup is used instead;
// - a damaged chat or message is skipped on its own instead of taking the
//   whole file (or the whole chat) with it, and the original file is kept
//   aside so nothing is lost for good.
//
// Chats are private: the folders are 0700 and every file written here is 0600,
// including files created by older versions, which are tightened on launch.
final class ChatArchive {
    struct Snapshot: Codable {
        var projects: [Project]
        var chats: [Chat]
    }

    enum LoadResult {
        case fresh                                        // no file yet
        case loaded(Snapshot)
        case partial(Snapshot, skipped: Int, keptAt: URL) // some items could not be read
        case recovered(Snapshot, from: URL, keptAt: URL)  // file unreadable, backup used
        case unreadable(keptAt: URL)                      // file and backups unreadable
    }

    static let keepBackups = 5

    let directory: URL
    var file: URL { directory.appendingPathComponent("chats.json") }
    var backupDirectory: URL { directory.appendingPathComponent("backups", isDirectory: true) }

    private let queue = DispatchQueue(label: "embershard.chat-archive")
    private var backedUpThisLaunch = false
    private let fm = FileManager.default

    init(directory: URL) {
        self.directory = directory
        makePrivateDirectory(directory)
        makePrivateDirectory(backupDirectory)
        for url in [file] + backups() where fm.fileExists(atPath: url.path) { makePrivateFile(url) }
    }

    // MARK: Loading

    func load() -> LoadResult {
        guard fm.fileExists(atPath: file.path) else { return .fresh }
        if let data = try? Data(contentsOf: file), let (snap, skipped) = Self.decode(data) {
            if skipped == 0 { return .loaded(snap) }
            let kept = keepAside(file, reason: "partly-unreadable")
            return .partial(snap, skipped: skipped, keptAt: kept)
        }
        // The file is unreadable: keep it, never write over it, and fall back to
        // the newest backup that can be read.
        let kept = keepAside(file, reason: "unreadable", move: true)
        for backup in backups() {
            if let data = try? Data(contentsOf: backup), let (snap, _) = Self.decode(data) {
                return .recovered(snap, from: backup, keptAt: kept)
            }
        }
        return .unreadable(keptAt: kept)
    }

    /// Decodes a snapshot, skipping items that cannot be read. Returns nil only
    /// when the data is not a snapshot at all.
    static func decode(_ data: Data) -> (Snapshot, skipped: Int)? {
        let counter = SkipCounter()
        let decoder = JSONDecoder()
        decoder.userInfo[.skipCounter] = counter
        guard let lossy = try? decoder.decode(LossySnapshot.self, from: data) else { return nil }
        return (Snapshot(projects: lossy.projects, chats: lossy.chats), counter.count)
    }

    // MARK: Saving

    /// Queues an atomic write of `snapshot`. Safe to call often: writes happen
    /// in order on a background queue.
    func save(_ snapshot: Snapshot) {
        queue.async { self.write(snapshot) }
    }

    /// Waits until every queued write has reached the disk (call before quitting).
    func flush() {
        queue.sync {}
    }

    private func write(_ snapshot: Snapshot) {
        guard let data = try? JSONEncoder().encode(snapshot) else { return }
        if !backedUpThisLaunch {
            backedUpThisLaunch = true
            backUpCurrentFile()
        }
        do {
            try data.write(to: file, options: .atomic)
            makePrivateFile(file)
        } catch {
            NSLog("Embershard: could not save chats: \(error.localizedDescription)")
        }
    }

    // MARK: Backups

    /// Backups, newest first.
    func backups() -> [URL] {
        let urls = (try? fm.contentsOfDirectory(at: backupDirectory, includingPropertiesForKeys: nil)) ?? []
        return urls.filter { $0.pathExtension == "json" }
                   .sorted { $0.lastPathComponent > $1.lastPathComponent }
    }

    private func backUpCurrentFile() {
        guard fm.fileExists(atPath: file.path) else { return }
        makePrivateDirectory(backupDirectory)
        let dest = backupDirectory.appendingPathComponent("chats-\(Self.stamp()).json")
        try? fm.copyItem(at: file, to: dest)
        makePrivateFile(dest)
        for old in backups().dropFirst(Self.keepBackups) { try? fm.removeItem(at: old) }
    }

    @discardableResult
    private func keepAside(_ url: URL, reason: String, move: Bool = false) -> URL {
        let dest = directory.appendingPathComponent("chats.\(reason)-\(Self.stamp()).json")
        if move { try? fm.moveItem(at: url, to: dest) } else { try? fm.copyItem(at: url, to: dest) }
        makePrivateFile(dest)
        return dest
    }

    // MARK: Permissions

    private func makePrivateDirectory(_ url: URL) {
        try? fm.createDirectory(at: url, withIntermediateDirectories: true,
                                attributes: [.posixPermissions: 0o700])
        try? fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
    }

    private func makePrivateFile(_ url: URL) {
        try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
    }

    // Sortable and unique enough: two backups in the same millisecond are not a concern.
    private static func stamp() -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone(identifier: "UTC")
        f.dateFormat = "yyyyMMdd'T'HHmmss.SSS'Z'"
        return f.string(from: Date())
    }
}

// MARK: - Lossy decoding

/// Counts the items skipped while decoding one file.
final class SkipCounter { var count = 0 }

extension CodingUserInfoKey {
    static let skipCounter = CodingUserInfoKey(rawValue: "embershard.skipCounter")!
}

/// Decodes a T, or records a skip and yields nil, so one bad element does not
/// fail the array around it.
struct Lossy<T: Decodable>: Decodable {
    let value: T?
    init(from decoder: Decoder) throws {
        do {
            value = try T(from: decoder)
        } catch {
            value = nil
            (decoder.userInfo[.skipCounter] as? SkipCounter)?.count += 1
        }
    }
}

extension KeyedDecodingContainer {
    /// An array where unreadable elements are skipped (and counted) instead of
    /// failing the whole array. A missing key gives an empty array; a value that
    /// is not an array at all still throws, so the caller can treat it as damaged.
    func decodeLossyArray<T: Decodable>(_ type: T.Type, forKey key: Key) throws -> [T] {
        try decodeIfPresent([Lossy<T>].self, forKey: key)?.compactMap(\.value) ?? []
    }
}

private struct LossySnapshot: Decodable {
    let projects: [Project]
    let chats: [Chat]
    enum CodingKeys: String, CodingKey { case projects, chats }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        guard c.contains(.chats) || c.contains(.projects) else {
            throw DecodingError.dataCorrupted(.init(codingPath: [], debugDescription: "not a chat archive"))
        }
        projects = try c.decodeLossyArray(Project.self, forKey: .projects)
        chats    = try c.decodeLossyArray(Chat.self, forKey: .chats)
    }
}
