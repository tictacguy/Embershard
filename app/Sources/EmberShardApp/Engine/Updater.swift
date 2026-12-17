import Foundation
import Sparkle

// Software updates through Sparkle 2.
//
// The appcast is published on the project site (SUFeedURL in Info.plist). Every
// update is checked against the EdDSA public key in Info.plist (SUPublicEDKey)
// before it is installed, so a tampered download is refused even though the app
// is not signed with an Apple Developer ID. Sparkle downloads, verifies,
// replaces the app in place and relaunches it.
@MainActor
final class Updater: ObservableObject {
    static let shared = Updater()

    @Published private(set) var canCheckForUpdates = false
    private let controller: SPUStandardUpdaterController?

    private init() {
        // A development binary run straight from `swift build` has no Info.plist,
        // hence no feed and no key: leave Sparkle off there.
        let info = Bundle.main.infoDictionary
        guard info?["SUFeedURL"] != nil, info?["SUPublicEDKey"] != nil else {
            controller = nil
            return
        }
        let c = SPUStandardUpdaterController(startingUpdater: true,
                                             updaterDelegate: nil,
                                             userDriverDelegate: nil)
        controller = c
        c.updater.publisher(for: \.canCheckForUpdates).assign(to: &$canCheckForUpdates)
    }

    var isAvailable: Bool { controller != nil }

    var automaticallyChecks: Bool {
        get { controller?.updater.automaticallyChecksForUpdates ?? false }
        set {
            objectWillChange.send()
            controller?.updater.automaticallyChecksForUpdates = newValue
        }
    }

    func checkForUpdates() { controller?.checkForUpdates(nil) }
}
