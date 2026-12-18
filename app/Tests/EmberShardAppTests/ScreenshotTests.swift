import XCTest
import SwiftUI
import AppKit
@testable import EmberShardApp

// Renders the real views with demo data to PNG files, in light and dark mode,
// for the README. The windows stay off screen and only this process's own
// windows are captured, so it needs no Screen Recording permission.
//
//   EMBERSHARD_SCREENSHOTS=../docs/images swift test --filter ScreenshotTests
//
// Skipped unless EMBERSHARD_SCREENSHOTS names the output folder.
@MainActor
final class ScreenshotTests: XCTestCase {
    private var outDir: URL!

    override func setUp() async throws {
        guard let path = ProcessInfo.processInfo.environment["EMBERSHARD_SCREENSHOTS"], !path.isEmpty else {
            throw XCTSkip("set EMBERSHARD_SCREENSHOTS to an output folder to render screenshots")
        }
        outDir = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        _ = NSApplication.shared
    }

    func testRenderScreenshots() throws {
        for dark in [false, true] {
            let suffix = dark ? "dark" : "light"

            let (chats, selected) = DemoContent.chatStore()
            try render(app(chats: chats, models: DemoContent.modelStore(),
                           state: DemoContent.appState(selecting: selected)),
                       size: CGSize(width: 1280, height: 800), dark: dark, name: "chat-\(suffix)")

            let (emptyChats, _) = DemoContent.chatStore(empty: true)
            try render(app(chats: emptyChats, models: DemoContent.modelStore(empty: true),
                           state: DemoContent.appState(selecting: nil)),
                       size: CGSize(width: 1280, height: 800), dark: dark, name: "welcome-\(suffix)")

            // Not in the README; for reviewing the empty and error states.
            for failed in [false, true] {
                let (one, id) = DemoContent.singleChat(failed: failed)
                try render(app(chats: one, models: DemoContent.modelStore(),
                               state: DemoContent.appState(selecting: id)),
                           size: CGSize(width: 1280, height: 800), dark: dark,
                           name: "\(failed ? "error" : "new-chat")-\(suffix)")
            }

            for answered in [true, false] {
                let (store, id) = DemoContent.arenaChat(answered: answered)
                try render(app(chats: store, models: DemoContent.modelStore(),
                               state: DemoContent.appState(selecting: id)),
                           size: CGSize(width: 1280, height: 800), dark: dark,
                           name: "\(answered ? "arena" : "arena-new")-\(suffix)")
            }

            for empty in [true, false] {
                let (store, id) = DemoContent.pommeChat(empty: empty)
                try render(app(chats: store, models: DemoContent.modelStore(),
                               state: DemoContent.appState(selecting: id)),
                           size: CGSize(width: 1280, height: 800), dark: dark,
                           name: "\(empty ? "pomme" : "pomme-results")-\(suffix)")
            }

            // The review step on its own: it only appears while a request waits for an answer.
            try render(PommeReviewCard(plan: DemoContent.reviewPlan, accent: Theme.ember,
                                       onDecline: {}, onAccept: {})
                        .tint(Theme.ember)
                        .padding(Theme.Space.xl)
                        .background(Theme.canvas)
                        .environments(chats: chats, models: DemoContent.modelStore(),
                                      state: DemoContent.appState(selecting: nil)),
                       size: CGSize(width: 760, height: 420), dark: dark, sheet: true,
                       name: "pomme-review-\(suffix)")

            for tab in [SettingsView.Tab.models, .display] {
                try render(SettingsSheet(tab: tab)
                            .background(Theme.canvas)
                            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                            .environments(chats: chats, models: DemoContent.modelStore(),
                                          state: DemoContent.appState(selecting: nil)),
                           size: CGSize(width: 680, height: 560), dark: dark, sheet: true,
                           name: "settings-\(tab.rawValue.lowercased())-\(suffix)")
            }
        }
    }

    private func app(chats: ChatStore, models: LocalModelStore, state: AppState) -> some View {
        ContentView().environments(chats: chats, models: models, state: state)
    }

    /// `sheet`: a borderless window with clear corners, drawn like a sheet.
    private func render<V: View>(_ view: V, size: CGSize, dark: Bool, sheet: Bool = false, name: String) throws {
        let style: NSWindow.StyleMask = sheet
            ? [.borderless]
            : [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView]
        let window = ShotWindow(contentRect: CGRect(origin: CGPoint(x: -20_000, y: -20_000), size: size),
                                styleMask: style, backing: .buffered, defer: false)
        if sheet { window.isOpaque = false; window.backgroundColor = .clear }
        window.isReleasedWhenClosed = false
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        window.contentView = NSHostingView(rootView: view.frame(width: size.width, height: size.height))
        window.orderFrontRegardless()                              // off screen, see ShotWindow
        RunLoop.main.run(until: Date().addingTimeInterval(0.8))   // let SwiftUI settle

        // The window server's image of our own window: unlike cacheDisplay it
        // includes the sidebar, materials and window controls. Capturing a
        // window of this process needs no Screen Recording permission.
        let image = try XCTUnwrap(CGWindowListCreateImage(
            .null, .optionIncludingWindow, CGWindowID(window.windowNumber),
            [.boundsIgnoreFraming, .bestResolution]))
        window.close()
        let png = try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
        try png.write(to: outDir.appendingPathComponent("\(name).png"))
    }
}

/// A window that stays where it is put (off screen) and draws as the active window.
private final class ShotWindow: NSWindow {
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect { frameRect }
    override var isKeyWindow: Bool { true }
    override var isMainWindow: Bool { true }
}

private extension View {
    @MainActor
    func environments(chats: ChatStore, models: LocalModelStore, state: AppState) -> some View {
        self.environmentObject(chats)
            .environmentObject(models)
            .environmentObject(state)
            .environmentObject(SkillsStore(defaults: nil))
            .environmentObject(UpdateChecker())
            .environmentObject(HardwareScanner(info: DemoContent.hardware))
            .environmentObject(HFAvatarStore(online: false))
            .environmentObject(ModelDownloader.shared)
            .environment(\.locale, Locale(identifier: "en_US"))
            .environment(\.timeZone, TimeZone(identifier: "UTC")!)
            .environment(\.controlActiveState, .key)
    }
}
