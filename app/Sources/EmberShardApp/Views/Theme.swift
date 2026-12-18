import SwiftUI
import AppKit

// Design tokens shared by every screen. Views use these instead of literal
// numbers and colors, so spacing, shape and color stay consistent in light and
// dark mode. Text uses the system text styles (.body, .callout, …), so it
// follows the user's text size settings.
enum Theme {
    enum Space {
        static let xxs: CGFloat = 2
        static let xs: CGFloat = 4
        static let s: CGFloat = 8
        static let m: CGFloat = 12
        static let l: CGFloat = 16
        static let xl: CGFloat = 24
        static let xxl: CGFloat = 40
    }

    enum Radius {
        static let s: CGFloat = 6
        static let m: CGFloat = 10
        static let l: CGFloat = 14
        static let xl: CGFloat = 18
    }

    /// Width of the conversation column: long lines are hard to read.
    static let readingWidth: CGFloat = 760

    /// The default accent. White text on it has a contrast ratio above 4.5:1.
    static let ember = Color(red: 0xC2 / 255, green: 0x41 / 255, blue: 0x0C / 255)   // #C2410C

    /// Accent presets offered in Settings, ember first.
    static let accentPresets: [(name: String, color: Color)] = [
        ("Ember", ember),
        ("Blue", Color(red: 0x1D / 255, green: 0x5F / 255, blue: 0xD6 / 255)),
        ("Green", Color(red: 0x15 / 255, green: 0x80 / 255, blue: 0x3D / 255)),
        ("Purple", Color(red: 0x6D / 255, green: 0x28 / 255, blue: 0xD9 / 255)),
        ("Graphite", Color(red: 0x4B / 255, green: 0x55 / 255, blue: 0x63 / 255)),
    ]

    // Surfaces, from back to front. All follow light and dark mode.
    static let canvas = Color(nsColor: .windowBackgroundColor)
    static let surface = Color(nsColor: .controlBackgroundColor)
    static let fill = Color.primary.opacity(0.05)
    static let fillHover = Color.primary.opacity(0.08)
    static let hairline = Color(nsColor: .separatorColor)
}

extension Color {
    /// Black or white, whichever has more contrast on this color (WCAG relative
    /// luminance), so text stays readable whatever accent the user picks.
    var readableForeground: Color {
        guard let c = NSColor(self).usingColorSpace(.sRGB) else { return .white }
        func lin(_ v: CGFloat) -> CGFloat { v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4) }
        let l = 0.2126 * lin(c.redComponent) + 0.7152 * lin(c.greenComponent) + 0.0722 * lin(c.blueComponent)
        // Contrast with white is 1.05 / (l + 0.05); with black (l + 0.05) / 0.05.
        return 1.05 / (l + 0.05) >= (l + 0.05) / 0.05 ? .white : .black
    }
}

/// A rounded panel on the surface color with a hairline border.
struct CardBackground: ViewModifier {
    var radius: CGFloat = Theme.Radius.l
    func body(content: Content) -> some View {
        content
            .background(Theme.surface, in: RoundedRectangle(cornerRadius: radius, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: radius, style: .continuous)
                .strokeBorder(Theme.hairline.opacity(0.6), lineWidth: 1))
    }
}

extension View {
    func card(radius: CGFloat = Theme.Radius.l) -> some View { modifier(CardBackground(radius: radius)) }
}
