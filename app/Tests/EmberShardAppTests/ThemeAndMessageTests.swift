import XCTest
import SwiftUI
@testable import EmberShardApp

final class ThemeAndMessageTests: XCTestCase {
    func testTextOnAccentStaysReadable() {
        for preset in Theme.accentPresets {
            XCTAssertTrue(preset.color.readableForeground.matches(.white), "\(preset.name) should take white text")
        }
        XCTAssertTrue(Color(red: 1, green: 0.85, blue: 0.2).readableForeground.matches(.black), "yellow takes black text")
        XCTAssertTrue(Color.white.readableForeground.matches(.black))
    }

    func testMessageSavedBeforeErrorFieldStillDecodes() throws {
        let old = #"{"id":"\#(UUID().uuidString)","role":"assistant","content":"Hi","timestamp":0}"#
        let msg = try JSONDecoder().decode(Message.self, from: Data(old.utf8))
        XCTAssertEqual(msg.content, "Hi")
        XCTAssertEqual(msg.error, "")
    }

    func testErrorRoundTrips() throws {
        var msg = Message(role: "assistant")
        msg.error = "The model could not be loaded."
        let back = try JSONDecoder().decode(Message.self, from: JSONEncoder().encode(msg))
        XCTAssertEqual(back.error, msg.error)
    }
}
