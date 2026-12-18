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

    func testArenaTurnSavedBeforeErrorFieldStillDecodes() throws {
        let json = """
        {"id":"\(UUID().uuidString)","prompt":"Hi","answers":[{"id":"\(UUID().uuidString)",
         "modelPath":"/m.gguf","modelName":"M","text":"Hello","done":true,"tokenCount":3,"contextFraction":0.1}]}
        """
        let turn = try JSONDecoder().decode(CompareTurn.self, from: Data(json.utf8))
        XCTAssertEqual(turn.answers.first?.text, "Hello")
        XCTAssertNil(turn.answers.first?.error)
    }

    func testArenaAnswerErrorRoundTrips() throws {
        var ans = CompareAnswer(modelPath: "/m.gguf", modelName: "M", text: "", done: true)
        ans.error = "This model could not be loaded."
        let turn = CompareTurn(prompt: "Hi", answers: [ans])
        let back = try JSONDecoder().decode(CompareTurn.self, from: JSONEncoder().encode(turn))
        XCTAssertEqual(back.answers.first?.error, "This model could not be loaded.")
    }

    func testCountReadsAsASentence() {
        XCTAssertEqual(MacToolbox.count(1, "item", "items"), "1 item")
        XCTAssertEqual(MacToolbox.count(0, "item", "items"), "0 items")
        XCTAssertEqual(MacToolbox.count(3, "file", "files"), "3 files")
    }
}
