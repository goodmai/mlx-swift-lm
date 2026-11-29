// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLXLMCommon

/// Large agent edits must parse, framing work must stay linear in the call
/// size, and an end tag inside a Gemma escaped string must not close the call.
struct ToolCallLargePayloadTests {
    private static let editTools: [[String: any Sendable]] = [
        ["function": ["name": "edit"] as [String: any Sendable]]
    ]

    private static func jsonEdit(_ text: String) -> String {
        #"<tool_call>{"name":"edit","arguments":{"text":""# + text + #""}}</tool_call>"#
    }

    @Test("A 70 KiB call parses under the default limit", arguments: [false, true])
    func seventyKiBCallParses(declareTools: Bool) throws {
        let text = String(repeating: "x", count: 70 * 1024)
        let processor = ToolCallProcessor(
            format: .json, tools: declareTools ? Self.editTools : nil)

        _ = processor.processChunk(Self.jsonEdit(text))
        processor.processEOS()

        #expect(processor.rejectedToolCalls.isEmpty)
        let call = try #require(processor.toolCalls.first)
        #expect(processor.toolCalls.count == 1)
        #expect(call.function.arguments["text"] == .string(text))
    }

    @Test("A call above the limit is rejected", arguments: [false, true])
    func callAboveLimitIsRejected(declareTools: Bool) {
        let processor = ToolCallProcessor(
            format: .json, tools: declareTools ? Self.editTools : nil,
            maximumToolCallBufferByteCount: 65_536)

        _ = processor.processChunk(Self.jsonEdit(String(repeating: "x", count: 70 * 1024)))
        processor.processEOS()

        #expect(processor.toolCalls.isEmpty)
        #expect(processor.rejectedToolCalls.map(\.reason) == [.resourceLimitExceeded])
    }

    @Test("A call above the default 1 MiB limit is rejected")
    func callAboveDefaultLimitIsRejected() {
        let processor = ToolCallProcessor(format: .json)

        _ = processor.processChunk(Self.jsonEdit(String(repeating: "x", count: 1_048_576)))
        processor.processEOS()

        #expect(processor.toolCalls.isEmpty)
        #expect(processor.rejectedToolCalls.map(\.reason) == [.resourceLimitExceeded])
    }

    @Test("A 512 KiB argument streamed one character at a time parses")
    func characterStreamedLargeArgument() throws {
        let text = String(repeating: "a", count: 512 * 1024)
        let processor = ToolCallProcessor(format: .json)

        var visible = ""
        for character in Self.jsonEdit(text) {
            visible += processor.processChunk(String(character)) ?? ""
        }
        processor.processEOS()

        #expect(visible.isEmpty)
        #expect(processor.rejectedToolCalls.isEmpty)
        let call = try #require(processor.toolCalls.first)
        #expect(call.function.arguments["text"] == .string(text))
    }

    /// Feeds `frame` one byte at a time and returns the bytes the search
    /// examined, failing unless the frame closes exactly at its end.
    private static func examinedBytes(_ frame: String, endTag: String, escapeMarker: String?)
        -> Int
    {
        var search = ToolCallFrameEndSearch(endTag: endTag, escapeMarker: escapeMarker)
        var buffer = ""
        var closedAt: Int?
        for character in frame {
            buffer.append(character)
            if let end = search.frameEnd(in: buffer) {
                closedAt = buffer.utf8.distance(from: buffer.utf8.startIndex, to: end)
                break
            }
        }
        #expect(closedAt == frame.utf8.count)
        return search.examinedByteCount
    }

    @Test("Frame search work is linear in the call size")
    func frameSearchIsLinear() {
        let small = String(repeating: "a", count: 64 * 1024)
        let large = String(repeating: "a", count: 512 * 1024)

        for (frame, endTag, marker) in [
            (Self.jsonEdit, "</tool_call>", nil as String?),
            ({ #"<|tool_call>call:edit{text:<|"|>"# + $0 + #"<|"|>}<tool_call|>"# },
             "<tool_call|>", #"<|"|>"#),
        ] as [((String) -> String, String, String?)] {
            let smallWork = Self.examinedBytes(frame(small), endTag: endTag, escapeMarker: marker)
            let largeWork = Self.examinedBytes(frame(large), endTag: endTag, escapeMarker: marker)
            // Each byte is examined at most once per tag byte; a full rescan per
            // chunk would cost about n²/2 bytes instead.
            #expect(largeWork <= 16 * frame(large).utf8.count)
            #expect(Double(largeWork) <= 8.5 * Double(smallWork))
        }
    }

    @Test(
        "A Gemma end tag inside an escaped string stays data",
        arguments: [
            (
                ToolCallFormat.gemma4,
                #"<|tool_call>call:edit{text:<|"|>see <tool_call|> here<|"|>}<tool_call|>"#,
                "see <tool_call|> here"
            ),
            (
                ToolCallFormat.gemma,
                "<start_function_call>call:edit{text:<escape>see <end_function_call> here<escape>}<end_function_call>",
                "see <end_function_call> here"
            ),
        ])
    func gemmaEscapedEndTag(format: ToolCallFormat, content: String, expected: String) throws {
        let parsed = try #require(format.createParser().parse(content: content, tools: nil))
        #expect(parsed.function.arguments["text"] == .string(expected))

        let whole = [content]
        let streamed = content.map { String($0) }
        for chunks in [whole, streamed] {
            for tools in [nil, Self.editTools] {
                let processor = ToolCallProcessor(format: format, tools: tools)
                var visible = ""
                for chunk in chunks {
                    visible += processor.processChunk(chunk) ?? ""
                }
                visible += processor.processEOS(returnBufferedText: true) ?? ""

                #expect(visible.isEmpty)
                #expect(processor.rejectedToolCalls.isEmpty)
                #expect(processor.toolCalls.count == 1)
                let call = try #require(processor.toolCalls.first)
                #expect(call.function.name == "edit")
                #expect(call.function.arguments["text"] == .string(expected))
            }
        }
    }

    @Test("A repeated non-string XML parameter keeps its first value")
    func repeatedParameterFirstWinsForNonStrings() throws {
        let tools: [[String: any Sendable]] = [
            [
                "function": [
                    "name": "edit",
                    "parameters": [
                        "type": "object",
                        "properties": [
                            "count": ["type": "integer"] as [String: any Sendable],
                            "note": ["type": "string"] as [String: any Sendable],
                        ] as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable]
            ]
        ]
        let content =
            "<tool_call><function=edit><parameter=count>1</parameter><parameter=count>2</parameter>"
            + "<parameter=note>a</parameter><parameter=note>b</parameter></function></tool_call>"

        let call = try #require(
            ToolCallFormat.xmlFunction.createParser().parse(content: content, tools: tools))
        #expect(call.function.arguments["count"] == .int(1))
        #expect(call.function.arguments["note"] == .string("b"))
    }
}
