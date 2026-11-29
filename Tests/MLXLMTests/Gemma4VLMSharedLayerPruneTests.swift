// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// KV-shared layer pruning on the VLM `Gemma4` text backbone (goodmai/basalt#939), the
/// class E2B/E4B checkpoints load as. Kept rows must get the full forward's logits
/// (float32) and the caches must be bitwise identical.
struct Gemma4VLMSharedLayerPruneTests {

    static let vocabulary = 200

    /// The `Gemma4ChunkedPrefillTests` config in float32: 6 layers
    /// `[sliding, sliding, full] x 2`, the last 2 (one of each type) KV-shared, a sliding
    /// window of 8 under a 13-token prompt, per-layer inputs on.
    private static func makeModel() throws -> Gemma4 {
        let json = """
            {
                "text_config": {
                    "hidden_size": 64,
                    "num_hidden_layers": 6,
                    "intermediate_size": 128,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 16,
                    "global_head_dim": 32,
                    "vocab_size": \(vocabulary),
                    "vocab_size_per_layer_input": \(vocabulary),
                    "num_kv_shared_layers": 2,
                    "hidden_size_per_layer_input": 8,
                    "sliding_window": 8,
                    "sliding_window_pattern": 3,
                    "max_position_embeddings": 4096
                },
                "vision_config": {
                    "num_hidden_layers": 1,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_attention_heads": 2,
                    "head_dim": 8,
                    "position_embedding_size": 64
                }
            }
            """
        let config = try JSONDecoder().decode(Gemma4Configuration.self, from: Data(json.utf8))
        let model = withRandomState(MLXRandom.RandomState(seed: 939)) { Gemma4(config) }
        eval(model)
        return model
    }

    private static func tokens(_ count: Int, from start: Int = 0) -> MLXArray {
        MLXArray((start ..< start + count).map { Int32(($0 * 7 + 3) % (vocabulary - 1)) })
    }

    private static func identical(_ a: [KVCache], _ b: [KVCache]) -> Bool {
        a.count == b.count
            && zip(a, b).allSatisfy { left, right in
                left.offset == right.offset && left.state.count == right.state.count
                    && zip(left.state, right.state).allSatisfy {
                        $0.shape == $1.shape
                            && allClose($0, $1, rtol: 0, atol: 0).item(Bool.self)
                    }
            }
    }

    private static func maxDrift(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    @Test(
        "Kept trailing rows of the text backbone match the full forward and the caches stay bitwise identical",
        arguments: [1, 3])
    func keptRowsMatchFullForward(keep: Int) throws {
        let languageModel = try Self.makeModel().languageModel
        let fullCache = try languageModel.newCache(parameters: nil)
        let prunedCache = try languageModel.newCache(parameters: nil)

        for chunk in [Self.tokens(13), Self.tokens(5, from: 13)] {
            let full = languageModel(chunk[.newAxis], cache: fullCache).logits
            let pruned = languageModel(chunk[.newAxis], cache: prunedCache, logitsToKeep: keep)
                .logits
            eval(full, pruned)

            #expect(pruned.shape == [1, keep, Self.vocabulary])
            #expect(Self.maxDrift(pruned, full[0..., (full.dim(1) - keep)..., 0...]) < 1e-4)
            #expect(Self.identical(fullCache, prunedCache))
        }
    }

    @Test("Unchunked lastRowLogitsOnly prefill returns one row equal to the full prefill's last row")
    func unchunkedLastRowPrefill() throws {
        let model = try Self.makeModel()
        let input = LMInput(tokens: Self.tokens(13)[.newAxis])
        let prefill = PrefillParameters(chunking: .unchunked)
        var lastRow = prefill
        lastRow.lastRowLogitsOnly = true

        let fullCache = try model.newCache(parameters: nil)
        let prunedCache = try model.newCache(parameters: nil)
        guard
            case .logits(let full) = try model.prepare(
                input, cache: fullCache, state: nil, prefill: prefill),
            case .logits(let pruned) = try model.prepare(
                input, cache: prunedCache, state: nil, prefill: lastRow)
        else {
            Issue.record("Gemma4.prepare returns logits")
            return
        }
        eval(full.logits, pruned.logits)

        #expect(full.logits.dim(1) == 13)
        #expect(pruned.logits.shape == [1, 1, Self.vocabulary])
        #expect(
            Self.maxDrift(pruned.logits[0..., -1, 0...], full.logits[0..., -1, 0...]) < 1e-4)
        #expect(Self.identical(fullCache, prunedCache))
    }
}
