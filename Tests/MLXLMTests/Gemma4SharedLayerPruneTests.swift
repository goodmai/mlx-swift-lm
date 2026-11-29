// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

/// KV-shared layer pruning on `Gemma4TextModel` (goodmai/basalt#939).
///
/// With `logitsToKeep` (or `PrefillParameters.lastRowLogitsOnly` through `prepare`) the
/// KV-shared layers run on the kept trailing rows only. Those rows must get the logits of
/// the full forward (float32, so the only drift is the 1-row vs L-row kernels), and the
/// caches must be bitwise identical: shared layers write no cache, and the layers that do
/// still see every row.
struct Gemma4SharedLayerPruneTests {

    static let vocabulary = 128

    /// 6 layers, `[sliding, sliding, full] x 2`, the last 3 KV-shared, so both attention
    /// types reach the shared tail. A sliding window of 8 under a 13-token prompt makes the
    /// sliding mask an explicit array while the full mask stays symbolic causal; per-layer
    /// inputs are on.
    private static func makeModel() throws -> Gemma4TextModel {
        let json = """
            {
              "model_type": "gemma4_text",
              "hidden_size": 64,
              "num_hidden_layers": 6,
              "intermediate_size": 128,
              "num_attention_heads": 4,
              "num_key_value_heads": 2,
              "head_dim": 16,
              "global_head_dim": 32,
              "num_kv_shared_layers": 3,
              "hidden_size_per_layer_input": 16,
              "vocab_size": \(vocabulary),
              "vocab_size_per_layer_input": \(vocabulary),
              "sliding_window": 8,
              "sliding_window_pattern": 3,
              "use_double_wide_mlp": false,
              "rms_norm_eps": 0.000001
            }
            """
        let config = try JSONDecoder().decode(
            Gemma4TextConfiguration.self, from: Data(json.utf8))
        let model = withRandomState(MLXRandom.RandomState(seed: 939)) {
            Gemma4TextModel(config)
        }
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
        "Kept trailing rows match the full forward and the caches stay bitwise identical, cold and warm",
        arguments: [1, 3])
    func keptRowsMatchFullForward(keep: Int) throws {
        let model = try Self.makeModel()
        let fullCache = try model.newCache(parameters: nil)
        let prunedCache = try model.newCache(parameters: nil)

        for chunk in [Self.tokens(13), Self.tokens(5, from: 13)] {
            let full = model(chunk[.newAxis], cache: fullCache)
            let pruned = model(chunk[.newAxis], cache: prunedCache, logitsToKeep: keep)
            eval(full, pruned)

            #expect(pruned.shape == [1, keep, Self.vocabulary])
            #expect(Self.maxDrift(pruned, full[0..., (full.dim(1) - keep)..., 0...]) < 1e-4)
            #expect(Self.identical(fullCache, prunedCache))
        }
    }

    @Test(
        "lastRowLogitsOnly prefill returns one row equal to the default prefill's last logits and the same cache",
        arguments: [512, 8])
    func lastRowPrefillMatchesDefault(stepSize: Int) throws {
        let model = try Self.makeModel()
        let input = LMInput(tokens: Self.tokens(13))
        let prefill = PrefillParameters(stepSize: stepSize, chunking: .remainder)

        let defaultCache = try model.newCache(parameters: nil)
        guard
            case .tokens(let tail) = try model.prepare(
                input, cache: defaultCache, state: nil, prefill: prefill)
        else {
            Issue.record("The default prefill must leave the tail to the iterator")
            return
        }
        #expect(tail.tokens.size > 1)
        let reference = model(tail.tokens[.newAxis], cache: defaultCache)

        var lastRow = prefill
        lastRow.lastRowLogitsOnly = true
        let prunedCache = try model.newCache(parameters: nil)
        guard
            case .logits(let output) = try model.prepare(
                input, cache: prunedCache, state: nil, prefill: lastRow)
        else {
            Issue.record("lastRowLogitsOnly must run the tail forward inside prepare")
            return
        }
        eval(reference, output.logits)

        #expect(output.logits.shape == [1, 1, Self.vocabulary])
        #expect(
            Self.maxDrift(output.logits[0..., -1, 0...], reference[0..., -1, 0...]) < 1e-4)
        #expect(Self.identical(defaultCache, prunedCache))
    }
}
