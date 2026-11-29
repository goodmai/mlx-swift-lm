import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

final class DeepseekV3Tests: XCTestCase {

    // Tiny MoE config: 4 routed experts in 2 groups, top-1 group, top-2 experts.
    private func makeConfig(numHiddenLayers: Int = 2) throws -> DeepseekV3Configuration {
        let json = """
            {
                "model_type": "deepseek_v3",
                "vocab_size": 32,
                "hidden_size": 8,
                "intermediate_size": 16,
                "moe_intermediate_size": 8,
                "num_hidden_layers": \(numHiddenLayers),
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "n_routed_experts": 4,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "n_group": 2,
                "topk_group": 1,
                "norm_topk_prob": true,
                "routed_scaling_factor": 1.0,
                "first_k_dense_replace": 1,
                "moe_layer_freq": 1,
                "q_lora_rank": 4,
                "kv_lora_rank": 4,
                "qk_rope_head_dim": 2,
                "qk_nope_head_dim": 2,
                "v_head_dim": 4,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "max_position_embeddings": 128,
                "attention_bias": false
            }
            """
        return try JSONDecoder().decode(DeepseekV3Configuration.self, from: Data(json.utf8))
    }

    /// Attention must update the KV cache exactly once per forward pass.
    ///
    /// The attention path builds `keys`/`values` and hands them to
    /// `attentionWithCacheUpdate`, which performs the cache update itself. An
    /// additional explicit `cache.update(...)` beforehand appended the returned
    /// history a second time, so a prompt of L tokens left the cache at 2L and
    /// every subsequent token attended over duplicated keys.
    func testForwardPassUpdatesCacheExactlyOnce() throws {
        let model = DeepseekV3Model(try makeConfig())
        let cache = try model.newCache(parameters: nil)
        let tokenCount = 5
        let inputs = MLXArray(Array(Int32(1) ... Int32(tokenCount))).reshaped(1, tokenCount)

        let logits = model(inputs, cache: cache)
        eval(logits)

        for (i, layerCache) in cache.enumerated() {
            XCTAssertEqual(
                layerCache.offset, tokenCount,
                "layer \(i) cache advanced by \(layerCache.offset) for \(tokenCount) tokens")
        }
    }

    func testForwardPassProducesLogitsShape() throws {
        let model = DeepseekV3Model(try makeConfig())
        let inputs = MLXArray([1, 2, 3] as [Int32]).reshaped(1, 3)

        let logits = model(inputs, cache: nil)
        eval(logits)

        XCTAssertEqual(logits.shape, [1, 3, 32])
    }

    private func relativeGap(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self) / abs(b).max().item(Float.self)
    }

    private let tokens = (0 ..< 12).map { Int32(($0 * 7 + 3) % 32) }

    private func decode(_ model: DeepseekV3Model, latent: Bool, prefill: Int) throws -> (MLXArray, [KVCache]) {
        model.latentKVCache = latent
        defer { model.latentKVCache = true }
        let cache = try model.newCache(parameters: nil)
        var chunks = [model(MLXArray(Array(tokens[..<prefill])).reshaped(1, prefill), cache: cache)]
        for token in tokens[prefill...] {
            chunks.append(model(MLXArray([token]).reshaped(1, 1), cache: cache))
        }
        return (concatenated(chunks, axis: 1), cache)
    }

    /// The latent cache and the per-head expanded cache of earlier releases compute the same
    /// attention: the prefill chunk takes the expanded form over the cached latent, each
    /// single-token step the absorbed form.
    func testLatentCacheMatchesExpandedCache() throws {
        let model = DeepseekV3Model(try makeConfig())
        for prefill in [1, 4] {
            let (expanded, expandedCache) = try decode(model, latent: false, prefill: prefill)
            let (latent, latentCache) = try decode(model, latent: true, prefill: prefill)
            XCTAssertEqual(expandedCache[0].state.map(\.shape), [[1, 2, tokens.count, 4], [1, 2, tokens.count, 4]])
            XCTAssertEqual(latentCache[0].state.map(\.shape), [[1, 1, tokens.count, 4], [1, 1, tokens.count, 2]])
            XCTAssertLessThan(relativeGap(latent, expanded), 1e-4, "prefill \(prefill)")
            XCTAssertEqual(argMax(latent, axis: -1).asArray(Int32.self), argMax(expanded, axis: -1).asArray(Int32.self))
        }
        let full = model(MLXArray(tokens).reshaped(1, tokens.count), cache: nil)
        let (latent, _) = try decode(model, latent: true, prefill: 1)
        XCTAssertLessThan(relativeGap(latent, full), 1e-4)
    }

    /// A checkpoint with one `kv_b_proj` keeps it: sanitize swaps the per-head modules for it,
    /// and slicing it per head gives the logits of the same weights split into `embed_q`
    /// (key rows, transposed) and `unembed_out` (value rows).
    func testCombinedKvBProjMatchesPerHeadProjections() throws {
        let perHead = DeepseekV3Model(try makeConfig())
        var weights = Dictionary(uniqueKeysWithValues: perHead.parameters().flattened())
        for layer in 0 ..< 2 {
            let prefix = "model.layers.\(layer).self_attn"
            let keys = try XCTUnwrap(weights.removeValue(forKey: "\(prefix).embed_q.weight")).swappedAxes(-1, -2)
            let values = try XCTUnwrap(weights.removeValue(forKey: "\(prefix).unembed_out.weight"))
            weights["\(prefix).kv_b_proj.weight"] = concatenated([keys, values], axis: 1).reshaped(2 * (2 + 4), 4)
        }
        let combined = DeepseekV3Model(try makeConfig())
        let sanitized = combined.sanitize(weights: weights)
        try combined.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        try combined.prepare()

        let names = Set(combined.parameters().flattened().map(\.0))
        XCTAssertTrue(names.contains("model.layers.0.self_attn.kv_b_proj.weight"))
        XCTAssertFalse(names.contains("model.layers.0.self_attn.embed_q.weight"))
        let (expected, _) = try decode(perHead, latent: true, prefill: 4)
        let (sliced, _) = try decode(combined, latent: true, prefill: 4)
        XCTAssertLessThan(relativeGap(sliced, expected), 1e-5)
    }

    func testValidationRefusesMLADimensionsTheAttentionCannotSplit() throws {
        var config = try makeConfig()
        XCTAssertNoThrow(try config.validateModelConfiguration())
        config.qkRopeHeadDim = 3
        XCTAssertThrowsError(try config.validateModelConfiguration())
        config.qkRopeHeadDim = 2
        config.qkNopeHeadDim = 0
        XCTAssertThrowsError(try config.validateModelConfiguration())
    }

    func testCombinedProjectionWithABiasIsRefused() throws {
        let config = try makeConfig().mla
        let projections = MLAProjections.combined(Linear(4, 2 * (2 + 4), bias: true))
        XCTAssertThrowsError(try projections.validate(config, context: "test"))
        XCTAssertNoThrow(try MLAProjections.combined(Linear(4, 2 * (2 + 4), bias: false)).validate(config, context: "test"))
    }

    func testSanitizeDropsPredictionLayerAfterDeepseekV3Stack() throws {
        let model = DeepseekV3Model(try makeConfig(numHiddenLayers: 61))
        let sanitized = model.sanitize(weights: [
            "model.layers.60.self_attn.q_proj.weight": MLXArray.zeros([1]),
            "model.layers.61.self_attn.q_proj.weight": MLXArray.zeros([1]),
        ])

        XCTAssertNotNil(sanitized["model.layers.60.self_attn.q_proj.weight"])
        XCTAssertNil(sanitized["model.layers.61.self_attn.q_proj.weight"])
    }

    func testSanitizeUsesConfiguredLayerCount() throws {
        let model = DeepseekV3Model(try makeConfig(numHiddenLayers: 78))
        let sanitized = model.sanitize(weights: [
            "model.layers.61.self_attn.q_proj.weight": MLXArray.zeros([1]),
            "model.layers.77.self_attn.q_proj.weight": MLXArray.zeros([1]),
            "model.layers.78.self_attn.q_proj.weight": MLXArray.zeros([1]),
        ])

        XCTAssertNotNil(sanitized["model.layers.61.self_attn.q_proj.weight"])
        XCTAssertNotNil(sanitized["model.layers.77.self_attn.q_proj.weight"])
        XCTAssertNil(sanitized["model.layers.78.self_attn.q_proj.weight"])
    }
}
