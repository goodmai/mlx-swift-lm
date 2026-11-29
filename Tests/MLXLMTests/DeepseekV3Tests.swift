import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM

final class DeepseekV3Tests: XCTestCase {

    // Tiny MoE config: 4 routed experts in 2 groups, top-1 group, top-2 experts.
    private func makeConfig(
        numHiddenLayers: Int = 2, qkNopeHeadDim: Int = 2, kvLoraRank: Int = 4, vHeadDim: Int = 4
    ) throws -> DeepseekV3Configuration {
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
                "kv_lora_rank": \(kvLoraRank),
                "qk_rope_head_dim": 2,
                "qk_nope_head_dim": \(qkNopeHeadDim),
                "v_head_dim": \(vHeadDim),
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

    func testInputEmbeddingsOfTheTokensGiveTheTokenLogits() throws {
        let model = DeepseekV3Model(try makeConfig())
        let ids = MLXArray(tokens).reshaped(1, tokens.count)
        let fromIds = model(ids, cache: nil)
        let fromEmbeddings = model(ids, cache: nil, inputEmbeddings: model.model.embedTokens(ids))
        XCTAssertEqual(fromEmbeddings.shape, fromIds.shape)
        XCTAssertTrue(arrayEqual(fromEmbeddings, fromIds).item(Bool.self))
    }

    private func relativeGap(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self) / max(abs(b).max().item(Float.self), 1)
    }

    private let tokens = (0 ..< 12).map { Int32(($0 * 7 + 3) % 32) }

    private let longTokens = (0 ..< 80).map { Int32(($0 * 11 + 5) % 32) }

    private let longChunks = [MLAConfig.absorbedQueryLimit + 2, 3, 7, 1, 1, 1, 1]

    private func decode(_ model: DeepseekV3Model, latent: Bool, prefill: Int) throws -> (MLXArray, [KVCache]) {
        try decode(model, latent: latent, tokens: tokens, chunks: [prefill] + Array(repeating: 1, count: tokens.count - prefill))
    }

    private func decode(
        _ model: DeepseekV3Model, latent: Bool, tokens: [Int32], chunks: [Int]
    ) throws -> (MLXArray, [KVCache]) {
        XCTAssertEqual(chunks.reduce(0, +), tokens.count)
        model.latentKVCache = latent
        defer { model.latentKVCache = true }
        let cache = try model.newCache(parameters: nil)
        var start = 0
        var outputs: [MLXArray] = []
        for length in chunks {
            outputs.append(model(MLXArray(Array(tokens[start ..< start + length])).reshaped(1, length), cache: cache))
            start += length
        }
        return (concatenated(outputs, axis: 1), cache)
    }

    private func assertMatches(_ actual: MLXArray, _ expected: MLXArray, within tolerance: Float, _ message: String = "") {
        XCTAssertLessThan(relativeGap(actual, expected), tolerance, message)
        XCTAssertEqual(argMax(actual, axis: -1).asArray(Int32.self), argMax(expected, axis: -1).asArray(Int32.self), message)
    }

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
        let config = try makeConfig()
        let perHead = DeepseekV3Model(config)
        let combined = try combinedModel(from: perHead, config)

        let names = Set(combined.parameters().flattened().map(\.0))
        XCTAssertTrue(names.contains("model.layers.0.self_attn.kv_b_proj.weight"))
        XCTAssertFalse(names.contains("model.layers.0.self_attn.embed_q.weight"))
        let (expected, _) = try decode(perHead, latent: true, prefill: 4)
        let (sliced, _) = try decode(combined, latent: true, prefill: 4)
        XCTAssertLessThan(relativeGap(sliced, expected), 1e-5)
    }

    private func combinedModel(
        from perHead: DeepseekV3Model, _ config: DeepseekV3Configuration
    ) throws -> DeepseekV3Model {
        let mla = config.mla
        var weights = Dictionary(uniqueKeysWithValues: perHead.parameters().flattened())
        for layer in 0 ..< config.numHiddenLayers {
            let prefix = "model.layers.\(layer).self_attn"
            let keys = try XCTUnwrap(weights.removeValue(forKey: "\(prefix).embed_q.weight")).swappedAxes(-1, -2)
            let values = try XCTUnwrap(weights.removeValue(forKey: "\(prefix).unembed_out.weight"))
            weights["\(prefix).kv_b_proj.weight"] = concatenated([keys, values], axis: 1)
                .reshaped(mla.heads * (mla.qkNopeHeadDim + mla.vHeadDim), mla.kvLoraRank)
        }
        let combined = DeepseekV3Model(config)
        try combined.update(parameters: ModuleParameters.unflattened(combined.sanitize(weights: weights)), verify: [.all])
        try combined.prepare()
        return combined
    }

    func testShortChunksAttendAbsorbedLikeTheFullForward() throws {
        let model = DeepseekV3Model(try makeConfig())
        let full = model(MLXArray(longTokens).reshaped(1, longTokens.count), cache: nil)
        let (perHead, _) = try decode(model, latent: false, tokens: longTokens, chunks: longChunks)
        let (latent, _) = try decode(model, latent: true, tokens: longTokens, chunks: longChunks)
        assertMatches(perHead, full, within: 1e-4, "per-head cache")
        assertMatches(latent, full, within: 1e-4, "latent cache")
    }

    func testAbsorbedAttentionMasksCausallyLikeTheExpandedForm() throws {
        let config = try makeConfig().mla
        let projections = MLAProjections.perHead(
            embedQ: MultiLinear(inputDims: 2, outputDims: 4, numHeads: 2),
            unembedOut: MultiLinear(inputDims: 4, outputDims: 4, numHeads: 2))
        for (queries, cached) in [(3, 5), (7, 9)] {
            let keys = queries + cached
            let qNope = MLXRandom.normal([1, 2, queries, 2], key: MLXRandom.key(UInt64(queries)))
            let qPe = MLXRandom.normal([1, 2, queries, 2], key: MLXRandom.key(UInt64(queries + 1)))
            let latent = MLXRandom.normal([1, 1, keys, 4], key: MLXRandom.key(UInt64(queries + 2)))
            let pe = MLXRandom.normal([1, 1, keys, 2], key: MLXRandom.key(UInt64(queries + 3)))
            func attend(_ mask: MLXFast.ScaledDotProductAttentionMaskMode, absorbed: Bool) -> MLXArray {
                absorbed
                    ? config.absorbedAttention(
                        qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: projections)
                    : config.expandedAttention(
                        qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: projections)
            }
            let expanded = attend(.causal, absorbed: false)
            let explicit = MLXFast.ScaledDotProductAttentionMaskMode.array(createCausalMask(n: queries, offset: cached))
            XCTAssertLessThan(relativeGap(attend(.causal, absorbed: true), expanded), 1e-4, "L \(queries) causal")
            XCTAssertLessThan(relativeGap(attend(explicit, absorbed: true), expanded), 1e-4, "L \(queries) array")
            XCTAssertGreaterThan(relativeGap(attend(.none, absorbed: true), expanded), 1e-3, "L \(queries) unmasked")
        }
    }

    func testFourBitPerHeadProjectionsMatchTheirDequantizedWeights() throws {
        let config = try makeConfig(qkNopeHeadDim: 32, kvLoraRank: 64, vHeadDim: 32)
        let quantized = DeepseekV3Model(config)
        var weights = Dictionary(uniqueKeysWithValues: quantized.parameters().flattened())
        for (layer, block) in quantized.model.layers.enumerated() {
            let attention = block.selfAttn
            let embedQ = QuantizedMultiLinear(
                weight: try XCTUnwrap(attention.embedQ as? MultiLinear).weight, groupSize: 32, bits: 4)
            let unembedOut = QuantizedMultiLinear(
                weight: try XCTUnwrap(attention.unembedOut as? MultiLinear).weight, groupSize: 32, bits: 4)
            attention.update(modules: ModuleChildren(values: ["embed_q": .value(embedQ), "unembed_out": .value(unembedOut)]))
            for (name, packed) in [("embed_q", embedQ), ("unembed_out", unembedOut)] {
                weights["model.layers.\(layer).self_attn.\(name).weight"] = dequantized(
                    packed.weight, scales: packed.scales, biases: packed.biases, groupSize: 32, bits: 4)
            }
        }
        let dense = DeepseekV3Model(config)
        try dense.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        try quantized.prepare()
        try assertQuantizedMatchesDense(quantized, dense)
    }

    func testFourBitCombinedKvBProjMatchesItsDequantizedWeights() throws {
        let config = try makeConfig(qkNopeHeadDim: 32, kvLoraRank: 64, vHeadDim: 32)
        let perHead = DeepseekV3Model(config)
        let quantized = try combinedModel(from: perHead, config)
        let dense = try combinedModel(from: perHead, config)
        var packed: [QuantizedLinear] = []
        for (quantizedBlock, denseBlock) in zip(quantized.model.layers, dense.model.layers) {
            let layer = QuantizedLinear(
                weight: try XCTUnwrap(quantizedBlock.selfAttn.kvBProj).weight, bias: nil, groupSize: 32, bits: 4)
            let weight = dequantized(layer.weight, scales: layer.scales, biases: layer.biases, groupSize: 32, bits: 4)
            quantizedBlock.selfAttn.update(modules: ModuleChildren(values: ["kv_b_proj": .value(layer)]))
            denseBlock.selfAttn.update(modules: ModuleChildren(values: ["kv_b_proj": .value(Linear(weight: weight))]))
            packed.append(layer)
        }
        try quantized.prepare()
        try assertQuantizedMatchesDense(quantized, dense)

        for (block, layer) in zip(quantized.model.layers, packed) {
            block.selfAttn.update(modules: ModuleChildren(values: ["kv_b_proj": .value(PackedKernelLinear(replacing: layer))]))
        }
        try quantized.prepare()
        try assertQuantizedMatchesDense(quantized, dense)
    }

    private func assertQuantizedMatchesDense(_ quantized: DeepseekV3Model, _ dense: DeepseekV3Model) throws {
        for latent in [true, false] {
            let (expected, _) = try decode(dense, latent: latent, tokens: longTokens, chunks: longChunks)
            let (actual, _) = try decode(quantized, latent: latent, tokens: longTokens, chunks: longChunks)
            assertMatches(actual, expected, within: 1e-4, "latent \(latent)")
        }
    }

    func testCombinedProjectionAcceptsOnlyThePlainPackedForm() throws {
        let config = try makeConfig(qkNopeHeadDim: 32, kvLoraRank: 64, vHeadDim: 32).mla
        let packed = QuantizedLinear(64, 2 * (32 + 32), bias: false, groupSize: 32, bits: 4)
        func validate(_ layer: Linear) throws { try MLAProjections.combined(layer).validate(config, context: "test") }
        XCTAssertNoThrow(try validate(packed))
        XCTAssertNoThrow(try validate(PackedKernelLinear(replacing: packed)))
        XCTAssertThrowsError(try validate(RotatedInputLinear(replacing: packed)))
        let quantizedAdapter = try XCTUnwrap(QLoRALinear.from(linear: packed) as? QLoRALinear)
        XCTAssertThrowsError(try validate(quantizedAdapter))
        let float = Linear(64, 2 * (32 + 32), bias: false)
        XCTAssertNoThrow(try validate(float))
        let floatAdapter = try XCTUnwrap(LoRALinear.from(linear: float) as? LoRALinear)
        XCTAssertThrowsError(try validate(floatAdapter))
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

private final class PackedKernelLinear: QuantizedLinear {
    init(replacing layer: QuantizedLinear) {
        super.init(
            weight: layer.weight, bias: layer.bias, scales: layer.scales, biases: layer.biases,
            groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode)
        freeze()
    }
}

private final class RotatedInputLinear: QuantizedLinear {
    let signs: MLXArray

    init(replacing layer: QuantizedLinear) {
        signs = MLXArray.ones([layer.shape.1])
        super.init(
            weight: layer.weight, bias: layer.bias, scales: layer.scales, biases: layer.biases,
            groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        super.callAsFunction(x * signs)
    }
}
