import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

private let realLayerTypes = [
    "conv", "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention",
    "conv", "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
]

private func lfm3Config(
    layerTypes: [String] = [
        "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention",
    ],
    headDim: Int = 8, slidingWindow: Int = 4, tied: Bool = true
) throws -> LFM3Configuration {
    let json = """
        {
          "model_type": "lfm3", "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
          "num_hidden_layers": \(layerTypes.count), "num_attention_heads": 4,
          "num_key_value_heads": 2, "head_dim": \(headDim), "norm_eps": 1e-5, "conv_bias": false,
          "conv_L_cache": 7, "sliding_window": \(slidingWindow), "use_sandwich_norm": true,
          "tie_word_embeddings": \(tied), "layer_types": \(layerTypes),
          "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
          }
        }
        """
    return try JSONDecoder().decode(LFM3Configuration.self, from: Data(json.utf8))
}

private func referenceRoPE(_ x: MLXArray, base: Float, partial: Float, offset: Int) -> MLXArray {
    let d = x.dim(-1)
    let l = x.dim(-2)
    let angles = Int(partial * Float(d)) / 2
    let inverse = (0 ..< d / 2).map { i in i < angles ? 1 / pow(base, Float(2 * i) / Float(d)) : 0 }
    let positions = MLXArray((offset ..< offset + l).map(Float.init))[0..., .newAxis]
    let freqs = positions * MLXArray(inverse)[.newAxis]
    let emb = concatenated([freqs, freqs], axis: -1)
    let halves = x.split(parts: 2, axis: -1)
    let rotated = concatenated([-halves[1], halves[0]], axis: -1)
    return x * MLX.cos(emb) + rotated * MLX.sin(emb)
}

struct LFM3Tests {

    @Test("The published layer pattern gets a conv state, a plain KV cache or a 256-row rotating cache per layer")
    func realLayoutCaches() throws {
        let config = try lfm3Config(layerTypes: realLayerTypes, slidingWindow: 256)
        try Device.withDefaultDevice(.cpu) {
            let model = LFM3Model(config)
            let cache = try model.newCache(parameters: nil)
            #expect(cache.count == 24)
            #expect(cache.filter { $0 is MambaCache }.count == 13)
            #expect(cache.filter { type(of: $0) == KVCacheSimple.self }.count == 6)
            let rotating = cache.compactMap { $0 as? RotatingKVCache }
            #expect(rotating.count == 5)
            #expect(rotating.allSatisfy { $0.maxSize == 256 })
            for (layerType, layerCache) in zip(realLayerTypes, cache) where layerType == "sliding_attention" {
                #expect(layerCache is RotatingKVCache)
            }
            #expect(model.kvHeads == realLayerTypes.map { $0 == "conv" ? 0 : 2 })
            #expect(model.toolCallFormat == .xmlFunction)
            #expect(model.reasoningConfig == QwenReasoningProtocol.qwen3)
        }
    }

    @Test("The module tree uses the checkpoint's names: gate_proj, q_norm, sandwich norms, no lm_head when tied")
    func moduleTreeMatchesCheckpointNames() throws {
        let config = try lfm3Config()
        let keys = Device.withDefaultDevice(.cpu) {
            Set(LFM3Model(config).parameters().flattened().map(\.0))
        }
        for key in [
            "model.embed_tokens.weight", "model.embedding_norm.weight",
            "model.layers.0.conv.conv.weight", "model.layers.0.conv.in_proj.weight",
            "model.layers.0.conv.out_proj.weight", "model.layers.1.self_attn.gate_proj.weight",
            "model.layers.1.self_attn.q_norm.weight", "model.layers.3.self_attn.k_norm.weight",
            "model.layers.3.self_attn.o_proj.weight", "model.layers.2.feed_forward.w2.weight",
            "model.layers.2.operator_norm.weight", "model.layers.2.ffn_norm.weight",
            "model.layers.2.post_operator_norm.weight", "model.layers.2.post_ffn_norm.weight",
        ] {
            #expect(keys.contains(key), "missing \(key)")
        }
        #expect(!keys.contains { $0.hasPrefix("lm_head") })
        #expect(!keys.contains("model.layers.0.conv.conv.bias"))
        #expect(!keys.contains("model.layers.1.conv.conv.weight"))
    }

    @Test("sanitize strips the MLX pack's language_model prefix, drops a tied lm_head and transposes only Hugging Face conv weights")
    func sanitizeMapsBothLayouts() throws {
        let config = try lfm3Config()
        try Device.withDefaultDevice(.cpu) {
            let model = LFM3Model(config)
            let pack = model.sanitize(weights: [
                "language_model.model.embed_tokens.weight": MLXArray.zeros([64, 32]),
                "language_model.model.layers.0.conv.conv.weight": MLXArray.zeros([32, 7, 1]),
                "language_model.lm_head.weight": MLXArray.zeros([64, 32]),
            ])
            #expect(Set(pack.keys) == ["model.embed_tokens.weight", "model.layers.0.conv.conv.weight"])
            #expect(pack["model.layers.0.conv.conv.weight"]?.shape == [32, 7, 1])

            let hf = model.sanitize(weights: [
                "model.layers.0.conv.conv.weight": MLXArray.zeros([32, 1, 7])
            ])
            #expect(hf["model.layers.0.conv.conv.weight"]?.shape == [32, 7, 1])

            let untied = LFM3Model(try lfm3Config(tied: false))
            #expect(untied.sanitize(weights: ["lm_head.weight": MLXArray.zeros([64, 32])]).count == 1)
        }
    }

    @Test("Full-attention RoPE rotates the first half of the pairs with the full-head frequency progression and leaves the tail unrotated; sliding RoPE rotates all", arguments: [0, 5])
    func ropeMatchesZeroTailReference(offset: Int) throws {
        let config = try lfm3Config(headDim: 16)
        Device.withDefaultDevice(.cpu) {
            let x = MLXRandom.normal([1, 2, 6, 16], key: MLXRandom.key(971))
            let full = applyRotaryPosition(config.rope(for: "full_attention"), to: x, offset: .scalar(offset))
            let sliding = applyRotaryPosition(config.rope(for: "sliding_attention"), to: x, offset: .scalar(offset))
            let fullReference = referenceRoPE(x, base: 1_000_000, partial: 0.5, offset: offset)
            let slidingReference = referenceRoPE(x, base: 10_000, partial: 1, offset: offset)
            #expect(allClose(full, fullReference, atol: 1e-4).item(Bool.self))
            #expect(allClose(sliding, slidingReference, atol: 1e-4).item(Bool.self))
            #expect(allClose(full[.ellipsis, 4 ..< 8], x[.ellipsis, 4 ..< 8]).item(Bool.self))
        }
    }

    @Test("A prompt longer than the sliding window, prefilled in one pass or in chunks and then decoded token by token, gives the logits of one cacheless forward", arguments: [14, 5, 3])
    func cachedDecodeMatchesCachelessForward(chunk: Int) throws {
        let config = try lfm3Config()
        try Device.withDefaultDevice(.cpu) {
            let model = withRandomState(MLXRandom.RandomState(seed: 971)) { LFM3Model(config) }
            eval(model)
            let tokens = (0 ..< 20).map { Int32(($0 * 7 + 3) % 64) }
            let expected = model(MLXArray(tokens)[.newAxis], cache: nil)

            let cache = try model.newCache(parameters: nil)
            var produced: [MLXArray] = []
            var start = 0
            while start < 14 {
                let end = min(start + chunk, 14)
                produced.append(model(MLXArray(Array(tokens[start ..< end]))[.newAxis], cache: cache))
                start = end
            }
            for token in tokens[14...] {
                produced.append(model(MLXArray([token])[.newAxis], cache: cache))
            }
            let incremental = concatenated(produced, axis: 1)
            #expect(incremental.shape == [1, 20, 64])
            #expect(allClose(incremental, expected, rtol: 1e-4, atol: 1e-4).item(Bool.self))
            #expect(cache.compactMap { $0 as? RotatingKVCache }.allSatisfy { $0.offset == 20 })
        }
    }

    @Test("A sliding-only stack never sees a token that fell out of every layer's window")
    func slidingWindowBoundsAttention() throws {
        let config = try lfm3Config(layerTypes: ["sliding_attention", "sliding_attention"])
        Device.withDefaultDevice(.cpu) {
            let model = withRandomState(MLXRandom.RandomState(seed: 972)) { LFM3Model(config) }
            eval(model)
            let base: [Int32] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            var edited = base
            edited[0] = 40
            let a = model(MLXArray(base)[.newAxis], cache: nil)[0, -1]
            let b = model(MLXArray(edited)[.newAxis], cache: nil)[0, -1]
            #expect(allClose(a, b, atol: 1e-6).item(Bool.self))
        }
    }

    @Test("Unknown layer kinds, a layer_types length mismatch and scaled RoPE types are refused at decode time")
    func configurationIsValidated() throws {
        #expect(throws: DecodingError.self) { try lfm3Config(layerTypes: ["conv", "mamba"]) }
        let mismatched = """
            {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 3, "num_attention_heads": 4,
             "layer_types": ["conv", "full_attention"]}
            """
        #expect(throws: DecodingError.self) {
            try JSONDecoder().decode(LFM3Configuration.self, from: Data(mismatched.utf8))
        }
        let yarn = """
            {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
             "layer_types": ["full_attention"],
             "rope_parameters": {"full_attention": {"rope_type": "yarn", "rope_theta": 10000, "factor": 4}}}
            """
        #expect(throws: DecodingError.self) {
            try JSONDecoder().decode(LFM3Configuration.self, from: Data(yarn.utf8))
        }
    }
}
