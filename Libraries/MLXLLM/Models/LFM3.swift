//
//  LFM3.swift
//  mlx-swift-lm
//

// LiquidAI LFM3 text model (`model_type: lfm3`): LFM2's gated short convolutions and
// attention, plus sliding-window attention layers, per-layer-type RoPE, a sigmoid output
// gate per attention head and sandwich norms around both sublayers.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct LFM3Configuration: Codable, Sendable {
    var modelType: String
    var vocabularySize: Int
    var hiddenSize: Int
    var intermediateSize: Int
    var hiddenLayers: Int
    var attentionHeads: Int
    var kvHeads: Int
    var headDim: Int
    var normEps: Float
    var convBias: Bool
    var convLCache: Int
    var slidingWindow: Int
    var useSandwichNorm: Bool
    var tieWordEmbeddings: Bool
    var layerTypes: [String]
    var ropeParameters: [String: [String: StringOrNumber]]

    static let layerKinds: Set<String> = ["conv", "full_attention", "sliding_attention"]

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case normEps = "norm_eps"
        case convBias = "conv_bias"
        case convLCache = "conv_L_cache"
        case slidingWindow = "sliding_window"
        case useSandwichNorm = "use_sandwich_norm"
        case tieWordEmbeddings = "tie_word_embeddings"
        case layerTypes = "layer_types"
        case ropeParameters = "rope_parameters"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "lfm3"
        vocabularySize = try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 128_000
        hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try container.decodeIfPresent(Int.self, forKey: .kvHeads) ?? attentionHeads
        headDim =
            try container.decodeIfPresent(Int.self, forKey: .headDim) ?? hiddenSize / attentionHeads
        normEps = try container.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-5
        convBias = try container.decodeIfPresent(Bool.self, forKey: .convBias) ?? false
        convLCache = try container.decodeIfPresent(Int.self, forKey: .convLCache) ?? 7
        slidingWindow = try container.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 256
        useSandwichNorm =
            try container.decodeIfPresent(Bool.self, forKey: .useSandwichNorm) ?? true
        tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        layerTypes = try container.decode([String].self, forKey: .layerTypes)
        ropeParameters =
            try container.decodeIfPresent(
                [String: [String: StringOrNumber]].self, forKey: .ropeParameters)
            ?? [
                "full_attention": [
                    "rope_type": .string("default"), "rope_theta": .float(1_000_000),
                    "partial_rotary_factor": .float(0.5),
                ],
                "sliding_attention": ["rope_type": .string("default"), "rope_theta": .float(10_000)],
            ]
        try validate(codingPath: container.codingPath)
    }

    private func validate(codingPath: [any CodingKey]) throws {
        func refuse(_ message: String) -> DecodingError {
            .dataCorrupted(.init(codingPath: codingPath, debugDescription: "LFM3: " + message))
        }
        guard layerTypes.count == hiddenLayers else {
            throw refuse("layer_types has \(layerTypes.count) entries for \(hiddenLayers) layers")
        }
        if let unknown = layerTypes.first(where: { !Self.layerKinds.contains($0) }) {
            throw refuse("unknown layer type '\(unknown)'")
        }
        for (layerType, entry) in ropeParameters {
            guard case .string(let type) = entry["rope_type"] ?? .string("default") else { continue }
            guard type == "default" else {
                throw refuse("\(layerType) rope_type '\(type)' is not supported")
            }
        }
    }

    func rope(for layerType: String) -> RoPELayer {
        let entry = ropeParameters[layerType] ?? [:]
        let base = entry["rope_theta"]?.asFloat() ?? 10_000
        let partial = entry["partial_rotary_factor"]?.asFloat() ?? 1
        guard partial < 1 else {
            return RoPE(dimensions: headDim, traditional: false, base: base)
        }
        // LFM3 keeps the full-head frequency progression and leaves the tail pairs unrotated,
        // which is Gemma 4's proportional layout.
        return initializeRope(
            dims: headDim, base: base, traditional: false,
            scalingConfig: [
                "rope_type": .string("proportional"), "partial_rotary_factor": .float(partial),
            ],
            maxPositionEmbeddings: nil)
    }
}

class LFM3Attention: Module {
    let heads: Int
    let kvHeads: Int
    let scale: Float
    let rope: RoPELayer

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    init(_ args: LFM3Configuration, layerType: String) {
        heads = args.attentionHeads
        kvHeads = args.kvHeads
        scale = pow(Float(args.headDim), -0.5)
        rope = args.rope(for: layerType)

        let dim = args.hiddenSize
        _qProj.wrappedValue = Linear(dim, heads * args.headDim, bias: false)
        _kProj.wrappedValue = Linear(dim, kvHeads * args.headDim, bias: false)
        _vProj.wrappedValue = Linear(dim, kvHeads * args.headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * args.headDim, dim, bias: false)
        _gateProj.wrappedValue = Linear(dim, heads, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: args.headDim, eps: args.normEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: args.headDim, eps: args.normEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
        probe: (any ForwardProbe)?, layer: Int
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var queries = qNorm(qProj(x).reshaped(B, L, heads, -1)).transposed(0, 2, 1, 3)
        var keys = kNorm(kProj(x).reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        let offset = cache?.ropeOffset
        queries = applyRotaryPosition(rope, to: queries, offset: offset)
        keys = applyRotaryPosition(rope, to: keys, offset: offset)

        let output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask,
            probe: probe, layer: layer
        )
        .transposed(0, 2, 1, 3)

        let gate = sigmoid(gateProj(x))[.ellipsis, .newAxis]
        return oProj((output * gate).reshaped(B, L, -1))
    }
}

class LFM3ShortConv: Module {
    let hiddenSize: Int
    let lCache: Int

    @ModuleInfo(key: "conv") var conv: Conv1d
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: LFM3Configuration) {
        hiddenSize = args.hiddenSize
        lCache = args.convLCache
        _conv.wrappedValue = Conv1d(
            inputChannels: args.hiddenSize, outputChannels: args.hiddenSize,
            kernelSize: args.convLCache, groups: args.hiddenSize, bias: args.convBias)
        _inProj.wrappedValue = Linear(args.hiddenSize, 3 * args.hiddenSize, bias: args.convBias)
        _outProj.wrappedValue = Linear(args.hiddenSize, args.hiddenSize, bias: args.convBias)
    }

    func callAsFunction(_ x: MLXArray, cache: MambaCache?) -> MLXArray {
        let parts = inProj(x).split(parts: 3, axis: -1)
        let bx = parts[0] * parts[2]

        let state =
            cache?[0] ?? MLXArray.zeros([bx.dim(0), lCache - 1, hiddenSize], dtype: bx.dtype)
        let window = concatenated([state, bx], axis: -2)
        if let cache {
            cache[0] = contiguous(window[0..., (window.dim(1) - (lCache - 1))..., 0...])
            cache.advance(x.dim(1))
        }
        return outProj(parts[1] * conv(window))
    }
}

class LFM3MLP: Module, UnaryLayer {
    @ModuleInfo(key: "w1") var w1: Linear
    @ModuleInfo(key: "w2") var w2: Linear
    @ModuleInfo(key: "w3") var w3: Linear

    init(dim: Int, hiddenDim: Int) {
        _w1.wrappedValue = Linear(dim, hiddenDim, bias: false)
        _w2.wrappedValue = Linear(hiddenDim, dim, bias: false)
        _w3.wrappedValue = Linear(dim, hiddenDim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(silu(w1(x)) * w3(x))
    }
}

class LFM3DecoderLayer: Module {
    let layerType: String

    @ModuleInfo(key: "self_attn") var attention: LFM3Attention?
    @ModuleInfo(key: "conv") var conv: LFM3ShortConv?
    @ModuleInfo(key: "feed_forward") var feedForward: LFM3MLP
    @ModuleInfo(key: "operator_norm") var operatorNorm: RMSNorm
    @ModuleInfo(key: "ffn_norm") var ffnNorm: RMSNorm
    @ModuleInfo(key: "post_operator_norm") var postOperatorNorm: RMSNorm?
    @ModuleInfo(key: "post_ffn_norm") var postFFNNorm: RMSNorm?

    init(_ args: LFM3Configuration, layerType: String) {
        self.layerType = layerType
        if layerType == "conv" {
            _conv.wrappedValue = LFM3ShortConv(args)
        } else {
            _attention.wrappedValue = LFM3Attention(args, layerType: layerType)
        }
        _feedForward.wrappedValue = LFM3MLP(dim: args.hiddenSize, hiddenDim: args.intermediateSize)
        _operatorNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        _ffnNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        if args.useSandwichNorm {
            _postOperatorNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
            _postFFNNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
        probe: (any ForwardProbe)?, layer: Int
    ) -> MLXArray {
        var r: MLXArray
        if let conv {
            r = conv(operatorNorm(x), cache: cache as? MambaCache)
        } else {
            r = attention!(operatorNorm(x), mask: mask, cache: cache, probe: probe, layer: layer)
        }
        if let postOperatorNorm { r = postOperatorNorm(r) }
        let h = x + r
        var f = feedForward(ffnNorm(h))
        if let postFFNNorm { f = postFFNNorm(f) }
        return h + f
    }
}

public class LFM3ModelInner: Module {
    let args: LFM3Configuration

    fileprivate let layers: [LFM3DecoderLayer]

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "embedding_norm") var embeddingNorm: RMSNorm

    init(_ args: LFM3Configuration) {
        self.args = args
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        layers = args.layerTypes.map { LFM3DecoderLayer(args, layerType: $0) }
        _embeddingNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedTokens(inputs)

        func firstCache(_ layerType: String) -> KVCache? {
            args.layerTypes.firstIndex(of: layerType).flatMap { cache?[$0] }
        }
        let fullMask = createAttentionMask(h: h, cache: firstCache("full_attention"))
        let slidingMask = createAttentionMask(
            h: h, cache: firstCache("sliding_attention"), windowSize: args.slidingWindow)

        let probe = currentForwardProbe
        for (i, layer) in layers.enumerated() {
            let mask = layer.layerType == "sliding_attention" ? slidingMask : fullMask
            h = layer(h, mask: mask, cache: cache?[i], probe: probe, layer: i)
            if let probe { h = probe.residual(layer: i, h) }
        }
        return embeddingNorm(h)
    }
}

public class LFM3Model: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]

    public let model: LFM3ModelInner
    let configuration: LFM3Configuration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: LFM3Configuration) {
        configuration = args
        vocabularySize = args.vocabularySize
        kvHeads = args.layerTypes.map { $0 == "conv" ? 0 : args.kvHeads }
        model = LFM3ModelInner(args)
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let out = model(inputs, cache: cache)
        if let lmHead { return lmHead(out) }
        return model.embedTokens.asLinear(out)
    }

    /// Accepts both the Hugging Face layout and LiquidAI's MLX packs, which are saved under
    /// `language_model.` and already carry MLX's `[out, kernel, in]` conv weights.
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        for (name, param) in weights {
            let key =
                name.hasPrefix("language_model.")
                ? String(name.dropFirst("language_model.".count)) : name
            if key.hasSuffix("conv.conv.weight"), param.ndim == 3, param.dim(2) > param.dim(1) {
                sanitized[key] = param.transposed(0, 2, 1)
            } else {
                sanitized[key] = param
            }
        }
        return filterLMHeadWeights(
            from: sanitized, tiedWordEmbeddings: configuration.tieWordEmbeddings)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try configuration.layerTypes.map { layerType in
            guard layerType != "conv" else { return MambaCache() }
            return try makeHybridAttentionKVCache(
                parameters: parameters, slidingWindow: configuration.slidingWindow,
                usesSlidingWindow: layerType == "sliding_attention")
        }
    }
}

extension LFM3Model: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

extension LFM3Model {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }

    /// LFM3's template opens `<think>` unless `enable_thinking` is false and writes Qwen 3's
    /// `<tool_call>` frames, so it shares the hybrid Qwen 3 protocol.
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.qwen3 }
}
