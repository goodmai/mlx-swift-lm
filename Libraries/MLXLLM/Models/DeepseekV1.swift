//
//  DeepseekV1.swift
//  LLM
//
//  DeepSeek-MoE v1 (`model_type: deepseek`, `DeepseekForCausalLM`), the architecture of
//  GigaChat-20B-A3B: plain grouped-query attention with RoPE (no MLA), `first_k_dense_replace`
//  dense layers, then MoE layers with softmax routing over `n_routed_experts` plus
//  `n_shared_experts` folded into one dense MLP.
//
//  Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/deepseek.py
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

class DeepseekV1Attention: Module {
    let config: DeepseekV1Configuration
    let scale: Float
    let rope: RoPELayer

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    init(_ config: DeepseekV1Configuration) {
        self.config = config
        let headDim = config.resolvedHeadDim
        self.scale = pow(Float(headDim), -0.5)
        let bias = config.attentionBias
        _wq.wrappedValue = Linear(config.hiddenSize, config.attentionHeads * headDim, bias: bias)
        _wk.wrappedValue = Linear(config.hiddenSize, config.resolvedKVHeads * headDim, bias: bias)
        _wv.wrappedValue = Linear(config.hiddenSize, config.resolvedKVHeads * headDim, bias: bias)
        _wo.wrappedValue = Linear(config.attentionHeads * headDim, config.hiddenSize, bias: bias)
        self.rope = initializeRope(
            dims: headDim, base: config.ropeTheta, traditional: false,
            scalingConfig: config.ropeScaling,
            maxPositionEmbeddings: config.maxPositionEmbeddings)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
        probe: (any ForwardProbe)?, layer: Int
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var queries = wq(x).reshaped(B, L, config.attentionHeads, -1).transposed(0, 2, 1, 3)
        var keys = wk(x).reshaped(B, L, config.resolvedKVHeads, -1).transposed(0, 2, 1, 3)
        let values = wv(x).reshaped(B, L, config.resolvedKVHeads, -1).transposed(0, 2, 1, 3)

        let offset = cache?.ropeOffset
        queries = applyRotaryPosition(rope, to: queries, offset: offset)
        keys = applyRotaryPosition(rope, to: keys, offset: offset)

        let output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache, scale: scale,
            mask: mask, probe: probe, layer: layer
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return wo(output)
    }
}

class DeepseekV1MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        _gate.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _up.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _down.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(silu(gate(x)) * up(x))
    }
}

class DeepseekV1MoE: Module, UnaryLayer {
    let topK: Int
    let normTopkProb: Bool

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: DeepseekV1MLP?

    init(_ config: DeepseekV1Configuration, experts: Int) {
        self.topK = config.numExpertsPerToken
        self.normTopkProb = config.normTopkProb
        _gate.wrappedValue = Linear(config.hiddenSize, experts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize, hiddenDims: config.moeIntermediateSize,
            numExperts: experts)
        if let shared = config.sharedExperts, shared > 0 {
            _sharedExperts.wrappedValue = DeepseekV1MLP(
                dimensions: config.hiddenSize,
                hiddenDimensions: config.moeIntermediateSize * shared)
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, probe: nil, layer: 0)
    }

    func callAsFunction(_ x: MLXArray, probe: (any ForwardProbe)?, layer: Int) -> MLXArray {
        var gates = gate(x)
        if let probe { gates = probe.maskedRouterLogits(layer: layer, gates) }
        let softGates = MLX.softmax(gates, axis: -1, precise: true)

        let inds: MLXArray
        let scores: MLXArray
        if supportsFusedRouterTopK(gates, k: topK) {
            (inds, scores) = fusedRouterTopK(
                selection: gates, values: softGates, k: topK,
                normalize: normTopkProb, order: .descending)
        } else {
            inds = MLX.stopGradient(
                MLX.argPartition(-gates, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
            var selected = MLX.takeAlong(softGates, inds, axis: -1)
            if normTopkProb {
                selected = selected / MLX.sum(selected, axis: -1, keepDims: true)
            }
            scores = selected
        }
        probe?.routerTopK(layer: layer, indices: inds, gates: scores)

        var y = weightedExpertSum(switchMLP(x, inds), scores)
        if let sharedExperts {
            y = y + sharedExperts(x)
        }
        return y
    }
}

class DeepseekV1DecoderLayer: Module {
    let layerIdx: Int

    @ModuleInfo(key: "self_attn") var selfAttn: DeepseekV1Attention
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    fileprivate let mlp: UnaryLayer

    init(_ config: DeepseekV1Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        _selfAttn.wrappedValue = DeepseekV1Attention(config)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        if let experts = config.routedExperts, config.isMoELayer(layerIdx) {
            self.mlp = DeepseekV1MoE(config, experts: experts)
        } else {
            self.mlp = DeepseekV1MLP(
                dimensions: config.hiddenSize, hiddenDimensions: config.intermediateSize)
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let h = x + selfAttn(
            inputLayerNorm(x), mask: mask, cache: cache, probe: probe, layer: layerIdx)
        let normed = postAttentionLayerNorm(h)
        if let probe, let moe = mlp as? DeepseekV1MoE {
            return h + moe(normed, probe: probe, layer: layerIdx)
        }
        return h + mlp(normed)
    }
}

public class DeepseekV1ModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    fileprivate let layers: [DeepseekV1DecoderLayer]
    let norm: RMSNorm

    init(_ config: DeepseekV1Configuration) {
        precondition(config.vocabularySize > 0)
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        self.layers = (0 ..< config.hiddenLayers).map { DeepseekV1DecoderLayer(config, layerIdx: $0) }
        self.norm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        var h = embedTokens(inputs)
        let mask = createAttentionMask(h: h, cache: cache?.first)
        let probe = currentForwardProbe
        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i], probe: probe)
            if let probe { h = probe.residual(layer: i, h) }
        }
        return norm(h)
    }
}

public class DeepseekV1Model: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]

    public let model: DeepseekV1ModelInner
    let configuration: DeepseekV1Configuration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: DeepseekV1Configuration) {
        self.configuration = config
        self.vocabularySize = config.vocabularySize
        self.kvHeads = Array(repeating: config.resolvedKVHeads, count: config.hiddenLayers)
        self.model = DeepseekV1ModelInner(config)
        if !config.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let out = model(inputs, cache: cache)
        if let lmHead { return lmHead(out) }
        return model.embedTokens.asLinear(out)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized = filterLMHeadWeights(
            from: weights, tiedWordEmbeddings: configuration.tieWordEmbeddings
        ).filter { key, _ in !key.contains("rotary_emb.inv_freq") }
        guard let experts = configuration.routedExperts else { return sanitized }
        for l in 0 ..< configuration.hiddenLayers {
            let prefix = "model.layers.\(l).mlp"
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                for suffix in ["weight", "scales", "biases"]
                where sanitized["\(prefix).experts.0.\(projection).\(suffix)"] != nil {
                    let keys = (0 ..< experts).map { "\(prefix).experts.\($0).\(projection).\(suffix)" }
                    let parts = keys.compactMap { sanitized[$0] }
                    guard parts.count == keys.count else { continue }
                    keys.forEach { sanitized.removeValue(forKey: $0) }
                    sanitized["\(prefix).switch_mlp.\(projection).\(suffix)"] = MLX.stacked(parts)
                }
            }
        }
        return sanitized
    }
}

public struct DeepseekV1Configuration: Codable, Sendable {
    var modelType: String = "deepseek"
    var hiddenSize: Int
    var hiddenLayers: Int
    var intermediateSize: Int
    var moeIntermediateSize: Int
    var attentionHeads: Int
    var kvHeads: Int?
    var headDim: Int?
    var vocabularySize: Int
    var rmsNormEps: Float
    var routedExperts: Int?
    var sharedExperts: Int?
    var numExpertsPerToken: Int
    var firstKDenseReplace: Int
    var moeLayerFreq: Int
    var normTopkProb: Bool
    var scoringFunction: String
    var ropeTheta: Float
    var ropeScaling: [String: StringOrNumber]?
    var attentionBias: Bool
    var tieWordEmbeddings: Bool
    var maxPositionEmbeddings: Int?

    var resolvedKVHeads: Int { kvHeads ?? attentionHeads }
    var resolvedHeadDim: Int { headDim ?? hiddenSize / attentionHeads }

    func isMoELayer(_ index: Int) -> Bool {
        index >= firstKDenseReplace && index % max(moeLayerFreq, 1) == 0
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabularySize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case routedExperts = "n_routed_experts"
        case sharedExperts = "n_shared_experts"
        case numExpertsPerToken = "num_experts_per_tok"
        case firstKDenseReplace = "first_k_dense_replace"
        case moeLayerFreq = "moe_layer_freq"
        case normTopkProb = "norm_topk_prob"
        case scoringFunction = "scoring_func"
        case ropeTheta = "rope_theta"
        case ropeScaling = "rope_scaling"
        case attentionBias = "attention_bias"
        case tieWordEmbeddings = "tie_word_embeddings"
        case maxPositionEmbeddings = "max_position_embeddings"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "deepseek"
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        moeIntermediateSize =
            try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? intermediateSize
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads)
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        routedExperts = try c.decodeIfPresent(Int.self, forKey: .routedExperts)
        sharedExperts = try c.decodeIfPresent(Int.self, forKey: .sharedExperts)
        numExpertsPerToken = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerToken) ?? 1
        firstKDenseReplace = try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 0
        moeLayerFreq = try c.decodeIfPresent(Int.self, forKey: .moeLayerFreq) ?? 1
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? false
        scoringFunction = try c.decodeIfPresent(String.self, forKey: .scoringFunction) ?? "softmax"
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000
        ropeScaling = try c.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings)
    }
}

extension DeepseekV1Configuration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        try validateDimensions()
        try validateRoPEConfiguration(ropeScaling, context: "DeepseekV1Configuration.rope_scaling")
        guard scoringFunction == "softmax" else {
            throw ModelFactoryError.invalidConfiguration(
                "DeepseekV1Configuration.scoring_func: unsupported '\(scoringFunction)'; deepseek v1 routes with softmax")
        }
        if let routedExperts, numExpertsPerToken < 1 || numExpertsPerToken > routedExperts {
            throw ModelFactoryError.invalidConfiguration(
                "DeepseekV1Configuration.num_experts_per_tok: \(numExpertsPerToken) is outside 1...\(routedExperts)")
        }
    }

    private func validateDimensions() throws {
        let positive = [
            ("hidden_size", hiddenSize), ("num_hidden_layers", hiddenLayers),
            ("num_attention_heads", attentionHeads), ("num_key_value_heads", resolvedKVHeads),
            ("vocab_size", vocabularySize), ("moe_layer_freq", moeLayerFreq),
            ("n_routed_experts", routedExperts ?? 1),
        ]
        if let (name, value) = positive.first(where: { $0.1 <= 0 }) {
            throw ModelFactoryError.invalidConfiguration(
                "DeepseekV1Configuration.\(name): needs a positive value, got \(value)")
        }
        guard attentionHeads.isMultiple(of: resolvedKVHeads) else {
            throw ModelFactoryError.invalidConfiguration(
                "DeepseekV1Configuration.num_attention_heads: \(attentionHeads) is not a multiple of num_key_value_heads \(resolvedKVHeads)")
        }
        guard resolvedHeadDim > 0, resolvedHeadDim.isMultiple(of: 2) else {
            throw ModelFactoryError.invalidConfiguration(
                "DeepseekV1Configuration.head_dim: RoPE rotates pairs, so it must be positive and even, got \(resolvedHeadDim)")
        }
    }
}

// MARK: - LoRA

extension DeepseekV1Model: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}
