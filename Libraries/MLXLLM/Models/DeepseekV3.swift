// Copyright © 2025 Apple Inc.

// port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/deepseek_v3.py

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct DeepseekV3Configuration: Codable, Sendable {
    var vocabSize: Int
    var hiddenSize: Int
    var intermediateSize: Int
    var moeIntermediateSize: Int
    var numHiddenLayers: Int
    var numAttentionHeads: Int
    var numKeyValueHeads: Int
    var nSharedExperts: Int?
    var nRoutedExperts: Int?
    var routedScalingFactor: Float
    var kvLoraRank: Int
    var qLoraRank: Int?
    var qkRopeHeadDim: Int
    var vHeadDim: Int
    var qkNopeHeadDim: Int
    var normTopkProb: Bool
    var nGroup: Int?
    var topkGroup: Int?
    var numExpertsPerTok: Int?
    var moeLayerFreq: Int
    var firstKDenseReplace: Int
    var maxPositionEmbeddings: Int
    var rmsNormEps: Float
    var ropeTheta: Float
    var ropeScaling: [String: StringOrNumber]?
    var attentionBias: Bool

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case nSharedExperts = "n_shared_experts"
        case nRoutedExperts = "n_routed_experts"
        case routedScalingFactor = "routed_scaling_factor"
        case kvLoraRank = "kv_lora_rank"
        case qLoraRank = "q_lora_rank"
        case qkRopeHeadDim = "qk_rope_head_dim"
        case vHeadDim = "v_head_dim"
        case qkNopeHeadDim = "qk_nope_head_dim"
        case normTopkProb = "norm_topk_prob"
        case nGroup = "n_group"
        case topkGroup = "topk_group"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeLayerFreq = "moe_layer_freq"
        case firstKDenseReplace = "first_k_dense_replace"
        case maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case ropeScaling = "rope_scaling"
        case attentionBias = "attention_bias"
    }
}

extension DeepseekV3Configuration: ModelConfigurationValidating {
    var mla: MLAConfig {
        MLAConfig(
            heads: numAttentionHeads, kvLoraRank: kvLoraRank, qkNopeHeadDim: qkNopeHeadDim,
            qkRopeHeadDim: qkRopeHeadDim, vHeadDim: vHeadDim, ropeScaling: ropeScaling)
    }

    public func validateModelConfiguration() throws {
        try mla.validate(context: "deepseek_v3")
        if let qLoraRank, qLoraRank <= 0 {
            throw ModelFactoryError.invalidConfiguration(
                "deepseek_v3 needs a positive q_lora_rank or null, got \(qLoraRank)")
        }
    }
}

private func yarnFindCorrectionDim(
    numRotations: Float, dim: Float, base: Float = 10000, maxPositionEmbeddings: Float = 2048
) -> Float {
    return (dim * log(maxPositionEmbeddings / (numRotations * 2 * Float.pi))) / (2 * log(base))
}

private func yarnFindCorrectionRange(
    lowRot: Float, highRot: Float, dim: Float, base: Float = 10000,
    maxPositionEmbeddings: Float = 2048
) -> (Float, Float) {
    let low = floor(
        yarnFindCorrectionDim(
            numRotations: lowRot, dim: dim, base: base, maxPositionEmbeddings: maxPositionEmbeddings
        ))
    let high = ceil(
        yarnFindCorrectionDim(
            numRotations: highRot, dim: dim, base: base,
            maxPositionEmbeddings: maxPositionEmbeddings))
    return (max(low, 0), min(high, dim - 1))
}

private func clippedSilu(_ x: MLXArray) -> MLXArray {
    clip(x * sigmoid(x), min: -100, max: 100)
}

class DeepseekV3Attention: Module {
    let config: DeepseekV3Configuration
    let mla: MLAConfig
    let numHeads: Int
    let qLoraRank: Int?
    let qkRopeHeadDim: Int
    let kvLoraRank: Int
    let vHeadDim: Int
    let qkNopeHeadDim: Int
    let qHeadDim: Int

    /// Plain caches hold the MLA latent: keys `[B, 1, S, kv_lora_rank]` (c_kv after
    /// kv_a_layernorm), values `[B, 1, S, qk_rope_head_dim]` (the rotated k_pe all heads share).
    /// `false` caches per-head keys and values as earlier releases did, kept to compare the two
    /// forms. A cache holds one layout, so flip this only between sequences.
    var latentKVCache = true
    private var validatedKvBProj: ValidatedProjection?

    let rope: RoPELayer
    @ModuleInfo(key: "q_proj") var qProj: Linear?
    @ModuleInfo(key: "q_a_proj") var qAProj: Linear?
    @ModuleInfo(key: "q_a_layernorm") var qALayerNorm: RMSNorm?
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear?
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvAProjWithMqa: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvALayerNorm: RMSNorm
    @ModuleInfo(key: "embed_q") var embedQ: Module?
    @ModuleInfo(key: "unembed_out") var unembedOut: Module?
    @ModuleInfo(key: "kv_b_proj") var kvBProj: Linear?

    init(config: DeepseekV3Configuration) {
        self.config = config
        self.mla = config.mla
        self.numHeads = config.numAttentionHeads
        self.qLoraRank = config.qLoraRank
        self.qkRopeHeadDim = config.qkRopeHeadDim
        self.kvLoraRank = config.kvLoraRank
        self.vHeadDim = config.vHeadDim
        self.qkNopeHeadDim = config.qkNopeHeadDim
        self.qHeadDim = config.qkNopeHeadDim + config.qkRopeHeadDim
        let hiddenSize = config.hiddenSize

        if let qLoraRank = qLoraRank {
            self._qAProj.wrappedValue = Linear(
                hiddenSize, qLoraRank, bias: config.attentionBias
            )
            self._qALayerNorm.wrappedValue = RMSNorm(dimensions: qLoraRank, eps: 1e-6)
            self._qBProj.wrappedValue = Linear(
                qLoraRank, numHeads * qHeadDim, bias: false
            )
        } else {
            self._qProj.wrappedValue = Linear(hiddenSize, numHeads * qHeadDim, bias: false)
        }

        self._kvAProjWithMqa.wrappedValue = Linear(
            hiddenSize,
            kvLoraRank + qkRopeHeadDim,
            bias: config.attentionBias
        )
        self._kvALayerNorm.wrappedValue = RMSNorm(dimensions: kvLoraRank, eps: 1e-6)
        self._embedQ.wrappedValue = MultiLinear(
            inputDims: qkNopeHeadDim, outputDims: kvLoraRank, numHeads: numHeads)
        self._unembedOut.wrappedValue = MultiLinear(
            inputDims: kvLoraRank, outputDims: vHeadDim, numHeads: numHeads)
        self._oProj.wrappedValue = Linear(
            numHeads * vHeadDim, hiddenSize, bias: config.attentionBias)

        self.rope = initializeRope(
            dims: qkRopeHeadDim, base: config.ropeTheta, traditional: true,
            scalingConfig: config.ropeScaling,
            maxPositionEmbeddings: config.maxPositionEmbeddings)
    }

    /// W_UK and W_UV as the checkpoint ships them: mlx-lm's per-head `embed_q` / `unembed_out`
    /// (the default), or one `kv_b_proj` after ``useCombinedProjection()``.
    var projections: MLAProjections {
        if let kvBProj { return .combined(kvBProj) }
        return .perHead(embedQ: embedQ!, unembedOut: unembedOut!)
    }

    /// Hugging Face checkpoints and older packs ship one `kv_b_proj`; the loader quantizes it
    /// as a `Linear` when the pack did, and the latent forms slice it per head.
    func useCombinedProjection() {
        guard kvBProj == nil else { return }
        update(
            modules: ModuleChildren(values: [
                "embed_q": .none, "unembed_out": .none,
                "kv_b_proj": .value(
                    Linear(kvLoraRank, numHeads * (qkNopeHeadDim + vHeadDim), bias: false)),
            ]))
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var q: MLXArray
        if qLoraRank == nil {
            q = self.qProj!(x)
        } else {
            q = self.qBProj!(self.qALayerNorm!(self.qAProj!(x)))
        }

        q = q.reshaped(B, L, self.numHeads, self.qHeadDim).transposed(0, 2, 1, 3)
        let splitQ = split(q, indices: [qkNopeHeadDim], axis: -1)
        let splitCompressedKv = split(self.kvAProjWithMqa(x), indices: [kvLoraRank], axis: -1)
        let kvLatent = expandedDimensions(kvALayerNorm(splitCompressedKv[0]), axis: 1)
        let offset = cache?.ropeOffset
        let qNope = splitQ[0]
        let qPe = applyRotaryPosition(rope, to: splitQ[1], offset: offset)
        let kPe = applyRotaryPosition(
            rope, to: splitCompressedKv[1].reshaped(B, L, 1, qkRopeHeadDim).transposed(0, 2, 1, 3),
            offset: offset)

        let projections = checkedProjections()
        let output: MLXArray
        if latentKVCache {
            precondition(
                cache.map(Self.holdsLatent) ?? true,
                "deepseek_v3 caches the MLA latent; \(cache.map { "\(type(of: $0))" } ?? "") attends over per-head keys and is refused rather than caching 21 times more"
            )
            let (latent, pe) = cache?.update(keys: kvLatent, values: kPe) ?? (kvLatent, kPe)
            output = mla.attention(
                qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask,
                projections: projections)
        } else {
            output = attentionWithCacheUpdate(
                queries: concatenated([qNope, qPe], axis: -1),
                keys: mla.expandedKeys(latent: kvLatent, pe: kPe, projections: projections),
                values: projections.unembed(kvLatent, mla),
                cache: cache,
                scale: mla.scale,
                mask: mask
            )
        }

        return self.oProj(output.transposed(0, 2, 1, 3).reshaped(B, L, -1))
    }

    /// The forward refuses what ``DeepseekV3Model/prepare()`` reports at load: the loader
    /// only logs a failed prepare, and wrong slices would decode silently.
    private func checkedProjections() -> MLAProjections {
        let projections = self.projections
        if let kvBProj, validatedKvBProj?.kvB === kvBProj { return projections }
        do {
            try projections.validate(mla, context: "deepseek_v3")
        } catch {
            preconditionFailure("\(error)")
        }
        validatedKvBProj = kvBProj.map(ValidatedProjection.init)
        return projections
    }

    /// Caches that attend from their own storage (quantized, TurboQuant, Quest, zoned, ...)
    /// expect per-head keys and values; converting a latent cache to one of them mid-sequence
    /// (kvBits) would mix the layouts. basalt refuses `--kv-bits` and those caches for this
    /// family, and the latent path refuses them here.
    private static func holdsLatent(_ cache: KVCache) -> Bool {
        usesPlainAttentionCacheRoute(cache) && !(cache is KVCacheAttentionProtocol)
    }
}

private final class ValidatedProjection {
    let kvB: Linear

    init(_ kvB: Linear) {
        self.kvB = kvB
    }
}

class DeepseekV3MLP: Module, UnaryLayer {
    var config: DeepseekV3Configuration
    var hiddenSize: Int
    var intermediateSize: Int
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(config: DeepseekV3Configuration, hiddenSize: Int? = nil, intermediateSize: Int? = nil) {
        self.config = config
        self.hiddenSize = hiddenSize ?? config.hiddenSize
        self.intermediateSize = intermediateSize ?? config.intermediateSize
        self._gateProj.wrappedValue = Linear(self.hiddenSize, self.intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(self.hiddenSize, self.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(self.intermediateSize, self.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        self.downProj(silu(self.gateProj(x)) * self.upProj(x))
    }
}

class MoEGate: Module {
    var config: DeepseekV3Configuration
    var topK: Int?
    var normTopkProb: Bool
    var nRoutedExperts: Int?
    var routedScalingFactor: Float
    var nGroup: Int
    var topkGroup: Int?

    var weight: MLXArray
    var e_score_correction_bias: MLXArray

    init(config: DeepseekV3Configuration) {
        self.config = config
        self.topK = config.numExpertsPerTok
        self.normTopkProb = config.normTopkProb
        self.nRoutedExperts = config.nRoutedExperts
        self.routedScalingFactor = config.routedScalingFactor
        self.nGroup = config.nGroup ?? 1
        self.topkGroup = config.topkGroup
        self.weight = zeros([self.nRoutedExperts ?? 1, config.hiddenSize])
        self.e_score_correction_bias = zeros([self.nRoutedExperts ?? 1])
    }

    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let originalScores = sigmoid(x.matmul(weight.T).asType(.float32))
        var scores = originalScores + e_score_correction_bias
        if nGroup > 1 {
            scores = unflatten(scores, axis: -1, shape: [nGroup, -1])
            let groupScores = top(scores, k: 2, axis: -1).sum(axis: -1, keepDims: true)
            let k = nGroup - (topkGroup ?? 1)
            let groupIdx = argPartition(groupScores, kth: k - 1, axis: -2)[.ellipsis, ..<k, 0...]
            scores = putAlong(scores, stopGradient(groupIdx), values: MLXArray(0.0), axis: -2)
            scores = flattened(scores, start: -2, end: -1)
        }

        let k = topK ?? 1
        let inds = argPartition(-scores, kth: k - 1, axis: -1)[.ellipsis, ..<k]
        scores = takeAlong(originalScores, inds, axis: -1)
        if k > 1, normTopkProb {
            scores = scores / scores.sum(axis: -1, keepDims: true)
        }
        scores = scores * routedScalingFactor

        return (inds, scores)
    }
}

class DeepseekV3MoE: Module, UnaryLayer {
    var config: DeepseekV3Configuration
    var numExpertsPerTok: Int
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    var gate: MoEGate
    @ModuleInfo(key: "shared_experts") var sharedExperts: DeepseekV3MLP?

    init(config: DeepseekV3Configuration) {
        self.config = config
        self.numExpertsPerTok = config.numExpertsPerTok ?? 1

        self._switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.nRoutedExperts ?? 1,
            activation: clippedSilu
        )

        self.gate = MoEGate(config: config)

        if let sharedExpertCount = config.nSharedExperts {
            let intermediateSize = config.moeIntermediateSize * sharedExpertCount
            self._sharedExperts.wrappedValue = DeepseekV3MLP(
                config: config, intermediateSize: intermediateSize)
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (indices, scores) = gate(x)
        var y = switchMLP(x, indices)
        y = weightedExpertSum(y, scores).asType(y.dtype)

        if let shared = sharedExperts {
            y = y + shared(x)
        }
        return y
    }
}

class DeepseekV3DecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: DeepseekV3Attention
    var mlp: UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(config: DeepseekV3Configuration, layerIdx: Int) {
        self._selfAttn.wrappedValue = DeepseekV3Attention(config: config)

        if config.nRoutedExperts != nil,
            layerIdx >= config.firstKDenseReplace,
            layerIdx % config.moeLayerFreq == 0
        {
            self.mlp = DeepseekV3MoE(config: config)
        } else {
            self.mlp = DeepseekV3MLP(config: config)
        }

        self._inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let r = selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
        let h = x + r
        let r2 = mlp(postAttentionLayerNorm(h))
        return h + r2
    }
}

public class DeepseekV3ModelInner: Module {
    var config: DeepseekV3Configuration
    var vocabSize: Int
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    var layers: [DeepseekV3DecoderLayer]
    var startIdx: Int
    var endIdx: Int
    var numLayers: Int
    @ModuleInfo(key: "norm") var norm: RMSNorm
    var pipelineRank: Int
    var pipelineSize: Int

    init(config: DeepseekV3Configuration) {
        self.config = config
        self.vocabSize = config.vocabSize
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self.layers = (0 ..< config.numHiddenLayers).map {
            DeepseekV3DecoderLayer(config: config, layerIdx: $0)
        }
        self.startIdx = 0
        self.endIdx = layers.count
        self.numLayers = endIdx
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.pipelineRank = 0
        self.pipelineSize = 1
    }

    func callAsFunction(_ x: MLXArray, cache: [KVCache]?, inputEmbeddings: MLXArray? = nil) -> MLXArray {
        var h = inputEmbeddings ?? embedTokens(x)

        let attentionMask = createAttentionMask(h: h, cache: cache?.first)

        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: attentionMask, cache: cache?[i])
        }

        return norm(h)
    }
}

public class DeepseekV3Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public var kvHeads: [Int] {
        Array(repeating: latentKVCache ? 1 : args.numKeyValueHeads, count: args.numHiddenLayers)
    }

    /// Whether plain caches hold the shared MLA latent (the default) or per-head keys and
    /// values (the layout of earlier releases, kept to compare the two forms). Caches made
    /// under one setting must not be used under the other.
    public var latentKVCache: Bool {
        get { model.layers.first?.selfAttn.latentKVCache ?? true }
        set { model.layers.forEach { $0.selfAttn.latentKVCache = newValue } }
    }

    var args: DeepseekV3Configuration
    public var model: DeepseekV3ModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ args: DeepseekV3Configuration) {
        self.args = args
        self.model = DeepseekV3ModelInner(config: args)
        self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabSize, bias: false)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        let out = model(inputs, cache: cache)
        return lmHead(out)
    }

    public func callAsFunction(
        _ inputs: MLXArray, cache: [KVCache]?, inputEmbeddings: MLXArray?
    ) -> MLXArray {
        lmHead(model(inputs, cache: cache, inputEmbeddings: inputEmbeddings))
    }

    private func isMultiTokenPredictionLayer(_ key: String) -> Bool {
        let components = key.split(separator: ".", maxSplits: 3)
        guard components.count >= 3,
            components[0] == "model", components[1] == "layers",
            let layerIndex = Int(components[2])
        else { return false }

        return layerIndex >= args.numHiddenLayers
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var newWeights = weights

        func dequant(weight: MLXArray, scaleInv: MLXArray) -> MLXArray {
            let bs = 128
            let (m, n) = (weight.dim(0), weight.dim(1))
            let padBottom = (bs - m % bs) % bs
            let padSide = (bs - n % bs) % bs

            var padded = padded(weight, widths: [.init((0, padBottom)), .init((0, padSide))])
            padded = padded.reshaped([(m + padBottom) / bs, bs, (n + padSide) / bs, bs])
            let scaled = padded * scaleInv[0..., .newAxis, 0..., .newAxis]
            return scaled.reshaped([m + padBottom, n + padSide])[0 ..< m, 0 ..< n]
        }

        for (key, value) in weights {
            if key.contains("weight_scale_inv") {
                let weightKey = key.replacingOccurrences(of: "_scale_inv", with: "")
                if let weight = weights[weightKey] {
                    let dequantized = dequant(weight: weight, scaleInv: value)
                    newWeights[weightKey] = dequantized
                }
            } else if newWeights[key] == nil {
                newWeights[key] = value
            }
        }

        for l in 0 ..< args.numHiddenLayers {
            let prefix = "model.layers.\(l)"
            for (_, projName) in [("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")] {
                for key in ["weight", "scales", "biases"] {
                    let firstKey = "\(prefix).mlp.experts.0.\(projName).\(key)"
                    if weights[firstKey] != nil {
                        let joined = (0 ..< (args.nRoutedExperts ?? 1)).map {
                            weights["\(prefix).mlp.experts.\($0).\(projName).\(key)"]!
                        }
                        newWeights["\(prefix).mlp.switch_mlp.\(projName).\(key)"] = stacked(joined)
                    }
                }
            }
        }

        // Hugging Face checkpoints and older packs store one `kv_b_proj`
        // ([heads * (qk_nope + v), kv_lora]) instead of mlx-lm's per-head `embed_q` and
        // `unembed_out`. Keep it as it is, float or quantized: the latent forms slice it per
        // head (MLAProjections.combined), so nothing is dequantized or requantized.
        for l in 0 ..< args.numHiddenLayers
        where newWeights["model.layers.\(l).self_attn.kv_b_proj.weight"] != nil {
            model.layers[l].selfAttn.useCombinedProjection()
        }

        return newWeights.filter { key, _ in
            !isMultiTokenPredictionLayer(key) && !key.contains("rotary_emb.inv_freq")
        }
    }

    /// Refuses W_UK / W_UV the latent forms would compute wrongly (an adapter wrapping
    /// `kv_b_proj`, a bias, an NVFP4 global scale, groups that straddle a head's rows).
    public func prepare() throws {
        for layer in model.layers {
            try layer.selfAttn.projections.validate(args.mla, context: "deepseek_v3")
        }
    }

    public var loraLayers: [Module] {
        model.layers
    }
}

// MARK: - Chat conventions
//
// Deliberately none. `deepseek_v3` is an architecture shared by DeepSeek-V3 and
// DeepSeek-R1, while always-on reasoning is a property of the R1 checkpoints and
// their chat template, not of the architecture. Declaring it here would advertise
// reasoning for plain V3 too, so R1 is recognized by repo id in
// `DeepSeekR1ConventionsResolver` instead.
