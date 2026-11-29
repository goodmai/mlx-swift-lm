// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

// MARK: - MultiLinear

/// One linear map per attention head, weight `[numHeads, outputDims, inputDims]`. The input
/// carries the head axis at `-3` (or a 1 there, which broadcasts over the heads). With
/// `transpose` it maps `inputDims -> outputDims` (`x @ Wᵀ`); without, `outputDims -> inputDims`.
public class MultiLinear: Module, Quantizable {
    public let inputDims: Int
    public let outputDims: Int
    public let numHeads: Int

    @ParameterInfo(key: "weight") public var weight: MLXArray

    public init(inputDims: Int, outputDims: Int, numHeads: Int) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numHeads = numHeads

        let scale = sqrt(1.0 / Float(inputDims))
        _weight.wrappedValue = MLXRandom.uniform(
            low: -scale,
            high: scale,
            [numHeads, outputDims, inputDims]
        )
        super.init()
    }

    public func callAsFunction(_ x: MLXArray, transpose: Bool = true) -> MLXArray {
        x.matmul(transpose ? weight.swappedAxes(-1, -2) : weight)
    }

    /// Stays float when `groupSize` does not divide `inputDims`, so a model-wide quantize
    /// skips this layer instead of trapping in `MLX.quantized`.
    public func toQuantized(groupSize: Int, bits: Int, mode: QuantizationMode) -> Module {
        guard inputDims.isMultiple(of: groupSize) else { return self }
        return QuantizedMultiLinear(weight: weight, groupSize: groupSize, bits: bits, mode: mode)
    }
}

/// ``MultiLinear`` with a packed weight `[numHeads, outputDims, inputDims / pack]`, the
/// Swift form of mlx-lm's `QuantizedMultiLinear`.
public class QuantizedMultiLinear: Module, Quantized {
    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationMode

    @ParameterInfo(key: "weight") public var weight: MLXArray
    @ParameterInfo(key: "scales") public var scales: MLXArray
    @ParameterInfo(key: "biases") public var biases: MLXArray?

    /// Quantizes a float ``MultiLinear`` weight.
    public init(weight: MLXArray, groupSize: Int, bits: Int, mode: QuantizationMode = .affine) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
        let (quantizedWeight, scales, biases) = MLX.quantized(
            weight, groupSize: groupSize, bits: bits, mode: mode)
        _weight.wrappedValue = quantizedWeight
        _scales.wrappedValue = scales
        _biases.wrappedValue = biases
        super.init()
        self.freeze()
    }

    /// Wraps an already packed weight.
    public init(
        weight: MLXArray, scales: MLXArray, biases: MLXArray?, groupSize: Int, bits: Int,
        mode: QuantizationMode = .affine
    ) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
        _weight.wrappedValue = weight
        _scales.wrappedValue = scales
        _biases.wrappedValue = biases
        super.init()
        self.freeze()
    }

    public func callAsFunction(_ x: MLXArray, transpose: Bool = true) -> MLXArray {
        quantizedMM(
            x, weight, scales: scales, biases: biases, transpose: transpose,
            groupSize: groupSize, bits: bits, mode: mode)
    }
}

/// Calls a ``MultiLinear`` or the ``QuantizedMultiLinear`` the loader swapped in for it.
public func callMultiLinear(_ module: Module, _ x: MLXArray, transpose: Bool = true) -> MLXArray {
    if let multiLinear = module as? MultiLinear {
        return multiLinear(x, transpose: transpose)
    } else if let quantized = module as? QuantizedMultiLinear {
        return quantized(x, transpose: transpose)
    } else {
        fatalError("Module must be MultiLinear or QuantizedMultiLinear")
    }
}

// MARK: - Multi-head latent attention

/// The shape of one DeepSeek-style multi-head latent attention (MLA) layer.
///
/// Each token caches `c_kv` (`kvLoraRank` values after the KV latent norm) and one rotated
/// RoPE key `k_pe` (`qkRopeHeadDim`) shared by all heads, instead of per-head keys and values.
/// A head's query splits into a no-RoPE part (`qkNopeHeadDim`) and a RoPE part; its key's
/// no-RoPE part is `c_kv · W_UKᵀ`, its value `c_kv · W_UVᵀ` (`vHeadDim`, which may differ from
/// `qkNopeHeadDim`).
public struct MLAConfig: Sendable, Equatable {
    public let heads: Int
    public let kvLoraRank: Int
    public let qkNopeHeadDim: Int
    public let qkRopeHeadDim: Int
    public let vHeadDim: Int
    /// `mscale² / sqrt(qk_head_dim)`, see ``softmaxScale(qkHeadDim:ropeScaling:)``.
    public let scale: Float

    public init(
        heads: Int, kvLoraRank: Int, qkNopeHeadDim: Int, qkRopeHeadDim: Int, vHeadDim: Int,
        ropeScaling: [String: StringOrNumber]?
    ) {
        self.heads = heads
        self.kvLoraRank = kvLoraRank
        self.qkNopeHeadDim = qkNopeHeadDim
        self.qkRopeHeadDim = qkRopeHeadDim
        self.vHeadDim = vHeadDim
        self.scale = Self.softmaxScale(
            qkHeadDim: qkNopeHeadDim + qkRopeHeadDim, ropeScaling: ropeScaling)
    }

    public var qkHeadDim: Int { qkNopeHeadDim + qkRopeHeadDim }

    /// Cached values per token per layer: `c_kv` and `k_pe`.
    public var latentElementsPerToken: Int { kvLoraRank + qkRopeHeadDim }

    /// DeepSeek's softmax scale: `qk_head_dim^-0.5`, times `mscale²` with
    /// `mscale = 0.1 · mscale_all_dim · ln(factor) + 1` when YaRN scales the context
    /// (`factor > 1` and a nonzero `mscale_all_dim`).
    public static func softmaxScale(qkHeadDim: Int, ropeScaling: [String: StringOrNumber]?) -> Float {
        let base = pow(Float(qkHeadDim), -0.5)
        guard let mscaleAllDim = ropeScaling?["mscale_all_dim"]?.asFloat(), mscaleAllDim != 0,
            let factor = ropeScaling?["factor"]?.asFloat(), factor > 1
        else { return base }
        let mscale = 0.1 * mscaleAllDim * log(factor) + 1.0
        return base * mscale * mscale
    }

    /// Refuses shapes the latent forms cannot split: every dimension positive, and an even
    /// RoPE part (it rotates in pairs).
    public func validate(context: String) throws {
        let dims = [
            ("num_attention_heads", heads), ("kv_lora_rank", kvLoraRank),
            ("qk_nope_head_dim", qkNopeHeadDim), ("qk_rope_head_dim", qkRopeHeadDim),
            ("v_head_dim", vHeadDim),
        ]
        if let (name, value) = dims.first(where: { $0.1 <= 0 }) {
            throw ModelFactoryError.invalidConfiguration(
                "\(context) MLA needs a positive \(name), got \(value)")
        }
        guard qkRopeHeadDim.isMultiple(of: 2) else {
            throw ModelFactoryError.invalidConfiguration(
                "\(context) MLA rotates qk_rope_head_dim in pairs, got \(qkRopeHeadDim)")
        }
    }
}

/// W_UK and W_UV of one MLA layer, in either checkpoint layout.
public enum MLAProjections {
    /// mlx-lm packs: `embed_q` (W_UK transposed per head, `[H, kv_lora_rank, qk_nope]`) and
    /// `unembed_out` (W_UV per head, `[H, v, kv_lora_rank]`), each a ``MultiLinear`` or a
    /// ``QuantizedMultiLinear``.
    case perHead(embedQ: Module, unembedOut: Module)
    /// Hugging Face checkpoints and older packs: one `kv_b_proj` (`[H · (qk_nope + v),
    /// kv_lora_rank]`, a `Linear` or `QuantizedLinear`), each head's key rows then value rows.
    /// It is sliced per head without dequantizing: quantization packs along kv_lora_rank, so
    /// every row keeps its groups.
    case combined(Linear)

    /// `q_nope · W_UK`: `[B, H, L, qk_nope]` to `[B, H, L, kv_lora_rank]`.
    public func absorbQuery(_ qNope: MLXArray, _ config: MLAConfig) -> MLXArray {
        switch self {
        case .perHead(let embedQ, _): callMultiLinear(embedQ, qNope)
        case .combined(let kvB): Self.project(kvB, config, keys: true, qNope, transpose: false)
        }
    }

    /// Per-head no-RoPE keys `c_kv · W_UKᵀ`: `[B, 1, S, kv_lora_rank]` to `[B, H, S, qk_nope]`.
    public func keys(_ latent: MLXArray, _ config: MLAConfig) -> MLXArray {
        switch self {
        case .perHead(let embedQ, _): callMultiLinear(embedQ, latent, transpose: false)
        case .combined(let kvB): Self.project(kvB, config, keys: true, latent, transpose: true)
        }
    }

    /// `x · W_UVᵀ`: the values from the latent (`[B, 1, S, kv_lora_rank]`) or a head's output
    /// from its attended latent (`[B, H, L, kv_lora_rank]`), to `[B, H, ·, v]`.
    public func unembed(_ x: MLXArray, _ config: MLAConfig) -> MLXArray {
        switch self {
        case .perHead(_, let unembedOut): callMultiLinear(unembedOut, x)
        case .combined(let kvB): Self.project(kvB, config, keys: false, x, transpose: true)
        }
    }

    /// Refuses projections the slices would compute wrongly: an adapter or other wrapper (it
    /// would be bypassed), a bias, an NVFP4 global scale, groups that straddle heads' rows, or
    /// a row count that does not match the config.
    public func validate(_ config: MLAConfig, context: String) throws {
        func refuse(_ reason: String) -> any Error {
            ModelFactoryError.invalidConfiguration("\(context): \(reason)")
        }
        switch self {
        case .perHead(let embedQ, let unembedOut):
            guard [embedQ, unembedOut].allSatisfy({ $0 is MultiLinear || $0 is QuantizedMultiLinear })
            else { throw refuse("embed_q and unembed_out must be MultiLinear or QuantizedMultiLinear") }
        case .combined(let kvB):
            let kind = type(of: kvB)
            guard kind == Linear.self || kind == QuantizedLinear.self else {
                throw refuse("kv_b_proj is a \(kind); the latent forms slice only a Linear or QuantizedLinear")
            }
            guard kvB.bias == nil else { throw refuse("kv_b_proj has a bias, which the latent forms cannot fold") }
            guard kvB.weight.dim(0) == config.heads * (config.qkNopeHeadDim + config.vHeadDim) else {
                throw refuse("kv_b_proj has \(kvB.weight.dim(0)) rows, not heads × (qk_nope + v)")
            }
            if let quantized = kvB as? QuantizedLinear {
                guard quantized.globalScale == nil else {
                    throw refuse("kv_b_proj carries an NVFP4 global_scale, which the per-head slices do not apply")
                }
                guard config.kvLoraRank.isMultiple(of: quantized.groupSize) else {
                    throw refuse("kv_lora_rank \(config.kvLoraRank) is not a multiple of the quantization group \(quantized.groupSize)")
                }
            }
        }
    }

    private static func project(
        _ kvB: Linear, _ config: MLAConfig, keys: Bool, _ x: MLXArray, transpose: Bool
    ) -> MLXArray {
        let nope = config.qkNopeHeadDim
        let rows = keys ? 0 ..< nope : nope ..< nope + config.vHeadDim
        func perHead(_ array: MLXArray) -> MLXArray {
            array.reshaped(config.heads, nope + config.vHeadDim, -1)[0..., rows, 0...]
        }
        if let quantized = kvB as? QuantizedLinear {
            return quantizedMM(
                x, perHead(quantized.weight), scales: perHead(quantized.scales),
                biases: quantized.biases.map(perHead), transpose: transpose,
                groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode)
        }
        let weight = perHead(kvB.weight)
        return matmul(x, transpose ? weight.swappedAxes(-1, -2) : weight)
    }
}

extension MLAConfig {
    /// One query attends in the absorbed form, more than one in the expanded form. Both take
    /// the whole cached latent `[B, 1, S, kv_lora_rank]` and RoPE keys `[B, 1, S, qk_rope]`
    /// and return `[B, H, L, v]`.
    public func attention(
        qNope: MLXArray, qPe: MLXArray, latent: MLXArray, pe: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, projections: MLAProjections
    ) -> MLXArray {
        qNope.dim(2) == 1
            ? absorbedDecode(
                qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: projections)
            : expandedAttention(
                qNope: qNope, qPe: qPe, latent: latent, pe: pe, mask: mask, projections: projections)
    }

    /// Decode: scores = (q_nope · W_UK) · c_kvᵀ + q_pe · k_peᵀ, out = (softmax · c_kv) · W_UVᵀ.
    /// The RoPE scores (`[B, H, 1, S]`, the size of the scores themselves) enter the attention
    /// as an additive mask that also carries a padding mask, so keys and values are the one
    /// cached latent stream, read once per head group.
    public func absorbedDecode(
        qNope: MLXArray, qPe: MLXArray, latent: MLXArray, pe: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, projections: MLAProjections
    ) -> MLXArray {
        precondition(qNope.dim(2) == 1, "the absorbed MLA form takes one query; expand longer chunks")
        var peScores = matmul(qPe * scale, pe.swappedAxes(-1, -2))
        if let allowed = mask.mask {
            peScores =
                allowed.dtype == .bool
                ? MLX.where(allowed, peScores, MLXArray.maskFill(for: peScores.dtype))
                : peScores + allowed.asType(peScores.dtype)
        }
        let latentOut = MLXFast.scaledDotProductAttention(
            queries: projections.absorbQuery(qNope, self), keys: latent, values: latent,
            scale: scale, mask: .array(peScores))
        return projections.unembed(latentOut, self)
    }

    /// Prefill and speculative verify: per-head keys and values rebuilt from the latent for
    /// this chunk, under the caller's causal or array mask, so no `[B, H, L, S]` RoPE-score
    /// mask is ever built.
    public func expandedAttention(
        qNope: MLXArray, qPe: MLXArray, latent: MLXArray, pe: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, projections: MLAProjections
    ) -> MLXArray {
        MLXFast.scaledDotProductAttention(
            queries: concatenated([qNope, qPe], axis: -1),
            keys: expandedKeys(latent: latent, pe: pe, projections: projections),
            values: projections.unembed(latent, self), scale: scale, mask: mask)
    }

    /// Per-head keys `[B, H, S, qk_nope + qk_rope]`: `c_kv · W_UKᵀ` beside the shared `k_pe`.
    public func expandedKeys(latent: MLXArray, pe: MLXArray, projections: MLAProjections) -> MLXArray {
        concatenated(
            [projections.keys(latent, self), repeated(pe, count: heads, axis: 1)], axis: -1)
    }
}
