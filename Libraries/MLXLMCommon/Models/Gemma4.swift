import MLX

/// Per-layer key/value state threaded between Gemma 4 decoder layers when KV sharing
/// is enabled.
///
/// `public` rather than `package` because `Gemma4DecoderLayer.callAsFunction` is exposed
/// at `@_spi(GemmaEncoder)` scope for encoder-style client taps, and it appears in that
/// signature — an SPI method cannot be called from outside the package if a type in its
/// signature is package-scoped. Clients that do not use KV sharing pass `nil` and ignore
/// the returned value.
public enum Gemma4SharedKVState {
    case regular(keys: MLXArray, values: MLXArray)
    case quantized(
        keys: (MLXArray, MLXArray, MLXArray?),
        values: (MLXArray, MLXArray, MLXArray?),
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    )

    public var sequenceLength: Int {
        switch self {
        case .regular(let keys, _):
            keys.dim(2)
        case .quantized(let keys, _, _, _, _):
            keys.0.dim(-2)
        }
    }
}

/// The trailing rows a Gemma 4 forward keeps from its first KV-shared layer on.
///
/// KV-shared layers read an earlier layer's K/V and write no cache, so from the first of
/// them on a row matters only if its output is read. When the caller reads the logits of
/// the last `logitsToKeep` positions only, the hidden state and the per-layer inputs are
/// cut to those rows before the first shared layer. Queries are the kept rows while keys
/// and values stay the full shared K/V, so masks keep only the kept query rows and the
/// RoPE offset moves to the first kept position: each kept row computes what it computes
/// in the full forward. llama.cpp prunes the same way (`inp_prune_ids`, goodmai/basalt#939).
package struct Gemma4SharedLayerRows {
    /// Leading rows dropped.
    package let skip: Int

    /// `nil` when nothing would be dropped: `logitsToKeep` is `nil`, not positive, or
    /// covers all `length` rows.
    package init?(length: Int, logitsToKeep: Int?) {
        guard let logitsToKeep, logitsToKeep > 0, logitsToKeep < length else { return nil }
        skip = length - logitsToKeep
    }

    /// The kept rows of a `[B, L, ...]` array.
    package func rows(_ x: MLXArray) -> MLXArray {
        x[0..., skip...]
    }

    /// The kept query rows (axis -2) of an explicit mask. Symbolic causal masks already
    /// align the queries to the last keys, and a mask broadcast over queries stays as is.
    package func mask(_ mask: MLXFast.ScaledDotProductAttentionMaskMode)
        -> MLXFast.ScaledDotProductAttentionMaskMode
    {
        switch mask {
        case .array(let array): .array(queryRows(array))
        case .arrays(let arrays): .arrays(arrays.map(queryRows))
        case .causal, .none: mask
        }
    }

    /// The RoPE offset of the first kept row.
    package func offset(_ offset: RoPEOffset?) -> RoPEOffset {
        switch offset {
        case nil: .scalar(skip)
        case .scalar(let value): .scalar(value + skip)
        case .batch(let values): .batch(values + skip)
        }
    }

    private func queryRows(_ mask: MLXArray) -> MLXArray {
        mask.dim(-2) == 1 ? mask : mask[.ellipsis, skip..., 0...]
    }
}
