// Copyright © 2026 Apple Inc.
//
// Verifies the #143 fix: Qwen35 VLM sanitize must remap bare `model.*`
// weight keys to `language_model.model.*`. Pre-fix the keys fell through
// unchanged and `language_model` lost its tensors at load time.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import XCTest

final class Qwen35SanitizeTests: XCTestCase {

    private func makeMinimalConfig(numExperts: Int = 0, numExpertsPerTok: Int = 0) throws
        -> MLXVLM.Qwen35Configuration
    {
        // Minimum-viable config with small dims so module init stays cheap.
        // Only the fields without defaults need values; everything else
        // falls back to the public defaults (which we never exercise in the
        // sanitize-only test).
        let json = """
            {
                "model_type": "qwen3_5_moe_vl",
                "text_config": {
                    "hidden_size": 8,
                    "num_hidden_layers": 1,
                    "intermediate_size": 16,
                    "moe_intermediate_size": 8,
                    "shared_expert_intermediate_size": 8,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "linear_num_value_heads": 1,
                    "linear_num_key_heads": 1,
                    "linear_key_head_dim": 8,
                    "linear_value_head_dim": 8,
                    "linear_conv_kernel_dim": 4,
                    "vocab_size": 32,
                    "full_attention_interval": 2,
                    "num_experts": \(numExperts),
                    "num_experts_per_tok": \(numExpertsPerTok)
                },
                "vision_config": {
                    "model_type": "qwen3_5_moe_vl",
                    "depth": 1,
                    "hidden_size": 8,
                    "intermediate_size": 16,
                    "out_hidden_size": 8,
                    "num_heads": 1,
                    "patch_size": 16,
                    "spatial_merge_size": 1,
                    "temporal_patch_size": 1,
                    "num_position_embeddings": 8
                }
            }
            """
        return try JSONDecoder().decode(
            MLXVLM.Qwen35Configuration.self, from: Data(json.utf8))
    }

    /// Pre-fix, weights with `model.*` paths (no `language_model` prefix and
    /// no `visual` prefix) fell through `sanitize` unchanged, so the
    /// `language_model` submodule received no weights and load failed with
    /// `keyNotFound`.
    func testBareModelKeysAreRemapped() throws {
        let config = try makeMinimalConfig()
        let model = Qwen35(config)

        // 2D dummy avoids tripping vision-side sanitize transposes for any
        // weights that flow through the Qwen3VL vision model's sanitize at
        // the end of Qwen35.sanitize — only language-side keys are tested.
        let dummy = MLXArray.zeros([1, 1])
        let weights: [String: MLXArray] = [
            // Path that issue #143 calls out: bare `model.layers.*`.
            "model.layers.0.mlp.up_proj.weight": dummy,
            "model.layers.0.self_attn.q_proj.weight": dummy,
            "model.embed_tokens.weight": dummy,
            "model.norm.weight": dummy,
            // Already-namespaced path — verify the existing rename branch
            // still fires.
            "model.language_model.layers.0.mlp.up_proj.weight": dummy,
            // Top-level path the existing logic remaps.
            "lm_head.weight": dummy,
        ]

        let sanitized = model.sanitize(weights: weights)

        // Bare `model.*` keys are now under `language_model.model.*`.
        XCTAssertNotNil(
            sanitized["language_model.model.layers.0.mlp.up_proj.weight"],
            "bare `model.layers.0.mlp.up_proj.weight` must be remapped")
        XCTAssertNotNil(
            sanitized["language_model.model.layers.0.self_attn.q_proj.weight"])
        XCTAssertNotNil(sanitized["language_model.model.embed_tokens.weight"])
        XCTAssertNotNil(sanitized["language_model.model.norm.weight"])

        // The `lm_head` rename branch is preserved.
        XCTAssertNotNil(sanitized["language_model.lm_head.weight"])

        // None of the bare `model.*` keys remain in the sanitized dict.
        for key in sanitized.keys {
            XCTAssertFalse(
                key.hasPrefix("model.layers.")
                    || key == "model.embed_tokens.weight"
                    || key == "model.norm.weight",
                "bare model.* key leaked through sanitize: \(key)")
        }
    }

    /// A pre-converted MLX checkpoint (conv1d already sanitized, trailing dim
    /// == 1, no MTP tensors) already stores RMSNorm weights in the shifted
    /// convention. Sanitize must NOT add the `+1` again: double-shifting every
    /// layernorm decoheres the whole model and produces garbage tokens. This is
    /// the VLM/LLM sanitize divergence — the LLM path gated the shift, the VLM
    /// path did not.
    func testPreConvertedNormWeightsAreNotShifted() throws {
        let config = try makeMinimalConfig()
        let model = Qwen35(config)

        let weights: [String: MLXArray] = [
            // Sanitized conv1d (trailing dim == 1) marks an already-converted
            // checkpoint, so the norm shift must be suppressed.
            "language_model.model.layers.0.linear_attn.conv1d.weight": MLXArray.zeros([8, 4, 1]),
            "language_model.model.norm.weight": MLXArray.zeros([8]),
        ]

        let sanitized = model.sanitize(weights: weights)

        let norm = try XCTUnwrap(sanitized["language_model.model.norm.weight"])
        XCTAssertEqual(
            norm.sum().item(Float.self), 0.0, accuracy: 1e-6,
            "pre-converted norm weight must not be +1 shifted (double-shift => garbage)")
    }

    /// A converted MLX checkpoint can keep its MTP head. Its keys must not
    /// reach the model, or loading fails with unhandled keys.
    func testMLXCheckpointDropsMTPWeights() throws {
        let config = try makeMinimalConfig()
        let model = Qwen35(config)

        let dummy = MLXArray.zeros([1, 1])
        let weights: [String: MLXArray] = [
            "language_model.model.norm.weight": dummy,
            "language_model.mtp.fc.weight": dummy,
            "language_model.mtp.layers.0.self_attn.q_proj.weight": dummy,
        ]

        let sanitized = model.sanitize(weights: weights, metadata: ["format": "mlx"])

        XCTAssertEqual(Set(sanitized.keys), ["language_model.model.norm.weight"])
    }

    /// A raw HF checkpoint (unsanitized conv1d, trailing dim != 1) stores
    /// RMSNorm weights un-shifted, so sanitize must add the `+1`.
    func testRawCheckpointNormWeightsAreShifted() throws {
        let config = try makeMinimalConfig()
        let model = Qwen35(config)

        let weights: [String: MLXArray] = [
            // Unsanitized conv1d (trailing dim != 1) marks a raw checkpoint.
            "language_model.model.layers.0.linear_attn.conv1d.weight": MLXArray.zeros([8, 1, 4]),
            "language_model.model.norm.weight": MLXArray.zeros([8]),
        ]

        let sanitized = model.sanitize(weights: weights)

        let norm = try XCTUnwrap(sanitized["language_model.model.norm.weight"])
        XCTAssertEqual(
            norm.sum().item(Float.self), 8.0, accuracy: 1e-6,
            "raw-checkpoint norm weight must be +1 shifted (8 zeros => sum 8)")
    }

    private func makeMinimalLLMConfig(numExperts: Int = 4, numExpertsPerTok: Int = 2) throws
        -> MLXLLM.Qwen35Configuration
    {
        let json = """
            {
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "hidden_size": 16,
                    "num_hidden_layers": 2,
                    "intermediate_size": 32,
                    "moe_intermediate_size": 16,
                    "shared_expert_intermediate_size": 16,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 8,
                    "linear_num_value_heads": 2,
                    "linear_num_key_heads": 1,
                    "linear_key_head_dim": 8,
                    "linear_value_head_dim": 8,
                    "linear_conv_kernel_dim": 4,
                    "vocab_size": 32,
                    "full_attention_interval": 2,
                    "num_experts": \(numExperts),
                    "num_experts_per_tok": \(numExpertsPerTok)
                }
            }
            """
        return try JSONDecoder().decode(
            MLXLLM.Qwen35Configuration.self, from: Data(json.utf8))
    }

    /// Raw per-expert checkpoints (such as InternScience/Sage-A1.5, goodmai/basalt#980)
    /// store `mlp.experts.{0..E-1}.{gate,up,down}_proj.weight` instead of fused
    /// `mlp.experts.gate_up_proj` + `mlp.experts.down_proj`. Both LLM and VLM sanitize
    /// must stack them into identical `switch_mlp.*` weights and produce identical forward logits.
    func testUnfusedExpertsMatchFusedInLLMAndVLM() throws {
        let numExperts = 4
        let llmConfig = try makeMinimalLLMConfig(numExperts: numExperts, numExpertsPerTok: 2)
        let fusedLLM = MLXLLM.Qwen35MoEModel(llmConfig)
        let unfusedLLM = MLXLLM.Qwen35MoEModel(llmConfig)

        let baseWeights = Dictionary(
            uniqueKeysWithValues: fusedLLM.parameters().flattened().map { ($0.0, $0.1) })
        var fusedRaw = baseWeights
        var unfusedRaw = baseWeights
        for l in 0 ..< 2 {
            let prefix = "language_model.model.layers.\(l).mlp"
            let rawPrefix = "model.language_model.layers.\(l).mlp"
            let gateW = try XCTUnwrap(baseWeights["\(prefix).switch_mlp.gate_proj.weight"])
            let upW = try XCTUnwrap(baseWeights["\(prefix).switch_mlp.up_proj.weight"])
            let downW = try XCTUnwrap(baseWeights["\(prefix).switch_mlp.down_proj.weight"])
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                fusedRaw.removeValue(forKey: "\(prefix).switch_mlp.\(proj).weight")
                unfusedRaw.removeValue(forKey: "\(prefix).switch_mlp.\(proj).weight")
            }
            fusedRaw["\(rawPrefix).experts.gate_up_proj"] = concatenated([gateW, upW], axis: -2)
            fusedRaw["\(rawPrefix).experts.down_proj"] = downW
            for e in 0 ..< numExperts {
                unfusedRaw["\(rawPrefix).experts.\(e).gate_proj.weight"] = gateW[e]
                unfusedRaw["\(rawPrefix).experts.\(e).up_proj.weight"] = upW[e]
                unfusedRaw["\(rawPrefix).experts.\(e).down_proj.weight"] = downW[e]
            }
        }

        let llmFusedSanitized = fusedLLM.sanitize(weights: fusedRaw)
        let llmUnfusedSanitized = unfusedLLM.sanitize(weights: unfusedRaw)
        XCTAssertEqual(Set(llmFusedSanitized.keys), Set(llmUnfusedSanitized.keys))
        for l in 0 ..< 2 {
            let prefix = "language_model.model.layers.\(l).mlp"
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let key = "\(prefix).switch_mlp.\(proj).weight"
                let fused = try XCTUnwrap(llmFusedSanitized[key])
                let unfused = try XCTUnwrap(llmUnfusedSanitized[key])
                let diff = abs(fused - unfused).max().item(Float.self)
                XCTAssertEqual(diff, 0.0, accuracy: 1e-6)
            }
        }

        try fusedLLM.update(parameters: ModuleParameters.unflattened(llmFusedSanitized), verify: .all)
        try unfusedLLM.update(parameters: ModuleParameters.unflattened(llmUnfusedSanitized), verify: .all)
        let tokens = MLXArray([Int32(1), 5, 9, 3]).reshaped(1, 4)
        let fusedLogits = fusedLLM(tokens, cache: try fusedLLM.newCache(parameters: nil))
        let unfusedLogits = unfusedLLM(tokens, cache: try unfusedLLM.newCache(parameters: nil))
        eval(fusedLogits, unfusedLogits)
        let maxDiff = abs(fusedLogits - unfusedLogits).max().item(Float.self)
        XCTAssertLessThanOrEqual(maxDiff, 1e-5)
        XCTAssertEqual(
            argMax(fusedLogits, axis: -1).asArray(Int32.self),
            argMax(unfusedLogits, axis: -1).asArray(Int32.self))

        let vlmConfig = try makeMinimalConfig(numExperts: numExperts, numExpertsPerTok: 2)
        let vlm = MLXVLM.Qwen35MoE(vlmConfig)
        let prefix0 = "language_model.model.layers.0.mlp"
        let vlmFused = vlm.sanitize(weights: fusedRaw.filter { !$0.key.contains("layers.1.") })
        let vlmUnfused = vlm.sanitize(weights: unfusedRaw.filter { !$0.key.contains("layers.1.") })
        XCTAssertEqual(Set(vlmFused.keys), Set(vlmUnfused.keys))
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let key = "\(prefix0).switch_mlp.\(proj).weight"
            let fused = try XCTUnwrap(vlmFused[key])
            let unfused = try XCTUnwrap(vlmUnfused[key])
            let diff = abs(fused - unfused).max().item(Float.self)
            XCTAssertEqual(diff, 0.0, accuracy: 1e-6)
        }

        var partial = unfusedRaw
        partial.removeValue(forKey: "model.language_model.layers.0.mlp.experts.3.gate_proj.weight")
        let partialSanitized = unfusedLLM.sanitize(weights: partial)
        XCTAssertNil(partialSanitized["\(prefix0).switch_mlp.gate_proj.weight"])
    }
}
