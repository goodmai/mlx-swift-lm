//
//  Qwen35MoE.swift
//  mlx-swift-lm
//
//  Created by John Mai on 2026/2/25.
//
//  Port of https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/qwen3_5_moe
//

import MLX

public final class Qwen35MoE: Qwen35 {
    public override func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var remapped = [String: MLXArray]()
        remapped.reserveCapacity(weights.count)
        for (key, value) in weights {
            remapped[key] = value
        }

        let numExperts = config.textConfiguration.numExperts
        for layer in 0 ..< config.textConfiguration.hiddenLayers {
            let prefixes = [
                "model.language_model.layers.\(layer).mlp",
                "language_model.model.layers.\(layer).mlp",
                "model.layers.\(layer).mlp",
            ]

            for prefix in prefixes {
                let gateUpKey = "\(prefix).experts.gate_up_proj"
                if let gateUp = remapped.removeValue(forKey: gateUpKey) {
                    let mid = gateUp.dim(-2) / 2
                    remapped["\(prefix).switch_mlp.gate_proj.weight"] =
                        gateUp[
                            .ellipsis, ..<mid, 0...]
                    remapped["\(prefix).switch_mlp.up_proj.weight"] =
                        gateUp[
                            .ellipsis, mid..., 0...]

                    let downProjKey = "\(prefix).experts.down_proj"
                    if let downProj = remapped.removeValue(forKey: downProjKey) {
                        remapped["\(prefix).switch_mlp.down_proj.weight"] = downProj
                    }
                } else if numExperts > 0 {
                    Self.stackUnfusedExperts(
                        in: &remapped, prefix: prefix, numExperts: numExperts)
                }
            }
        }

        return super.sanitize(weights: remapped)
    }

    private static func stackUnfusedExperts(
        in weights: inout [String: MLXArray], prefix: String, numExperts: Int
    ) {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            for suffix in ["weight", "scales", "biases"] {
                guard weights["\(prefix).experts.0.\(proj).\(suffix)"] != nil else { continue }
                let keys = (0 ..< numExperts).map { "\(prefix).experts.\($0).\(proj).\(suffix)" }
                guard keys.allSatisfy({ weights[$0] != nil }) else { continue }
                let stackedExperts = stacked(keys.compactMap { weights.removeValue(forKey: $0) })
                weights["\(prefix).switch_mlp.\(proj).\(suffix)"] = stackedExperts
            }
        }
    }
}
