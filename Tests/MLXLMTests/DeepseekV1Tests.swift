import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

private func deepseekV1Config(_ overrides: [String: Any] = [:]) throws -> DeepseekV1Configuration {
    let defaults: [String: Any] = [
        "model_type": "deepseek", "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
        "moe_intermediate_size": 8, "num_hidden_layers": 3, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 4, "n_routed_experts": 4, "n_shared_experts": 1,
        "num_experts_per_tok": 2, "first_k_dense_replace": 1, "moe_layer_freq": 1,
        "norm_topk_prob": false, "scoring_func": "softmax", "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0, "tie_word_embeddings": false,
    ]
    let json = try JSONSerialization.data(withJSONObject: defaults.merging(overrides) { $1 })
    return try JSONDecoder().decode(DeepseekV1Configuration.self, from: json)
}

private func referenceExpert(_ glu: SwitchGLU, _ e: Int, _ x: MLXArray) -> MLXArray {
    let g = matmul(x, glu.gateProj.weight[e].T)
    let u = matmul(x, glu.upProj.weight[e].T)
    return matmul(silu(g) * u, glu.downProj.weight[e].T)
}

struct DeepseekV1Tests {

    @Test("The GigaChat-20B-A3B config decodes: layer 0 dense, 27 MoE layers of 64 experts top-6, two shared experts as one 3584-wide MLP")
    func gigaChatConfig() throws {
        let json = """
            {"model_type": "deepseek", "vocab_size": 128256, "hidden_size": 2048, "intermediate_size": 14336,
             "moe_intermediate_size": 1792, "num_hidden_layers": 28, "num_attention_heads": 16,
             "num_key_value_heads": 8, "head_dim": 128, "n_routed_experts": 64, "n_shared_experts": 2,
             "num_experts_per_tok": 6, "first_k_dense_replace": 1, "moe_layer_freq": 1,
             "norm_topk_prob": false, "scoring_func": "softmax", "rms_norm_eps": 1e-5,
             "rope_theta": 1400000, "rope_scaling": null, "attention_bias": false,
             "tie_word_embeddings": false, "max_position_embeddings": 131072}
            """
        let config = try JSONDecoder().decode(DeepseekV1Configuration.self, from: Data(json.utf8))
        try config.validateModelConfiguration()
        #expect(!config.isMoELayer(0))
        #expect((1 ..< 28).allSatisfy(config.isMoELayer))
        #expect(config.resolvedKVHeads == 8 && config.resolvedHeadDim == 128)
        #expect(config.moeIntermediateSize * (config.sharedExperts ?? 0) == 3584)
    }

    @Test("A scoring function other than softmax is refused at load")
    func sigmoidRefused() throws {
        let config = try deepseekV1Config(["scoring_func": "sigmoid"])
        #expect(throws: ModelFactoryError.self) { try config.validateModelConfiguration() }
    }

    @Test(
        "A config whose dimensions the attention or the router cannot split is refused at load",
        arguments: [
            ("num_attention_heads", 0), ("hidden_size", 0), ("num_hidden_layers", 0),
            ("num_key_value_heads", 0), ("num_key_value_heads", 3), ("head_dim", 3), ("head_dim", 0),
            ("vocab_size", 0), ("moe_layer_freq", 0), ("n_routed_experts", 0),
            ("num_experts_per_tok", 0), ("num_experts_per_tok", 5),
        ])
    func invalidDimensionsRefused(_ key: String, _ value: Int) throws {
        let config = try deepseekV1Config([key: value])
        #expect(throws: ModelFactoryError.self) { try config.validateModelConfiguration() }
    }

    @Test("A config without head_dim takes hidden_size / num_attention_heads and still refuses zero heads")
    func zeroHeadsWithoutHeadDimRefused() throws {
        var config = try deepseekV1Config()
        config.headDim = nil
        try config.validateModelConfiguration()
        config.attentionHeads = 0
        #expect(throws: ModelFactoryError.self) { try config.validateModelConfiguration() }
    }

    @Test("Sanitize leaves an incomplete per-expert set unstacked, so the strict load reports the missing expert")
    func sanitizeKeepsIncompleteExperts() throws {
        let model = DeepseekV1Model(try deepseekV1Config())
        var weights: [String: MLXArray] = [:]
        for e in [0, 1, 3] {
            weights["model.layers.1.mlp.experts.\(e).gate_proj.weight"] = MLXArray.zeros([8, 2])
        }
        for e in 0 ..< 4 {
            weights["model.layers.1.mlp.experts.\(e).up_proj.weight"] = MLXArray.zeros([8, 2])
        }
        let out = model.sanitize(weights: weights)
        #expect(out["model.layers.1.mlp.switch_mlp.gate_proj.weight"] == nil)
        #expect([0, 1, 3].allSatisfy { out["model.layers.1.mlp.experts.\($0).gate_proj.weight"] != nil })
        #expect(out["model.layers.1.mlp.switch_mlp.up_proj.weight"]?.shape == [4, 8, 2])
    }

    @Test("The MoE block equals a per-expert loop over softmax top-k weights plus the shared expert, as the reference moe_infer computes")
    func moeMatchesReference() throws {
        try Device.withDefaultDevice(.cpu) {
            let config = try deepseekV1Config()
            let moe = withRandomState(MLXRandom.RandomState(seed: 896)) { DeepseekV1MoE(config, experts: 4) }
            let x = withRandomState(MLXRandom.RandomState(seed: 7)) { MLXRandom.normal([1, 5, 16]) }
            let out = moe(x)

            let probs = softmax(matmul(x, moe.gate.weight.T), axis: -1, precise: true)
            let shared = try #require(moe.sharedExperts)
            var rows: [MLXArray] = []
            for t in 0 ..< 5 {
                let token = x[0, t ..< t + 1]
                let p = probs[0, t].asArray(Float.self)
                let top = p.indices.sorted { p[$0] > p[$1] }.prefix(2)
                var y = shared(token)
                for e in top { y = y + referenceExpert(moe.switchMLP, e, token) * p[e] }
                rows.append(y)
            }
            let reference = concatenated(rows, axis: 0).expandedDimensions(axis: 0)
            #expect(allClose(out, reference, rtol: 1e-4, atol: 1e-5).item(Bool.self))
        }
    }

    @Test("The model gives [batch, sequence, vocab] logits and caches one KV entry per layer")
    func forwardShape() throws {
        let model = DeepseekV1Model(try deepseekV1Config())
        let logits = model(MLXArray([1, 2, 3] as [Int32]).reshaped(1, 3), cache: nil)
        #expect(logits.shape == [1, 3, 32])
        #expect(model.kvHeads == [2, 2, 2])
    }

    @Test("Sanitize stacks per-expert weights, scales and biases into switch_mlp, drops rotary inv_freq, and keeps a stacked MLX pack as is")
    func sanitizeStacksExperts() throws {
        let model = DeepseekV1Model(try deepseekV1Config())
        var weights: [String: MLXArray] = ["model.layers.0.self_attn.rotary_emb.inv_freq": MLXArray.zeros([2])]
        for e in 0 ..< 4 {
            for p in ["gate_proj", "up_proj", "down_proj"] {
                for s in ["weight", "scales", "biases"] {
                    weights["model.layers.1.mlp.experts.\(e).\(p).\(s)"] = MLXArray.zeros([8, 2])
                }
            }
        }
        weights["model.layers.2.mlp.switch_mlp.gate_proj.weight"] = MLXArray.zeros([4, 8, 2])
        let out = model.sanitize(weights: weights)
        #expect(!out.keys.contains { $0.contains(".experts.") || $0.contains("inv_freq") })
        for p in ["gate_proj", "up_proj", "down_proj"] {
            for s in ["weight", "scales", "biases"] {
                #expect(out["model.layers.1.mlp.switch_mlp.\(p).\(s)"]?.shape == [4, 8, 2])
            }
        }
        #expect(out["model.layers.2.mlp.switch_mlp.gate_proj.weight"]?.shape == [4, 8, 2])
    }
}
