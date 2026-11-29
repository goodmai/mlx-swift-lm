import CoreImage
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

private let realVisionLayerTypes = [
    "conv", "conv", "full_attention", "conv", "full_attention", "conv", "full_attention",
    "conv", "full_attention", "conv", "full_attention", "conv", "full_attention", "conv",
]

private let realTextLayerTypes = [
    "conv", "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention",
    "conv", "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
]

private func tinyLFM3VLConfig(
    visionLayerTypes: [String] = ["conv", "full_attention", "conv"],
    textLayerTypes: [String] = ["conv", "full_attention", "sliding_attention", "conv"],
    tied: Bool = true
) throws -> LFM3VLConfiguration {
    let json = """
        {
          "model_type": "lfm3_vl",
          "downsample_factor": 2,
          "image_token_id": 60,
          "video_token_id": 61,
          "vision_start_token_id": 58,
          "vision_end_token_id": 59,
          "projector_bias": true,
          "projector_hidden_act": "gelu",
          "projector_hidden_size": 48,
          "projector_layer_norm_eps": 1e-6,
          "tie_word_embeddings": \(tied),
          "vision_config": {
            "model_type": "lfm3_vl_vision",
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": \(visionLayerTypes.count),
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "in_channels": 3,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "conv_kernel_size": 3,
            "norm_eps": 1e-5,
            "layer_types": \(visionLayerTypes),
            "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "axial"}
          },
          "text_config": {
            "model_type": "lfm3",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": \(textLayerTypes.count),
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "norm_eps": 1e-5,
            "conv_bias": false,
            "conv_L_cache": 7,
            "sliding_window": 4,
            "use_sandwich_norm": true,
            "tie_word_embeddings": \(tied),
            "layer_types": \(textLayerTypes),
            "rope_parameters": {
              "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
              "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
            }
          }
        }
        """
    return try JSONDecoder().decode(LFM3VLConfiguration.self, from: Data(json.utf8))
}

private struct MockLFM3VLTokenizer: Tokenizer {
    let vocab: [String: Int] = [
        "<|startoftext|>": 1,
        "<|vision_start|>": 58,
        "<|vision_end|>": 59,
        "<|image|>": 60,
        "<|video|>": 61,
    ]

    var bosToken: String? { "<|startoftext|>" }
    var eosToken: String? { "<|im_end|>" }
    var unknownToken: String? { nil }

    func convertTokenToId(_ token: String) -> Int? { vocab[token] }
    func convertIdToToken(_ id: Int) -> String? { vocab.first { $0.value == id }?.key }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        var ids: [Int] = addSpecialTokens ? [1] : []
        if let exact = vocab[text] {
            ids.append(exact)
            return ids
        }
        for byte in text.utf8 {
            ids.append(10 + Int(byte % 40))
        }
        return ids
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map(String.init).joined(separator: ",")
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        var out = [1, 10, 11]
        for msg in messages {
            if let parts = msg["content"] as? [[String: any Sendable]] {
                for part in parts {
                    if let kind = part["type"] as? String {
                        if kind == "image" {
                            out.append(contentsOf: [58, 60, 59])
                        } else if kind == "video" {
                            out.append(contentsOf: [58, 61, 59])
                        } else if kind == "text" {
                            out.append(contentsOf: [12, 13])
                        }
                    }
                }
            }
        }
        out.append(14)
        return out
    }
}

struct LFM3VLTests {

    @Test("Published LFM3-VL-2B config and processor_config decode cleanly and match checkpoint parameter names")
    func publishedConfigAndParameterNames() throws {
        let config = try tinyLFM3VLConfig(
            visionLayerTypes: realVisionLayerTypes,
            textLayerTypes: realTextLayerTypes
        )
        let keys = Device.withDefaultDevice(.cpu) {
            Set(LFM3VL(config).parameters().flattened().map(\.0))
        }
        for expected in [
            "vision_tower.patchifier.weight",
            "vision_tower.embedding_norm.weight",
            "vision_tower.layers.0.conv.in_proj.weight",
            "vision_tower.layers.0.conv.spatial_conv.weight",
            "vision_tower.layers.0.conv.out_proj.weight",
            "vision_tower.layers.0.feed_forward.w1.weight",
            "vision_tower.layers.0.operator_norm.weight",
            "vision_tower.layers.0.ffn_norm.weight",
            "vision_tower.layers.2.self_attn.q_proj.weight",
            "vision_tower.layers.2.self_attn.k_proj.weight",
            "vision_tower.layers.2.self_attn.v_proj.weight",
            "vision_tower.layers.2.self_attn.out_proj.weight",
            "vision_tower.layers.2.self_attn.q_layernorm.weight",
            "vision_tower.layers.2.self_attn.k_layernorm.weight",
            "multi_modal_projector.layer_norm.weight",
            "multi_modal_projector.layer_norm.bias",
            "multi_modal_projector.linear_1.weight",
            "multi_modal_projector.linear_1.bias",
            "multi_modal_projector.linear_2.weight",
            "multi_modal_projector.linear_2.bias",
            "language_model.model.embed_tokens.weight",
            "language_model.model.embedding_norm.weight",
            "language_model.model.layers.0.conv.conv.weight",
            "language_model.model.layers.2.self_attn.gate_proj.weight",
            "language_model.model.layers.2.post_operator_norm.weight",
        ] {
            #expect(keys.contains(expected), "missing \(expected)")
        }
        #expect(!keys.contains { $0.hasPrefix("language_model.lm_head") })

        let processorJSON = """
            {
              "image_processor": {
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "merge_size": 2,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "size": {"shortest_edge": 65536, "longest_edge": 16777216}
              },
              "processor_class": "Lfm3VlProcessor",
              "video_processor": {
                "fps": 2.0,
                "merge_size": 2,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "size": {"shortest_edge": 4096, "longest_edge": 25165824}
              }
            }
            """
        let procConfig = try JSONDecoder().decode(
            LFM3VLProcessorConfiguration.self, from: Data(processorJSON.utf8))
        #expect(procConfig.patchSize == 16)
        #expect(procConfig.mergeSize == 2)
        #expect(procConfig.temporalPatchSize == 2)
        #expect(procConfig.minPixels == 65_536)
        #expect(procConfig.maxPixels == 16_777_216)
        #expect(procConfig.videoFPS == 2.0)
        #expect(procConfig.videoMinPixels == 4_096)
    }

    @Test("VLMTypeRegistry, VLMProcessorTypeRegistry and VLMProcessorLoadingRegistry wire lfm3_vl")
    func registriesExposeLFM3VL() async throws {
        let config = try tinyLFM3VLConfig()
        let configData = try JSONEncoder().encode(config)
        let model = try await VLMTypeRegistry.shared.createModel(
            configuration: configData, modelType: "lfm3_vl")
        #expect(model is LFM3VL)
        let alias = try await VLMTypeRegistry.shared.createModel(
            configuration: configData, modelType: "lfm3-vl")
        #expect(alias is LFM3VL)

        let context = VLMProcessorLoadingContext(
            modelId: "LiquidAI/LFM3-VL-2B-MLX-4bit",
            modelType: "lfm3_vl",
            configurationData: configData)
        let fallback = try VLMProcessorLoadingRegistry.shared.fallbackProcessorConfiguration(
            for: context)
        #expect(fallback?.processorType == "Lfm3VlProcessor")
        let proc = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: try #require(fallback?.data),
            processorType: "Lfm3VlProcessor",
            tokenizer: MockLFM3VLTokenizer())
        #expect(proc is LFM3VLProcessor)
    }

    @Test("sanitize handles both MLX pack layout and Hugging Face PyTorch conv layouts")
    func sanitizeBothLayouts() throws {
        let config = try tinyLFM3VLConfig()
        try Device.withDefaultDevice(.cpu) {
            let model = LFM3VL(config)
            let mlxPack = model.sanitize(weights: [
                "vision_tower.layers.0.conv.spatial_conv.weight": MLXArray.zeros([32, 3, 3, 1]),
                "language_model.model.layers.0.conv.conv.weight": MLXArray.zeros([32, 7, 1]),
                "language_model.lm_head.weight": MLXArray.zeros([64, 32]),
            ])
            #expect(mlxPack["vision_tower.layers.0.conv.spatial_conv.weight"]?.shape == [32, 3, 3, 1])
            #expect(mlxPack["language_model.model.layers.0.conv.conv.weight"]?.shape == [32, 7, 1])
            #expect(mlxPack["language_model.lm_head.weight"] == nil)

            let hfWeights = model.sanitize(weights: [
                "model.vision_tower.layers.0.conv.spatial_conv.weight": MLXArray.zeros([32, 1, 3, 3]),
                "model.multi_modal_projector.linear_1.weight": MLXArray.zeros([48, 128]),
                "model.language_model.layers.0.conv.conv.weight": MLXArray.zeros([32, 1, 7]),
                "lm_head.weight": MLXArray.zeros([64, 32]),
            ])
            #expect(hfWeights["vision_tower.layers.0.conv.spatial_conv.weight"]?.shape == [32, 3, 3, 1])
            #expect(hfWeights["multi_modal_projector.linear_1.weight"]?.shape == [48, 128])
            #expect(hfWeights["language_model.model.layers.0.conv.conv.weight"]?.shape == [32, 7, 1])
            #expect(hfWeights["language_model.lm_head.weight"] == nil)

            let untied = LFM3VL(try tinyLFM3VLConfig(tied: false))
            let untiedSanitized = untied.sanitize(weights: ["lm_head.weight": MLXArray.zeros([64, 32])])
            #expect(untiedSanitized["language_model.lm_head.weight"]?.shape == [64, 32])
        }
    }

    @Test("Vision tower encodes equal-shape and mixed-shape frames independently without cross-frame leakage")
    func visionTowerEqualAndMixedShapes() throws {
        let config = try tinyLFM3VLConfig()
        Device.withDefaultDevice(.cpu) {
            let model = withRandomState(MLXRandom.RandomState(seed: 9712)) { LFM3VL(config) }
            eval(model)
            let patchDim = 3 * 2 * 4 * 4
            let imgA = MLXRandom.normal([16, patchDim], key: MLXRandom.key(1))
            let imgB = MLXRandom.normal([24, patchDim], key: MLXRandom.key(2))

            let soloA = model.encodeVision(imgA, frames: [THW(1, 4, 4)])
            let soloB = model.encodeVision(imgB, frames: [THW(1, 6, 4)])
            let mixed = model.encodeVision(
                concatenated([imgA, imgB], axis: 0),
                frames: [THW(1, 4, 4), THW(1, 6, 4)])
            let batchedEqual = model.encodeVision(
                concatenated([imgA, imgA], axis: 0),
                frames: [THW(1, 4, 4), THW(1, 4, 4)])

            #expect(soloA.shape == [4, 32])
            #expect(soloB.shape == [6, 32])
            #expect(mixed.shape == [10, 32])
            #expect(allClose(mixed[0 ..< 4], soloA, rtol: 1e-4, atol: 1e-4).item(Bool.self))
            #expect(allClose(mixed[4 ..< 10], soloB, rtol: 1e-4, atol: 1e-4).item(Bool.self))
            #expect(allClose(batchedEqual[0 ..< 4], soloA, rtol: 1e-4, atol: 1e-4).item(Bool.self))
            #expect(allClose(batchedEqual[4 ..< 8], soloA, rtol: 1e-4, atol: 1e-4).item(Bool.self))
        }
    }

    @Test("Multimodal prepare + chunked prefill + cached decode matches full single-pass prefill and rejects token count mismatch")
    func multimodalPrepareAndCachedDecodeParity() throws {
        let config = try tinyLFM3VLConfig()
        try Device.withDefaultDevice(.cpu) {
            let model = withRandomState(MLXRandom.RandomState(seed: 9713)) { LFM3VL(config) }
            eval(model)
            let patchDim = 3 * 2 * 4 * 4
            let pixels = MLXRandom.normal([16, patchDim], key: MLXRandom.key(9713))
            let frames = [THW(1, 4, 4)]
            let tokens: [Int32] = [1, 10, 58, 60, 60, 60, 60, 59, 12, 13, 14, 15, 16]
            let promptInput = LMInput(
                text: .init(tokens: MLXArray(tokens)[.newAxis]),
                image: .init(pixels: pixels, frames: frames))

            let fullCache = try model.newCache(parameters: nil)
            let fullPrepared = try model.prepare(
                promptInput, cache: fullCache, state: nil, prefill: PrefillParameters(stepSize: 64))
            guard case .logits(let fullOut) = fullPrepared else {
                Issue.record("expected .logits")
                return
            }

            let chunkCache = try model.newCache(parameters: nil)
            let chunkPrepared = try model.prepare(
                promptInput, cache: chunkCache, state: nil, prefill: PrefillParameters(stepSize: 4))
            guard case .logits(let chunkOut) = chunkPrepared else {
                Issue.record("expected .logits")
                return
            }
            #expect(allClose(chunkOut.logits[0, -1], fullOut.logits[0, -1], rtol: 1e-4, atol: 1e-4).item(Bool.self))

            let nextToken = MLXArray([Int32(20)])[.newAxis]
            let stepFull = model(nextToken, cache: fullCache)
            let stepChunk = model(nextToken, cache: chunkCache)
            #expect(allClose(stepChunk, stepFull, rtol: 1e-4, atol: 1e-4).item(Bool.self))

            let wrongTokens = LMInput(
                text: .init(tokens: MLXArray([Int32(1), 58, 60, 60, 59])[.newAxis]),
                image: .init(pixels: pixels, frames: frames))
            #expect(throws: VLMError.self) {
                _ = try model.prepare(
                    wrongTokens, cache: try model.newCache(parameters: nil), state: nil,
                    prefill: PrefillParameters())
            }
        }
    }

    @Test("Processor expands <|image|> placeholders without injecting stray BOS tokens and supports 2-image splitPreparedInput")
    func processorExpandsPlaceholdersAndSplits() async throws {
        let tokenizer = MockLFM3VLTokenizer()
        let procConfig = LFM3VLProcessorConfiguration(
            mergeSize: 2, patchSize: 16, temporalPatchSize: 2, minPixels: 1024, maxPixels: 4096)
        let processor = LFM3VLProcessor(procConfig, tokenizer: tokenizer)
        let imgA = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64))
        let imgB = CIImage(color: .blue).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64))
        let userInput = UserInput(
            chat: [
                .user("first", images: [.ciImage(imgA)]),
                .assistant("ok"),
                .user("second", images: [.ciImage(imgB)]),
            ],
            processing: .init(minPixels: 1024, maxPixels: 4096))

        let prepared = try await processor.prepare(input: userInput)
        let ids = prepared.text.tokens.flattened().asArray(Int.self)
        let imageFrames = try #require(prepared.image?.frames)
        #expect(imageFrames.count == 2)
        let tokensPerImage = imageFrames[0].product / 4
        #expect(ids.filter { $0 == 60 }.count == tokensPerImage * 2)
        #expect(ids.filter { $0 == 1 }.count == 1)

        let firstEnd = try #require(ids.firstIndex(of: 59))
        let model = LFM3VL(try tinyLFM3VLConfig())
        let suffix = try #require(model.splitPreparedInput(prepared, droppingFirst: firstEnd + 1))
        let suffixFrames = try #require(suffix.image?.frames)
        #expect(suffixFrames.count == 1)
        #expect(suffixFrames[0].t == imageFrames[1].t && suffixFrames[0].h == imageFrames[1].h && suffixFrames[0].w == imageFrames[1].w)
        #expect(suffix.text.tokens.dim(1) == ids.count - (firstEnd + 1))

        let midFirst = try #require(ids.firstIndex(of: 60)) + 1
        #expect(model.splitPreparedInput(prepared, droppingFirst: midFirst) == nil)
    }

    @Test("Multi-frame video encoding scatters into video_token_id independently of image_token_id")
    func videoEncodingAndScatter() throws {
        let config = try tinyLFM3VLConfig()
        try Device.withDefaultDevice(.cpu) {
            let model = withRandomState(MLXRandom.RandomState(seed: 9714)) { LFM3VL(config) }
            eval(model)
            let patchDim = 3 * 2 * 4 * 4
            let videoPixels = MLXRandom.normal([32, patchDim], key: MLXRandom.key(9714))
            let videoFrames = [THW(2, 4, 4)]
            let tokens: [Int32] = [1, 58, 61, 61, 61, 61, 61, 61, 61, 61, 59, 12]
            let input = LMInput(
                text: .init(tokens: MLXArray(tokens)[.newAxis]),
                video: .init(pixels: videoPixels, frames: videoFrames))
            let cache = try model.newCache(parameters: nil)
            let prepared = try model.prepare(
                input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: 32))
            guard case .logits(let out) = prepared else {
                Issue.record("expected .logits")
                return
            }
            #expect(out.logits.shape == [1, 1, 64])
            #expect(cache[1].offset == tokens.count)
            #expect(out.logits.asArray(Float.self).allSatisfy { $0.isFinite })
        }
    }

    @Test("Invalid vision or text configurations are refused at decode time")
    func rejectsInvalidConfig() throws {
        #expect(throws: DecodingError.self) {
            _ = try tinyLFM3VLConfig(visionLayerTypes: ["conv", "sliding_attention"])
        }
        #expect(throws: DecodingError.self) {
            _ = try tinyLFM3VLConfig(textLayerTypes: ["conv", "mamba"])
        }
    }
}
