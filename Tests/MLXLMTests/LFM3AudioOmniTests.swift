import CoreImage
import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

private let realAudioEncoderLayerTypes = [
    "conv", "conv", "full_attention", "conv", "conv", "full_attention",
    "conv", "conv", "full_attention", "conv", "conv", "full_attention",
    "conv", "conv", "full_attention", "full_attention", "full_attention",
]

private let realOmniVisionLayerTypes = [
    "conv", "conv", "full_attention", "conv", "full_attention", "conv", "full_attention",
    "conv", "full_attention", "conv", "full_attention", "conv", "full_attention", "conv",
]

private let realLFM3TextLayerTypes = [
    "conv", "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention",
    "conv", "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention", "conv",
]

private func tinyLFM3AudioConfig(
    encoderLayerTypes: [String] = ["conv", "full_attention", "conv"],
    textLayerTypes: [String] = ["conv", "full_attention", "sliding_attention", "conv"],
    numMelBins: Int = 16,
    convChannels: Int = 8,
    encoderHiddenSize: Int = 24,
    encoderTextHiddenSize: Int? = nil,
    slidingWindow: Int = 4,
    audioTokenId: Int = 62,
    audioOutTokenId: Int = 63,
    tied: Bool = true
) throws -> LFM3AudioConfiguration {
    let textHidden = encoderTextHiddenSize ?? encoderHiddenSize
    let json = """
        {
          "model_type": "lfm3_audio",
          "audio_token_id": \(audioTokenId),
          "audio_out_token_id": \(audioOutTokenId),
          "tie_word_embeddings": \(tied),
          "audio_encoder_config": {
            "model_type": "lfm3_audio_encoder",
            "conv_channels": \(convChannels),
            "hidden_size": \(encoderHiddenSize),
            "num_mel_bins": \(numMelBins),
            "sliding_window": \(slidingWindow),
            "text_config": {
              "model_type": "lfm2",
              "hidden_size": \(textHidden),
              "intermediate_size": 48,
              "block_auto_adjust_ff_dim": false,
              "num_hidden_layers": \(encoderLayerTypes.count),
              "num_attention_heads": 4,
              "num_key_value_heads": 2,
              "norm_eps": 1e-5,
              "conv_bias": false,
              "conv_L_cache": 3,
              "layer_types": \(encoderLayerTypes),
              "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}
            }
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
    return try JSONDecoder().decode(LFM3AudioConfiguration.self, from: Data(json.utf8))
}

private func tinyLFM3OmniConfig(
    visionLayerTypes: [String] = ["conv", "full_attention"],
    encoderLayerTypes: [String] = ["conv", "full_attention", "conv"],
    textLayerTypes: [String] = ["conv", "full_attention", "sliding_attention", "conv"],
    numMelBins: Int = 16,
    convChannels: Int = 8,
    tied: Bool = true
) throws -> LFM3OmniConfiguration {
    let json = """
        {
          "model_type": "lfm3_omni",
          "downsample_factor": 2,
          "image_token_id": 60,
          "video_token_id": 61,
          "audio_token_id": 62,
          "audio_out_token_id": 63,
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
          "audio_encoder_config": {
            "model_type": "lfm3_omni_encoder",
            "conv_channels": \(convChannels),
            "hidden_size": 24,
            "num_mel_bins": \(numMelBins),
            "sliding_window": 4,
            "text_config": {
              "model_type": "lfm2",
              "hidden_size": 24,
              "intermediate_size": 48,
              "block_auto_adjust_ff_dim": false,
              "num_hidden_layers": \(encoderLayerTypes.count),
              "num_attention_heads": 4,
              "num_key_value_heads": 2,
              "norm_eps": 1e-5,
              "conv_bias": false,
              "conv_L_cache": 3,
              "layer_types": \(encoderLayerTypes),
              "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}
            }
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
    return try JSONDecoder().decode(LFM3OmniConfiguration.self, from: Data(json.utf8))
}

private struct MockLFM3AudioOmniTokenizer: Tokenizer {
    let vocab: [String: Int]
    let wrapVisionInTemplate: Bool

    init(useMediaSpanTokens: Bool = true, wrapVisionInTemplate: Bool = false) {
        var map: [String: Int] = [
            "<|startoftext|>": 1,
            "<|image|>": 60,
            "<|video|>": 61,
            "<|audio|>": 62,
            "<|audio_out|>": 63,
        ]
        if useMediaSpanTokens {
            map["<|media_start|>"] = 58
            map["<|media_end|>"] = 59
        } else {
            map["<|vision_start|>"] = 58
            map["<|vision_end|>"] = 59
        }
        self.vocab = map
        self.wrapVisionInTemplate = wrapVisionInTemplate
    }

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
                    guard let kind = part["type"] as? String else { continue }
                    if kind == "image" {
                        if wrapVisionInTemplate {
                            out.append(contentsOf: [58, 60, 59])
                        } else {
                            out.append(60)
                        }
                    } else if kind == "video" {
                        if wrapVisionInTemplate {
                            out.append(contentsOf: [58, 61, 59])
                        } else {
                            out.append(61)
                        }
                    } else if kind == "audio" {
                        out.append(62)
                    } else if kind == "text" {
                        out.append(contentsOf: [12, 13])
                    }
                }
            }
        }
        out.append(14)
        return out
    }
}

struct LFM3AudioOmniTests {

    @Test("Published LFM3-Audio-2B and LFM3-Omni-2B configs and processor_configs decode cleanly")
    func publishedConfigsAndProcessorConfigs() throws {
        let publishedOmniJSON = """
            {
              "model_type": "lfm3_omni",
              "downsample_factor": 2,
              "image_token_id": 125030,
              "video_token_id": 125029,
              "audio_token_id": 125031,
              "audio_out_token_id": 125032,
              "projector_bias": true,
              "projector_hidden_act": "gelu",
              "projector_hidden_size": 4096,
              "projector_layer_norm_eps": 1e-6,
              "tie_word_embeddings": true,
              "audio_encoder_config": {
                "model_type": "lfm3_omni_encoder",
                "conv_channels": 256,
                "hidden_size": 768,
                "num_mel_bins": 128,
                "sliding_window": 32,
                "text_config": {
                  "model_type": "lfm2",
                  "block_auto_adjust_ff_dim": true,
                  "block_ffn_dim_multiplier": 1.0,
                  "block_multiple_of": 256,
                  "conv_L_cache": 3,
                  "conv_bias": false,
                  "full_attn_idxs": null,
                  "hidden_size": 768,
                  "intermediate_size": 2560,
                  "layer_types": \(realAudioEncoderLayerTypes),
                  "norm_eps": 1e-5,
                  "num_attention_heads": 8,
                  "num_hidden_layers": 17,
                  "num_key_value_heads": 4,
                  "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}
                }
              },
              "vision_config": {
                "model_type": "lfm3_vl_vision",
                "conv_kernel_size": 3,
                "hidden_size": 1024,
                "in_channels": 3,
                "intermediate_size": 2560,
                "layer_types": \(realOmniVisionLayerTypes),
                "norm_eps": 1e-5,
                "num_attention_heads": 16,
                "num_hidden_layers": 14,
                "num_key_value_heads": 8,
                "patch_size": 16,
                "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "axial"},
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
              },
              "text_config": {
                "model_type": "lfm3",
                "vocab_size": 128000,
                "hidden_size": 2048,
                "intermediate_size": 7680,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "norm_eps": 1e-5,
                "conv_bias": false,
                "conv_L_cache": 7,
                "sliding_window": 256,
                "use_sandwich_norm": true,
                "tie_word_embeddings": true,
                "layer_types": \(realLFM3TextLayerTypes),
                "rope_parameters": {
                  "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
                  "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
                }
              }
            }
            """
        let omniConfig = try JSONDecoder().decode(
            LFM3OmniConfiguration.self, from: Data(publishedOmniJSON.utf8))
        #expect(omniConfig.audioEncoderConfiguration.convChannels == 256)
        #expect(omniConfig.audioEncoderConfiguration.hiddenSize == 768)
        #expect(omniConfig.audioEncoderConfiguration.numMelBins == 128)
        #expect(omniConfig.audioEncoderConfiguration.slidingWindow == 32)
        #expect(omniConfig.audioEncoderConfiguration.textConfiguration.headDim == 96)
        #expect(omniConfig.audioEncoderConfiguration.textConfiguration.effectiveIntermediateSize == 1792)
        #expect(omniConfig.audioTokenId == 125_031)
        #expect(omniConfig.audioOutTokenId == 125_032)
        #expect(omniConfig.imageTokenId == 125_030)
        #expect(omniConfig.videoTokenId == 125_029)

        let audioConfig = try JSONDecoder().decode(
            LFM3AudioConfiguration.self, from: Data(publishedOmniJSON.utf8))
        #expect(audioConfig.audioEncoderConfiguration.textConfiguration.numHiddenLayers == 17)
        #expect(audioConfig.textConfiguration.hiddenLayers == 24)

        let publishedAudioFormatV1JSON = """
            {
              "model_type": "lfm3_audio",
              "format_version": 1,
              "encoder": {
                "dim_in": 128,
                "dim_conv": 256,
                "dim_out": 768,
                "sliding_window": 32,
                "lfm": {
                  "model_type": "lfm2",
                  "block_auto_adjust_ff_dim": true,
                  "block_ffn_dim_multiplier": 1.0,
                  "block_multiple_of": 256,
                  "conv_L_cache": 3,
                  "conv_bias": false,
                  "full_attn_idxs": null,
                  "hidden_size": 768,
                  "intermediate_size": 2560,
                  "layer_types": \(realAudioEncoderLayerTypes),
                  "norm_eps": 1e-5,
                  "num_attention_heads": 8,
                  "num_hidden_layers": 17,
                  "num_key_value_heads": 4,
                  "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}
                }
              },
              "lfm": {
                "model_type": "lfm3",
                "vocab_size": 128000,
                "hidden_size": 2048,
                "intermediate_size": 7680,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "norm_eps": 1e-5,
                "conv_bias": false,
                "conv_L_cache": 7,
                "sliding_window": 256,
                "use_sandwich_norm": true,
                "tie_word_embeddings": true,
                "layer_types": \(realLFM3TextLayerTypes),
                "rope_parameters": {
                  "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
                  "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
                }
              }
            }
            """
        let v1AudioConfig = try JSONDecoder().decode(
            LFM3AudioConfiguration.self, from: Data(publishedAudioFormatV1JSON.utf8))
        #expect(v1AudioConfig.audioEncoderConfiguration.convChannels == 256)
        #expect(v1AudioConfig.audioEncoderConfiguration.hiddenSize == 768)
        #expect(v1AudioConfig.audioEncoderConfiguration.numMelBins == 128)
        #expect(v1AudioConfig.audioEncoderConfiguration.slidingWindow == 32)
        #expect(v1AudioConfig.audioEncoderConfiguration.textConfiguration.effectiveIntermediateSize == 1792)
        #expect(v1AudioConfig.textConfiguration.hiddenLayers == 24)
        #expect(v1AudioConfig.audioTokenId == 125_031)

        let audioProcessorJSON = """
            {
              "processor_class": "Lfm3AudioProcessor",
              "audio_token": "<|audio|>",
              "audio_out_token": "<|audio_out|>",
              "feature_extractor": {
                "feature_size": 128,
                "sampling_rate": 16000,
                "n_fft": 400,
                "hop_length": 160,
                "win_length": 400,
                "log_floor": -12.0,
                "normalization_offset": 4.0,
                "normalization_divisor": 4.0,
                "encoder_stride": 8,
                "padding_value": 0.0
              }
            }
            """
        let audioProcConfig = try JSONDecoder().decode(
            LFM3AudioProcessorConfiguration.self, from: Data(audioProcessorJSON.utf8))
        #expect(audioProcConfig.featureExtractor.featureSize == 128)
        #expect(audioProcConfig.featureExtractor.samplingRate == 16_000)
        #expect(audioProcConfig.featureExtractor.nFFT == 400)
        #expect(audioProcConfig.featureExtractor.hopLength == 160)
        #expect(audioProcConfig.audioToken == "<|audio|>")

        let legacyAudioJSON = """
            {
              "preprocessor": {
                "n_mels": 128,
                "sample_rate": 16000,
                "n_fft": 400,
                "hop_length": 160,
                "win_length": 400,
                "logmel_floor": -12.0,
                "normalization": {"type": "affine", "offset": 4.0, "divisor": 4.0}
              }
            }
            """
        let legacyProcConfig = try JSONDecoder().decode(
            LFM3AudioProcessorConfiguration.self, from: Data(legacyAudioJSON.utf8))
        #expect(legacyProcConfig.featureExtractor.featureSize == 128)
        #expect(legacyProcConfig.featureExtractor.logFloor == -12.0)

        let omniProcessorJSON = """
            {
              "processor_class": "Lfm3OmniProcessor",
              "audio_token": "<|audio|>",
              "audio_out_token": "<|audio_out|>",
              "image_token": "<|image|>",
              "video_token": "<|video|>",
              "vision_start_token": "<|media_start|>",
              "vision_end_token": "<|media_end|>",
              "vision_markers": true,
              "audio_markers": true,
              "feature_extractor": {
                "feature_size": 128,
                "sampling_rate": 16000,
                "n_fft": 400,
                "hop_length": 160,
                "win_length": 400
              },
              "image_processor": {
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "merge_size": 2,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "size": {"shortest_edge": 65536, "longest_edge": 16777216}
              },
              "video_processor": {
                "fps": 2.0,
                "merge_size": 2,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "size": {"shortest_edge": 4096, "longest_edge": 25165824}
              }
            }
            """
        let omniProcConfig = try JSONDecoder().decode(
            LFM3OmniProcessorConfiguration.self, from: Data(omniProcessorJSON.utf8))
        #expect(omniProcConfig.audioMarkers == true)
        #expect(omniProcConfig.visionMarkers == true)
        #expect(omniProcConfig.visionStartToken == "<|media_start|>")
        #expect(omniProcConfig.visionEndToken == "<|media_end|>")
        #expect(omniProcConfig.visionConfiguration.patchSize == 16)
        #expect(omniProcConfig.featureExtractor.featureSize == 128)
    }

    @Test("LFM3AudioFeatureExtractor matches exact framing, Slaney mel filters, log-mel floor, and batch masking")
    func featureExtractorMathAndBatching() throws {
        let extractor = LFM3AudioFeatureExtractor()
        #expect(extractor.padLength(for: 0) == 400)
        #expect(extractor.padLength(for: 200) == 400)
        #expect(extractor.padLength(for: 399) == 400)
        #expect(extractor.padLength(for: 400) == 400)
        #expect(extractor.padLength(for: 401) == 560)
        #expect(extractor.padLength(for: 560) == 560)
        #expect(extractor.padLength(for: 16_000) == 16_080)
        #expect(extractor.padLength(for: 24_000) == 24_080)

        #expect(extractor.numFrames(for: 200) == 1)
        #expect(extractor.numFrames(for: 400) == 1)
        #expect(extractor.numFrames(for: 560) == 2)
        #expect(extractor.numFrames(for: 16_000) == 99)
        #expect(extractor.numFrames(for: 24_000) == 149)

        #expect(extractor.numEncoderTokens(forFrames: 0) == 0)
        #expect(extractor.numEncoderTokens(forFrames: 1) == 1)
        #expect(extractor.numEncoderTokens(forFrames: 8) == 1)
        #expect(extractor.numEncoderTokens(forFrames: 9) == 2)
        #expect(extractor.numEncoderTokens(forFrames: 99) == 13)
        #expect(extractor.numEncoderTokens(forFrames: 149) == 19)

        try Device.withDefaultDevice(.cpu) {
            let filters = extractor.melFilterBank
            #expect(filters.shape == [201, 128])
            let filterValues = filters.asArray(Float.self)
            #expect(filterValues.allSatisfy { $0.isFinite && $0 >= 0 })
            let perFilterMax = filters.max(axis: 0).asArray(Float.self)
            #expect(perFilterMax.allSatisfy { $0 > 0 })

            let window = extractor.hannWindow.asArray(Float.self)
            #expect(window.count == 400)
            #expect(Swift.abs(window[0]) < 1e-6)
            #expect(Swift.abs(window[200] - 1.0) < 1e-6)
            #expect(Swift.abs(window[1] - window[399]) < 1e-6)

            let expectedMin = (extractor.logFloor + extractor.normalizationOffset)
                / extractor.normalizationDivisor
            let silence = MLXArray.zeros([16_000], dtype: .float32)
            let silenceMel = try extractor.logMelSpectrogram(for: silence)
            #expect(silenceMel.shape == [128, 99])
            let silenceVals = silenceMel.asArray(Float.self)
            #expect(silenceVals.allSatisfy { $0.isFinite && Swift.abs($0 - expectedMin) < 1e-5 })

            let toneSamples = (0 ..< 24_000).map { i -> Float in
                Float(0.5 * Foundation.sin(2.0 * Double.pi * 440.0 * Double(i) / 16_000.0))
            }
            let tone = MLXArray(toneSamples)
            let toneMel = try extractor.logMelSpectrogram(for: tone)
            #expect(toneMel.shape == [128, 149])
            let toneVals = toneMel.asArray(Float.self)
            #expect(toneVals.allSatisfy { $0.isFinite && $0 >= expectedMin - 1e-5 })
            #expect(toneMel.max().item(Float.self) > expectedMin + 0.5)

            let batched = try extractor.extract(waveforms: [silence, tone])
            #expect(batched.features.shape == [2, 128, 149])
            #expect(batched.attentionMask.shape == [2, 149])
            #expect(batched.frameCounts == [99, 149])
            #expect(batched.encoderTokenCounts == [13, 19])
            #expect(
                allClose(batched.features[0, 0..., ..<99], silenceMel, rtol: 1e-5, atol: 1e-5)
                    .item(Bool.self))
            #expect(
                allClose(
                    batched.features[0, 0..., 99...],
                    MLXArray.zeros([128, 50], dtype: .float32),
                    rtol: 1e-5, atol: 1e-5
                ).item(Bool.self))
            #expect(
                allClose(batched.features[1], toneMel, rtol: 1e-5, atol: 1e-5).item(Bool.self))
            let maskRow0 = batched.attentionMask[0].asArray(Int32.self)
            #expect(maskRow0[..<99].allSatisfy { $0 == 1 })
            #expect(maskRow0[99...].allSatisfy { $0 == 0 })
            let maskRow1 = batched.attentionMask[1].asArray(Int32.self)
            #expect(maskRow1.allSatisfy { $0 == 1 })
        }
    }

    @Test("LFM3Audio and LFM3Omni parameter key trees match real checkpoint keys and sanitize handles all layouts")
    func parameterTreesAndSanitize() throws {
        let audioConfig = try tinyLFM3AudioConfig(
            encoderLayerTypes: realAudioEncoderLayerTypes,
            textLayerTypes: realLFM3TextLayerTypes)
        let omniConfig = try tinyLFM3OmniConfig(
            visionLayerTypes: realOmniVisionLayerTypes,
            encoderLayerTypes: realAudioEncoderLayerTypes,
            textLayerTypes: realLFM3TextLayerTypes)

        try Device.withDefaultDevice(.cpu) {
            let audioModel = LFM3Audio(audioConfig)
            let audioKeys = Set(audioModel.parameters().flattened().map(\.0))
            for expected in [
                "audio_tower.downsample.conv_in.weight",
                "audio_tower.downsample.conv_in.bias",
                "audio_tower.downsample.conv_mid.weight",
                "audio_tower.downsample.conv_mid.bias",
                "audio_tower.downsample.lin_mid.weight",
                "audio_tower.downsample.lin_mid.bias",
                "audio_tower.downsample.conv_end.weight",
                "audio_tower.downsample.conv_end.bias",
                "audio_tower.downsample.lin_end.weight",
                "audio_tower.downsample.lin_end.bias",
                "audio_tower.downsample.lin_out.weight",
                "audio_tower.downsample.lin_out.bias",
                "audio_tower.lfm.layers.0.conv.conv.weight",
                "audio_tower.lfm.layers.0.conv.in_proj.weight",
                "audio_tower.lfm.layers.0.conv.out_proj.weight",
                "audio_tower.lfm.layers.0.feed_forward.w1.weight",
                "audio_tower.lfm.layers.0.feed_forward.w2.weight",
                "audio_tower.lfm.layers.0.feed_forward.w3.weight",
                "audio_tower.lfm.layers.0.operator_norm.weight",
                "audio_tower.lfm.layers.0.ffn_norm.weight",
                "audio_tower.lfm.layers.2.self_attn.q_proj.weight",
                "audio_tower.lfm.layers.2.self_attn.k_proj.weight",
                "audio_tower.lfm.layers.2.self_attn.v_proj.weight",
                "audio_tower.lfm.layers.2.self_attn.out_proj.weight",
                "audio_tower.lfm.layers.2.self_attn.q_layernorm.weight",
                "audio_tower.lfm.layers.2.self_attn.k_layernorm.weight",
                "audio_tower.lfm.embedding_norm.weight",
                "audio_projector.layer_norm.weight",
                "audio_projector.layer_norm.bias",
                "audio_projector.linear_1.weight",
                "audio_projector.linear_1.bias",
                "audio_projector.linear_2.weight",
                "audio_projector.linear_2.bias",
                "language_model.model.embed_tokens.weight",
                "language_model.model.embedding_norm.weight",
                "language_model.model.layers.0.conv.conv.weight",
                "language_model.model.layers.2.self_attn.gate_proj.weight",
                "language_model.model.layers.2.post_operator_norm.weight",
            ] {
                #expect(audioKeys.contains(expected), "LFM3Audio missing \(expected)")
            }
            #expect(!audioKeys.contains { $0.hasPrefix("language_model.lm_head") })
            #expect(!audioKeys.contains { $0.contains("audio_tower.lfm.embed_tokens") })

            let omniModel = LFM3Omni(omniConfig)
            let omniKeys = Set(omniModel.parameters().flattened().map(\.0))
            for expected in [
                "vision_tower.patchifier.weight",
                "vision_tower.layers.0.conv.spatial_conv.weight",
                "vision_tower.layers.2.self_attn.q_layernorm.weight",
                "multi_modal_projector.layer_norm.weight",
                "multi_modal_projector.linear_1.weight",
                "multi_modal_projector.linear_2.weight",
                "audio_tower.downsample.lin_out.weight",
                "audio_tower.lfm.layers.2.self_attn.q_proj.weight",
                "audio_projector.linear_2.bias",
                "language_model.model.embed_tokens.weight",
            ] {
                #expect(omniKeys.contains(expected), "LFM3Omni missing \(expected)")
            }

            // MLX-layout weights stay untouched; unused depth_decoder/codebook_embedding/audio_tokenizer dropped.
            let linOutIn = 16 * 8 / 8
            let mlxPack = audioModel.sanitize(weights: [
                "audio_tower.downsample.conv_in.weight": MLXArray.zeros([8, 3, 3, 1]),
                "audio_tower.downsample.conv_mid.weight": MLXArray.zeros([8, 3, 3, 1]),
                "audio_tower.downsample.lin_mid.weight": MLXArray.zeros([8, 1, 1, 8]),
                "audio_tower.downsample.conv_end.weight": MLXArray.zeros([8, 3, 3, 1]),
                "audio_tower.downsample.lin_end.weight": MLXArray.zeros([8, 1, 1, 8]),
                "audio_tower.downsample.lin_out.weight": MLXArray.zeros([24, linOutIn]),
                "audio_tower.lfm.layers.0.conv.conv.weight": MLXArray.zeros([24, 3, 1]),
                "language_model.model.layers.0.conv.conv.weight": MLXArray.zeros([32, 7, 1]),
                "language_model.lm_head.weight": MLXArray.zeros([64, 32]),
                "depth_decoder.depth_linear.weight": MLXArray.zeros([32, 32]),
                "depth_decoder.mask_embedding": MLXArray.zeros([32]),
                "codebook_embedding.weight": MLXArray.zeros([128, 32]),
                "audio_tokenizer.encoder.weight": MLXArray.zeros([8, 8]),
            ])
            #expect(mlxPack["audio_tower.downsample.conv_in.weight"]?.shape == [8, 3, 3, 1])
            #expect(mlxPack["audio_tower.downsample.lin_mid.weight"]?.shape == [8, 1, 1, 8])
            #expect(mlxPack["audio_tower.downsample.lin_end.weight"]?.shape == [8, 1, 1, 8])
            #expect(mlxPack["audio_tower.downsample.lin_out.weight"]?.shape == [24, linOutIn])
            #expect(mlxPack["audio_tower.lfm.layers.0.conv.conv.weight"]?.shape == [24, 3, 1])
            #expect(mlxPack["language_model.model.layers.0.conv.conv.weight"]?.shape == [32, 7, 1])
            #expect(mlxPack["language_model.lm_head.weight"] == nil)
            #expect(mlxPack["depth_decoder.depth_linear.weight"] == nil)
            #expect(mlxPack["codebook_embedding.weight"] == nil)
            #expect(mlxPack["audio_tokenizer.encoder.weight"] == nil)

            // HuggingFace PyTorch layout transposes all Conv2d/Conv1d weights and rewrites prefixes.
            let hfOmni = omniModel.sanitize(weights: [
                "model.audio_encoder.downsample.conv_in.weight": MLXArray.zeros([8, 1, 3, 3]),
                "model.audio_encoder.downsample.conv_mid.weight": MLXArray.zeros([8, 1, 3, 3]),
                "model.audio_encoder.downsample.lin_mid.weight": MLXArray.zeros([8, 8, 1, 1]),
                "model.audio_encoder.downsample.conv_end.weight": MLXArray.zeros([8, 1, 3, 3]),
                "model.audio_encoder.downsample.lin_end.weight": MLXArray.zeros([8, 8, 1, 1]),
                "model.audio_encoder.downsample.lin_out.weight": MLXArray.zeros([24, linOutIn, 1]),
                "model.audio_encoder.lfm.layers.0.conv.conv.weight": MLXArray.zeros([24, 1, 3]),
                "model.audio_projector.linear_1.weight": MLXArray.zeros([32, 24]),
                "model.vision_tower.layers.0.conv.spatial_conv.weight": MLXArray.zeros([32, 1, 3, 3]),
                "model.multi_modal_projector.linear_1.weight": MLXArray.zeros([48, 128]),
                "model.language_model.layers.0.conv.conv.weight": MLXArray.zeros([32, 1, 7]),
                "model.depth_decoder.depth_linear.weight": MLXArray.zeros([32, 32]),
                "model.codebook_embedding.weight": MLXArray.zeros([128, 32]),
                "lm_head.weight": MLXArray.zeros([64, 32]),
            ])
            #expect(hfOmni["audio_tower.downsample.conv_in.weight"]?.shape == [8, 3, 3, 1])
            #expect(hfOmni["audio_tower.downsample.conv_mid.weight"]?.shape == [8, 3, 3, 1])
            #expect(hfOmni["audio_tower.downsample.lin_mid.weight"]?.shape == [8, 1, 1, 8])
            #expect(hfOmni["audio_tower.downsample.conv_end.weight"]?.shape == [8, 3, 3, 1])
            #expect(hfOmni["audio_tower.downsample.lin_end.weight"]?.shape == [8, 1, 1, 8])
            #expect(hfOmni["audio_tower.downsample.lin_out.weight"]?.shape == [24, linOutIn])
            #expect(hfOmni["audio_tower.lfm.layers.0.conv.conv.weight"]?.shape == [24, 3, 1])
            #expect(hfOmni["audio_projector.linear_1.weight"]?.shape == [32, 24])
            #expect(hfOmni["vision_tower.layers.0.conv.spatial_conv.weight"]?.shape == [32, 3, 3, 1])
            #expect(hfOmni["multi_modal_projector.linear_1.weight"]?.shape == [48, 128])
            #expect(hfOmni["language_model.model.layers.0.conv.conv.weight"]?.shape == [32, 7, 1])
            #expect(hfOmni["language_model.lm_head.weight"] == nil)
            #expect(hfOmni["depth_decoder.depth_linear.weight"] == nil)
            #expect(hfOmni["codebook_embedding.weight"] == nil)

            // Untied audio model preserves lm_head.
            let untiedAudio = LFM3Audio(try tinyLFM3AudioConfig(tied: false))
            let untiedSanitized = untiedAudio.sanitize(weights: [
                "lm_head.weight": MLXArray.zeros([64, 32]),
                "encoder.downsample.conv_in.weight": MLXArray.zeros([8, 1, 3, 3]),
                "encoder.lfm.lfm.embedding_norm.weight": MLXArray.zeros([24]),
                "mlp.model.0.weight": MLXArray.zeros([24]),
                "mlp.model.1.weight": MLXArray.zeros([32, 24]),
                "mlp.model.3.weight": MLXArray.zeros([32, 32]),
                "depthformer.model.layers.0.weight": MLXArray.zeros([4]),
                "mask_embedding": MLXArray.zeros([4]),
            ])
            #expect(untiedSanitized["language_model.lm_head.weight"]?.shape == [64, 32])
            #expect(untiedSanitized["audio_tower.downsample.conv_in.weight"]?.shape == [8, 3, 3, 1])
            #expect(untiedSanitized["audio_tower.lfm.embedding_norm.weight"]?.shape == [24])
            #expect(untiedSanitized["audio_projector.layer_norm.weight"]?.shape == [24])
            #expect(untiedSanitized["audio_projector.linear_1.weight"]?.shape == [32, 24])
            #expect(untiedSanitized["audio_projector.linear_2.weight"]?.shape == [32, 32])
            #expect(untiedSanitized["depthformer.model.layers.0.weight"] == nil)
            #expect(untiedSanitized["mask_embedding"] == nil)
        }
    }

    @Test("LFM3Audio prepare + chunked prefill + cached decode matches full prefill, isolates padded clips, and refuses mismatches")
    func lfm3AudioParityMaskingAndRefusal() throws {
        let config = try tinyLFM3AudioConfig()
        try Device.withDefaultDevice(.cpu) {
            let model = withRandomState(MLXRandom.RandomState(seed: 9715)) { LFM3Audio(config) }
            eval(model)

            // Variable-length multi-clip masking invariance:
            // clipA has 10 frames (2 encoder tokens), clipB has 25 frames (4 encoder tokens).
            let clipA = MLXRandom.normal([1, 16, 10], key: MLXRandom.key(101))
            let clipB = MLXRandom.normal([1, 16, 25], key: MLXRandom.key(102))
            let soloA = try model.encodeAudio(clipA, mask: MLXArray.ones([1, 10], dtype: .int32))
            let soloB = try model.encodeAudio(clipB, mask: MLXArray.ones([1, 25], dtype: .int32))
            #expect(soloA.shape == [2, 32])
            #expect(soloB.shape == [4, 32])

            // Fill clipA's padded tail [10..<25] with huge sentinel values to prove mask_padding zeros them out.
            let junkTail = MLXArray.full([1, 16, 15], values: MLXArray(Float(1000.0)), dtype: .float32)
            let paddedA = concatenated([clipA, junkTail], axis: 2)
            let batchedFeatures = concatenated([paddedA, clipB], axis: 0)
            let maskA = concatenated(
                [MLXArray.ones([1, 10], dtype: .int32), MLXArray.zeros([1, 15], dtype: .int32)],
                axis: 1)
            let maskB = MLXArray.ones([1, 25], dtype: .int32)
            let batchedMask = concatenated([maskA, maskB], axis: 0)

            let batchedEncoded = try model.encodeAudio(batchedFeatures, mask: batchedMask)
            #expect(batchedEncoded.shape == [6, 32])
            #expect(allClose(batchedEncoded[0 ..< 2], soloA, rtol: 1e-4, atol: 1e-4).item(Bool.self))
            #expect(allClose(batchedEncoded[2 ..< 6], soloB, rtol: 1e-4, atol: 1e-4).item(Bool.self))

            // Full vs chunked prefill + cached decode parity with 6 audio tokens (2 + 4).
            let tokens: [Int32] = [1, 10, 62, 62, 11, 62, 62, 62, 62, 12, 13, 14]
            let promptInput = LMInput(
                text: .init(tokens: MLXArray(tokens)[.newAxis]),
                audio: .init(features: batchedFeatures, mask: batchedMask))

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
            #expect(
                allClose(chunkOut.logits[0, -1], fullOut.logits[0, -1], rtol: 1e-4, atol: 1e-4)
                    .item(Bool.self))

            let nextToken = MLXArray([Int32(20)])[.newAxis]
            let stepFull = model(nextToken, cache: fullCache)
            let stepChunk = model(nextToken, cache: chunkCache)
            #expect(allClose(stepChunk, stepFull, rtol: 1e-4, atol: 1e-4).item(Bool.self))

            // Token count mismatch refusal.
            let wrongCount = LMInput(
                text: .init(tokens: MLXArray([Int32(1), 62, 62, 12])[.newAxis]),
                audio: .init(features: batchedFeatures, mask: batchedMask))
            #expect(throws: VLMError.self) {
                _ = try model.prepare(
                    wrongCount, cache: try model.newCache(parameters: nil), state: nil,
                    prefill: PrefillParameters())
            }

            // Placeholder without audio features refusal.
            let missingAudio = LMInput(tokens: MLXArray([Int32(1), 62, 12])[.newAxis])
            #expect(throws: VLMError.self) {
                _ = try model.prepare(
                    missingAudio, cache: try model.newCache(parameters: nil), state: nil,
                    prefill: PrefillParameters())
            }
        }
    }

    @Test("LFM3Omni joint image + audio + text prepare + chunked prefill + cached decode matches full prefill")
    func lfm3OmniJointImageAudioTextParity() throws {
        let config = try tinyLFM3OmniConfig()
        try Device.withDefaultDevice(.cpu) {
            let model = withRandomState(MLXRandom.RandomState(seed: 9716)) { LFM3Omni(config) }
            eval(model)

            let patchDim = 3 * 2 * 4 * 4
            let imagePixels = MLXRandom.normal([16, patchDim], key: MLXRandom.key(201))
            let imageFrames = [THW(1, 4, 4)]  // 4 image tokens
            let audioFeatures = MLXRandom.normal([1, 16, 17], key: MLXRandom.key(202))
            let audioMask = MLXArray.ones([1, 17], dtype: .int32)  // ceil(17 / 8) = 3 audio tokens

            let tokens: [Int32] = [1, 10, 58, 60, 60, 60, 60, 59, 58, 62, 62, 62, 59, 12, 13, 14]
            let promptInput = LMInput(
                text: .init(tokens: MLXArray(tokens)[.newAxis]),
                image: .init(pixels: imagePixels, frames: imageFrames),
                audio: .init(features: audioFeatures, mask: audioMask))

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
            #expect(
                allClose(chunkOut.logits[0, -1], fullOut.logits[0, -1], rtol: 1e-4, atol: 1e-4)
                    .item(Bool.self))

            let nextToken = MLXArray([Int32(21)])[.newAxis]
            let stepFull = model(nextToken, cache: fullCache)
            let stepChunk = model(nextToken, cache: chunkCache)
            #expect(allClose(stepChunk, stepFull, rtol: 1e-4, atol: 1e-4).item(Bool.self))

            // Audio inputs decline prefix splitting safely.
            #expect(model.splitPreparedInput(promptInput, droppingFirst: 2) == nil)
        }
    }

    @Test("LFM3AudioProcessor and LFM3OmniProcessor expand placeholders without stray BOS and wire registries")
    func processorsAndRegistries() async throws {
        // 1. LFM3AudioProcessor: bare <|audio|> expansion without stray BOS.
        let audioTokenizer = MockLFM3AudioOmniTokenizer()
        let audioProcessor = LFM3AudioProcessor(
            LFM3AudioProcessorConfiguration(), tokenizer: audioTokenizer)
        let clipA = MLXArray.zeros([16_000], dtype: .float32)  // 99 frames -> 13 tokens
        let clipB = MLXArray.zeros([560], dtype: .float32)  // 2 frames -> 1 token
        let audioUserInput = UserInput(
            chat: [.user("transcribe both", audios: [.array(clipA), .array(clipB)])])
        let audioPrepared = try await audioProcessor.prepare(input: audioUserInput)
        let audioIds = audioPrepared.text.tokens.flattened().asArray(Int.self)
        #expect(audioIds.filter { $0 == 62 }.count == 14)
        #expect(audioIds.filter { $0 == 1 }.count == 1)
        let audioPayload = try #require(audioPrepared.audio)
        #expect(audioPayload.features.shape == [2, 128, 99])
        #expect(audioPayload.mask?.shape == [2, 99])

        // 2. LFM3OmniProcessor: joint image + audio expansion with audio_markers=true and fallback <|vision_start|>.
        let omniTokenizer = MockLFM3AudioOmniTokenizer(
            useMediaSpanTokens: false, wrapVisionInTemplate: true)
        let omniProcConfig = LFM3OmniProcessorConfiguration(
            visionConfiguration: LFM3VLProcessorConfiguration(
                mergeSize: 2, patchSize: 16, temporalPatchSize: 2, minPixels: 1024, maxPixels: 4096),
            featureExtractor: LFM3AudioFeatureExtractor(),
            visionMarkers: true,
            audioMarkers: true)
        let omniProcessor = LFM3OmniProcessor(omniProcConfig, tokenizer: omniTokenizer)
        let img = CIImage(color: .green).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64))
        let omniUserInput = UserInput(
            chat: [.user("describe", images: [.ciImage(img)], audios: [.array(clipA)])],
            processing: .init(minPixels: 1024, maxPixels: 4096))
        let omniPrepared = try await omniProcessor.prepare(input: omniUserInput)
        let omniIds = omniPrepared.text.tokens.flattened().asArray(Int.self)
        let omniFrames = try #require(omniPrepared.image?.frames)
        let expectedImageTokens = omniFrames[0].product / 4
        #expect(omniIds.filter { $0 == 60 }.count == expectedImageTokens)
        #expect(omniIds.filter { $0 == 62 }.count == 13)
        // Both image and audio wrapped cleanly (1 pair each, no double-wrapping from template)
        #expect(omniIds.filter { $0 == 58 }.count == 2)
        #expect(omniIds.filter { $0 == 59 }.count == 2)
        #expect(omniIds.filter { $0 == 1 }.count == 1)

        // 3. LFM3OmniProcessor with audio_markers=false keeps audio unwrapped.
        let unwrappedAudioConfig = LFM3OmniProcessorConfiguration(
            visionConfiguration: omniProcConfig.visionConfiguration,
            featureExtractor: LFM3AudioFeatureExtractor(),
            visionMarkers: true,
            audioMarkers: false)
        let unwrappedProcessor = LFM3OmniProcessor(unwrappedAudioConfig, tokenizer: omniTokenizer)
        let unwrappedPrepared = try await unwrappedProcessor.prepare(input: omniUserInput)
        let unwrappedIds = unwrappedPrepared.text.tokens.flattened().asArray(Int.self)
        #expect(unwrappedIds.filter { $0 == 62 }.count == 13)
        #expect(unwrappedIds.filter { $0 == 58 }.count == 1)
        #expect(unwrappedIds.filter { $0 == 59 }.count == 1)

        // 4. Registry lookups for lfm3_audio, lfm3-audio, lfm3_omni, lfm3-omni.
        let audioConfigData = try JSONEncoder().encode(try tinyLFM3AudioConfig())
        for alias in ["lfm3_audio", "lfm3-audio"] {
            let model = try await VLMTypeRegistry.shared.createModel(
                configuration: audioConfigData, modelType: alias)
            #expect(model is LFM3Audio)

            let ctx = VLMProcessorLoadingContext(
                modelId: "LiquidAI/LFM3-Audio-2B-MLX-4bit",
                modelType: alias,
                configurationData: audioConfigData)
            let fallback = try VLMProcessorLoadingRegistry.shared.fallbackProcessorConfiguration(
                for: ctx)
            #expect(fallback?.processorType == "Lfm3AudioProcessor")
            let resolvedType = try VLMProcessorLoadingRegistry.shared.processorType(
                for: ctx, declaredProcessorType: nil)
            #expect(resolvedType == "Lfm3AudioProcessor")
            let proc = try await VLMProcessorTypeRegistry.shared.createModel(
                configuration: try #require(fallback?.data),
                processorType: "Lfm3AudioProcessor",
                tokenizer: audioTokenizer)
            #expect(proc is LFM3AudioProcessor)
        }

        let omniConfigData = try JSONEncoder().encode(try tinyLFM3OmniConfig())
        for alias in ["lfm3_omni", "lfm3-omni"] {
            let model = try await VLMTypeRegistry.shared.createModel(
                configuration: omniConfigData, modelType: alias)
            #expect(model is LFM3Omni)

            let ctx = VLMProcessorLoadingContext(
                modelId: "LiquidAI/LFM3-Omni-2B-MLX-4bit",
                modelType: alias,
                configurationData: omniConfigData)
            let fallback = try VLMProcessorLoadingRegistry.shared.fallbackProcessorConfiguration(
                for: ctx)
            #expect(fallback?.processorType == "Lfm3OmniProcessor")
            let resolvedType = try VLMProcessorLoadingRegistry.shared.processorType(
                for: ctx, declaredProcessorType: nil)
            #expect(resolvedType == "Lfm3OmniProcessor")
            let proc = try await VLMProcessorTypeRegistry.shared.createModel(
                configuration: try #require(fallback?.data),
                processorType: "Lfm3OmniProcessor",
                tokenizer: omniTokenizer)
            #expect(proc is LFM3OmniProcessor)
        }

        let allIds = Set(VLMRegistry.all().map(\.name))
        #expect(allIds.contains("LiquidAI/LFM3-Audio-2B-MLX-4bit"))
        #expect(allIds.contains("LiquidAI/LFM3-Omni-2B-MLX-4bit"))
    }

    @Test("Invalid audio encoder, feature extractor, and omni configurations are refused at decode time")
    func rejectsInvalidConfigurations() throws {
        #expect(throws: DecodingError.self) {
            _ = try tinyLFM3AudioConfig(encoderLayerTypes: ["conv", "sliding_attention"])
        }
        #expect(throws: DecodingError.self) {
            _ = try tinyLFM3AudioConfig(numMelBins: 130)
        }
        #expect(throws: DecodingError.self) {
            _ = try tinyLFM3AudioConfig(encoderHiddenSize: 24, encoderTextHiddenSize: 32)
        }
        #expect(throws: DecodingError.self) {
            _ = try tinyLFM3AudioConfig(audioTokenId: 62, audioOutTokenId: 62)
        }
        #expect(throws: DecodingError.self) {
            _ = try tinyLFM3OmniConfig(visionLayerTypes: ["conv", "sliding_attention"])
        }
        #expect(throws: DecodingError.self) {
            let badExtractorJSON = #"{"n_fft": 400, "win_length": 512}"#
            _ = try JSONDecoder().decode(
                LFM3AudioFeatureExtractor.self, from: Data(badExtractorJSON.utf8))
        }
        #expect(throws: DecodingError.self) {
            let badNormJSON = #"{"normalization": {"type": "zscore"}}"#
            _ = try JSONDecoder().decode(
                LFM3AudioFeatureExtractor.self, from: Data(badNormJSON.utf8))
        }
    }
}
