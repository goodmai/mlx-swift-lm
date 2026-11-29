//
//  LFM3Audio.swift
//  mlx-swift-lm
//

// LiquidAI LFM3-Audio (`model_type: lfm3_audio`) and LFM3-Omni (`model_type: lfm3_omni`):
// Slaney log-mel feature extractor, stride-8 convolutional downsampler + sliding-window LFM2
// speech encoder, 2-layer GELU audio projector, reused LFM3-VL vision tower/projector (Omni),
// and reused LFM3 hybrid language backbone (conv + full + sliding-window attention).

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configurations

public struct LFM3AudioEncoderConfiguration: Codable, Sendable {

    public struct TextConfiguration: Codable, Sendable {
        public let modelType: String
        public let hiddenSize: Int
        public let intermediateSize: Int
        public let numHiddenLayers: Int
        public let numAttentionHeads: Int
        public let numKeyValueHeads: Int
        public let headDim: Int
        public let normEps: Float
        public let convBias: Bool
        public let convLCache: Int
        public let blockMultipleOf: Int
        public let blockFFNDimMultiplier: Float?
        public let blockAutoAdjustFFDim: Bool
        public let layerTypes: [String]
        public let ropeParameters: [String: StringOrNumber]

        public var ropeTheta: Float {
            ropeParameters["rope_theta"]?.asFloat() ?? 1_000_000.0
        }

        public var effectiveIntermediateSize: Int {
            guard blockAutoAdjustFFDim else { return intermediateSize }
            var dim = (2 * intermediateSize) / 3
            if let multiplier = blockFFNDimMultiplier {
                dim = Int(Double(multiplier) * Double(dim))
                dim = blockMultipleOf * ((dim + blockMultipleOf - 1) / blockMultipleOf)
            }
            return dim
        }

        static let layerKinds: Set<String> = ["conv", "full_attention"]

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case blockFFDim = "block_ff_dim"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case normEps = "norm_eps"
            case convBias = "conv_bias"
            case convLCache = "conv_L_cache"
            case blockMultipleOf = "block_multiple_of"
            case blockFFNDimMultiplier = "block_ffn_dim_multiplier"
            case blockAutoAdjustFFDim = "block_auto_adjust_ff_dim"
            case fullAttnIdxs = "full_attn_idxs"
            case layerTypes = "layer_types"
            case ropeParameters = "rope_parameters"
            case ropeTheta = "rope_theta"
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "lfm2"
            hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
            if let explicit = try container.decodeIfPresent(Int.self, forKey: .intermediateSize) {
                intermediateSize = explicit
            } else {
                intermediateSize = try container.decode(Int.self, forKey: .blockFFDim)
            }
            numHiddenLayers = try container.decode(Int.self, forKey: .numHiddenLayers)
            numAttentionHeads = try container.decode(Int.self, forKey: .numAttentionHeads)
            numKeyValueHeads =
                try container.decodeIfPresent(Int.self, forKey: .numKeyValueHeads)
                ?? numAttentionHeads
            headDim =
                try container.decodeIfPresent(Int.self, forKey: .headDim)
                ?? (numAttentionHeads > 0 ? hiddenSize / numAttentionHeads : 0)
            normEps = try container.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-5
            convBias = try container.decodeIfPresent(Bool.self, forKey: .convBias) ?? false
            convLCache = try container.decodeIfPresent(Int.self, forKey: .convLCache) ?? 3
            blockMultipleOf =
                try container.decodeIfPresent(Int.self, forKey: .blockMultipleOf) ?? 256
            if container.contains(.blockFFNDimMultiplier) {
                blockFFNDimMultiplier = try container.decodeIfPresent(
                    Float.self, forKey: .blockFFNDimMultiplier)
            } else {
                blockFFNDimMultiplier = 1.0
            }
            blockAutoAdjustFFDim =
                try container.decodeIfPresent(Bool.self, forKey: .blockAutoAdjustFFDim) ?? true

            if let explicitLayerTypes = try container.decodeIfPresent(
                [String].self, forKey: .layerTypes)
            {
                layerTypes = explicitLayerTypes
            } else if let fullAttnIdxs = try container.decodeIfPresent(
                [Int].self, forKey: .fullAttnIdxs)
            {
                let indexSet = Set(fullAttnIdxs)
                let layerCount = numHiddenLayers
                if let outOfRange = fullAttnIdxs.first(where: { $0 < 0 || $0 >= layerCount }) {
                    throw DecodingError.dataCorrupted(
                        .init(
                            codingPath: container.codingPath,
                            debugDescription:
                                "LFM3Audio encoder text: full_attn_idxs contains out-of-range index \(outOfRange)"))
                }
                layerTypes = (0 ..< max(layerCount, 0)).map {
                    indexSet.contains($0) ? "full_attention" : "conv"
                }
            } else {
                throw DecodingError.keyNotFound(
                    CodingKeys.layerTypes,
                    .init(
                        codingPath: container.codingPath,
                        debugDescription:
                            "LFM3Audio encoder text: layer_types or full_attn_idxs is required"))
            }

            let legacyTheta = try container.decodeIfPresent(Float.self, forKey: .ropeTheta)
            if var params = try container.decodeIfPresent(
                [String: StringOrNumber].self, forKey: .ropeParameters)
            {
                if params["rope_theta"] == nil, let legacyTheta {
                    params["rope_theta"] = .float(legacyTheta)
                }
                ropeParameters = params
            } else {
                ropeParameters = [
                    "rope_type": .string("default"),
                    "rope_theta": .float(legacyTheta ?? 1_000_000.0),
                ]
            }

            try validate(codingPath: container.codingPath)
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(modelType, forKey: .modelType)
            try container.encode(hiddenSize, forKey: .hiddenSize)
            try container.encode(intermediateSize, forKey: .intermediateSize)
            try container.encode(numHiddenLayers, forKey: .numHiddenLayers)
            try container.encode(numAttentionHeads, forKey: .numAttentionHeads)
            try container.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
            try container.encode(headDim, forKey: .headDim)
            try container.encode(normEps, forKey: .normEps)
            try container.encode(convBias, forKey: .convBias)
            try container.encode(convLCache, forKey: .convLCache)
            try container.encode(blockMultipleOf, forKey: .blockMultipleOf)
            try container.encode(blockFFNDimMultiplier, forKey: .blockFFNDimMultiplier)
            try container.encode(blockAutoAdjustFFDim, forKey: .blockAutoAdjustFFDim)
            try container.encode(layerTypes, forKey: .layerTypes)
            try container.encode(ropeParameters, forKey: .ropeParameters)
        }

        private func validate(codingPath: [any CodingKey]) throws {
            func refuse(_ message: String) -> DecodingError {
                .dataCorrupted(
                    .init(codingPath: codingPath, debugDescription: "LFM3Audio encoder text: " + message))
            }
            guard hiddenSize > 0, intermediateSize > 0, numHiddenLayers > 0,
                  numAttentionHeads > 0, numKeyValueHeads > 0, headDim > 0, convLCache > 0
            else {
                throw refuse("encoder text dimensions must be positive")
            }
            guard numAttentionHeads.isMultiple(of: numKeyValueHeads) else {
                throw refuse("num_attention_heads must be divisible by num_key_value_heads")
            }
            guard headDim.isMultiple(of: 2) else {
                throw refuse("head_dim must be even")
            }
            if blockAutoAdjustFFDim {
                guard blockMultipleOf > 0 else {
                    throw refuse("block_multiple_of must be positive")
                }
                if let multiplier = blockFFNDimMultiplier, multiplier <= 0 {
                    throw refuse("block_ffn_dim_multiplier must be positive")
                }
            }
            guard effectiveIntermediateSize > 0 else {
                throw refuse("effective intermediate_size must be positive")
            }
            guard layerTypes.count == numHiddenLayers else {
                throw refuse("layer_types has \(layerTypes.count) entries for \(numHiddenLayers) layers")
            }
            if let unknown = layerTypes.first(where: { !Self.layerKinds.contains($0) }) {
                throw refuse("unknown encoder layer type '\(unknown)'")
            }
            if case .string(let ropeType) = ropeParameters["rope_type"] ?? .string("default"),
               ropeType != "default"
            {
                throw refuse("encoder rope_type '\(ropeType)' is not supported")
            }
        }
    }

    public let modelType: String
    public let convChannels: Int
    public let hiddenSize: Int
    public let numMelBins: Int
    public let slidingWindow: Int
    public let textConfiguration: TextConfiguration

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case convChannels = "conv_channels"
        case dimConv = "dim_conv"
        case hiddenSize = "hidden_size"
        case dimOut = "dim_out"
        case numMelBins = "num_mel_bins"
        case dimIn = "dim_in"
        case slidingWindow = "sliding_window"
        case textConfiguration = "text_config"
        case lfm = "lfm"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType =
            try container.decodeIfPresent(String.self, forKey: .modelType) ?? "lfm3_audio_encoder"
        convChannels =
            try container.decodeIfPresent(Int.self, forKey: .convChannels)
            ?? container.decodeIfPresent(Int.self, forKey: .dimConv)
            ?? 256
        if let nested = try container.decodeIfPresent(TextConfiguration.self, forKey: .textConfiguration) {
            textConfiguration = nested
        } else {
            textConfiguration = try container.decode(TextConfiguration.self, forKey: .lfm)
        }
        hiddenSize =
            try container.decodeIfPresent(Int.self, forKey: .hiddenSize)
            ?? container.decodeIfPresent(Int.self, forKey: .dimOut)
            ?? textConfiguration.hiddenSize
        numMelBins =
            try container.decodeIfPresent(Int.self, forKey: .numMelBins)
            ?? container.decodeIfPresent(Int.self, forKey: .dimIn)
            ?? 128
        slidingWindow = try container.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 32
        try validate(codingPath: container.codingPath)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(modelType, forKey: .modelType)
        try container.encode(convChannels, forKey: .convChannels)
        try container.encode(hiddenSize, forKey: .hiddenSize)
        try container.encode(numMelBins, forKey: .numMelBins)
        try container.encode(slidingWindow, forKey: .slidingWindow)
        try container.encode(textConfiguration, forKey: .textConfiguration)
    }

    private func validate(codingPath: [any CodingKey]) throws {
        func refuse(_ message: String) -> DecodingError {
            .dataCorrupted(
                .init(codingPath: codingPath, debugDescription: "LFM3Audio encoder: " + message))
        }
        guard convChannels > 0, hiddenSize > 0, numMelBins > 0, slidingWindow > 0 else {
            throw refuse("conv_channels, hidden_size, num_mel_bins, and sliding_window must be positive")
        }
        guard numMelBins.isMultiple(of: 8) else {
            throw refuse("num_mel_bins (\(numMelBins)) must be divisible by 8")
        }
        guard hiddenSize == textConfiguration.hiddenSize else {
            throw refuse(
                "hidden_size (\(hiddenSize)) must match text_config.hidden_size (\(textConfiguration.hiddenSize))")
        }
    }
}

public struct LFM3AudioConfiguration: Codable, Sendable {
    public let modelType: String
    public let textConfiguration: LFM3VLConfiguration.TextConfiguration
    public let audioEncoderConfiguration: LFM3AudioEncoderConfiguration
    public let audioTokenId: Int
    public let audioOutTokenId: Int
    public let tieWordEmbeddings: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfiguration = "text_config"
        case lfm = "lfm"
        case audioEncoderConfiguration = "audio_encoder_config"
        case encoder = "encoder"
        case audioTokenId = "audio_token_id"
        case audioOutTokenId = "audio_out_token_id"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "lfm3_audio"
        if let text = try container.decodeIfPresent(
            LFM3VLConfiguration.TextConfiguration.self, forKey: .textConfiguration)
        {
            textConfiguration = text
        } else {
            textConfiguration = try container.decode(
                LFM3VLConfiguration.TextConfiguration.self, forKey: .lfm)
        }
        if let audioEncoder = try container.decodeIfPresent(
            LFM3AudioEncoderConfiguration.self, forKey: .audioEncoderConfiguration)
        {
            audioEncoderConfiguration = audioEncoder
        } else {
            audioEncoderConfiguration = try container.decode(
                LFM3AudioEncoderConfiguration.self, forKey: .encoder)
        }
        audioTokenId = try container.decodeIfPresent(Int.self, forKey: .audioTokenId) ?? 125_031
        audioOutTokenId =
            try container.decodeIfPresent(Int.self, forKey: .audioOutTokenId) ?? 125_032
        tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)
            ?? textConfiguration.tieWordEmbeddings
        guard audioTokenId >= 0, audioOutTokenId >= 0, audioTokenId != audioOutTokenId else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: container.codingPath,
                    debugDescription:
                        "LFM3Audio: audio_token_id and audio_out_token_id must be non-negative and distinct"))
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(modelType, forKey: .modelType)
        try container.encode(textConfiguration, forKey: .textConfiguration)
        try container.encode(audioEncoderConfiguration, forKey: .audioEncoderConfiguration)
        try container.encode(audioTokenId, forKey: .audioTokenId)
        try container.encode(audioOutTokenId, forKey: .audioOutTokenId)
        try container.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
    }
}

public struct LFM3OmniConfiguration: Codable, Sendable {
    public let modelType: String
    public let textConfiguration: LFM3VLConfiguration.TextConfiguration
    public let visionConfiguration: LFM3VLConfiguration.VisionConfiguration
    public let audioEncoderConfiguration: LFM3AudioEncoderConfiguration
    public let downsampleFactor: Int
    public let projectorHiddenSize: Int
    public let projectorHiddenAct: String
    public let projectorBias: Bool
    public let projectorLayerNormEps: Float
    public let imageTokenId: Int
    public let videoTokenId: Int
    public let audioTokenId: Int
    public let audioOutTokenId: Int
    public let visionStartTokenId: Int
    public let visionEndTokenId: Int
    public let tieWordEmbeddings: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfiguration = "text_config"
        case visionConfiguration = "vision_config"
        case audioEncoderConfiguration = "audio_encoder_config"
        case downsampleFactor = "downsample_factor"
        case projectorHiddenSize = "projector_hidden_size"
        case projectorHiddenAct = "projector_hidden_act"
        case projectorBias = "projector_bias"
        case projectorLayerNormEps = "projector_layer_norm_eps"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case audioTokenId = "audio_token_id"
        case audioOutTokenId = "audio_out_token_id"
        case visionStartTokenId = "vision_start_token_id"
        case visionEndTokenId = "vision_end_token_id"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "lfm3_omni"
        textConfiguration = try container.decode(
            LFM3VLConfiguration.TextConfiguration.self, forKey: .textConfiguration)
        visionConfiguration = try container.decode(
            LFM3VLConfiguration.VisionConfiguration.self, forKey: .visionConfiguration)
        audioEncoderConfiguration = try container.decode(
            LFM3AudioEncoderConfiguration.self, forKey: .audioEncoderConfiguration)
        downsampleFactor =
            try container.decodeIfPresent(Int.self, forKey: .downsampleFactor)
            ?? visionConfiguration.spatialMergeSize
        projectorHiddenSize =
            try container.decodeIfPresent(Int.self, forKey: .projectorHiddenSize) ?? 4096
        projectorHiddenAct =
            try container.decodeIfPresent(String.self, forKey: .projectorHiddenAct) ?? "gelu"
        projectorBias = try container.decodeIfPresent(Bool.self, forKey: .projectorBias) ?? true
        projectorLayerNormEps =
            try container.decodeIfPresent(Float.self, forKey: .projectorLayerNormEps) ?? 1e-6
        imageTokenId = try container.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 125_030
        videoTokenId = try container.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 125_029
        audioTokenId = try container.decodeIfPresent(Int.self, forKey: .audioTokenId) ?? 125_031
        audioOutTokenId =
            try container.decodeIfPresent(Int.self, forKey: .audioOutTokenId) ?? 125_032
        visionStartTokenId =
            try container.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 125_009
        visionEndTokenId =
            try container.decodeIfPresent(Int.self, forKey: .visionEndTokenId) ?? 125_010
        tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)
            ?? textConfiguration.tieWordEmbeddings

        guard downsampleFactor > 0, projectorHiddenSize > 0 else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: container.codingPath,
                    debugDescription:
                        "LFM3Omni: downsample_factor and projector_hidden_size must be positive"))
        }
        let mediaIds = [imageTokenId, videoTokenId, audioTokenId, audioOutTokenId]
        guard mediaIds.allSatisfy({ $0 >= 0 }), Set(mediaIds).count == mediaIds.count else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: container.codingPath,
                    debugDescription:
                        "LFM3Omni: image/video/audio/audio_out token ids must be non-negative and distinct"))
        }
    }
}

// MARK: - Audio Feature Extractor

public struct LFM3AudioFeatureExtractor: Codable, Sendable {

    public struct ExtractedFeatures {
        public let features: MLXArray
        public let attentionMask: MLXArray
        public let frameCounts: [Int]
        public let encoderTokenCounts: [Int]
    }

    public let featureSize: Int
    public let samplingRate: Int
    public let nFFT: Int
    public let hopLength: Int
    public let winLength: Int
    public let logFloor: Float
    public let normalizationOffset: Float
    public let normalizationDivisor: Float
    public let encoderStride: Int
    public let paddingValue: Float

    private let hannWindowValues: [Float]
    private let melFilterValues: [Float]

    public var hannWindow: MLXArray {
        MLXArray(hannWindowValues)
    }

    public var melFilterBank: MLXArray {
        MLXArray(melFilterValues, [nFFT / 2 + 1, featureSize])
    }

    private struct LegacyNormalization: Decodable {
        let type: String?
        let offset: Float?
        let divisor: Float?
    }

    enum CodingKeys: String, CodingKey {
        case featureSize = "feature_size"
        case nMels = "n_mels"
        case samplingRate = "sampling_rate"
        case sampleRate = "sample_rate"
        case nFFT = "n_fft"
        case hopLength = "hop_length"
        case winLength = "win_length"
        case logFloor = "log_floor"
        case logMelFloor = "logmel_floor"
        case normalizationOffset = "normalization_offset"
        case normalizationDivisor = "normalization_divisor"
        case normalization = "normalization"
        case encoderStride = "encoder_stride"
        case paddingValue = "padding_value"
    }

    public init(
        featureSize: Int = 128,
        samplingRate: Int = 16_000,
        nFFT: Int = 400,
        hopLength: Int = 160,
        winLength: Int = 400,
        logFloor: Float = -12.0,
        normalizationOffset: Float = 4.0,
        normalizationDivisor: Float = 4.0,
        encoderStride: Int = 8,
        paddingValue: Float = 0.0
    ) {
        self.featureSize = featureSize
        self.samplingRate = samplingRate
        self.nFFT = nFFT
        self.hopLength = hopLength
        self.winLength = winLength
        self.logFloor = logFloor
        self.normalizationOffset = normalizationOffset
        self.normalizationDivisor = normalizationDivisor
        self.encoderStride = encoderStride
        self.paddingValue = paddingValue
        self.hannWindowValues = Self.makePeriodicHannWindow(winLength: winLength, nFFT: nFFT)
        self.melFilterValues = Self.makeSlaneyMelFilterBank(
            numFrequencyBins: nFFT / 2 + 1,
            numMelFilters: featureSize,
            minFrequency: 0.0,
            maxFrequency: Double(samplingRate) / 2.0,
            samplingRate: samplingRate)
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let featureSize =
            try container.decodeIfPresent(Int.self, forKey: .featureSize)
            ?? container.decodeIfPresent(Int.self, forKey: .nMels)
            ?? 128
        let samplingRate =
            try container.decodeIfPresent(Int.self, forKey: .samplingRate)
            ?? container.decodeIfPresent(Int.self, forKey: .sampleRate)
            ?? 16_000
        let nFFT = try container.decodeIfPresent(Int.self, forKey: .nFFT) ?? 400
        let hopLength = try container.decodeIfPresent(Int.self, forKey: .hopLength) ?? 160
        let winLength = try container.decodeIfPresent(Int.self, forKey: .winLength) ?? nFFT
        let logFloor =
            try container.decodeIfPresent(Float.self, forKey: .logFloor)
            ?? container.decodeIfPresent(Float.self, forKey: .logMelFloor)
            ?? -12.0
        let legacyNorm = try container.decodeIfPresent(
            LegacyNormalization.self, forKey: .normalization)
        if let legacyType = legacyNorm?.type, legacyType != "affine" {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: container.codingPath,
                    debugDescription:
                        "LFM3AudioFeatureExtractor requires affine normalization, got '\(legacyType)'"))
        }
        let normalizationOffset =
            try container.decodeIfPresent(Float.self, forKey: .normalizationOffset)
            ?? legacyNorm?.offset
            ?? 4.0
        let normalizationDivisor =
            try container.decodeIfPresent(Float.self, forKey: .normalizationDivisor)
            ?? legacyNorm?.divisor
            ?? 4.0
        let encoderStride = try container.decodeIfPresent(Int.self, forKey: .encoderStride) ?? 8
        let paddingValue = try container.decodeIfPresent(Float.self, forKey: .paddingValue) ?? 0.0

        guard featureSize > 0, samplingRate >= 2, nFFT >= 2, hopLength > 0,
              winLength > 0, winLength <= nFFT, normalizationDivisor > 0, encoderStride > 0
        else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: container.codingPath,
                    debugDescription: "LFM3AudioFeatureExtractor: invalid audio feature parameters"))
        }

        self.init(
            featureSize: featureSize,
            samplingRate: samplingRate,
            nFFT: nFFT,
            hopLength: hopLength,
            winLength: winLength,
            logFloor: logFloor,
            normalizationOffset: normalizationOffset,
            normalizationDivisor: normalizationDivisor,
            encoderStride: encoderStride,
            paddingValue: paddingValue)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(featureSize, forKey: .featureSize)
        try container.encode(samplingRate, forKey: .samplingRate)
        try container.encode(nFFT, forKey: .nFFT)
        try container.encode(hopLength, forKey: .hopLength)
        try container.encode(winLength, forKey: .winLength)
        try container.encode(logFloor, forKey: .logFloor)
        try container.encode(normalizationOffset, forKey: .normalizationOffset)
        try container.encode(normalizationDivisor, forKey: .normalizationDivisor)
        try container.encode(encoderStride, forKey: .encoderStride)
        try container.encode(paddingValue, forKey: .paddingValue)
    }

    public func padLength(for numSamples: Int) -> Int {
        if numSamples < nFFT {
            return nFFT
        }
        let remainder = (numSamples - nFFT) % hopLength
        return remainder == 0 ? numSamples : numSamples + (hopLength - remainder)
    }

    public func numFrames(for numSamples: Int) -> Int {
        1 + (padLength(for: numSamples) - nFFT) / hopLength
    }

    public func numEncoderTokens(forFrames numFrames: Int) -> Int {
        guard numFrames > 0 else { return 0 }
        return (numFrames + encoderStride - 1) / encoderStride
    }

    static func makePeriodicHannWindow(winLength: Int, nFFT: Int) -> [Float] {
        var values = [Float](repeating: 0, count: nFFT)
        let offset = (nFFT - winLength) / 2
        let twoPi = 2.0 * Double.pi
        for i in 0 ..< winLength {
            values[offset + i] = Float(
                0.5 * (1.0 - Foundation.cos(twoPi * Double(i) / Double(winLength))))
        }
        return values
    }

    static func hertzToMelSlaney(_ frequency: Double) -> Double {
        let minLogHertz = 1000.0
        let minLogMel = 15.0
        let logStep = 27.0 / Foundation.log(6.4)
        if frequency >= minLogHertz {
            return minLogMel + Foundation.log(frequency / minLogHertz) * logStep
        }
        return 3.0 * frequency / 200.0
    }

    static func melToHertzSlaney(_ mel: Double) -> Double {
        let minLogHertz = 1000.0
        let minLogMel = 15.0
        let logStep = Foundation.log(6.4) / 27.0
        if mel >= minLogMel {
            return minLogHertz * Foundation.exp(logStep * (mel - minLogMel))
        }
        return 200.0 * mel / 3.0
    }

    static func makeSlaneyMelFilterBank(
        numFrequencyBins: Int,
        numMelFilters: Int,
        minFrequency: Double = 0.0,
        maxFrequency: Double,
        samplingRate: Int
    ) -> [Float] {
        let melMin = hertzToMelSlaney(minFrequency)
        let melMax = hertzToMelSlaney(maxFrequency)
        let numPoints = numMelFilters + 2
        let filterFreqs = (0 ..< numPoints).map { index -> Double in
            let fraction = Double(index) / Double(numPoints - 1)
            return melToHertzSlaney(melMin + fraction * (melMax - melMin))
        }
        let nyquist = Double(samplingRate / 2)
        let fftFreqs = (0 ..< numFrequencyBins).map { index -> Double in
            nyquist * Double(index) / Double(numFrequencyBins - 1)
        }

        var weights = [Float](repeating: 0, count: numFrequencyBins * numMelFilters)
        for m in 0 ..< numMelFilters {
            let lower = filterFreqs[m]
            let center = filterFreqs[m + 1]
            let upper = filterFreqs[m + 2]
            let lowerDiff = center - lower
            let upperDiff = upper - center
            let enorm = 2.0 / (upper - lower)
            for fIdx in 0 ..< numFrequencyBins {
                let freq = fftFreqs[fIdx]
                let downSlope = (freq - lower) / lowerDiff
                let upSlope = (upper - freq) / upperDiff
                let value = max(0.0, min(downSlope, upSlope)) * enorm
                weights[fIdx * numMelFilters + m] = Float(value)
            }
        }
        return weights
    }

    public func logMelSpectrogram(for waveform: MLXArray) throws -> MLXArray {
        guard waveform.ndim == 1 else {
            throw VLMError.processing(
                "LFM3AudioFeatureExtractor expects 1D mono waveforms, got shape \(waveform.shape)")
        }
        var samples = waveform.asType(.float32)
        let targetLength = padLength(for: samples.dim(0))
        if targetLength > samples.dim(0) {
            samples = MLX.padded(samples, widths: [IntOrPair((0, targetLength - samples.dim(0)))])
        }
        let frameCount = 1 + (targetLength - nFFT) / hopLength
        let frames = asStrided(
            contiguous(samples), [frameCount, nFFT], strides: [hopLength, 1])
        let windowed = frames * hannWindow
        let spectrum = MLXFFT.rfft(windowed, axis: -1)
        let power = MLX.abs(spectrum).square()
        let mel = matmul(power, melFilterBank).transposed(1, 0)
        let logMel = MLX.clip(MLX.log10(maximum(mel, Float(1e-30))), min: logFloor)
        return (logMel + normalizationOffset) / normalizationDivisor
    }

    public func extract(waveforms: [MLXArray]) throws -> ExtractedFeatures {
        guard !waveforms.isEmpty else {
            throw VLMError.processing("LFM3AudioFeatureExtractor requires at least one audio clip")
        }
        let spectrograms = try waveforms.map { try logMelSpectrogram(for: $0) }
        let frameCounts = spectrograms.map { $0.dim(1) }
        let maxLength = frameCounts.max() ?? 0

        var paddedFeatures: [MLXArray] = []
        var masks: [MLXArray] = []
        paddedFeatures.reserveCapacity(spectrograms.count)
        masks.reserveCapacity(spectrograms.count)

        for (spec, length) in zip(spectrograms, frameCounts) {
            let padRight = maxLength - length
            if padRight > 0 {
                paddedFeatures.append(
                    MLX.padded(
                        spec,
                        widths: [IntOrPair(0), IntOrPair((0, padRight))],
                        value: MLXArray(paddingValue, dtype: spec.dtype)))
                masks.append(
                    concatenated(
                        [
                            MLXArray.ones([length], dtype: .int32),
                            MLXArray.zeros([padRight], dtype: .int32),
                        ],
                        axis: 0))
            } else {
                paddedFeatures.append(spec)
                masks.append(MLXArray.ones([length], dtype: .int32))
            }
        }

        let encoderTokenCounts = frameCounts.map { numEncoderTokens(forFrames: $0) }
        return ExtractedFeatures(
            features: stacked(paddedFeatures, axis: 0),
            attentionMask: stacked(masks, axis: 0),
            frameCounts: frameCounts,
            encoderTokenCounts: encoderTokenCounts)
    }
}

// MARK: - Audio Tower & Projector

enum LFM3AudioTower {

    class Downsampler: Module {
        @ModuleInfo(key: "conv_in") var convIn: Conv2d
        @ModuleInfo(key: "conv_mid") var convMid: Conv2d
        @ModuleInfo(key: "lin_mid") var linMid: Conv2d
        @ModuleInfo(key: "conv_end") var convEnd: Conv2d
        @ModuleInfo(key: "lin_end") var linEnd: Conv2d
        @ModuleInfo(key: "lin_out") var linOut: Linear

        init(_ config: LFM3AudioEncoderConfiguration) {
            let channels = config.convChannels
            _convIn.wrappedValue = Conv2d(
                inputChannels: 1, outputChannels: channels,
                kernelSize: 3, stride: 2, padding: 1, bias: true)
            _convMid.wrappedValue = Conv2d(
                inputChannels: channels, outputChannels: channels,
                kernelSize: 3, stride: 2, padding: 1, groups: channels, bias: true)
            _linMid.wrappedValue = Conv2d(
                inputChannels: channels, outputChannels: channels,
                kernelSize: 1, bias: true)
            _convEnd.wrappedValue = Conv2d(
                inputChannels: channels, outputChannels: channels,
                kernelSize: 3, stride: 2, padding: 1, groups: channels, bias: true)
            _linEnd.wrappedValue = Conv2d(
                inputChannels: channels, outputChannels: channels,
                kernelSize: 1, bias: true)
            _linOut.wrappedValue = Linear(
                config.numMelBins * channels / 8,
                config.hiddenSize,
                bias: true)
        }

        private func maskPadding(_ hiddenStates: MLXArray, lengths: [Int]?) -> MLXArray {
            guard let lengths else { return hiddenStates }
            let width = hiddenStates.dim(2)
            let lengthsArray = MLXArray(lengths.map(Int32.init))[0..., .newAxis]
            let valid = MLXArray(Int32(0) ..< Int32(width))[.newAxis, 0...] .< lengthsArray
            return hiddenStates * valid[0..., .newAxis, 0..., .newAxis].asType(hiddenStates.dtype)
        }

        func callAsFunction(_ inputFeatures: MLXArray, featureLengths: [Int]? = nil) -> MLXArray {
            // inputFeatures: [B, num_mel_bins, num_frames] -> NHWC [B, H=mel, W=time, C=1]
            var hidden = maskPadding(
                inputFeatures.expandedDimensions(axis: -1), lengths: featureLengths)
            hidden = silu(convIn(hidden))
            var lengths = featureLengths?.map { ($0 + 1) / 2 }
            hidden = maskPadding(hidden, lengths: lengths)
            hidden = silu(linMid(convMid(hidden)))
            lengths = lengths?.map { ($0 + 1) / 2 }
            hidden = maskPadding(hidden, lengths: lengths)
            hidden = silu(linEnd(convEnd(hidden)))

            // Match PyTorch NCHW `flatten(1, 2)` (C outer, H_mel/8 inner) before NLC Conv1d:
            // [B, H_mel/8, W_time/8, C] -> [B, W_time/8, C, H_mel/8] -> [B, W_time/8, C * H_mel/8]
            let batch = hidden.dim(0)
            let melOut = hidden.dim(1)
            let timeOut = hidden.dim(2)
            let channels = hidden.dim(3)
            let flattened = hidden.transposed(0, 2, 3, 1).reshaped(batch, timeOut, channels * melOut)
            return linOut(flattened)
        }

        static func outputLengths(_ lengths: [Int]) -> [Int] {
            lengths.map { $0 > 0 ? ($0 + 7) / 8 : 0 }
        }
    }

    class Attention: Module {
        let numHeads: Int
        let numKVHeads: Int
        let headDim: Int
        let scale: Float
        let rope: RoPE

        @ModuleInfo(key: "q_proj") var qProj: Linear
        @ModuleInfo(key: "k_proj") var kProj: Linear
        @ModuleInfo(key: "v_proj") var vProj: Linear
        @ModuleInfo(key: "out_proj") var outProj: Linear
        @ModuleInfo(key: "q_layernorm") var qLayernorm: RMSNorm
        @ModuleInfo(key: "k_layernorm") var kLayernorm: RMSNorm

        init(_ config: LFM3AudioEncoderConfiguration.TextConfiguration) {
            self.numHeads = config.numAttentionHeads
            self.numKVHeads = config.numKeyValueHeads
            self.headDim = config.headDim
            self.scale = pow(Float(headDim), -0.5)
            self.rope = RoPE(dimensions: headDim, traditional: false, base: config.ropeTheta)

            let dim = config.hiddenSize
            _qProj.wrappedValue = Linear(dim, numHeads * headDim, bias: false)
            _kProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
            _vProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
            _outProj.wrappedValue = Linear(numHeads * headDim, dim, bias: false)
            _qLayernorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.normEps)
            _kLayernorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.normEps)
        }

        func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode
        ) -> MLXArray {
            let (batch, seqLen) = (x.dim(0), x.dim(1))
            var queries = qLayernorm(qProj(x).reshaped(batch, seqLen, numHeads, headDim))
                .transposed(0, 2, 1, 3)
            var keys = kLayernorm(kProj(x).reshaped(batch, seqLen, numKVHeads, headDim))
                .transposed(0, 2, 1, 3)
            let values = vProj(x).reshaped(batch, seqLen, numKVHeads, headDim)
                .transposed(0, 2, 1, 3)

            queries = rope(queries, offset: 0)
            keys = rope(keys, offset: 0)

            let output = MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: mask
            )
            .transposed(0, 2, 1, 3)
            .reshaped(batch, seqLen, numHeads * headDim)

            return outProj(output)
        }
    }

    class ShortConv: Module {
        let hiddenSize: Int
        let lCache: Int

        @ModuleInfo(key: "conv") var conv: Conv1d
        @ModuleInfo(key: "in_proj") var inProj: Linear
        @ModuleInfo(key: "out_proj") var outProj: Linear

        init(_ config: LFM3AudioEncoderConfiguration.TextConfiguration) {
            self.hiddenSize = config.hiddenSize
            self.lCache = config.convLCache
            _conv.wrappedValue = Conv1d(
                inputChannels: config.hiddenSize,
                outputChannels: config.hiddenSize,
                kernelSize: config.convLCache,
                groups: config.hiddenSize,
                bias: config.convBias)
            _inProj.wrappedValue = Linear(
                config.hiddenSize, 3 * config.hiddenSize, bias: config.convBias)
            _outProj.wrappedValue = Linear(
                config.hiddenSize, config.hiddenSize, bias: config.convBias)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let parts = inProj(x).split(parts: 3, axis: -1)
            let bx = parts[0] * parts[2]
            let window: MLXArray
            if lCache > 1 {
                let state = MLXArray.zeros([bx.dim(0), lCache - 1, hiddenSize], dtype: bx.dtype)
                window = concatenated([state, bx], axis: -2)
            } else {
                window = bx
            }
            return outProj(parts[1] * conv(window))
        }
    }

    class MLP: Module, UnaryLayer {
        @ModuleInfo(key: "w1") var w1: Linear
        @ModuleInfo(key: "w2") var w2: Linear
        @ModuleInfo(key: "w3") var w3: Linear

        init(_ config: LFM3AudioEncoderConfiguration.TextConfiguration) {
            let ffDim = config.effectiveIntermediateSize
            _w1.wrappedValue = Linear(config.hiddenSize, ffDim, bias: false)
            _w2.wrappedValue = Linear(ffDim, config.hiddenSize, bias: false)
            _w3.wrappedValue = Linear(config.hiddenSize, ffDim, bias: false)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            w2(silu(w1(x)) * w3(x))
        }
    }

    class EncoderLayer: Module {
        let isAttentionLayer: Bool

        @ModuleInfo(key: "self_attn") var selfAttn: Attention?
        @ModuleInfo(key: "conv") var conv: ShortConv?
        @ModuleInfo(key: "feed_forward") var feedForward: MLP
        @ModuleInfo(key: "operator_norm") var operatorNorm: RMSNorm
        @ModuleInfo(key: "ffn_norm") var ffnNorm: RMSNorm

        init(_ config: LFM3AudioEncoderConfiguration.TextConfiguration, layerType: String) {
            self.isAttentionLayer = layerType == "full_attention"
            if isAttentionLayer {
                _selfAttn.wrappedValue = Attention(config)
            } else {
                _conv.wrappedValue = ShortConv(config)
            }
            _feedForward.wrappedValue = MLP(config)
            _operatorNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
            _ffnNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
        }

        func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode
        ) -> MLXArray {
            let opOut: MLXArray
            if let selfAttn {
                opOut = selfAttn(operatorNorm(x), mask: mask)
            } else {
                opOut = conv!(operatorNorm(x))
            }
            let h = x + opOut
            return h + feedForward(ffnNorm(h))
        }
    }

    class Backbone: Module {
        let layers: [EncoderLayer]
        @ModuleInfo(key: "embedding_norm") var embeddingNorm: RMSNorm

        init(_ config: LFM3AudioEncoderConfiguration.TextConfiguration) {
            self.layers = config.layerTypes.map { EncoderLayer(config, layerType: $0) }
            _embeddingNorm.wrappedValue = RMSNorm(
                dimensions: config.hiddenSize, eps: config.normEps)
        }

        func callAsFunction(_ hiddenStates: MLXArray, slidingWindow: Int) -> MLXArray {
            let mask = createAttentionMask(
                h: hiddenStates, cache: nil, windowSize: slidingWindow)
            var h = hiddenStates
            for layer in layers {
                h = layer(h, mask: mask)
            }
            return embeddingNorm(h)
        }
    }

    class Encoder: Module {
        let config: LFM3AudioEncoderConfiguration

        @ModuleInfo(key: "downsample") var downsample: Downsampler
        @ModuleInfo(key: "lfm") var lfm: Backbone

        init(_ config: LFM3AudioEncoderConfiguration) {
            self.config = config
            _downsample.wrappedValue = Downsampler(config)
            _lfm.wrappedValue = Backbone(config.textConfiguration)
        }

        func callAsFunction(
            _ inputFeatures: MLXArray, featureLengths: [Int]
        ) -> (MLXArray, [Int]) {
            let hidden = downsample(inputFeatures, featureLengths: featureLengths)
            let encoded = lfm(hidden, slidingWindow: config.slidingWindow)
            return (encoded, Downsampler.outputLengths(featureLengths))
        }
    }

    class Projector: Module {
        @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm
        @ModuleInfo(key: "linear_1") var linear1: Linear
        @ModuleInfo(key: "linear_2") var linear2: Linear

        init(audioHiddenSize: Int, textHiddenSize: Int) {
            _layerNorm.wrappedValue = LayerNorm(dimensions: audioHiddenSize, eps: 1e-5)
            _linear1.wrappedValue = Linear(audioHiddenSize, textHiddenSize, bias: true)
            _linear2.wrappedValue = Linear(textHiddenSize, textHiddenSize, bias: true)
        }

        func callAsFunction(_ audioFeatures: MLXArray) -> MLXArray {
            linear2(gelu(linear1(layerNorm(audioFeatures))))
        }
    }
}

// MARK: - Shared Audio Encoding & Sanitization Helpers

private func lfm3EncodeAudio(
    _ features: MLXArray,
    mask: MLXArray?,
    audioTower: LFM3AudioTower.Encoder,
    audioProjector: LFM3AudioTower.Projector,
    config: LFM3AudioEncoderConfiguration
) throws -> MLXArray {
    guard features.ndim == 3, features.dim(1) == config.numMelBins, features.dim(2) > 0 else {
        throw VLMError.processing(
            "Expected audio features of shape [num_clips, \(config.numMelBins), num_frames > 0], got \(features.shape)")
    }
    let numClips = features.dim(0)
    let numFrames = features.dim(2)

    let featureLengths: [Int]
    if let mask {
        guard mask.ndim == 2, mask.dim(0) == numClips, mask.dim(1) == numFrames else {
            throw VLMError.processing(
                "Expected feature_attention_mask of shape [\(numClips), \(numFrames)], got \(mask.shape)")
        }
        featureLengths = mask.asType(.int32).sum(axis: -1).asArray(Int.self)
    } else {
        featureLengths = Array(repeating: numFrames, count: numClips)
    }

    for (idx, length) in featureLengths.enumerated() where length < 0 || length > numFrames {
        throw VLMError.processing(
            "Audio clip \(idx) has invalid frame length \(length) for feature width \(numFrames)")
    }

    let typedFeatures = features.asType(audioTower.downsample.convIn.weight.dtype)
    let (encoded, encodedLengths) = audioTower(typedFeatures, featureLengths: featureLengths)

    var validSlices: [MLXArray] = []
    validSlices.reserveCapacity(encodedLengths.count)
    for (idx, length) in encodedLengths.enumerated() where length > 0 {
        validSlices.append(encoded[idx, ..<length, 0...])
    }
    let flatEncoded: MLXArray
    if validSlices.isEmpty {
        flatEncoded = MLXArray.zeros([0, config.hiddenSize], dtype: encoded.dtype)
    } else if validSlices.count == 1 {
        flatEncoded = validSlices[0]
    } else {
        flatEncoded = concatenated(validSlices, axis: 0)
    }
    return audioProjector(flatEncoded)
}

private func lfm3ValidateSpeechPlaceholders(
    ids: [Int], hasAudio: Bool, audioTokenId: Int, audioOutTokenId: Int
) throws {
    if !hasAudio, ids.contains(audioTokenId) {
        throw VLMError.processing(
            "audio_token_id (\(audioTokenId)) placeholders require input audio features")
    }
    if ids.contains(audioOutTokenId) {
        throw VLMError.processing(
            "audio_out_token_id (\(audioOutTokenId)) placeholders are not supported for audio-to-text inference")
    }
}

private func lfm3ShouldDropUnusedAudioWeight(key: String) -> Bool {
    let trimmed = key.hasPrefix("model.") ? String(key.dropFirst("model.".count)) : key
    let droppedPrefixes = [
        "depth_decoder.",
        "codebook_embedding.",
        "audio_tokenizer.",
        "depth_linear.",
        "depthformer.",
        "depth_embeddings.",
        "mask_embedding.",
        "audio_tower.lfm.embed_tokens.",
        "audio_encoder.lfm.embed_tokens.",
    ]
    if trimmed == "mask_embedding" { return true }
    return droppedPrefixes.contains { trimmed.hasPrefix($0) }
}

private func lfm3SanitizeAudioWeights(
    _ weights: [String: MLXArray],
    audioEncoderConfig: LFM3AudioEncoderConfiguration,
    tieWordEmbeddings: Bool,
    includeVision: Bool
) -> [String: MLXArray] {
    var sanitized: [String: MLXArray] = [:]
    sanitized.reserveCapacity(weights.count)

    let convChannels = audioEncoderConfig.convChannels
    let linOutInChannels = audioEncoderConfig.numMelBins * convChannels / 8

    for (rawKey, rawValue) in weights {
        if lfm3ShouldDropUnusedAudioWeight(key: rawKey) {
            continue
        }

        var key = rawKey
        if key.hasPrefix("model.audio_encoder.") {
            key = "audio_tower." + key.dropFirst("model.audio_encoder.".count)
        } else if key.hasPrefix("model.audio_tower.") {
            key = String(key.dropFirst("model.".count))
        } else if key.hasPrefix("audio_encoder.") {
            key = "audio_tower." + key.dropFirst("audio_encoder.".count)
        } else if key.hasPrefix("model.audio_projector.") {
            key = String(key.dropFirst("model.".count))
        } else if includeVision, key.hasPrefix("model.vision_tower.") {
            key = String(key.dropFirst("model.".count))
        } else if includeVision, key.hasPrefix("model.multi_modal_projector.") {
            key = String(key.dropFirst("model.".count))
        } else if key.hasPrefix("model.language_model.") {
            key = "language_model.model." + key.dropFirst("model.language_model.".count)
        } else if key.hasPrefix("lm_head.") {
            key = "language_model." + key
        } else if key.hasPrefix("lfm.model.") {
            key = "language_model.model." + key.dropFirst("lfm.model.".count)
        } else if key.hasPrefix("lfm.lm_head.") {
            key = "language_model.lm_head." + key.dropFirst("lfm.lm_head.".count)
        } else if key.hasPrefix("encoder.downsample.") {
            key = "audio_tower.downsample." + key.dropFirst("encoder.downsample.".count)
        } else if key.hasPrefix("encoder.lfm.lfm.") {
            key = "audio_tower.lfm." + key.dropFirst("encoder.lfm.lfm.".count)
        } else if key.hasPrefix("mlp.model.0.") {
            key = "audio_projector.layer_norm." + key.dropFirst("mlp.model.0.".count)
        } else if key.hasPrefix("mlp.model.1.") {
            key = "audio_projector.linear_1." + key.dropFirst("mlp.model.1.".count)
        } else if key.hasPrefix("mlp.model.3.") {
            key = "audio_projector.linear_2." + key.dropFirst("mlp.model.3.".count)
        }

        if lfm3ShouldDropUnusedAudioWeight(key: key) {
            continue
        }
        if tieWordEmbeddings, key.hasPrefix("language_model.lm_head.") {
            continue
        }

        var value = rawValue
        if key.hasSuffix("downsample.conv_in.weight")
            || key.hasSuffix("downsample.conv_mid.weight")
            || key.hasSuffix("downsample.conv_end.weight")
        {
            if value.ndim == 4, value.dim(3) != 1, value.dim(1) == 1 {
                value = value.transposed(0, 2, 3, 1)
            }
        } else if key.hasSuffix("downsample.lin_mid.weight")
            || key.hasSuffix("downsample.lin_end.weight")
        {
            if value.ndim == 4, value.dim(3) != convChannels, value.dim(1) == convChannels {
                value = value.transposed(0, 2, 3, 1)
            }
        } else if key.hasSuffix("downsample.lin_out.weight") {
            if value.ndim == 3 {
                if value.dim(2) == 1, value.dim(1) == linOutInChannels {
                    value = value.squeezed(axis: 2)
                } else if value.dim(1) == 1, value.dim(2) == linOutInChannels {
                    value = value.squeezed(axis: 1)
                }
            }
        } else if key.hasSuffix("conv.conv.weight") {
            if value.ndim == 3, value.dim(2) > value.dim(1) {
                value = value.transposed(0, 2, 1)
            }
        } else if includeVision, key.hasSuffix("conv.spatial_conv.weight") {
            if value.ndim == 4, value.dim(1) == 1, value.dim(3) > 1 {
                value = value.transposed(0, 2, 3, 1)
            }
        }

        sanitized[key] = value
    }

    return sanitized
}

// MARK: - LFM3Audio Model

public class LFM3Audio: Module, VLMModel, KVCacheDimensionProvider {

    @ModuleInfo(key: "audio_tower") private var audioTower: LFM3AudioTower.Encoder
    @ModuleInfo(key: "audio_projector") private var audioProjector: LFM3AudioTower.Projector
    @ModuleInfo(key: "language_model") private var languageModel: LFM3Language.LanguageModel

    public let config: LFM3AudioConfiguration
    public var vocabularySize: Int { config.textConfiguration.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }

    public var loraLayers: [Module] {
        languageModel.model.layers.map { $0 as Module }
    }

    public init(_ config: LFM3AudioConfiguration) {
        self.config = config
        _audioTower.wrappedValue = LFM3AudioTower.Encoder(config.audioEncoderConfiguration)
        _audioProjector.wrappedValue = LFM3AudioTower.Projector(
            audioHiddenSize: config.audioEncoderConfiguration.hiddenSize,
            textHiddenSize: config.textConfiguration.hiddenSize)
        _languageModel.wrappedValue = LFM3Language.LanguageModel(
            config.textConfiguration, tieWordEmbeddings: config.tieWordEmbeddings)
    }

    func encodeAudio(_ features: MLXArray, mask: MLXArray? = nil) throws -> MLXArray {
        try lfm3EncodeAudio(
            features,
            mask: mask,
            audioTower: audioTower,
            audioProjector: audioProjector,
            config: config.audioEncoderConfiguration)
    }

    private func buildInputEmbeddings(
        inputIds: MLXArray, audio: LMInput.ProcessedAudio?
    ) throws -> MLXArray {
        let batchedIds = inputIds.ndim == 1 ? inputIds.expandedDimensions(axis: 0) : inputIds
        var embeds = languageModel.model.embedTokens(batchedIds)
        if embeds.ndim == 2 { embeds = embeds.expandedDimensions(axis: 0) }

        let ids = batchedIds.flattened().asArray(Int.self)
        try lfm3ValidateSpeechPlaceholders(
            ids: ids,
            hasAudio: audio != nil,
            audioTokenId: config.audioTokenId,
            audioOutTokenId: config.audioOutTokenId)

        if let audio {
            let features = try encodeAudio(audio.features, mask: audio.mask).asType(embeds.dtype)
            embeds = try lfm3ScatterFeatures(
                features,
                into: embeds,
                ids: ids,
                placeholderTokenId: config.audioTokenId,
                label: "Audio")
        }

        return embeds
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state _: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let inputEmbeddings = try buildInputEmbeddings(
            inputIds: input.text.tokens, audio: input.audio)
        return try lfm3PrefillEmbeddings(
            inputEmbeddings,
            languageModel: languageModel,
            cache: cache,
            lengths: input.text.sequenceLengths,
            prefill: prefill)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache).logits
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        lfm3SanitizeAudioWeights(
            weights,
            audioEncoderConfig: config.audioEncoderConfiguration,
            tieWordEmbeddings: config.tieWordEmbeddings,
            includeVision: false)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try lfm3MakeHybridCache(text: config.textConfiguration, parameters: parameters)
    }
}

extension LFM3Audio {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.qwen3 }
}

// MARK: - LFM3Omni Model

public class LFM3Omni: Module, VLMModel, KVCacheDimensionProvider, PreparedInputSplitting {

    @ModuleInfo(key: "vision_tower") private var visionTower: LFM3Vision.VisionModel
    @ModuleInfo(key: "multi_modal_projector") private var multiModalProjector:
        LFM3VLMultiModalProjector
    @ModuleInfo(key: "audio_tower") private var audioTower: LFM3AudioTower.Encoder
    @ModuleInfo(key: "audio_projector") private var audioProjector: LFM3AudioTower.Projector
    @ModuleInfo(key: "language_model") private var languageModel: LFM3Language.LanguageModel

    public let config: LFM3OmniConfiguration
    public var vocabularySize: Int { config.textConfiguration.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }

    public var loraLayers: [Module] {
        languageModel.model.layers.map { $0 as Module }
    }

    public init(_ config: LFM3OmniConfiguration) {
        self.config = config
        _visionTower.wrappedValue = LFM3Vision.VisionModel(config.visionConfiguration)
        _multiModalProjector.wrappedValue = LFM3VLMultiModalProjector(
            visionHiddenSize: config.visionConfiguration.hiddenSize,
            downsampleFactor: config.downsampleFactor,
            projectorHiddenSize: config.projectorHiddenSize,
            projectorHiddenAct: config.projectorHiddenAct,
            projectorBias: config.projectorBias,
            projectorLayerNormEps: config.projectorLayerNormEps,
            textHiddenSize: config.textConfiguration.hiddenSize)
        _audioTower.wrappedValue = LFM3AudioTower.Encoder(config.audioEncoderConfiguration)
        _audioProjector.wrappedValue = LFM3AudioTower.Projector(
            audioHiddenSize: config.audioEncoderConfiguration.hiddenSize,
            textHiddenSize: config.textConfiguration.hiddenSize)
        _languageModel.wrappedValue = LFM3Language.LanguageModel(
            config.textConfiguration, tieWordEmbeddings: config.tieWordEmbeddings)
    }

    func encodeVision(_ pixelValues: MLXArray, frames: [THW]) -> MLXArray {
        multiModalProjector(visionTower(pixelValues, frames: frames))
    }

    func encodeAudio(_ features: MLXArray, mask: MLXArray? = nil) throws -> MLXArray {
        try lfm3EncodeAudio(
            features,
            mask: mask,
            audioTower: audioTower,
            audioProjector: audioProjector,
            config: config.audioEncoderConfiguration)
    }

    private func buildInputEmbeddings(
        inputIds: MLXArray,
        image: LMInput.ProcessedImage?,
        video: LMInput.ProcessedVideo?,
        audio: LMInput.ProcessedAudio?
    ) throws -> MLXArray {
        let batchedIds = inputIds.ndim == 1 ? inputIds.expandedDimensions(axis: 0) : inputIds
        var embeds = languageModel.model.embedTokens(batchedIds)
        if embeds.ndim == 2 { embeds = embeds.expandedDimensions(axis: 0) }

        let ids = batchedIds.flattened().asArray(Int.self)
        try lfm3ValidateSpeechPlaceholders(
            ids: ids,
            hasAudio: audio != nil,
            audioTokenId: config.audioTokenId,
            audioOutTokenId: config.audioOutTokenId)

        if let image {
            let frames = try lfm3ResolveVisionFrames(
                for: image.pixels,
                frames: image.frames,
                spatialMergeSize: config.visionConfiguration.spatialMergeSize,
                modelName: "LFM3Omni")
            let features = encodeVision(image.pixels, frames: frames).asType(embeds.dtype)
            embeds = try lfm3ScatterFeatures(
                features,
                into: embeds,
                ids: ids,
                placeholderTokenId: config.imageTokenId,
                label: "Image")
        }

        if let video {
            let frames = try lfm3ResolveVisionFrames(
                for: video.pixels,
                frames: video.frames,
                spatialMergeSize: config.visionConfiguration.spatialMergeSize,
                modelName: "LFM3Omni")
            let features = encodeVision(video.pixels, frames: frames).asType(embeds.dtype)
            embeds = try lfm3ScatterFeatures(
                features,
                into: embeds,
                ids: ids,
                placeholderTokenId: config.videoTokenId,
                label: "Video")
        }

        if let audio {
            let features = try encodeAudio(audio.features, mask: audio.mask).asType(embeds.dtype)
            embeds = try lfm3ScatterFeatures(
                features,
                into: embeds,
                ids: ids,
                placeholderTokenId: config.audioTokenId,
                label: "Audio")
        }

        return embeds
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state _: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let inputEmbeddings = try buildInputEmbeddings(
            inputIds: input.text.tokens,
            image: input.image,
            video: input.video,
            audio: input.audio)
        return try lfm3PrefillEmbeddings(
            inputEmbeddings,
            languageModel: languageModel,
            cache: cache,
            lengths: input.text.sequenceLengths,
            prefill: prefill)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache).logits
    }

    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int) -> LMInput?
    {
        guard input.audio == nil else { return nil }
        let ids = input.text.tokens.flattened().asArray(Int.self)
        guard !ids.contains(config.audioTokenId), !ids.contains(config.audioOutTokenId) else {
            return nil
        }
        return QwenVL.splitPreparedInput(
            input,
            droppingFirst: prefixTokenCount,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            mergeSize: config.downsampleFactor)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        lfm3SanitizeAudioWeights(
            weights,
            audioEncoderConfig: config.audioEncoderConfiguration,
            tieWordEmbeddings: config.tieWordEmbeddings,
            includeVision: true)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try lfm3MakeHybridCache(text: config.textConfiguration, parameters: parameters)
    }
}

extension LFM3Omni {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.qwen3 }
}

// MARK: - LFM3Audio Processor

public struct LFM3AudioProcessorConfiguration: Codable, Sendable {
    public let featureExtractor: LFM3AudioFeatureExtractor
    public let audioToken: String
    public let audioOutToken: String

    enum CodingKeys: String, CodingKey {
        case featureExtractor = "feature_extractor"
        case preprocessor = "preprocessor"
        case audioToken = "audio_token"
        case audioOutToken = "audio_out_token"
    }

    public init(
        featureExtractor: LFM3AudioFeatureExtractor = LFM3AudioFeatureExtractor(),
        audioToken: String = "<|audio|>",
        audioOutToken: String = "<|audio_out|>"
    ) {
        self.featureExtractor = featureExtractor
        self.audioToken = audioToken
        self.audioOutToken = audioOutToken
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        if let nested = try container.decodeIfPresent(
            LFM3AudioFeatureExtractor.self, forKey: .featureExtractor)
        {
            featureExtractor = nested
        } else if let legacy = try container.decodeIfPresent(
            LFM3AudioFeatureExtractor.self, forKey: .preprocessor)
        {
            featureExtractor = legacy
        } else {
            featureExtractor = try LFM3AudioFeatureExtractor(from: decoder)
        }
        audioToken = try container.decodeIfPresent(String.self, forKey: .audioToken) ?? "<|audio|>"
        audioOutToken =
            try container.decodeIfPresent(String.self, forKey: .audioOutToken) ?? "<|audio_out|>"
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(featureExtractor, forKey: .featureExtractor)
        try container.encode(audioToken, forKey: .audioToken)
        try container.encode(audioOutToken, forKey: .audioOutToken)
    }
}

public struct LFM3AudioMessageGenerator: MessageGenerator {
    public init() {}

    public func generate(message: Chat.Message) -> MLXLMCommon.Message {
        var parts: [[String: String]] = message.audios.map { _ in ["type": "audio"] }
        parts.append(["type": "text", "text": message.content])
        var dictionary: MLXLMCommon.Message = [
            "role": message.role.rawValue,
            "content": parts,
        ]
        addToolMetadata(to: &dictionary, for: message)
        return dictionary
    }

    public func generate(from input: UserInput) -> [MLXLMCommon.Message] {
        switch input.prompt {
        case .text(let text):
            generate(messages: [.user(text, audios: input.audios)])
        case .messages(let messages):
            messages
        case .chat(let messages):
            generate(messages: messages)
        }
    }
}

public struct LFM3AudioProcessor: UserInputProcessor {
    private let config: LFM3AudioProcessorConfiguration
    private let tokenizer: any Tokenizer

    public init(_ config: LFM3AudioProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    private func tokenIds(for specialToken: String) -> [Int] {
        if let id = tokenizer.convertTokenToId(specialToken) { return [id] }
        return tokenizer.encode(text: specialToken, addSpecialTokens: false)
    }

    private func replaceAudioPlaceholders(
        in promptTokens: [Int], tokenCounts: [Int]
    ) throws -> [Int] {
        let placeholder = tokenIds(for: config.audioToken)
        let ranges = promptTokens.ranges(of: placeholder)
        guard ranges.count == tokenCounts.count else {
            throw VLMError.processing(
                "Number of \(config.audioToken) placeholders (\(ranges.count)) does not match number of audio clips (\(tokenCounts.count))")
        }
        var result: [Int] = []
        var cursor = promptTokens.startIndex
        for (range, count) in zip(ranges, tokenCounts) {
            result.append(contentsOf: promptTokens[cursor ..< range.lowerBound])
            for _ in 0 ..< count {
                result.append(contentsOf: placeholder)
            }
            cursor = range.upperBound
        }
        if cursor < promptTokens.endIndex {
            result.append(contentsOf: promptTokens[cursor...])
        }
        return result
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        let messages = LFM3AudioMessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))
        var promptTokens = try tokenizer.applyChatTemplate(
            messages: messages,
            tools: input.tools,
            additionalContext: input.additionalContext)

        if input.audios.isEmpty {
            return LMInput(tokens: MLXArray(promptTokens).expandedDimensions(axis: 0))
        }

        var audioProcessing = UserInput.AudioProcessing()
        audioProcessing.sampleRate = Double(config.featureExtractor.samplingRate)
        audioProcessing.channels = 1

        var waveforms: [MLXArray] = []
        waveforms.reserveCapacity(input.audios.count)
        for audio in input.audios {
            waveforms.append(try await audio.asMLXArray(processing: audioProcessing))
        }

        let extracted = try config.featureExtractor.extract(waveforms: waveforms)
        promptTokens = try replaceAudioPlaceholders(
            in: promptTokens, tokenCounts: extracted.encoderTokenCounts)

        let promptArray = MLXArray(promptTokens).expandedDimensions(axis: 0)
        let mask = ones(like: promptArray).asType(.int8)
        return LMInput(
            text: .init(tokens: promptArray, mask: mask),
            audio: .init(features: extracted.features, mask: extracted.attentionMask))
    }
}

public struct LFM3AudioProcessorLoadingResolver: VLMProcessorLoadingResolver {
    public init() {}

    private struct LegacyConfigPreprocessor: Decodable {
        let preprocessor: LFM3AudioFeatureExtractor?
    }

    public func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration? {
        guard context.modelType == "lfm3_audio" || context.modelType == "lfm3-audio" else {
            return nil
        }
        let modelConfig = try JSONDecoder.json5().decode(
            LFM3AudioConfiguration.self, from: context.configurationData)
        let legacy = try? JSONDecoder.json5().decode(
            LegacyConfigPreprocessor.self, from: context.configurationData)
        let extractor =
            legacy?.preprocessor
            ?? LFM3AudioFeatureExtractor(
                featureSize: modelConfig.audioEncoderConfiguration.numMelBins)
        let processorConfig = LFM3AudioProcessorConfiguration(featureExtractor: extractor)
        return VLMProcessorConfiguration(
            data: try JSONEncoder().encode(processorConfig),
            processorType: "Lfm3AudioProcessor")
    }
}

// MARK: - LFM3Omni Processor

public struct LFM3OmniProcessorConfiguration: Codable, Sendable {
    public let visionConfiguration: LFM3VLProcessorConfiguration
    public let featureExtractor: LFM3AudioFeatureExtractor
    public let audioToken: String
    public let audioOutToken: String
    public let imageToken: String
    public let videoToken: String
    public let visionStartToken: String
    public let visionEndToken: String
    public let visionMarkers: Bool
    public let audioMarkers: Bool

    enum CodingKeys: String, CodingKey {
        case imageProcessor = "image_processor"
        case videoProcessor = "video_processor"
        case featureExtractor = "feature_extractor"
        case preprocessor = "preprocessor"
        case audioToken = "audio_token"
        case audioOutToken = "audio_out_token"
        case imageToken = "image_token"
        case videoToken = "video_token"
        case visionStartToken = "vision_start_token"
        case visionEndToken = "vision_end_token"
        case visionMarkers = "vision_markers"
        case audioMarkers = "audio_markers"
    }

    public init(
        visionConfiguration: LFM3VLProcessorConfiguration = LFM3VLProcessorConfiguration(),
        featureExtractor: LFM3AudioFeatureExtractor = LFM3AudioFeatureExtractor(),
        audioToken: String = "<|audio|>",
        audioOutToken: String = "<|audio_out|>",
        imageToken: String = "<|image|>",
        videoToken: String = "<|video|>",
        visionStartToken: String = "<|media_start|>",
        visionEndToken: String = "<|media_end|>",
        visionMarkers: Bool = true,
        audioMarkers: Bool = true
    ) {
        self.visionConfiguration = visionConfiguration
        self.featureExtractor = featureExtractor
        self.audioToken = audioToken
        self.audioOutToken = audioOutToken
        self.imageToken = imageToken
        self.videoToken = videoToken
        self.visionStartToken = visionStartToken
        self.visionEndToken = visionEndToken
        self.visionMarkers = visionMarkers
        self.audioMarkers = audioMarkers
    }

    public init(from decoder: Decoder) throws {
        visionConfiguration = try LFM3VLProcessorConfiguration(from: decoder)
        let container = try decoder.container(keyedBy: CodingKeys.self)
        if let nested = try container.decodeIfPresent(
            LFM3AudioFeatureExtractor.self, forKey: .featureExtractor)
        {
            featureExtractor = nested
        } else if let legacy = try container.decodeIfPresent(
            LFM3AudioFeatureExtractor.self, forKey: .preprocessor)
        {
            featureExtractor = legacy
        } else {
            featureExtractor = try LFM3AudioFeatureExtractor(from: decoder)
        }
        audioToken = try container.decodeIfPresent(String.self, forKey: .audioToken) ?? "<|audio|>"
        audioOutToken =
            try container.decodeIfPresent(String.self, forKey: .audioOutToken) ?? "<|audio_out|>"
        imageToken = try container.decodeIfPresent(String.self, forKey: .imageToken) ?? "<|image|>"
        videoToken = try container.decodeIfPresent(String.self, forKey: .videoToken) ?? "<|video|>"
        visionStartToken =
            try container.decodeIfPresent(String.self, forKey: .visionStartToken)
            ?? "<|media_start|>"
        visionEndToken =
            try container.decodeIfPresent(String.self, forKey: .visionEndToken)
            ?? "<|media_end|>"
        visionMarkers = try container.decodeIfPresent(Bool.self, forKey: .visionMarkers) ?? true
        audioMarkers = try container.decodeIfPresent(Bool.self, forKey: .audioMarkers) ?? true
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(visionConfiguration.asImageProcessorConfig, forKey: .imageProcessor)
        try container.encode(visionConfiguration.asVideoProcessorConfig, forKey: .videoProcessor)
        try container.encode(featureExtractor, forKey: .featureExtractor)
        try container.encode(audioToken, forKey: .audioToken)
        try container.encode(audioOutToken, forKey: .audioOutToken)
        try container.encode(imageToken, forKey: .imageToken)
        try container.encode(videoToken, forKey: .videoToken)
        try container.encode(visionStartToken, forKey: .visionStartToken)
        try container.encode(visionEndToken, forKey: .visionEndToken)
        try container.encode(visionMarkers, forKey: .visionMarkers)
        try container.encode(audioMarkers, forKey: .audioMarkers)
    }
}

public struct LFM3OmniMessageGenerator: MessageGenerator {
    public init() {}

    public func generate(message: Chat.Message) -> MLXLMCommon.Message {
        var parts = contentParts(for: message, layout: .imagesThenVideosThenText)
        if !message.audios.isEmpty {
            let audioParts: [[String: String]] = message.audios.map { _ in ["type": "audio"] }
            let insertIndex = max(0, parts.count - 1)
            parts.insert(contentsOf: audioParts, at: insertIndex)
        }
        var dictionary: MLXLMCommon.Message = [
            "role": message.role.rawValue,
            "content": parts,
        ]
        addToolMetadata(to: &dictionary, for: message)
        return dictionary
    }

    public func generate(from input: UserInput) -> [MLXLMCommon.Message] {
        switch input.prompt {
        case .text(let text):
            generate(messages: [
                .user(text, images: input.images, videos: input.videos, audios: input.audios)
            ])
        case .messages(let messages):
            messages
        case .chat(let messages):
            generate(messages: messages)
        }
    }
}

public struct LFM3OmniProcessor: UserInputProcessor {
    private let config: LFM3OmniProcessorConfiguration
    private let tokenizer: any Tokenizer
    private let visionProcessor: LFM3VLProcessor

    public init(_ config: LFM3OmniProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
        self.visionProcessor = LFM3VLProcessor(config.visionConfiguration, tokenizer: tokenizer)
    }

    private func tokenIds(for specialToken: String) -> [Int] {
        if let id = tokenizer.convertTokenToId(specialToken) { return [id] }
        return tokenizer.encode(text: specialToken, addSpecialTokens: false)
    }

    private func resolvedSpanTokens() -> (start: [Int], end: [Int]) {
        let startFallback =
            config.visionStartToken == "<|media_start|>" ? "<|vision_start|>" : "<|media_start|>"
        let endFallback =
            config.visionEndToken == "<|media_end|>" ? "<|vision_end|>" : "<|media_end|>"
        let start =
            tokenizer.convertTokenToId(config.visionStartToken).map { [$0] }
            ?? tokenizer.convertTokenToId(startFallback).map { [$0] }
            ?? tokenizer.encode(text: config.visionStartToken, addSpecialTokens: false)
        let end =
            tokenizer.convertTokenToId(config.visionEndToken).map { [$0] }
            ?? tokenizer.convertTokenToId(endFallback).map { [$0] }
            ?? tokenizer.encode(text: config.visionEndToken, addSpecialTokens: false)
        return (start, end)
    }

    private func stripWrappedSpan(
        in tokens: [Int], media: [Int], start: [Int], end: [Int]
    ) -> [Int] {
        guard !start.isEmpty, !end.isEmpty else { return tokens }
        let wrapped = start + media + end
        let ranges = tokens.ranges(of: wrapped)
        guard !ranges.isEmpty else { return tokens }
        var result: [Int] = []
        result.reserveCapacity(tokens.count)
        var cursor = tokens.startIndex
        for range in ranges {
            result.append(contentsOf: tokens[cursor ..< range.lowerBound])
            result.append(contentsOf: media)
            cursor = range.upperBound
        }
        if cursor < tokens.endIndex {
            result.append(contentsOf: tokens[cursor...])
        }
        return result
    }

    private func expandPlaceholders(
        in promptTokens: [Int],
        placeholderToken: String,
        counts: [Int],
        wrapWithMarkers: Bool,
        span: (start: [Int], end: [Int]),
        label: String
    ) throws -> [Int] {
        let media = tokenIds(for: placeholderToken)
        let normalized = stripWrappedSpan(
            in: promptTokens, media: media, start: span.start, end: span.end)
        let ranges = normalized.ranges(of: media)
        guard ranges.count == counts.count else {
            throw VLMError.processing(
                "Number of \(placeholderToken) placeholders (\(ranges.count)) does not match number of \(label) (\(counts.count))")
        }
        var result: [Int] = []
        var cursor = normalized.startIndex
        for (range, count) in zip(ranges, counts) {
            result.append(contentsOf: normalized[cursor ..< range.lowerBound])
            if wrapWithMarkers { result.append(contentsOf: span.start) }
            for _ in 0 ..< count { result.append(contentsOf: media) }
            if wrapWithMarkers { result.append(contentsOf: span.end) }
            cursor = range.upperBound
        }
        if cursor < normalized.endIndex {
            result.append(contentsOf: normalized[cursor...])
        }
        return result
    }

    private func expandVideoPlaceholders(
        in promptTokens: [Int],
        frames: [THW],
        timestamps: [[Double]],
        span: (start: [Int], end: [Int])
    ) throws -> [Int] {
        let media = tokenIds(for: config.videoToken)
        let normalized = stripWrappedSpan(
            in: promptTokens, media: media, start: span.start, end: span.end)
        let ranges = normalized.ranges(of: media)
        guard ranges.count == frames.count else {
            throw VLMError.processing(
                "Number of \(config.videoToken) placeholders (\(ranges.count)) does not match number of videos (\(frames.count))")
        }
        let visionConfig = config.visionConfiguration
        let mergeLen = visionConfig.videoMergeSize * visionConfig.videoMergeSize
        var result: [Int] = []
        var cursor = normalized.startIndex
        for ((range, frame), times) in zip(zip(ranges, frames), timestamps) {
            result.append(contentsOf: normalized[cursor ..< range.lowerBound])
            let frameTokens = (frame.h * frame.w) / mergeLen
            if config.visionMarkers { result.append(contentsOf: span.start) }
            for t in 0 ..< frame.t {
                let sec = t < times.count ? times[t] : Double(t) / max(visionConfig.videoFPS, 1e-3)
                let label = String(format: "<%.1f seconds>", sec)
                result.append(contentsOf: tokenizer.encode(text: label, addSpecialTokens: false))
                if config.visionMarkers { result.append(contentsOf: span.start) }
                for _ in 0 ..< frameTokens { result.append(contentsOf: media) }
                if config.visionMarkers { result.append(contentsOf: span.end) }
            }
            if config.visionMarkers { result.append(contentsOf: span.end) }
            cursor = range.upperBound
        }
        if cursor < normalized.endIndex {
            result.append(contentsOf: normalized[cursor...])
        }
        return result
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        let messages = LFM3OmniMessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))
        var promptTokens = try tokenizer.applyChatTemplate(
            messages: messages,
            tools: input.tools,
            additionalContext: input.additionalContext)

        if input.images.isEmpty, input.videos.isEmpty, input.audios.isEmpty {
            return LMInput(tokens: MLXArray(promptTokens).expandedDimensions(axis: 0))
        }

        let span = resolvedSpanTokens()

        var processedImage: LMInput.ProcessedImage?
        if !input.images.isEmpty {
            let imageFrames = try input.images.map {
                try visionProcessor.preprocess(images: [$0.asCIImage()], processing: input.processing)
            }
            let pixels = concatenated(imageFrames.map(\.0), axis: 0)
            let frames = imageFrames.map(\.1)
            processedImage = .init(pixels: pixels, frames: frames)
            let mergeLen =
                config.visionConfiguration.mergeSize * config.visionConfiguration.mergeSize
            let counts = frames.map { $0.product / mergeLen }
            promptTokens = try expandPlaceholders(
                in: promptTokens,
                placeholderToken: config.imageToken,
                counts: counts,
                wrapWithMarkers: config.visionMarkers,
                span: span,
                label: "images")
        }

        var processedVideo: LMInput.ProcessedVideo?
        if !input.videos.isEmpty {
            let (videoPixels, videoTHWs, videoTimestamps) = try await visionProcessor
                .preprocessVideos(input.videos, processing: input.processing)
            processedVideo = .init(pixels: videoPixels, frames: videoTHWs)
            promptTokens = try expandVideoPlaceholders(
                in: promptTokens,
                frames: videoTHWs,
                timestamps: videoTimestamps,
                span: span)
        }

        var processedAudio: LMInput.ProcessedAudio?
        if !input.audios.isEmpty {
            var audioProcessing = UserInput.AudioProcessing()
            audioProcessing.sampleRate = Double(config.featureExtractor.samplingRate)
            audioProcessing.channels = 1

            var waveforms: [MLXArray] = []
            waveforms.reserveCapacity(input.audios.count)
            for audio in input.audios {
                waveforms.append(try await audio.asMLXArray(processing: audioProcessing))
            }

            let extracted = try config.featureExtractor.extract(waveforms: waveforms)
            processedAudio = .init(features: extracted.features, mask: extracted.attentionMask)
            promptTokens = try expandPlaceholders(
                in: promptTokens,
                placeholderToken: config.audioToken,
                counts: extracted.encoderTokenCounts,
                wrapWithMarkers: config.audioMarkers,
                span: span,
                label: "audio clips")
        }

        let promptArray = MLXArray(promptTokens).expandedDimensions(axis: 0)
        let mask = ones(like: promptArray).asType(.int8)
        return LMInput(
            text: .init(tokens: promptArray, mask: mask),
            image: processedImage,
            video: processedVideo,
            audio: processedAudio)
    }
}

public struct LFM3OmniProcessorLoadingResolver: VLMProcessorLoadingResolver {
    public init() {}

    public func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration? {
        guard context.modelType == "lfm3_omni" || context.modelType == "lfm3-omni" else {
            return nil
        }
        let modelConfig = try JSONDecoder.json5().decode(
            LFM3OmniConfiguration.self, from: context.configurationData)
        let processorConfig = LFM3OmniProcessorConfiguration(
            visionConfiguration: LFM3VLProcessorConfiguration(
                visionConfiguration: modelConfig.visionConfiguration),
            featureExtractor: LFM3AudioFeatureExtractor(
                featureSize: modelConfig.audioEncoderConfiguration.numMelBins))
        return VLMProcessorConfiguration(
            data: try JSONEncoder().encode(processorConfig),
            processorType: "Lfm3OmniProcessor")
    }
}
