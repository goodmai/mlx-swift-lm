//
//  LFM3VL.swift
//  mlx-swift-lm
//

// LiquidAI LFM3-VL (`model_type: lfm3_vl`): hybrid conv + axial-RoPE bidirectional GQA
// vision tower (`lfm3_vl_vision`), LayerNorm + GELU 2-layer spatial-merge projector, and
// the LFM3 hybrid language backbone (conv + full + sliding-window attention).

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

public struct LFM3VLConfiguration: Codable, Sendable {

    public struct TextConfiguration: Codable, Sendable {
        public let modelType: String
        public let vocabularySize: Int
        public let hiddenSize: Int
        public let intermediateSize: Int
        public let hiddenLayers: Int
        public let attentionHeads: Int
        public let kvHeads: Int
        public let headDim: Int
        public let normEps: Float
        public let convBias: Bool
        public let convLCache: Int
        public let slidingWindow: Int
        public let useSandwichNorm: Bool
        public let tieWordEmbeddings: Bool
        public let layerTypes: [String]
        public let ropeParameters: [String: [String: StringOrNumber]]

        static let layerKinds: Set<String> = ["conv", "full_attention", "sliding_attention"]

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case vocabularySize = "vocab_size"
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case hiddenLayers = "num_hidden_layers"
            case attentionHeads = "num_attention_heads"
            case kvHeads = "num_key_value_heads"
            case headDim = "head_dim"
            case normEps = "norm_eps"
            case convBias = "conv_bias"
            case convLCache = "conv_L_cache"
            case slidingWindow = "sliding_window"
            case useSandwichNorm = "use_sandwich_norm"
            case tieWordEmbeddings = "tie_word_embeddings"
            case layerTypes = "layer_types"
            case ropeParameters = "rope_parameters"
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "lfm3"
            vocabularySize = try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 128_000
            hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
            intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
            hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
            attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
            kvHeads = try container.decodeIfPresent(Int.self, forKey: .kvHeads) ?? attentionHeads
            headDim =
                try container.decodeIfPresent(Int.self, forKey: .headDim)
                ?? (attentionHeads > 0 ? hiddenSize / attentionHeads : 0)
            normEps = try container.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-5
            convBias = try container.decodeIfPresent(Bool.self, forKey: .convBias) ?? false
            convLCache = try container.decodeIfPresent(Int.self, forKey: .convLCache) ?? 7
            slidingWindow = try container.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 256
            useSandwichNorm =
                try container.decodeIfPresent(Bool.self, forKey: .useSandwichNorm) ?? true
            tieWordEmbeddings =
                try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
            layerTypes = try container.decode([String].self, forKey: .layerTypes)
            ropeParameters =
                try container.decodeIfPresent(
                    [String: [String: StringOrNumber]].self, forKey: .ropeParameters)
                ?? [
                    "full_attention": [
                        "rope_type": .string("default"), "rope_theta": .float(1_000_000),
                        "partial_rotary_factor": .float(0.5),
                    ],
                    "sliding_attention": [
                        "rope_type": .string("default"), "rope_theta": .float(10_000),
                    ],
                ]
            try validate(codingPath: container.codingPath)
        }

        private func validate(codingPath: [any CodingKey]) throws {
            func refuse(_ message: String) -> DecodingError {
                .dataCorrupted(.init(codingPath: codingPath, debugDescription: "LFM3VL text: " + message))
            }
            guard hiddenSize > 0, attentionHeads > 0, kvHeads > 0, headDim > 0, convLCache > 0 else {
                throw refuse("model dimensions must be positive")
            }
            guard layerTypes.count == hiddenLayers else {
                throw refuse("layer_types has \(layerTypes.count) entries for \(hiddenLayers) layers")
            }
            if let unknown = layerTypes.first(where: { !Self.layerKinds.contains($0) }) {
                throw refuse("unknown layer type '\(unknown)'")
            }
            for (layerType, entry) in ropeParameters {
                guard case .string(let type) = entry["rope_type"] ?? .string("default") else { continue }
                guard type == "default" else {
                    throw refuse("\(layerType) rope_type '\(type)' is not supported")
                }
            }
        }

        func rope(for layerType: String) -> RoPELayer {
            let entry = ropeParameters[layerType] ?? [:]
            let base = entry["rope_theta"]?.asFloat() ?? 10_000
            let partial = entry["partial_rotary_factor"]?.asFloat() ?? 1
            guard partial < 1 else {
                return RoPE(dimensions: headDim, traditional: false, base: base)
            }
            return initializeRope(
                dims: headDim, base: base, traditional: false,
                scalingConfig: [
                    "rope_type": .string("proportional"), "partial_rotary_factor": .float(partial),
                ],
                maxPositionEmbeddings: nil)
        }
    }

    public struct VisionConfiguration: Codable, Sendable {
        public let modelType: String
        public let hiddenSize: Int
        public let intermediateSize: Int
        public let numHiddenLayers: Int
        public let numAttentionHeads: Int
        public let numKeyValueHeads: Int
        public let inChannels: Int
        public let patchSize: Int
        public let temporalPatchSize: Int
        public let spatialMergeSize: Int
        public let convKernelSize: Int
        public let normEps: Float
        public let layerTypes: [String]
        public let ropeParameters: [String: StringOrNumber]

        public var headDim: Int { hiddenSize / numAttentionHeads }
        public var ropeTheta: Float { ropeParameters["rope_theta"]?.asFloat() ?? 1_000_000 }

        static let layerKinds: Set<String> = ["conv", "full_attention"]

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case inChannels = "in_channels"
            case patchSize = "patch_size"
            case temporalPatchSize = "temporal_patch_size"
            case spatialMergeSize = "spatial_merge_size"
            case convKernelSize = "conv_kernel_size"
            case normEps = "norm_eps"
            case layerTypes = "layer_types"
            case ropeParameters = "rope_parameters"
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "lfm3_vl_vision"
            hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
            intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
            numHiddenLayers = try container.decode(Int.self, forKey: .numHiddenLayers)
            numAttentionHeads = try container.decode(Int.self, forKey: .numAttentionHeads)
            numKeyValueHeads =
                try container.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numAttentionHeads
            inChannels = try container.decodeIfPresent(Int.self, forKey: .inChannels) ?? 3
            patchSize = try container.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
            temporalPatchSize = try container.decodeIfPresent(Int.self, forKey: .temporalPatchSize) ?? 2
            spatialMergeSize = try container.decodeIfPresent(Int.self, forKey: .spatialMergeSize) ?? 2
            convKernelSize = try container.decodeIfPresent(Int.self, forKey: .convKernelSize) ?? 3
            normEps = try container.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-5
            layerTypes = try container.decode([String].self, forKey: .layerTypes)
            ropeParameters =
                try container.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeParameters)
                ?? ["rope_type": .string("axial"), "rope_theta": .float(1_000_000)]
            try validate(codingPath: container.codingPath)
        }

        private func validate(codingPath: [any CodingKey]) throws {
            func refuse(_ message: String) -> DecodingError {
                .dataCorrupted(.init(codingPath: codingPath, debugDescription: "LFM3VL vision: " + message))
            }
            guard hiddenSize > 0, intermediateSize > 0, numAttentionHeads > 0, numKeyValueHeads > 0 else {
                throw refuse("vision dimensions must be positive")
            }
            guard hiddenSize.isMultiple(of: numAttentionHeads),
                  numAttentionHeads.isMultiple(of: numKeyValueHeads),
                  (hiddenSize / numAttentionHeads).isMultiple(of: 4)
            else {
                throw refuse("hidden_size must be divisible by num_attention_heads with head_dim divisible by 4")
            }
            guard inChannels > 0, patchSize > 0, temporalPatchSize > 0, spatialMergeSize > 0,
                  convKernelSize > 0, convKernelSize % 2 == 1
            else {
                throw refuse("patch/merge sizes must be positive and conv_kernel_size must be odd")
            }
            guard layerTypes.count == numHiddenLayers else {
                throw refuse("layer_types has \(layerTypes.count) entries for \(numHiddenLayers) layers")
            }
            if let unknown = layerTypes.first(where: { !Self.layerKinds.contains($0) }) {
                throw refuse("unknown vision layer type '\(unknown)'")
            }
            if case .string(let ropeType) = ropeParameters["rope_type"] ?? .string("axial"),
               ropeType != "axial"
            {
                throw refuse("vision rope_type '\(ropeType)' is not supported (expected 'axial')")
            }
        }
    }

    public let modelType: String
    public let textConfiguration: TextConfiguration
    public let visionConfiguration: VisionConfiguration
    public let downsampleFactor: Int
    public let imageTokenId: Int
    public let videoTokenId: Int
    public let visionStartTokenId: Int
    public let visionEndTokenId: Int
    public let projectorHiddenSize: Int
    public let projectorHiddenAct: String
    public let projectorBias: Bool
    public let projectorLayerNormEps: Float
    public let tieWordEmbeddings: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfiguration = "text_config"
        case visionConfiguration = "vision_config"
        case downsampleFactor = "downsample_factor"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case visionStartTokenId = "vision_start_token_id"
        case visionEndTokenId = "vision_end_token_id"
        case projectorHiddenSize = "projector_hidden_size"
        case projectorHiddenAct = "projector_hidden_act"
        case projectorBias = "projector_bias"
        case projectorLayerNormEps = "projector_layer_norm_eps"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "lfm3_vl"
        textConfiguration = try container.decode(TextConfiguration.self, forKey: .textConfiguration)
        visionConfiguration = try container.decode(VisionConfiguration.self, forKey: .visionConfiguration)
        downsampleFactor =
            try container.decodeIfPresent(Int.self, forKey: .downsampleFactor)
            ?? visionConfiguration.spatialMergeSize
        imageTokenId = try container.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 125_030
        videoTokenId = try container.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 125_029
        visionStartTokenId = try container.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 125_009
        visionEndTokenId = try container.decodeIfPresent(Int.self, forKey: .visionEndTokenId) ?? 125_010
        projectorHiddenSize =
            try container.decodeIfPresent(Int.self, forKey: .projectorHiddenSize) ?? 4096
        projectorHiddenAct =
            try container.decodeIfPresent(String.self, forKey: .projectorHiddenAct) ?? "gelu"
        projectorBias = try container.decodeIfPresent(Bool.self, forKey: .projectorBias) ?? true
        projectorLayerNormEps =
            try container.decodeIfPresent(Float.self, forKey: .projectorLayerNormEps) ?? 1e-6
        tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings)
            ?? textConfiguration.tieWordEmbeddings
        guard downsampleFactor > 0, projectorHiddenSize > 0 else {
            throw DecodingError.dataCorrupted(
                .init(codingPath: container.codingPath, debugDescription: "LFM3VL: downsample_factor and projector_hidden_size must be positive"))
        }
    }
}

// MARK: - Vision Tower

enum LFM3Vision {

    struct AxialRotaryEmbedding {
        let headDim: Int
        let theta: Float
        let invFreq: MLXArray

        init(config: LFM3VLConfiguration.VisionConfiguration) {
            self.headDim = config.headDim
            self.theta = config.ropeTheta
            let spatialDim = config.headDim / 2
            let exponent = MLXArray(stride(from: 0, to: spatialDim, by: 2)).asType(.float32) / Float(spatialDim)
            self.invFreq = 1.0 / pow(theta, exponent)
        }

        func callAsFunction(frames: [THW], mergeSize: Int) -> (cos: MLXArray, sin: MLXArray) {
            var hParts: [MLXArray] = []
            var wParts: [MLXArray] = []
            hParts.reserveCapacity(frames.count)
            wParts.reserveCapacity(frames.count)

            for frame in frames {
                let h = frame.h
                let w = frame.w
                let hGrid = broadcast(MLXArray(0 ..< h).reshaped(h, 1), to: [h, w])
                    .reshaped(h / mergeSize, mergeSize, w / mergeSize, mergeSize)
                    .transposed(0, 2, 1, 3)
                    .reshaped(-1)
                let wGrid = broadcast(MLXArray(0 ..< w).reshaped(1, w), to: [h, w])
                    .reshaped(h / mergeSize, mergeSize, w / mergeSize, mergeSize)
                    .transposed(0, 2, 1, 3)
                    .reshaped(-1)
                if frame.t > 1 {
                    hParts.append(tiled(hGrid, repetitions: [frame.t]))
                    wParts.append(tiled(wGrid, repetitions: [frame.t]))
                } else {
                    hParts.append(hGrid)
                    wParts.append(wGrid)
                }
            }

            let hPos = concatenated(hParts, axis: 0).asType(.float32)
            let wPos = concatenated(wParts, axis: 0).asType(.float32)
            let hFreqs = outer(hPos, invFreq)
            let wFreqs = outer(wPos, invFreq)
            let hw = concatenated([hFreqs, wFreqs], axis: -1)
            let angles = concatenated([hw, hw], axis: -1)
            return (
                cos: MLX.cos(angles).expandedDimensions(axis: -2),
                sin: MLX.sin(angles).expandedDimensions(axis: -2)
            )
        }
    }

    static func applyAxialRoPE(
        _ q: MLXArray, _ k: MLXArray, cos: MLXArray, sin: MLXArray
    ) -> (MLXArray, MLXArray) {
        let qDtype = q.dtype
        let kDtype = k.dtype
        let qf = q.asType(.float32)
        let kf = k.asType(.float32)
        let qEmbed = (qf * cos) + (QwenVL.rotateHalf(qf) * sin)
        let kEmbed = (kf * cos) + (QwenVL.rotateHalf(kf) * sin)
        return (qEmbed.asType(qDtype), kEmbed.asType(kDtype))
    }

    class Attention: Module {
        let numHeads: Int
        let numKVHeads: Int
        let headDim: Int
        let scale: Float

        @ModuleInfo(key: "q_proj") var qProj: Linear
        @ModuleInfo(key: "k_proj") var kProj: Linear
        @ModuleInfo(key: "v_proj") var vProj: Linear
        @ModuleInfo(key: "out_proj") var outProj: Linear
        @ModuleInfo(key: "q_layernorm") var qLayernorm: RMSNorm
        @ModuleInfo(key: "k_layernorm") var kLayernorm: RMSNorm

        init(_ config: LFM3VLConfiguration.VisionConfiguration) {
            self.numHeads = config.numAttentionHeads
            self.numKVHeads = config.numKeyValueHeads
            self.headDim = config.headDim
            self.scale = pow(Float(headDim), -0.5)

            let dim = config.hiddenSize
            _qProj.wrappedValue = Linear(dim, numHeads * headDim, bias: false)
            _kProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
            _vProj.wrappedValue = Linear(dim, numKVHeads * headDim, bias: false)
            _outProj.wrappedValue = Linear(numHeads * headDim, dim, bias: false)
            _qLayernorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.normEps)
            _kLayernorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.normEps)
        }

        func callAsFunction(
            _ x: MLXArray,
            frameShapes: [(Int, Int)],
            positionEmbeddings: (cos: MLXArray, sin: MLXArray)
        ) -> MLXArray {
            let seqLen = x.dim(0)
            var q = qLayernorm(qProj(x).reshaped(seqLen, numHeads, headDim))
            var k = kLayernorm(kProj(x).reshaped(seqLen, numKVHeads, headDim))
            let v = vProj(x).reshaped(seqLen, numKVHeads, headDim)

            (q, k) = applyAxialRoPE(q, k, cos: positionEmbeddings.cos, sin: positionEmbeddings.sin)

            let lengths = frameShapes.map { $0.0 * $0.1 }
            let attnOutput: MLXArray
            if let first = lengths.first, lengths.allSatisfy({ $0 == first }) {
                let batch = lengths.count
                let qb = q.reshaped(batch, first, numHeads, headDim).transposed(0, 2, 1, 3)
                let kb = k.reshaped(batch, first, numKVHeads, headDim).transposed(0, 2, 1, 3)
                let vb = v.reshaped(batch, first, numKVHeads, headDim).transposed(0, 2, 1, 3)
                attnOutput = MLXFast.scaledDotProductAttention(
                    queries: qb, keys: kb, values: vb, scale: scale, mask: .none
                )
                .transposed(0, 2, 1, 3)
                .reshaped(seqLen, numHeads * headDim)
            } else {
                var outputs: [MLXArray] = []
                outputs.reserveCapacity(lengths.count)
                var offset = 0
                for len in lengths {
                    let end = offset + len
                    let qf = q[offset ..< end].expandedDimensions(axis: 0).transposed(0, 2, 1, 3)
                    let kf = k[offset ..< end].expandedDimensions(axis: 0).transposed(0, 2, 1, 3)
                    let vf = v[offset ..< end].expandedDimensions(axis: 0).transposed(0, 2, 1, 3)
                    let out = MLXFast.scaledDotProductAttention(
                        queries: qf, keys: kf, values: vf, scale: scale, mask: .none
                    )
                    .transposed(0, 2, 1, 3)
                    .reshaped(len, numHeads * headDim)
                    outputs.append(out)
                    offset = end
                }
                attnOutput = concatenated(outputs, axis: 0)
            }
            return outProj(attnOutput)
        }
    }

    class VisionConv2d: Module {
        let spatialMergeSize: Int
        let hiddenSize: Int

        @ModuleInfo(key: "in_proj") var inProj: Linear
        @ModuleInfo(key: "spatial_conv") var spatialConv: Conv2d
        @ModuleInfo(key: "out_proj") var outProj: Linear

        init(_ config: LFM3VLConfiguration.VisionConfiguration) {
            self.spatialMergeSize = config.spatialMergeSize
            self.hiddenSize = config.hiddenSize
            _inProj.wrappedValue = Linear(config.hiddenSize, 3 * config.hiddenSize, bias: false)
            _spatialConv.wrappedValue = Conv2d(
                inputChannels: config.hiddenSize,
                outputChannels: config.hiddenSize,
                kernelSize: IntOrPair(config.convKernelSize),
                padding: IntOrPair(config.convKernelSize / 2),
                groups: config.hiddenSize,
                bias: false
            )
            _outProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
        }

        func callAsFunction(_ x: MLXArray, frameShapes: [(Int, Int)]) -> MLXArray {
            let parts = inProj(x).split(parts: 3, axis: -1)
            let gated = parts[0] * parts[2]
            let merge = spatialMergeSize
            let convOutput: MLXArray

            if let first = frameShapes.first,
               frameShapes.allSatisfy({ $0.0 == first.0 && $0.1 == first.1 })
            {
                let (h, w) = first
                let count = frameShapes.count
                let grid = gated
                    .reshaped(count, h / merge, w / merge, merge, merge, hiddenSize)
                    .transposed(0, 1, 3, 2, 4, 5)
                    .reshaped(count, h, w, hiddenSize)
                convOutput = spatialConv(grid)
                    .reshaped(count, h / merge, merge, w / merge, merge, hiddenSize)
                    .transposed(0, 1, 3, 2, 4, 5)
                    .reshaped(gated.dim(0), hiddenSize)
            } else {
                var outputs: [MLXArray] = []
                outputs.reserveCapacity(frameShapes.count)
                var offset = 0
                for (h, w) in frameShapes {
                    let len = h * w
                    let slice = gated[offset ..< (offset + len)]
                    let grid = slice
                        .reshaped(1, h / merge, w / merge, merge, merge, hiddenSize)
                        .transposed(0, 1, 3, 2, 4, 5)
                        .reshaped(1, h, w, hiddenSize)
                    let out = spatialConv(grid)
                        .reshaped(1, h / merge, merge, w / merge, merge, hiddenSize)
                        .transposed(0, 1, 3, 2, 4, 5)
                        .reshaped(len, hiddenSize)
                    outputs.append(out)
                    offset += len
                }
                convOutput = concatenated(outputs, axis: 0)
            }
            return outProj(parts[1] * convOutput)
        }
    }

    class MLP: Module, UnaryLayer {
        @ModuleInfo(key: "w1") var w1: Linear
        @ModuleInfo(key: "w2") var w2: Linear
        @ModuleInfo(key: "w3") var w3: Linear

        init(_ config: LFM3VLConfiguration.VisionConfiguration) {
            _w1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
            _w2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
            _w3.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            w2(silu(w1(x)) * w3(x))
        }
    }

    class VisionLayer: Module {
        let isAttentionLayer: Bool

        @ModuleInfo(key: "self_attn") var selfAttn: Attention?
        @ModuleInfo(key: "conv") var conv: VisionConv2d?
        @ModuleInfo(key: "feed_forward") var feedForward: MLP
        @ModuleInfo(key: "operator_norm") var operatorNorm: RMSNorm
        @ModuleInfo(key: "ffn_norm") var ffnNorm: RMSNorm

        init(_ config: LFM3VLConfiguration.VisionConfiguration, layerType: String) {
            self.isAttentionLayer = layerType == "full_attention"
            if isAttentionLayer {
                _selfAttn.wrappedValue = Attention(config)
            } else {
                _conv.wrappedValue = VisionConv2d(config)
            }
            _feedForward.wrappedValue = MLP(config)
            _operatorNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
            _ffnNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
        }

        func callAsFunction(
            _ x: MLXArray,
            frameShapes: [(Int, Int)],
            positionEmbeddings: (cos: MLXArray, sin: MLXArray)
        ) -> MLXArray {
            let opOut: MLXArray
            if let selfAttn {
                opOut = selfAttn(operatorNorm(x), frameShapes: frameShapes, positionEmbeddings: positionEmbeddings)
            } else {
                opOut = conv!(operatorNorm(x), frameShapes: frameShapes)
            }
            let h = x + opOut
            return h + feedForward(ffnNorm(h))
        }
    }

    class VisionModel: Module {
        let config: LFM3VLConfiguration.VisionConfiguration
        let rotaryPosEmb: AxialRotaryEmbedding

        @ModuleInfo(key: "patchifier") var patchifier: Linear
        @ModuleInfo(key: "embedding_norm") var embeddingNorm: RMSNorm
        let layers: [VisionLayer]

        init(_ config: LFM3VLConfiguration.VisionConfiguration) {
            self.config = config
            self.rotaryPosEmb = AxialRotaryEmbedding(config: config)
            let patchDim = config.inChannels * config.temporalPatchSize * config.patchSize * config.patchSize
            _patchifier.wrappedValue = Linear(patchDim, config.hiddenSize, bias: false)
            _embeddingNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.normEps)
            self.layers = config.layerTypes.map { VisionLayer(config, layerType: $0) }
        }

        func callAsFunction(_ pixelValues: MLXArray, frames: [THW]) -> MLXArray {
            let frameShapes: [(Int, Int)] = frames.flatMap { frame in
                Array(repeating: (frame.h, frame.w), count: frame.t)
            }
            var h = embeddingNorm(patchifier(pixelValues.asType(patchifier.weight.dtype)))
            let posEmb = rotaryPosEmb(frames: frames, mergeSize: config.spatialMergeSize)
            for layer in layers {
                h = layer(h, frameShapes: frameShapes, positionEmbeddings: posEmb)
            }
            return h
        }
    }
}

// MARK: - Multimodal Projector

class LFM3VLMultiModalProjector: Module {
    let inFeatures: Int
    let hiddenAct: String

    @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(
        visionHiddenSize: Int,
        downsampleFactor: Int,
        projectorHiddenSize: Int,
        projectorHiddenAct: String,
        projectorBias: Bool,
        projectorLayerNormEps: Float,
        textHiddenSize: Int
    ) {
        self.inFeatures = visionHiddenSize * downsampleFactor * downsampleFactor
        self.hiddenAct = projectorHiddenAct
        _layerNorm.wrappedValue = LayerNorm(dimensions: visionHiddenSize, eps: projectorLayerNormEps)
        _linear1.wrappedValue = Linear(inFeatures, projectorHiddenSize, bias: projectorBias)
        _linear2.wrappedValue = Linear(projectorHiddenSize, textHiddenSize, bias: projectorBias)
    }

    convenience init(_ config: LFM3VLConfiguration) {
        self.init(
            visionHiddenSize: config.visionConfiguration.hiddenSize,
            downsampleFactor: config.downsampleFactor,
            projectorHiddenSize: config.projectorHiddenSize,
            projectorHiddenAct: config.projectorHiddenAct,
            projectorBias: config.projectorBias,
            projectorLayerNormEps: config.projectorLayerNormEps,
            textHiddenSize: config.textConfiguration.hiddenSize)
    }

    func callAsFunction(_ imageFeatures: MLXArray) -> MLXArray {
        var h = layerNorm(imageFeatures).reshaped(-1, inFeatures)
        h = linear1(h)
        switch hiddenAct {
        case "gelu_pytorch_tanh", "gelu_new", "gelu_fast":
            h = geluApproximate(h)
        case "silu":
            h = silu(h)
        default:
            h = gelu(h)
        }
        return linear2(h)
    }
}

// MARK: - Language Backbone

enum LFM3Language {

    class Attention: Module {
        let heads: Int
        let kvHeads: Int
        let scale: Float
        let rope: RoPELayer

        @ModuleInfo(key: "q_proj") var qProj: Linear
        @ModuleInfo(key: "k_proj") var kProj: Linear
        @ModuleInfo(key: "v_proj") var vProj: Linear
        @ModuleInfo(key: "o_proj") var oProj: Linear
        @ModuleInfo(key: "gate_proj") var gateProj: Linear
        @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
        @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

        init(_ args: LFM3VLConfiguration.TextConfiguration, layerType: String) {
            heads = args.attentionHeads
            kvHeads = args.kvHeads
            scale = pow(Float(args.headDim), -0.5)
            rope = args.rope(for: layerType)

            let dim = args.hiddenSize
            _qProj.wrappedValue = Linear(dim, heads * args.headDim, bias: false)
            _kProj.wrappedValue = Linear(dim, kvHeads * args.headDim, bias: false)
            _vProj.wrappedValue = Linear(dim, kvHeads * args.headDim, bias: false)
            _oProj.wrappedValue = Linear(heads * args.headDim, dim, bias: false)
            _gateProj.wrappedValue = Linear(dim, heads, bias: false)
            _qNorm.wrappedValue = RMSNorm(dimensions: args.headDim, eps: args.normEps)
            _kNorm.wrappedValue = RMSNorm(dimensions: args.headDim, eps: args.normEps)
        }

        func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
            probe: (any ForwardProbe)?, layer: Int
        ) -> MLXArray {
            let (B, L) = (x.dim(0), x.dim(1))

            var queries = qNorm(qProj(x).reshaped(B, L, heads, -1)).transposed(0, 2, 1, 3)
            var keys = kNorm(kProj(x).reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
            let values = vProj(x).reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

            let offset = cache?.ropeOffset
            queries = applyRotaryPosition(rope, to: queries, offset: offset)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)

            let output = attentionWithCacheUpdate(
                queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: mask,
                probe: probe, layer: layer
            )
            .transposed(0, 2, 1, 3)

            let gate = sigmoid(gateProj(x))[.ellipsis, .newAxis]
            return oProj((output * gate).reshaped(B, L, -1))
        }
    }

    class ShortConv: Module {
        let hiddenSize: Int
        let lCache: Int

        @ModuleInfo(key: "conv") var conv: Conv1d
        @ModuleInfo(key: "in_proj") var inProj: Linear
        @ModuleInfo(key: "out_proj") var outProj: Linear

        init(_ args: LFM3VLConfiguration.TextConfiguration) {
            hiddenSize = args.hiddenSize
            lCache = args.convLCache
            _conv.wrappedValue = Conv1d(
                inputChannels: args.hiddenSize, outputChannels: args.hiddenSize,
                kernelSize: args.convLCache, groups: args.hiddenSize, bias: args.convBias)
            _inProj.wrappedValue = Linear(args.hiddenSize, 3 * args.hiddenSize, bias: args.convBias)
            _outProj.wrappedValue = Linear(args.hiddenSize, args.hiddenSize, bias: args.convBias)
        }

        func callAsFunction(_ x: MLXArray, cache: MambaCache?) -> MLXArray {
            let parts = inProj(x).split(parts: 3, axis: -1)
            let bx = parts[0] * parts[2]

            let state =
                cache?[0] ?? MLXArray.zeros([bx.dim(0), lCache - 1, hiddenSize], dtype: bx.dtype)
            let window = concatenated([state, bx], axis: -2)
            if let cache {
                cache[0] = contiguous(window[0..., (window.dim(1) - (lCache - 1))..., 0...])
                cache.advance(x.dim(1))
            }
            return outProj(parts[1] * conv(window))
        }
    }

    class MLP: Module, UnaryLayer {
        @ModuleInfo(key: "w1") var w1: Linear
        @ModuleInfo(key: "w2") var w2: Linear
        @ModuleInfo(key: "w3") var w3: Linear

        init(dim: Int, hiddenDim: Int) {
            _w1.wrappedValue = Linear(dim, hiddenDim, bias: false)
            _w2.wrappedValue = Linear(hiddenDim, dim, bias: false)
            _w3.wrappedValue = Linear(dim, hiddenDim, bias: false)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            w2(silu(w1(x)) * w3(x))
        }
    }

    class DecoderLayer: Module {
        let layerType: String

        @ModuleInfo(key: "self_attn") var attention: Attention?
        @ModuleInfo(key: "conv") var conv: ShortConv?
        @ModuleInfo(key: "feed_forward") var feedForward: MLP
        @ModuleInfo(key: "operator_norm") var operatorNorm: RMSNorm
        @ModuleInfo(key: "ffn_norm") var ffnNorm: RMSNorm
        @ModuleInfo(key: "post_operator_norm") var postOperatorNorm: RMSNorm?
        @ModuleInfo(key: "post_ffn_norm") var postFFNNorm: RMSNorm?

        init(_ args: LFM3VLConfiguration.TextConfiguration, layerType: String) {
            self.layerType = layerType
            if layerType == "conv" {
                _conv.wrappedValue = ShortConv(args)
            } else {
                _attention.wrappedValue = Attention(args, layerType: layerType)
            }
            _feedForward.wrappedValue = MLP(dim: args.hiddenSize, hiddenDim: args.intermediateSize)
            _operatorNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
            _ffnNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
            if args.useSandwichNorm {
                _postOperatorNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
                _postFFNNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
            }
        }

        func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
            probe: (any ForwardProbe)?, layer: Int
        ) -> MLXArray {
            var r: MLXArray
            if let conv {
                r = conv(operatorNorm(x), cache: cache as? MambaCache)
            } else {
                r = attention!(operatorNorm(x), mask: mask, cache: cache, probe: probe, layer: layer)
            }
            if let postOperatorNorm { r = postOperatorNorm(r) }
            let h = x + r
            var f = feedForward(ffnNorm(h))
            if let postFFNNorm { f = postFFNNorm(f) }
            return h + f
        }
    }

    class ModelInner: Module {
        let args: LFM3VLConfiguration.TextConfiguration
        let layers: [DecoderLayer]

        @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
        @ModuleInfo(key: "embedding_norm") var embeddingNorm: RMSNorm

        init(_ args: LFM3VLConfiguration.TextConfiguration) {
            self.args = args
            _embedTokens.wrappedValue = Embedding(
                embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
            layers = args.layerTypes.map { DecoderLayer(args, layerType: $0) }
            _embeddingNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.normEps)
        }

        func callAsFunction(
            _ inputs: MLXArray?, cache: [KVCache]?, inputsEmbeds: MLXArray? = nil
        ) -> MLXArray {
            var h = inputsEmbeds ?? embedTokens(inputs!)

            func firstCache(_ layerType: String) -> KVCache? {
                args.layerTypes.firstIndex(of: layerType).flatMap { cache?[$0] }
            }
            let fullMask = createAttentionMask(h: h, cache: firstCache("full_attention"))
            let slidingMask = createAttentionMask(
                h: h, cache: firstCache("sliding_attention"), windowSize: args.slidingWindow)

            let probe = currentForwardProbe
            for (i, layer) in layers.enumerated() {
                let mask = layer.layerType == "sliding_attention" ? slidingMask : fullMask
                h = layer(h, mask: mask, cache: cache?[i], probe: probe, layer: i)
                if let probe { h = probe.residual(layer: i, h) }
            }
            return embeddingNorm(h)
        }
    }

    class LanguageModel: Module {
        let args: LFM3VLConfiguration.TextConfiguration
        let kvHeads: [Int]

        @ModuleInfo(key: "model") var model: ModelInner
        @ModuleInfo(key: "lm_head") var lmHead: Linear?

        init(_ args: LFM3VLConfiguration.TextConfiguration, tieWordEmbeddings: Bool) {
            self.args = args
            self.kvHeads = args.layerTypes.map { $0 == "conv" ? 0 : args.kvHeads }
            _model.wrappedValue = ModelInner(args)
            if !tieWordEmbeddings {
                _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
            }
        }

        func callAsFunction(
            _ inputs: MLXArray?, cache: [KVCache]?, inputsEmbeds: MLXArray? = nil
        ) -> LMOutput {
            let out = model(inputs, cache: cache, inputsEmbeds: inputsEmbeds)
            let logits = lmHead?(out) ?? model.embedTokens.asLinear(out)
            return LMOutput(logits: logits)
        }
    }
}

// MARK: - Shared Multimodal Helpers

func lfm3ResolveVisionFrames(
    for pixels: MLXArray, frames: [THW]?, spatialMergeSize: Int, modelName: String = "LFM3VL"
) throws -> [THW] {
    if let frames, !frames.isEmpty {
        let expected = frames.reduce(0) { $0 + $1.product }
        guard expected == pixels.dim(0) else {
            throw VLMError.processing(
                "\(modelName) vision patch count (\(pixels.dim(0))) does not match grid_thw product (\(expected))")
        }
        for frame in frames {
            guard frame.t > 0, frame.h > 0, frame.w > 0,
                  frame.h.isMultiple(of: spatialMergeSize), frame.w.isMultiple(of: spatialMergeSize)
            else {
                throw VLMError.processing(
                    "\(modelName) grid_thw \(frame) must be positive with h and w divisible by merge_size \(spatialMergeSize)")
            }
        }
        return frames
    }
    let patches = pixels.dim(0)
    let side = Int(sqrt(Double(patches)))
    guard side > 0, side * side == patches, side.isMultiple(of: spatialMergeSize) else {
        throw VLMError.processing(
            "\(modelName) requires explicit THW frames for non-square patch count \(patches)")
    }
    return [THW(1, side, side)]
}

func lfm3ScatterFeatures(
    _ features: MLXArray, into embeds: MLXArray, ids: [Int], placeholderTokenId: Int, label: String
) throws -> MLXArray {
    var indices: [Int32] = []
    for (i, id) in ids.enumerated() where id == placeholderTokenId {
        indices.append(Int32(i))
    }
    guard indices.count == features.dim(0) else {
        throw VLMError.processing(
            "\(label) features and \(label.lowercased()) tokens do not match: tokens: \(indices.count), features: \(features.dim(0))")
    }
    guard !indices.isEmpty else { return embeds }
    let shape = embeds.shape
    let hidden = shape[shape.count - 1]
    let flatEmbeds = embeds.reshaped(-1, hidden)
    let flatFeatures = features.ndim == 2 ? features : features.reshaped(-1, hidden)
    flatEmbeds[MLXArray(indices)] = flatFeatures.asType(flatEmbeds.dtype)
    return flatEmbeds.reshaped(shape)
}

func lfm3PrefillEmbeddings(
    _ inputEmbeddings: MLXArray,
    languageModel: LFM3Language.LanguageModel,
    cache: [any KVCache],
    lengths: [Int]?,
    prefill: PrefillParameters
) throws -> PrepareResult {
    let result = try withPreparedCache(cache, lengths: lengths) {
        let total = inputEmbeddings.dim(1)
        let processed = try prefill.forEachChunk(total: total) { range in
            _ = languageModel(nil, cache: cache, inputsEmbeds: inputEmbeddings[0..., range, 0...])
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }

        let output = languageModel(
            nil, cache: cache, inputsEmbeds: inputEmbeddings[0..., processed..., 0...])
        prefill.progress?(total, total)
        return output
    }
    return .logits(result)
}

func lfm3MakeHybridCache(
    text: LFM3VLConfiguration.TextConfiguration, parameters: GenerateParameters?
) throws -> [KVCache] {
    try text.layerTypes.map { layerType in
        guard layerType != "conv" else { return MambaCache() }
        return try makeHybridAttentionKVCache(
            parameters: parameters,
            slidingWindow: text.slidingWindow,
            usesSlidingWindow: layerType == "sliding_attention")
    }
}

// MARK: - Model

public class LFM3VL: Module, VLMModel, KVCacheDimensionProvider, PreparedInputSplitting {

    @ModuleInfo(key: "vision_tower") private var visionTower: LFM3Vision.VisionModel
    @ModuleInfo(key: "multi_modal_projector") private var multiModalProjector: LFM3VLMultiModalProjector
    @ModuleInfo(key: "language_model") private var languageModel: LFM3Language.LanguageModel

    public let config: LFM3VLConfiguration
    public var vocabularySize: Int { config.textConfiguration.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }

    public var loraLayers: [Module] {
        languageModel.model.layers.map { $0 as Module }
    }

    public init(_ config: LFM3VLConfiguration) {
        self.config = config
        _visionTower.wrappedValue = LFM3Vision.VisionModel(config.visionConfiguration)
        _multiModalProjector.wrappedValue = LFM3VLMultiModalProjector(config)
        _languageModel.wrappedValue = LFM3Language.LanguageModel(
            config.textConfiguration, tieWordEmbeddings: config.tieWordEmbeddings)
    }

    func encodeVision(_ pixelValues: MLXArray, frames: [THW]) -> MLXArray {
        let hidden = visionTower(pixelValues, frames: frames)
        return multiModalProjector(hidden)
    }

    private func buildInputEmbeddings(
        inputIds: MLXArray,
        image: LMInput.ProcessedImage?,
        video: LMInput.ProcessedVideo?
    ) throws -> MLXArray {
        let batchedIds = inputIds.ndim == 1 ? inputIds.expandedDimensions(axis: 0) : inputIds
        var embeds = languageModel.model.embedTokens(batchedIds)
        if embeds.ndim == 2 { embeds = embeds.expandedDimensions(axis: 0) }
        guard image != nil || video != nil else { return embeds }

        let ids = batchedIds.flattened().asArray(Int.self)

        if let image {
            let frames = try lfm3ResolveVisionFrames(
                for: image.pixels, frames: image.frames,
                spatialMergeSize: config.visionConfiguration.spatialMergeSize)
            let features = encodeVision(image.pixels, frames: frames).asType(embeds.dtype)
            embeds = try lfm3ScatterFeatures(
                features, into: embeds, ids: ids, placeholderTokenId: config.imageTokenId, label: "Image")
        }

        if let video {
            let frames = try lfm3ResolveVisionFrames(
                for: video.pixels, frames: video.frames,
                spatialMergeSize: config.visionConfiguration.spatialMergeSize)
            let features = encodeVision(video.pixels, frames: frames).asType(embeds.dtype)
            embeds = try lfm3ScatterFeatures(
                features, into: embeds, ids: ids, placeholderTokenId: config.videoTokenId, label: "Video")
        }

        return embeds
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state _: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let inputEmbeddings = try buildInputEmbeddings(
            inputIds: input.text.tokens, image: input.image, video: input.video)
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

    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int) -> LMInput? {
        QwenVL.splitPreparedInput(
            input,
            droppingFirst: prefixTokenCount,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            mergeSize: config.downsampleFactor)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)

        for (rawKey, rawValue) in weights {
            var key = rawKey
            if key.hasPrefix("model.vision_tower.") {
                key = String(key.dropFirst("model.".count))
            } else if key.hasPrefix("model.multi_modal_projector.") {
                key = String(key.dropFirst("model.".count))
            } else if key.hasPrefix("model.language_model.") {
                key = "language_model.model." + key.dropFirst("model.language_model.".count)
            } else if key.hasPrefix("lm_head.") {
                key = "language_model." + key
            }

            if config.tieWordEmbeddings, key.hasPrefix("language_model.lm_head.") {
                continue
            }

            var value = rawValue
            if key.hasSuffix("conv.conv.weight"), value.ndim == 3, value.dim(2) > value.dim(1) {
                value = value.transposed(0, 2, 1)
            } else if key.hasSuffix("conv.spatial_conv.weight"),
                      value.ndim == 4, value.dim(1) == 1, value.dim(3) > 1
            {
                value = value.transposed(0, 2, 3, 1)
            }

            sanitized[key] = value
        }
        return sanitized
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try lfm3MakeHybridCache(text: config.textConfiguration, parameters: parameters)
    }
}

extension LFM3VL {
    public var toolCallFormat: ToolCallFormat? { .xmlFunction }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.qwen3 }
}

// MARK: - Processor

public struct LFM3VLProcessorConfiguration: Codable, Sendable {

    public struct SizeBudget: Codable, Sendable {
        public let minPixels: Int?
        public let maxPixels: Int?
        public let shortestEdge: Int?
        public let longestEdge: Int?

        enum CodingKeys: String, CodingKey {
            case minPixels = "min_pixels"
            case maxPixels = "max_pixels"
            case shortestEdge = "shortest_edge"
            case longestEdge = "longest_edge"
        }
    }

    public struct ImageProcessorConfig: Codable, Sendable {
        public let imageMean: [CGFloat]?
        public let imageStd: [CGFloat]?
        public let mergeSize: Int?
        public let patchSize: Int?
        public let temporalPatchSize: Int?
        public let minPixels: Int?
        public let maxPixels: Int?
        public let size: SizeBudget?

        enum CodingKeys: String, CodingKey {
            case imageMean = "image_mean"
            case imageStd = "image_std"
            case mergeSize = "merge_size"
            case patchSize = "patch_size"
            case temporalPatchSize = "temporal_patch_size"
            case minPixels = "min_pixels"
            case maxPixels = "max_pixels"
            case size = "size"
        }
    }

    public struct VideoProcessorConfig: Codable, Sendable {
        public let fps: Double?
        public let mergeSize: Int?
        public let patchSize: Int?
        public let temporalPatchSize: Int?
        public let minPixels: Int?
        public let maxPixels: Int?
        public let size: SizeBudget?

        enum CodingKeys: String, CodingKey {
            case fps = "fps"
            case mergeSize = "merge_size"
            case patchSize = "patch_size"
            case temporalPatchSize = "temporal_patch_size"
            case minPixels = "min_pixels"
            case maxPixels = "max_pixels"
            case size = "size"
        }
    }

    private let imageProcessor: ImageProcessorConfig?
    private let videoProcessor: VideoProcessorConfig?
    private let _imageMean: [CGFloat]?
    private let _imageStd: [CGFloat]?
    private let _mergeSize: Int?
    private let _patchSize: Int?
    private let _temporalPatchSize: Int?
    private let _minPixels: Int?
    private let _maxPixels: Int?
    private let _size: SizeBudget?

    public var imageMean: [CGFloat] { imageProcessor?.imageMean ?? _imageMean ?? [0.5, 0.5, 0.5] }
    public var imageStd: [CGFloat] { imageProcessor?.imageStd ?? _imageStd ?? [0.5, 0.5, 0.5] }
    public var mergeSize: Int { imageProcessor?.mergeSize ?? _mergeSize ?? 2 }
    public var patchSize: Int { imageProcessor?.patchSize ?? _patchSize ?? 16 }
    public var temporalPatchSize: Int { imageProcessor?.temporalPatchSize ?? _temporalPatchSize ?? 2 }

    public var minPixels: Int {
        imageProcessor?.minPixels ?? imageProcessor?.size?.minPixels ?? imageProcessor?.size?.shortestEdge
            ?? _minPixels ?? _size?.minPixels ?? _size?.shortestEdge ?? 65_536
    }

    public var maxPixels: Int {
        imageProcessor?.maxPixels ?? imageProcessor?.size?.maxPixels ?? imageProcessor?.size?.longestEdge
            ?? _maxPixels ?? _size?.maxPixels ?? _size?.longestEdge ?? 16_777_216
    }

    public var videoFPS: Double { videoProcessor?.fps ?? 2.0 }
    public var videoMergeSize: Int { videoProcessor?.mergeSize ?? mergeSize }
    public var videoPatchSize: Int { videoProcessor?.patchSize ?? patchSize }
    public var videoTemporalPatchSize: Int { videoProcessor?.temporalPatchSize ?? temporalPatchSize }

    public var videoMinPixels: Int {
        videoProcessor?.minPixels ?? videoProcessor?.size?.minPixels ?? videoProcessor?.size?.shortestEdge
            ?? 4_096
    }

    public var videoMaxPixels: Int {
        videoProcessor?.maxPixels ?? videoProcessor?.size?.maxPixels ?? videoProcessor?.size?.longestEdge
            ?? 25_165_824
    }

    public var imageMeanTuple: (CGFloat, CGFloat, CGFloat) { (imageMean[0], imageMean[1], imageMean[2]) }
    public var imageStdTuple: (CGFloat, CGFloat, CGFloat) { (imageStd[0], imageStd[1], imageStd[2]) }

    enum CodingKeys: String, CodingKey {
        case imageProcessor = "image_processor"
        case videoProcessor = "video_processor"
        case _imageMean = "image_mean"
        case _imageStd = "image_std"
        case _mergeSize = "merge_size"
        case _patchSize = "patch_size"
        case _temporalPatchSize = "temporal_patch_size"
        case _minPixels = "min_pixels"
        case _maxPixels = "max_pixels"
        case _size = "size"
    }

    public init(
        imageMean: [CGFloat] = [0.5, 0.5, 0.5],
        imageStd: [CGFloat] = [0.5, 0.5, 0.5],
        mergeSize: Int = 2,
        patchSize: Int = 16,
        temporalPatchSize: Int = 2,
        minPixels: Int = 65_536,
        maxPixels: Int = 16_777_216
    ) {
        self.imageProcessor = nil
        self.videoProcessor = nil
        self._imageMean = imageMean
        self._imageStd = imageStd
        self._mergeSize = mergeSize
        self._patchSize = patchSize
        self._temporalPatchSize = temporalPatchSize
        self._minPixels = minPixels
        self._maxPixels = maxPixels
        self._size = nil
    }

    init(visionConfiguration config: LFM3VLConfiguration.VisionConfiguration) {
        self.init(
            mergeSize: config.spatialMergeSize,
            patchSize: config.patchSize,
            temporalPatchSize: config.temporalPatchSize)
    }

    var asImageProcessorConfig: ImageProcessorConfig {
        ImageProcessorConfig(
            imageMean: imageMean,
            imageStd: imageStd,
            mergeSize: mergeSize,
            patchSize: patchSize,
            temporalPatchSize: temporalPatchSize,
            minPixels: minPixels,
            maxPixels: maxPixels,
            size: nil)
    }

    var asVideoProcessorConfig: VideoProcessorConfig {
        VideoProcessorConfig(
            fps: videoFPS,
            mergeSize: videoMergeSize,
            patchSize: videoPatchSize,
            temporalPatchSize: videoTemporalPatchSize,
            minPixels: videoMinPixels,
            maxPixels: videoMaxPixels,
            size: nil)
    }
}

public struct LFM3VLMessageGenerator: MessageGenerator {
    public init() {}

    public func generate(message: Chat.Message) -> MLXLMCommon.Message {
        var dictionary: MLXLMCommon.Message = [
            "role": message.role.rawValue,
            "content": contentParts(for: message, layout: .imagesThenVideosThenText),
        ]
        addToolMetadata(to: &dictionary, for: message)
        return dictionary
    }
}

public struct LFM3VLProcessor: UserInputProcessor {
    private let config: LFM3VLProcessorConfiguration
    private let tokenizer: any Tokenizer

    public init(_ config: LFM3VLProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    private static func defaultTokenBudgetPixels(factor: Int, ceiling: Int, tokens: Int = 1280) -> Int {
        let (sq, o1) = factor.multipliedReportingOverflow(by: factor)
        guard !o1 else { return ceiling }
        let (budget, o2) = sq.multipliedReportingOverflow(by: tokens)
        guard !o2 else { return ceiling }
        return min(ceiling, budget)
    }

    private func resolvedMaxPixels(
        processing: UserInput.Processing?, factor: Int, ceiling: Int
    ) -> Int {
        if let explicit = processing?.maxPixels { return explicit }
        if let softTokens = processing?.maxSoftTokens, softTokens > 0 {
            return Self.defaultTokenBudgetPixels(factor: factor, ceiling: ceiling, tokens: softTokens)
        }
        return Self.defaultTokenBudgetPixels(factor: factor, ceiling: ceiling)
    }

    public func preprocess(images: [CIImage], processing: UserInput.Processing?) throws -> (MLXArray, THW) {
        let processed = images.map { MediaProcessing.apply($0, processing: processing) }
        guard let first = processed.first else {
            throw VLMError.imageProcessingFailure("No image provided")
        }

        let extent = first.extent.size
        let factor = config.patchSize * config.mergeSize
        let maxPixels = resolvedMaxPixels(processing: processing, factor: factor, ceiling: config.maxPixels)
        let (resizedH, resizedW) = try QwenVL.targetSize(
            height: Int(extent.height),
            width: Int(extent.width),
            factor: factor,
            minPixels: processing?.minPixels ?? config.minPixels,
            maxPixels: maxPixels)

        let targetSize = CGSize(width: resizedW, height: resizedH)
        let normalized = processed
            .map { MediaProcessing.resampleBicubic(MediaProcessing.inSRGBToneCurveSpace($0), to: targetSize) }
            .map { MediaProcessing.normalize($0, mean: config.imageMeanTuple, std: config.imageStdTuple) }
            .map { MediaProcessing.asMLXArray($0) }

        return try QwenVL.patchify(
            images: normalized,
            mergeSize: config.mergeSize,
            patchSize: config.patchSize,
            temporalPatchSize: config.temporalPatchSize)
    }

    private func tokenIds(for specialToken: String) -> [Int] {
        if let id = tokenizer.convertTokenToId(specialToken) { return [id] }
        return tokenizer.encode(text: specialToken, addSpecialTokens: false)
    }

    private func replaceImagePlaceholders(in promptTokens: [Int], frames: [THW]) throws -> [Int] {
        let start = tokenIds(for: "<|vision_start|>")
        let media = tokenIds(for: "<|image|>")
        let end = tokenIds(for: "<|vision_end|>")
        let pattern = start + media + end
        let ranges = promptTokens.ranges(of: pattern)
        guard ranges.count == frames.count else {
            throw VLMError.processing(
                "Number of <|image|> placeholders (\(ranges.count)) does not match number of images (\(frames.count))")
        }
        let mergeLen = config.mergeSize * config.mergeSize
        var result: [Int] = []
        var cursor = promptTokens.startIndex
        for (range, frame) in zip(ranges, frames) {
            result.append(contentsOf: promptTokens[cursor ..< range.lowerBound])
            let count = frame.product / mergeLen
            result.append(contentsOf: start)
            for _ in 0 ..< count { result.append(contentsOf: media) }
            result.append(contentsOf: end)
            cursor = range.upperBound
        }
        if cursor < promptTokens.endIndex {
            result.append(contentsOf: promptTokens[cursor...])
        }
        return result
    }

    private func replaceVideoPlaceholders(
        in promptTokens: [Int], frames: [THW], timestamps: [[Double]]
    ) throws -> [Int] {
        let start = tokenIds(for: "<|vision_start|>")
        let media = tokenIds(for: "<|video|>")
        let end = tokenIds(for: "<|vision_end|>")
        let pattern = start + media + end
        let ranges = promptTokens.ranges(of: pattern)
        guard ranges.count == frames.count else {
            throw VLMError.processing(
                "Number of <|video|> placeholders (\(ranges.count)) does not match number of videos (\(frames.count))")
        }
        let mergeLen = config.videoMergeSize * config.videoMergeSize
        var result: [Int] = []
        var cursor = promptTokens.startIndex
        for ((range, frame), times) in zip(zip(ranges, frames), timestamps) {
            result.append(contentsOf: promptTokens[cursor ..< range.lowerBound])
            let frameTokens = (frame.h * frame.w) / mergeLen
            for t in 0 ..< frame.t {
                let sec = t < times.count ? times[t] : Double(t) / max(config.videoFPS, 1e-3)
                let label = String(format: "<%.1f seconds>", sec)
                result.append(contentsOf: tokenizer.encode(text: label, addSpecialTokens: false))
                result.append(contentsOf: start)
                for _ in 0 ..< frameTokens { result.append(contentsOf: media) }
                result.append(contentsOf: end)
            }
            cursor = range.upperBound
        }
        if cursor < promptTokens.endIndex {
            result.append(contentsOf: promptTokens[cursor...])
        }
        return result
    }

    func preprocessVideos(
        _ videos: [UserInput.Video], processing: UserInput.Processing
    ) async throws -> (pixels: MLXArray, frames: [THW], timestamps: [[Double]]) {
        let factor = config.videoPatchSize * config.videoMergeSize
        let maxPixels = resolvedMaxPixels(
            processing: processing, factor: factor, ceiling: config.videoMaxPixels)
        var videoPatches: [MLXArray] = []
        var videoTHWs: [THW] = []
        var videoTimestamps: [[Double]] = []

        for video in videos {
            var resizedSize: CGSize = .zero
            let sequence = try await MediaProcessing.asProcessedSequence(
                video,
                processing: processing.video,
                targetFPS: { _ in config.videoFPS }
            ) { frame in
                let applied = MediaProcessing.apply(
                    try frame.image.asCIImage(), processing: processing)
                if resizedSize == .zero {
                    let size = applied.extent.size
                    let (h, w) = try QwenVL.targetSize(
                        height: Int(size.height),
                        width: Int(size.width),
                        factor: factor,
                        minPixels: processing.minPixels ?? config.videoMinPixels,
                        maxPixels: maxPixels)
                    resizedSize = CGSize(width: w, height: h)
                }
                let resampled = MediaProcessing.resampleBicubic(
                    MediaProcessing.inSRGBToneCurveSpace(applied), to: resizedSize)
                let normalized = MediaProcessing.normalize(
                    resampled, mean: config.imageMeanTuple, std: config.imageStdTuple)
                return VideoFrame(image: .ciImage(normalized), timeStamp: frame.timeStamp)
            }
            let (patches, thw) = try QwenVL.patchify(
                images: sequence.frames,
                mergeSize: config.videoMergeSize,
                patchSize: config.videoPatchSize,
                temporalPatchSize: config.videoTemporalPatchSize)
            videoPatches.append(patches)
            videoTHWs.append(thw)
            let step = Double(config.videoTemporalPatchSize) / max(config.videoFPS, 1e-3)
            videoTimestamps.append((0 ..< thw.t).map { (Double($0) + 0.5) * step })
        }

        return (concatenated(videoPatches, axis: 0), videoTHWs, videoTimestamps)
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        let messages = LFM3VLMessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))
        var promptTokens = try tokenizer.applyChatTemplate(
            messages: messages,
            tools: input.tools,
            additionalContext: input.additionalContext)

        if input.images.isEmpty, input.videos.isEmpty {
            return LMInput(tokens: MLXArray(promptTokens).expandedDimensions(axis: 0))
        }

        var processedImage: LMInput.ProcessedImage?
        if !input.images.isEmpty {
            let imageFrames = try input.images.map {
                try preprocess(images: [$0.asCIImage()], processing: input.processing)
            }
            let pixels = concatenated(imageFrames.map(\.0), axis: 0)
            let frames = imageFrames.map(\.1)
            processedImage = .init(pixels: pixels, frames: frames)
            promptTokens = try replaceImagePlaceholders(in: promptTokens, frames: frames)
        }

        var processedVideo: LMInput.ProcessedVideo?
        if !input.videos.isEmpty {
            let (videoPixels, videoTHWs, videoTimestamps) = try await preprocessVideos(
                input.videos, processing: input.processing)
            processedVideo = .init(pixels: videoPixels, frames: videoTHWs)
            promptTokens = try replaceVideoPlaceholders(
                in: promptTokens, frames: videoTHWs, timestamps: videoTimestamps)
        }

        let promptArray = MLXArray(promptTokens).expandedDimensions(axis: 0)
        let mask = ones(like: promptArray).asType(.int8)
        return LMInput(
            text: .init(tokens: promptArray, mask: mask),
            image: processedImage,
            video: processedVideo)
    }
}

public struct LFM3VLProcessorLoadingResolver: VLMProcessorLoadingResolver {
    public init() {}

    public func fallbackProcessorConfiguration(
        for context: VLMProcessorLoadingContext
    ) throws -> VLMProcessorConfiguration? {
        guard context.modelType == "lfm3_vl" || context.modelType == "lfm3-vl" else {
            return nil
        }
        let modelConfig = try JSONDecoder.json5().decode(
            LFM3VLConfiguration.self, from: context.configurationData)
        let processorConfig = LFM3VLProcessorConfiguration(
            visionConfiguration: modelConfig.visionConfiguration)
        return VLMProcessorConfiguration(
            data: try JSONEncoder().encode(processorConfig),
            processorType: "Lfm3VlProcessor")
    }
}
