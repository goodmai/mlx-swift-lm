//
//  DoRA+Layers.swift
//  mlx-libraries
//
//  Created by Ivan Petrukha on 02.06.2025.
//

import Foundation
import MLX
import MLXNN

private struct BaseNormCache {
    var rowNormSq: MLXArray
}

/// Performs the forward pass for a DoRA linear layer.
private func forward(
    x: MLXArray, loraInput: MLXArray, y: MLXArray,
    weight: MLXArray, bias: MLXArray?,
    loraA: MLXArray, loraB: MLXArray,
    scale: Float, magnitude: MLXArray
) -> MLXArray {
    let z = matmul(matmul(loraInput, loraA), loraB)
    var out = y + (scale * z).asType(y.dtype)

    let delta = matmul((scale * loraB.T).asType(.float32), loraA.T.asType(.float32))
    let adapted = weight.asType(.float32) + delta
    let denom = stopGradient(maximum(norm(adapted, axis: 1), MLXArray(Float(1e-8))))
    out *= (magnitude.asType(.float32) / denom).asType(y.dtype)

    return if let bias {
        out + bias.asType(out.dtype)
    } else {
        out
    }
}

/// Fuses the base weights with the DoRA parameters.
private func fuse(
    weight: MLXArray,
    loraA: MLXArray, loraB: MLXArray,
    scale: Float, magnitude: MLXArray
) -> MLXArray {
    let targetDType = weight.dtype
    let loraA32 = loraA.T.asType(.float32)
    let loraB32 = (scale * loraB.T).asType(.float32)

    var adapted = weight.asType(.float32) + matmul(loraB32, loraA32)
    let denom = maximum(norm(adapted, axis: 1), MLXArray(Float(1e-8)))
    adapted *= (magnitude.asType(.float32) / denom).reshaped([-1, 1])

    return adapted.asType(targetDType)
}

/// Filters out DoRA-specific parameters from a list of module keys.
private func filterFreezeKeys(from module: Module, keys: [String]?) -> [String] {
    return
        (keys
        ?? module.filterMap(filter: type(of: module).filterLocalParameters)
        .flattened()
        .map { $0.0 })
        .filter { !["lora_a", "lora_b", "m"].contains($0) }
}

/// Implementation of DoRA `Linear` replacement layer.
///
/// This layer implements DoRA (Weight-Decomposed Low-Rank Adaptation) for `Linear` layers.
///
/// ``QDoRALinear`` is the equivalent class for `QuantizedLinear`.
public class DoRALinear: Linear, LoRALayer {

    let scale: Float
    let dropout: Dropout
    public var loraEnabled: Bool = true

    @ParameterInfo(key: "lora_a") var loraA: MLXArray
    @ParameterInfo(key: "lora_b") var loraB: MLXArray
    @ParameterInfo(key: "m") var magnitude: MLXArray

    required public convenience init(linear: Linear, rank: Int = 8, scale: Float = 20.0) {
        self.init(linear: linear, rank: rank, scale: scale, dropout: 0.0)
    }

    public init(linear: Linear, rank: Int = 8, scale: Float = 20.0, dropout: Float) {
        let (outputDimensions, inputDimensions) = linear.shape
        let loraScale = 1 / sqrt(Float(inputDimensions))

        self.scale = scale
        self.dropout = Dropout(p: dropout)
        self._loraA.wrappedValue = MLXRandom.uniform(
            low: -loraScale, high: loraScale, [inputDimensions, rank])
        self._loraB.wrappedValue = MLXArray.zeros([rank, outputDimensions])
        self._magnitude.wrappedValue = MLXLinalg.norm(linear.weight.asType(.float32), axis: 1)
            .asType(linear.weight.dtype)

        super.init(weight: linear.weight, bias: linear.bias)

        freeze()
    }

    public static func from(
        linear: Linear, rank: Int = 8, scale: Float = 20.0, dropout: Float = 0.0
    ) -> LoRALayer {
        let result: LoRALayer
        if let linear = linear as? QuantizedLinear {
            result = QDoRALinear(linear: linear, rank: rank, scale: scale, dropout: dropout)
        } else {
            result = DoRALinear(linear: linear, rank: rank, scale: scale, dropout: dropout)
        }
        result.train(linear.training)
        return result
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false)
        throws
    {
        let keys = filterFreezeKeys(from: self, keys: keys)
        try super.freeze(recursive: recursive, keys: keys, strict: strict)
    }

    public func fused() -> Module {
        Linear(
            weight: fuse(
                weight: weight, loraA: loraA, loraB: loraB, scale: scale, magnitude: magnitude),
            bias: bias
        )
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        if !loraEnabled {
            return super.callAsFunction(baseInput)
        }
        let y = matmul(baseInput, weight.T)
        return forward(
            x: x, loraInput: dropout(x), y: y,
            weight: weight, bias: bias,
            loraA: loraA, loraB: loraB,
            scale: scale, magnitude: magnitude
        )
    }
}

/// Implementation of DoRA `QuantizedLinear` replacement layer.
///
/// See ``DoRALinear`` (equivalent class for `Linear` layers) for more information.
///
/// ### See Also
/// - ``DoRALinear``
public class QDoRALinear: QuantizedLinear, LoRALayer {

    let scale: Float
    let dropout: Dropout
    public var loraEnabled: Bool = true
    private var baseNormCache: BaseNormCache

    @ParameterInfo(key: "lora_a") var loraA: MLXArray
    @ParameterInfo(key: "lora_b") var loraB: MLXArray
    @ParameterInfo(key: "m") var magnitude: MLXArray

    required public convenience init(
        linear: QuantizedLinear, rank: Int = 8, scale: Float = 20.0
    ) {
        self.init(linear: linear, rank: rank, scale: scale, dropout: 0.0)
    }

    public init(
        linear: QuantizedLinear, rank: Int = 8, scale: Float = 20.0, dropout: Float
    ) {
        let (outputDimensions, inputDimensions) = linear.shape
        let loraScale = 1 / sqrt(Float(inputDimensions))

        self.scale = scale
        self.dropout = Dropout(p: dropout)
        let rowNormSq = Self.computeBaseRowNormSq(
            weight: linear.weight, scales: linear.scales, biases: linear.biases,
            groupSize: linear.groupSize, bits: linear.bits, mode: linear.mode,
            globalScale: linear.globalScale)
        self.baseNormCache = BaseNormCache(rowNormSq: rowNormSq)
        let magDType = linear.scales.dtype.isFloatingPoint ? linear.scales.dtype : DType.float32
        self._loraA.wrappedValue = MLXRandom.uniform(
            low: -loraScale, high: loraScale, [inputDimensions, rank])
        self._loraB.wrappedValue = MLXArray.zeros([rank, outputDimensions])
        self._magnitude.wrappedValue = sqrt(maximum(rowNormSq, MLXArray(Float(0))))
            .asType(magDType)

        super.init(
            weight: linear.weight, bias: linear.bias,
            scales: linear.scales, biases: linear.biases,
            groupSize: linear.groupSize, bits: linear.bits,
            mode: linear.mode, globalScale: linear.globalScale
        )

        freeze()
    }

    private static func computeBaseRowNormSq(
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray?,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode,
        globalScale: MLXArray?
    ) -> MLXArray {
        let deq = dequantized(
            weight, scales: scales, biases: biases,
            groupSize: groupSize, bits: bits, mode: mode,
            globalScale: globalScale, dtype: .float32)
        let normSq = sum(deq * deq, axis: 1)
        eval(normSq)
        return normSq
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
        if parameters["weight"] != nil || parameters["scales"] != nil
            || parameters["biases"] != nil || parameters["global_scale"] != nil
        {
            baseNormCache.rowNormSq = Self.computeBaseRowNormSq(
                weight: weight, scales: scales, biases: biases,
                groupSize: groupSize, bits: bits, mode: mode,
                globalScale: globalScale)
        }
        return self
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false)
        throws
    {
        let keys = filterFreezeKeys(from: self, keys: keys)
        try super.freeze(recursive: recursive, keys: keys, strict: strict)
    }

    public func fused() -> Module {
        QuantizedLinear(
            weight: fuse(
                weight: dequantizedWeight, loraA: loraA, loraB: loraB, scale: scale,
                magnitude: magnitude),
            bias: bias, groupSize: groupSize, bits: bits, mode: mode,
            globalScale: globalScale
        )
    }

    public func adaptedRowNorm() -> MLXArray {
        let loraA32 = loraA.asType(.float32)
        let loraB32 = loraB.asType(.float32)
        var wa = quantizedMM(
            loraA32.T, weight, scales: scales, biases: biases, transpose: true,
            groupSize: groupSize, bits: bits, mode: mode
        ).T.asType(.float32)
        if let globalScale {
            wa = wa * (globalScale.asType(.float32) / Float(448 * 6))
        }
        let gramA = matmul(loraA32.T, loraA32)
        let bT = loraB32.T
        let crossTerm = (2 * scale) * sum(bT * wa, axis: 1)
        let quadTerm = (scale * scale) * sum(matmul(bT, gramA) * bT, axis: 1)
        let rowNormSq = baseNormCache.rowNormSq + crossTerm + quadTerm
        return maximum(
            sqrt(maximum(rowNormSq, MLXArray(Float(1e-16)))),
            MLXArray(Float(1e-8)))
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = scales.dtype.isFloatingPoint ? x.asType(scales.dtype) : x
        if !loraEnabled {
            return super.callAsFunction(baseInput)
        }
        var y = quantizedMM(
            baseInput, weight, scales: scales, biases: biases, transpose: true,
            groupSize: groupSize, bits: bits, mode: mode)
        if let globalScale {
            y = (y * (globalScale.asType(.float32) / Float(448 * 6))).asType(y.dtype)
        }
        let z = matmul(matmul(dropout(x), loraA), loraB)
        var out = y + (scale * z).asType(y.dtype)
        let denom = stopGradient(adaptedRowNorm())
        out *= (magnitude.asType(.float32) / denom).asType(y.dtype)
        return if let bias {
            out + bias.asType(out.dtype)
        } else {
            out
        }
    }
}
