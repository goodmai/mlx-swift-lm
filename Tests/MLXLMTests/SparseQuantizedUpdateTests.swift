import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

private final class Block: Module {
    @ModuleInfo(key: "proj") var proj: Linear
    override init() { _proj.wrappedValue = Linear(64, 64, bias: false) }
}

private final class Stack: Module {
    @ModuleInfo(key: "layers") var layers: [Block]
    @ModuleInfo(key: "head") var head: Linear
    override init() {
        _layers.wrappedValue = [Block(), Block(), Block()]
        _head.wrappedValue = Linear(64, 64, bias: false)
    }
}

struct SparseQuantizedUpdateTests {
    @Test("a pack whose layer 0 stays unquantized installs the other layers' quantized modules instead of trapping")
    func firstLayerUnquantized() throws {
        let model = Stack()
        let updates: [(String, Module)] = ["layers.1.proj", "layers.2.proj", "head"].map { path in
            let linear = Linear(64, 64, bias: false)
            return (path, QuantizedLinear(linear, groupSize: 64, bits: 8))
        }
        applyQuantizedModules(updates, to: model)
        #expect(!(model.layers[0].proj is QuantizedLinear))
        #expect(model.layers[1].proj is QuantizedLinear)
        #expect(model.layers[2].proj is QuantizedLinear)
        #expect(model.head is QuantizedLinear)
    }
}
