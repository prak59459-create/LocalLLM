import Foundation

/// 専門家の混合（MoE）の、専門家の選び方と FFN の活性化（CPU の計算。llama.cpp の build_moe_ffn と同じ）。
/// GPU（GGUFMetalSource の moe_route・moe_gate_up）も同じ計算をする
enum GGUFExperts {
    typealias MoE = GGUFModelConfig.MoE

    /// 選んだ専門家と、その出力に掛ける重み
    struct Choice: Equatable {
        var expert: Int
        var weight: Float
    }

    /// 1 トークンの振り分けの値（logits。専門家の数だけ）から、used 個の専門家を選ぶ。
    /// routerBias は振り分けの値に足すもの、selectionBias は選ぶときだけ確率に足すもの（重みには使わない。DeepSeek V3 など。
    /// sizes.selectionBiasOnLogits なら、確率にする前の振り分けの値に足す: Kolibri-1）
    static func choose(_ logits: UnsafePointer<Float>, sizes: MoE, used: Int, routerBias: UnsafePointer<Float>?,
                       selectionBias: UnsafePointer<Float>?) -> [Choice] {
        let count = sizes.expertCount
        var probabilities = [Float](repeating: 0, count: count)
        for expert in 0..<count { probabilities[expert] = logits[expert] + (routerBias?[expert] ?? 0) }
        let raw = probabilities
        gate(&probabilities, sizes.gating)
        var selection = probabilities
        if let selectionBias {
            if sizes.selectionBiasOnLogits {
                for expert in 0..<count { selection[expert] = raw[expert] + selectionBias[expert] }
            } else {
                for expert in 0..<count { selection[expert] += selectionBias[expert] }
            }
        }
        if sizes.groupCount > 1 { keepBestGroups(&selection, groups: sizes.groupCount, used: sizes.groupsUsed) }
        var chosen = top(selection, count: min(max(1, used), count)).map { Choice(expert: $0, weight: probabilities[$0]) }
        finishWeights(&chosen, sizes: sizes)
        return chosen
    }

    /// 振り分けの値を確率にする（その場で）
    private static func gate(_ values: inout [Float], _ gating: MoE.Gating) {
        switch gating {
        case .softmax:
            let peak = values.max() ?? 0
            var total: Float = 0
            for index in values.indices {
                values[index] = Foundation.exp(values[index] - peak)
                total += values[index]
            }
            for index in values.indices { values[index] /= total }
        case .sigmoid:
            for index in values.indices { values[index] = 1 / (1 + Foundation.exp(-values[index])) }
        case .softmaxWeight:
            break
        case .sqrtSoftplus:
            for index in values.indices { values[index] = softplus(values[index]).squareRoot() }
        }
    }

    static func softplus(_ x: Float) -> Float {
        x > 20 ? x : Foundation.log1p(Foundation.exp(x))
    }

    /// 組ごとに上位 2 つの合計を出し、上位 used 個の組の外の専門家を選ばれないようにする（−∞）
    private static func keepBestGroups(_ selection: inout [Float], groups: Int, used: Int) {
        let size = selection.count / groups
        guard size > 0 else { return }
        var scores = [Float](repeating: 0, count: groups)
        for group in 0..<groups {
            let best = top(Array(selection[(group * size)..<((group + 1) * size)]), count: min(2, size))
            scores[group] = best.reduce(0) { $0 + selection[group * size + $1] }
        }
        let kept = Set(top(scores, count: min(used, groups)))
        for group in 0..<groups where !kept.contains(group) {
            for index in (group * size)..<((group + 1) * size) { selection[index] = -.infinity }
        }
    }

    /// 大きい順に count 個の位置（同じ値なら前のもの）
    static func top(_ values: [Float], count: Int) -> [Int] {
        var taken = [Bool](repeating: false, count: values.count)
        var result: [Int] = []
        for _ in 0..<count {
            var best = -1
            for index in values.indices where !taken[index] {
                if best < 0 || values[index] > values[best] { best = index }
            }
            guard best >= 0 else { break }
            taken[best] = true
            result.append(best)
        }
        return result
    }

    /// 選んだ専門家の重みの仕上げ（softmax・合計で割る・倍率）
    private static func finishWeights(_ chosen: inout [Choice], sizes: MoE) {
        if sizes.gating == .softmaxWeight {
            let peak = chosen.map(\.weight).max() ?? 0
            var total: Float = 0
            for index in chosen.indices {
                chosen[index].weight = Foundation.exp(chosen[index].weight - peak)
                total += chosen[index].weight
            }
            for index in chosen.indices { chosen[index].weight /= total }
        }
        if sizes.normalizeWeights {
            // 0 で割らないよう、半精度で表せるいちばん小さい正の正規化数より小さくしない（llama.cpp と同じ）
            let total = max(chosen.reduce(0) { $0 + $1.weight }, 6.103515625e-5)
            for index in chosen.indices { chosen[index].weight /= total }
        }
        if sizes.weightScale != 0 && sizes.weightScale != 1 {
            for index in chosen.indices { chosen[index].weight *= sizes.weightScale }
        }
    }

    /// gate = act(gate) × up（count 個。その場で）。clampsGate なら、上限を SiLU の前の gate に掛ける（Maple）
    static func activate(_ activation: MoE.Activation, clampLimit: Float, clampsGate: Bool = false,
                         gate: UnsafeMutablePointer<Float>, up: UnsafePointer<Float>, count: Int) {
        switch activation {
        case .silu where clampsGate && clampLimit > 0:
            for index in 0..<count {
                let g = min(gate[index], clampLimit)
                gate[index] = g / (1 + Foundation.exp(-g)) * min(max(up[index], -clampLimit), clampLimit)
            }
        case .silu:
            let limit = clampLimit > 0 ? clampLimit : Float.infinity
            for index in 0..<count {
                let g = gate[index]
                let value = min(g / (1 + Foundation.exp(-g)), limit)
                gate[index] = value * min(max(up[index], -limit), limit)
            }
        case .gelu:
            for index in 0..<count {
                let g = gate[index]
                let inner = 0.7978845608028654 * g * (1 + 0.044715 * g * g)
                gate[index] = 0.5 * g * (1 + Foundation.tanh(inner)) * up[index]
            }
        case .relu:
            for index in 0..<count { gate[index] = max(gate[index], 0) * up[index] }
        case .swigluOAI:
            for index in 0..<count {
                let g = min(gate[index], 7)
                let u = min(max(up[index], -7), 7)
                gate[index] = g / (1 + Foundation.exp(-1.702 * g)) * (u + 1)
            }
        }
    }
}
