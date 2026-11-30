import Foundation

/// 必要になったら大きくする Float の作業用メモリ。
final class GGUFBuffer {
    private(set) var pointer: UnsafeMutablePointer<Float>
    private(set) var capacity: Int

    init(_ capacity: Int = 0) {
        self.capacity = max(capacity, 16)
        pointer = .allocate(capacity: self.capacity)
    }

    deinit { pointer.deallocate() }

    /// count 個入るようにする（中身は引き継がない）
    @discardableResult
    func reserve(_ count: Int) -> UnsafeMutablePointer<Float> {
        if count > capacity {
            pointer.deallocate()
            capacity = count
            pointer = .allocate(capacity: count)
        }
        return pointer
    }
}

/// 1 層ぶんの重み（保存ファイルの中身を指す）。CPU 用と GPU 用のどちらの計算でも使う。
struct GGUFLayerWeights {
    var attentionNorm: UnsafePointer<Float>?
    var attentionNormBias: UnsafePointer<Float>?
    var query: GGUFMatrix
    /// KV キャッシュをほかの層から借りる層（Gemma 4）では nil
    var key: GGUFMatrix?
    /// nil なら k をそのまま使う（Gemma 4）
    var value: GGUFMatrix?
    var queryBias: UnsafePointer<Float>?
    var keyBias: UnsafePointer<Float>?
    var valueBias: UnsafePointer<Float>?
    var output: GGUFMatrix
    var outputBias: UnsafePointer<Float>?
    var queryNorm: UnsafePointer<Float>?
    var keyNorm: UnsafePointer<Float>?
    /// q / k の正規化の重みが、ヘッドごとに違う（StableLM・Command R）
    var queryNormPerHead = false
    var keyNormPerHead = false
    var postAttentionNorm: UnsafePointer<Float>?
    var feedForwardNorm: UnsafePointer<Float>?
    var feedForwardNormBias: UnsafePointer<Float>?
    /// gated のときだけ
    var gate: GGUFMatrix?
    var up: GGUFMatrix
    var down: GGUFMatrix
    var gateBias: UnsafePointer<Float>?
    var upBias: UnsafePointer<Float>?
    var downBias: UnsafePointer<Float>?
    var postFeedForwardNorm: UnsafePointer<Float>?
    /// 層ごとの入力（Gemma 4）: gate = gelu(inputGate · x) × その層の入力 → projection → 正規化 → 足す
    var inputGate: GGUFMatrix?
    var projection: GGUFMatrix?
    var perLayerPostNorm: UnsafePointer<Float>?
    /// 層の出力に掛ける倍率（Gemma 4）
    var outputScale: Float = 1
    /// 短い畳み込みの層（LFM2）: 重み [チャンネル][長さ]。このとき query は入力の射影（b・c・x の 3 つ分）、output は出力の射影
    var convolutionKernel: UnsafePointer<Float>?
    /// Gated DeltaNet の層（Qwen3.5）。query は q・k・v の射影、output は出力の射影、convolutionKernel は入力の畳み込み
    var delta: GGUFDeltaNetWeights?
    /// 専門家の混合（MoE）の FFN（このとき up・down は使わない）
    var moe: GGUFMoEWeights?
    /// 注意の出力のゲート（attn_gate。AFMoE など）と、そのヘッドごとのバイアス
    var attentionGate: GGUFMatrix?
    var attentionGateBias: UnsafePointer<Float>?
    /// 注意のシンク（ヘッドごと。gpt-oss など）
    var attentionSinks: UnsafePointer<Float>?

    static func load(_ index: Int, store: GGUFWeightStore, config: GGUFModelConfig) throws -> GGUFLayerWeights {
        let prefix = "blk.\(index)."
        let shape = config.layers[index]
        let q = shape.querySize, kv = shape.kvSize, ff = shape.feedForwardSize
        let ownsCache = shape.kvLayer == index
        if shape.convolution { return try loadConvolution(prefix: prefix, store: store, config: config, moe: shape.moe) }
        if shape.deltaNet { return try loadDeltaNet(prefix: prefix, store: store, config: config, moe: shape.moe) }
        var query: GGUFMatrix, key: GGUFMatrix?, value: GGUFMatrix?
        var queryBias: UnsafePointer<Float>?, keyBias: UnsafePointer<Float>?, valueBias: UnsafePointer<Float>?
        if store.has(prefix + "attn_qkv.weight") {
            let fused = try store.matrix(prefix + "attn_qkv.weight")
            query = fused.slice(0..<q)
            key = fused.slice(q..<(q + kv))
            value = fused.slice((q + kv)..<(q + 2 * kv))
            if let bias = store.vector(prefix + "attn_qkv.bias") {
                queryBias = bias
                keyBias = bias + q
                valueBias = bias + q + kv
            }
        } else {
            query = try store.matrix(prefix + "attn_q.weight")
            key = ownsCache ? try store.matrix(prefix + "attn_k.weight") : nil
            value = ownsCache && store.has(prefix + "attn_v.weight") ? try store.matrix(prefix + "attn_v.weight") : nil
        }
        queryBias = queryBias ?? store.vector(prefix + "attn_q.bias")
        keyBias = keyBias ?? store.vector(prefix + "attn_k.bias")
        valueBias = valueBias ?? store.vector(prefix + "attn_v.bias")

        // MoE の層は、up・down に専門家の行列を入れておく（使わない）
        let experts: GGUFMoEWeights? = shape.moe ? try GGUFMoEWeights(prefix: prefix, store: store) : nil
        let up: GGUFMatrix, down: GGUFMatrix
        if let experts {
            up = experts.up
            down = experts.down
        } else {
            up = try store.matrix(prefix + "ffn_up.weight")
            down = try store.matrix(prefix + "ffn_down.weight")
        }
        var weights = GGUFLayerWeights(
            query: query, key: ownsCache ? key : nil, value: ownsCache ? value : nil,
            queryBias: queryBias, keyBias: keyBias, valueBias: valueBias,
            output: try store.matrix(prefix + "attn_output.weight"),
            outputBias: config.dropsAttentionOutputBias ? nil : store.vector(prefix + "attn_output.bias"),
            up: up, down: down)
        weights.loadNorms(prefix: prefix, store: store, config: config, shape: shape)
        if let experts {
            weights.moe = experts
        } else {
            try weights.loadFeedForward(prefix: prefix, store: store, config: config, size: ff)
        }
        if config.perLayerInputSize > 0 {
            weights.inputGate = try store.matrix(prefix + "inp_gate.weight")
            weights.projection = try store.matrix(prefix + "proj.weight")
            weights.perLayerPostNorm = try store.requiredVector(prefix + "post_norm.weight")
        }
        if let scale = store.vector(prefix + "layer_output_scale.weight") { weights.outputScale = scale[0] }
        if config.hasAttentionSinks { weights.attentionSinks = store.vector(prefix + "attn_sinks.weight") }
        if config.attentionGate != nil, store.has(prefix + "attn_gate.weight") {
            weights.attentionGate = try store.matrix(prefix + "attn_gate.weight")
            weights.attentionGateBias = store.vector(prefix + "attn_gate.bias")
        }
        return weights
    }

    /// FFN の up・down と専門家（MoE の層は、up・down に専門家の行列を入れておく。使わない）
    private static func feedForwardMatrices(prefix: String, store: GGUFWeightStore, moe: Bool) throws
        -> (up: GGUFMatrix, down: GGUFMatrix, experts: GGUFMoEWeights?) {
        if moe {
            let experts = try GGUFMoEWeights(prefix: prefix, store: store)
            return (experts.up, experts.down, experts)
        }
        return (try store.matrix(prefix + "ffn_up.weight"), try store.matrix(prefix + "ffn_down.weight"), nil)
    }

    /// 短い畳み込みの層（LFM2）
    private static func loadConvolution(prefix: String, store: GGUFWeightStore, config: GGUFModelConfig, moe: Bool) throws
        -> GGUFLayerWeights {
        let ffn = try feedForwardMatrices(prefix: prefix, store: store, moe: moe)
        var weights = GGUFLayerWeights(
            query: try store.matrix(prefix + "shortconv.in_proj.weight"),
            output: try store.matrix(prefix + "shortconv.out_proj.weight"),
            up: ffn.up, down: ffn.down)
        weights.attentionNorm = try store.requiredVector(prefix + "attn_norm.weight")
        weights.feedForwardNorm = try store.requiredVector(prefix + "ffn_norm.weight")
        if ffn.experts == nil { weights.gate = try store.matrix(prefix + "ffn_gate.weight") }
        weights.moe = ffn.experts
        weights.convolutionKernel = try store.requiredVector(prefix + "shortconv.conv.weight")
        return weights
    }

    /// Gated DeltaNet の層（Qwen3.5）
    private static func loadDeltaNet(prefix: String, store: GGUFWeightStore, config: GGUFModelConfig, moe: Bool) throws
        -> GGUFLayerWeights {
        let ffn = try feedForwardMatrices(prefix: prefix, store: store, moe: moe)
        var weights = GGUFLayerWeights(
            query: try store.matrix(prefix + "attn_qkv.weight"),
            output: try store.matrix(prefix + "ssm_out.weight"),
            up: ffn.up, down: ffn.down)
        weights.attentionNorm = try store.requiredVector(prefix + "attn_norm.weight")
        weights.feedForwardNorm = try store.requiredVector(prefix + "post_attention_norm.weight")
        if ffn.experts == nil { weights.gate = try store.matrix(prefix + "ffn_gate.weight") }
        weights.moe = ffn.experts
        weights.convolutionKernel = try store.requiredVector(prefix + "ssm_conv1d.weight")
        weights.delta = GGUFDeltaNetWeights(
            outputGate: try store.matrix(prefix + "attn_gate.weight"),
            beta: try store.matrix(prefix + "ssm_beta.weight"),
            alpha: try store.matrix(prefix + "ssm_alpha.weight"),
            timeStepBias: try store.requiredVector(prefix + "ssm_dt.bias"),
            decay: try store.requiredVector(prefix + "ssm_a"),
            norm: try store.requiredVector(prefix + "ssm_norm.weight"))
        return weights
    }

    private mutating func loadNorms(prefix: String, store: GGUFWeightStore, config: GGUFModelConfig, shape: GGUFModelConfig.Layer) {
        if config.family == .falcon, let second = store.vector(prefix + "attn_norm_2.weight") {
            // Falcon 40B: 注意は 2 つ目の正規化、FFN は 1 つ目の正規化から
            attentionNorm = second
            attentionNormBias = store.vector(prefix + "attn_norm_2.bias")
            feedForwardNorm = store.vector(prefix + "attn_norm.weight")
            feedForwardNormBias = store.vector(prefix + "attn_norm.bias")
        } else {
            attentionNorm = store.vector(prefix + "attn_norm.weight")
            attentionNormBias = store.vector(prefix + "attn_norm.bias")
            let name = config.feedForwardNormName
            feedForwardNorm = store.vector(prefix + name + ".weight")
            feedForwardNormBias = store.vector(prefix + name + ".bias")
        }
        if config.unitQKNorm {
            // Llama 4: RoPE を使う層だけ、重みのない（すべて 1 の）RMSNorm
            if shape.usesRope {
                queryNorm = GGUFUnitWeights.ones(shape.headSize)
                keyNorm = GGUFUnitWeights.ones(shape.headSize)
            }
        } else if config.hasQKNorm {
            queryNorm = store.vector(prefix + "attn_q_norm.weight")
            keyNorm = store.vector(prefix + "attn_k_norm.weight")
            if !config.qkNormIsFull {
                queryNormPerHead = (store.length(prefix + "attn_q_norm.weight") ?? 0) == shape.querySize && shape.headCount > 1
                keyNormPerHead = (store.length(prefix + "attn_k_norm.weight") ?? 0) == shape.kvSize && shape.kvHeadCount > 1
            }
        }
        if config.hasPostNorms {
            postAttentionNorm = store.vector(prefix + "post_attention_norm.weight")
            postFeedForwardNorm = store.vector(prefix + "post_ffw_norm.weight")
        }
    }

    private mutating func loadFeedForward(prefix: String, store: GGUFWeightStore, config: GGUFModelConfig, size ff: Int) throws {
        downBias = store.vector(prefix + "ffn_down.bias")
        guard config.feedForward == .gated else {
            upBias = store.vector(prefix + "ffn_up.bias")
            return
        }
        if config.hasFusedGateUp {
            // gate と up が 1 つの行列（前半が gate）
            let fused = up
            gate = fused.slice(0..<ff)
            up = fused.slice(ff..<(2 * ff))
        } else {
            gate = try store.matrix(prefix + "ffn_gate.weight")
            gateBias = store.vector(prefix + "ffn_gate.bias")
            upBias = store.vector(prefix + "ffn_up.bias")
        }
    }
}

/// 専門家の混合（MoE）の重み。専門家 e の重みは、まとめた行列の e 番目の行の束
struct GGUFMoEWeights {
    /// 振り分け [専門家][d]
    var router: GGUFMatrix
    /// 振り分けの値に足すもの（gpt-oss）と、選ぶときだけ確率に足すもの（DeepSeek V3 など）[専門家]
    var routerBias: UnsafePointer<Float>?
    var selectionBias: UnsafePointer<Float>?
    /// [専門家 × ff][d]。mergedGateUp なら gate と up は同じ [専門家 × 2ff][d]（専門家ごとに gate の ff 行、up の ff 行の順）
    var gate: GGUFMatrix
    var up: GGUFMatrix
    var mergedGateUp = false
    /// [専門家 × d][ff]
    var down: GGUFMatrix
    /// 専門家ごとのバイアス（gpt-oss）: gate・up は [専門家][ff]、down は [専門家][d]
    var gateBias: UnsafePointer<Float>?
    var upBias: UnsafePointer<Float>?
    var downBias: UnsafePointer<Float>?
    /// 共通の専門家（いつも使う）
    var sharedGate: GGUFMatrix?
    var sharedUp: GGUFMatrix?
    var sharedDown: GGUFMatrix?
    /// 共通の専門家のゲート（sigmoid(w · x)。Qwen2-MoE）
    var sharedRouter: UnsafePointer<Float>?

    init(prefix: String, store: GGUFWeightStore) throws {
        router = try store.matrix(prefix + "ffn_gate_inp.weight")
        routerBias = store.vector(prefix + "ffn_gate_inp.bias")
        // HY V3 は .bias の付かない名前
        selectionBias = store.vector(prefix + "exp_probs_b.bias") ?? store.vector(prefix + "exp_probs_b")
        if store.has(prefix + "ffn_gate_up_exps.weight") {
            gate = try store.matrix(prefix + "ffn_gate_up_exps.weight")
            up = gate
            mergedGateUp = true
        } else {
            gate = try store.matrix(prefix + "ffn_gate_exps.weight")
            up = try store.matrix(prefix + "ffn_up_exps.weight")
        }
        down = try store.matrix(prefix + "ffn_down_exps.weight")
        gateBias = store.vector(prefix + "ffn_gate_exps.bias")
        upBias = store.vector(prefix + "ffn_up_exps.bias")
        downBias = store.vector(prefix + "ffn_down_exps.bias")
        if store.has(prefix + "ffn_up_shexp.weight") {
            if store.has(prefix + "ffn_gate_shexp.weight") {
                sharedGate = try store.matrix(prefix + "ffn_gate_shexp.weight")
                sharedUp = try store.matrix(prefix + "ffn_up_shexp.weight")
            } else {
                // gate と up が 1 つ（[2ff][d]: 前半が gate、後半が up。llama.cpp の LLM_FFN_SWIGLU）
                let fused = try store.matrix(prefix + "ffn_up_shexp.weight")
                let ff = fused.rows / 2
                sharedGate = fused.slice(0..<ff)
                sharedUp = fused.slice(ff..<(2 * ff))
            }
            sharedDown = try store.matrix(prefix + "ffn_down_shexp.weight")
        }
        sharedRouter = store.vector(prefix + "ffn_gate_inp_shexp.weight")
    }

    /// gate・up の、専門家 1 つの行の数（まとめてあれば 2 × ff）
    func expertRows(feedForward ff: Int) -> Int { mergedGateUp ? 2 * ff : ff }

    /// 専門家 e の重み
    func expert(_ e: Int, feedForward ff: Int, embedding d: Int) -> (gate: GGUFMatrix, up: GGUFMatrix, down: GGUFMatrix) {
        let first = e * expertRows(feedForward: ff)
        let upFirst = mergedGateUp ? first + ff : first
        return (gate.slice(first..<(first + ff)), up.slice(upFirst..<(upFirst + ff)), down.slice((e * d)..<((e + 1) * d)))
    }
}

/// Gated DeltaNet の層の重み（Qwen3.5）
struct GGUFDeltaNetWeights {
    /// z（出力の正規化のあとに silu(z) を掛ける）
    var outputGate: GGUFMatrix
    /// β = sigmoid(beta · x)（ヘッドごとの書き込みの強さ）
    var beta: GGUFMatrix
    /// 減衰 g = softplus(alpha · x + timeStepBias) × decay（decay = −exp(A_log)）
    var alpha: GGUFMatrix
    var timeStepBias: UnsafePointer<Float>
    var decay: UnsafePointer<Float>
    /// 出力の RMSNorm の重み（バリューのヘッドの大きさ。どのヘッドも同じ）
    var norm: UnsafePointer<Float>
}

/// 層の外の重み
/// すべて 1 の重み（重みのない正規化を、重みのある正規化の計算で行うため）。アプリが終わるまで置いておく
enum GGUFUnitWeights {
    private static let capacity = 1 << 14
    private static let storage: UnsafeMutablePointer<Float> = {
        let pointer = UnsafeMutablePointer<Float>.allocate(capacity: capacity)
        pointer.initialize(repeating: 1, count: capacity)
        return pointer
    }()

    static func ones(_ count: Int) -> UnsafePointer<Float> {
        precondition(count <= capacity, "unit weights: \(count) > \(capacity)")
        return UnsafePointer(storage)
    }
}

struct GGUFGlobalWeights {
    var embedding: GGUFMatrix
    var positions: GGUFMatrix?
    var output: GGUFMatrix
    var outputBias: UnsafePointer<Float>?
    var outputNorm: UnsafePointer<Float>?
    var outputNormBias: UnsafePointer<Float>?
    var ropeFactors: UnsafePointer<Float>?
    /// LongRoPE（Phi-3.5・Phi-4 mini）の周波数の割り算。短い文脈用と長い文脈用（rope_freqs が無いときに使う）
    var ropeFactorsShort: UnsafePointer<Float>?
    var ropeFactorsLong: UnsafePointer<Float>?
    /// 層ごとの入力（Gemma 4）
    var perLayerEmbedding: GGUFMatrix?
    var perLayerProjection: GGUFMatrix?
    var perLayerProjectionNorm: UnsafePointer<Float>?

    init(store: GGUFWeightStore, config: GGUFModelConfig) throws {
        embedding = try store.matrix("token_embd.weight")
        positions = config.learnedPositions ? try store.matrix("position_embd.weight") : nil
        output = try store.matrix(config.tiedOutput ? "token_embd.weight" : "output.weight")
        outputBias = store.vector("output.bias")
        // LFM2 は出力の前の正規化を token_embd_norm という名前で持つ
        outputNorm = store.vector("output_norm.weight") ?? store.vector("token_embd_norm.weight")
        outputNormBias = store.vector("output_norm.bias")
        ropeFactors = store.vector("rope_freqs.weight")
        ropeFactorsShort = store.vector("rope_factors_short.weight")
        ropeFactorsLong = store.vector("rope_factors_long.weight")
        if config.perLayerInputSize > 0 {
            perLayerEmbedding = try store.matrix("per_layer_token_embd.weight")
            perLayerProjection = try store.matrix("per_layer_model_proj.weight")
            perLayerProjectionNorm = try store.requiredVector("per_layer_proj_norm.weight")
        }
    }
}

extension GGUFGlobalWeights {
    /// 文脈の長さ context で使う、RoPE の周波数の割り算（llama.cpp の get_rope_factors: rope_freqs があればそれ、
    /// 無ければ、学習したときの長さより長い文脈なら long、そうでなければ short）
    func ropeFactors(context: Int, config: GGUFModelConfig) -> UnsafePointer<Float>? {
        if let ropeFactors { return ropeFactors }
        let original = config.ropeOriginalContext > 0 ? config.ropeOriginalContext : config.contextLength
        return context > original ? ropeFactorsLong : ropeFactorsShort
    }
}

/// 推測デコード（MTP の先読み）ができる本体。使い方: draft → verify → verifiedLogits（受け入れを決める）→ accept
protocol GGUFSpeculativeEvaluator: GGUFEvaluator {
    /// 先読み用のモデルがつながっているか
    var canDraft: Bool { get }
    /// 最後に計算した位置（受け入れたあとは、最後に受け入れた位置）の、出力層の前の隠れ状態
    var lastHidden: [Float] { get }
    /// token（位置 length の、まだ読んでいないトークン）と、その前の位置の隠れ状態 hidden から、count 個を貪欲に予想する
    func draft(after token: Int, hidden: [Float], count: Int) throws -> [Int]
    /// tokens（まだ読んでいないトークンと予想）をまとめて読む。どの位置の logits も、次の計算まで verifiedLogits で取り出せる
    func verify(_ tokens: [Int]) throws
    /// verify した i 番目の位置の、次のトークンの logits
    func verifiedLogits(_ index: Int) -> [Float]
    /// verify した tokens のうち、先頭の count + 1 個だけを残す（count = 受け入れた予想の数）
    func accept(_ count: Int)
}

/// GGUF のモデルを計算するもの（CPU 用の GGUFModel と、GPU 用の GGUFMetalModel）。
protocol GGUFEvaluator: AnyObject {
    var config: GGUFModelConfig { get }
    /// 扱える最大のトークン数
    var maxContext: Int { get }
    /// KV キャッシュに入っているトークン数
    var length: Int { get }
    /// どこで計算しているか（画面に出す）
    var computeDescription: String { get }
    func truncate(to newLength: Int)
    func releaseCache()
    /// tokens を今の系列の後ろに足して計算し、最後のトークンの次の logits を返す
    @discardableResult
    func evaluate(_ tokens: [Int], batch: Int, progress: ((Int) throws -> Void)?) throws -> [Float]
    /// tokens トークンまで読む・書くぶんの KV キャッシュなどを、先にまとめて用意する（途中で大きくしないように）
    func reserve(_ tokens: Int) throws
    /// KV キャッシュを用意してあるトークン数（これを超えると、計算の途中で大きくする）
    var reservedTokens: Int { get }
}

extension GGUFEvaluator {
    /// CPU の計算は、KV キャッシュを最初から最大の長さで用意している（使うまで実メモリにはならない）
    func reserve(_ tokens: Int) throws {}
    var reservedTokens: Int { maxContext }

    @discardableResult
    func evaluate(_ tokens: [Int], batch: Int = GGUFModel.maxBatch) throws -> [Float] {
        try evaluate(tokens, batch: batch, progress: nil)
    }

    /// evaluate に渡すトークンの確認（どの計算でも同じ）
    func validate(_ tokens: [Int]) throws {
        guard !tokens.isEmpty else { throw GGUFError.invalid("no tokens") }
        guard length + tokens.count <= maxContext else {
            throw GGUFError.invalid(L("コンテキストの上限（\(maxContext) トークン）を超えました", "context limit of \(maxContext) tokens exceeded"))
        }
        if let bad = tokens.first(where: { $0 < 0 || $0 >= config.vocabSize }) { throw GGUFError.invalid("token id \(bad)") }
    }
}

/// CPU・GPU の計算で共通の、最後の logits の仕上げ
enum GGUFLogits {
    /// 出力層の行数が語彙より少ないとき（Qwen3-VL）は、残りを -∞ にする。倍率・バイアス・tanh の上限も掛ける
    static func finish(_ logits: UnsafeMutablePointer<Float>, computedRows: Int, config: GGUFModelConfig,
                       bias: UnsafePointer<Float>?) {
        if let bias { MiniMath.add(bias, into: logits, count: computedRows) }
        if config.logitScale != 1 { MiniVector.scale(logits, config.logitScale, logits, computedRows) }
        if config.finalSoftcap > 0 { GGUFKernels.softcap(logits, count: computedRows, cap: config.finalSoftcap) }
        if computedRows < config.vocabSize {
            (logits + computedRows).update(repeating: -Float.infinity, count: config.vocabSize - computedRows)
        }
    }
}
