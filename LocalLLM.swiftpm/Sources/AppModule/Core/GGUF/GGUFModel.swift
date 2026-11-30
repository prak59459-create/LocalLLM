import Foundation

/// GGUF から変換した重みで、トランスフォーマーの計算（順伝播）を CPU で行う。KV キャッシュを持つ。
///
/// 計算の流れは llama.cpp と同じ。系列ごとの違いは GGUFModelConfig の値と印（正規化の種類・並列の残差・
/// 層ごとの形・KV の共有・層ごとの入力など）で表す。スレッドセーフではないので、1 つの場所から順番に使う。
final class GGUFModel: GGUFEvaluator {
    typealias In = UnsafePointer<Float>
    typealias Out = UnsafeMutablePointer<Float>

    let config: GGUFModelConfig
    /// 扱える最大のトークン数（KV キャッシュの大きさ）
    let maxContext: Int
    /// KV キャッシュに入っているトークン数（巻き戻したあと、まだ読み直していないトークンも含める）
    var length: Int { computed + pending.count }
    /// 実際に計算し終わったトークン数
    private var computed = 0
    /// 巻き戻しのあと、次の計算の前に読み直すトークン（状態を巻き戻せない層がある系列だけ）
    private var pending: [Int] = []
    /// 計算したトークン（状態を巻き戻せない層がある系列だけ。読み直しに使う）
    private var history: [Int] = []
    /// 最後にまとめて読み込んだ（プロンプトの）終わりの状態。巻き戻すときは、ここから読み直す
    private var snapshot: (position: Int, data: [Float])?
    /// Gated DeltaNet の層の状態（その層でなければ nil）
    private var deltaLayers: [GGUFDeltaNetLayer?] = []
    private let deltaWork = GGUFDeltaNetLayer.Work()

    private let store: GGUFWeightStore
    private let workers: GGUFWorkers
    private let shapes: [GGUFModelConfig.Layer]
    private let layers: [GGUFLayerWeights]
    private let globals: GGUFGlobalWeights

    /// 層ごとの KV キャッシュ: [kvHead][位置][headSize]（使った位置のページだけが実メモリになる）。借りる層は nil
    private var keys: [Out?] = []
    private var values: [Out?] = []

    /// RoPE の表。全体を見る層用と、直近だけを見る層用
    private let fullRope: GGUFRope.Table
    private let slidingRope: GGUFRope.Table

    // 作業用
    private let hidden = GGUFBuffer(), normed = GGUFBuffer(), normed2 = GGUFBuffer()
    private let queries = GGUFBuffer(), newKeys = GGUFBuffer(), newValues = GGUFBuffer()
    private let attended = GGUFBuffer(), projected = GGUFBuffer(), feedForwardOut = GGUFBuffer()
    private let gateBuffer = GGUFBuffer(), upBuffer = GGUFBuffer(), scratch = GGUFBuffer()
    private let scores = GGUFBuffer(), perLayerInputs = GGUFBuffer(), perLayerTokens = GGUFBuffer(), perLayerWork = GGUFBuffer()
    private let angles = GGUFBuffer()
    private let routerBuffer = GGUFBuffer(), gathered = GGUFBuffer(), expertOut = GGUFBuffer()
    /// 層の入力から先に計算しておく振り分けの値（SmallThinker）と、注意の出力のゲート（AFMoE など）
    private let earlyRouter = GGUFBuffer(), attentionGateBuffer = GGUFBuffer()

    /// 1 トークンで使う専門家の数を、モデルの既定から変える（MoE だけ。nil なら既定）。
    /// 少なくすると速く・メモリの読み込みも減るが、答えの質は下がる
    var expertsUsedOverride: Int?
    /// 専門家ごとの使われた回数（メモリの置き方の判断に使う）
    private(set) var expertUse: [[Int]] = []
    /// 専門家の重みを使い終わるたびに呼ぶ（層, 専門家）。使う分だけメモリに置く設定で、ページを手放すのに使う
    var onExpertFinished: ((Int, Int) -> Void)?
    /// 層の計算が終わるたびに呼ぶ（層）。普通のモデルで、使う分だけメモリに置く設定のときに使う
    var onLayerFinished: ((Int) -> Void)?
    /// メモリへの置き方の管理（持っておく）
    private var residency: GGUFResidency?

    /// メモリの置き方の設定をつなぐ
    func attach(_ residency: GGUFResidency, options: GGUFMemoryOptions) {
        self.residency = residency
        expertsUsedOverride = options.expertsUsed > 0 ? options.expertsUsed : nil
        guard options.residency == .activeOnly else { return }
        onExpertFinished = { [unowned residency] layer, expert in residency.expertFinished(layer: layer, expert: expert) }
        onLayerFinished = { [unowned residency] layer in residency.layerFinished(layer) }
    }
    private let fullCos = GGUFBuffer(), fullSin = GGUFBuffer(), slidingCos = GGUFBuffer(), slidingSin = GGUFBuffer()

    /// 1 回にまとめて計算するトークン数の上限
    static let maxBatch = 64

    /// 最後に logits を計算した位置の、出力層の前（最後の正規化のあと）の隠れ状態（先読みの入力）
    private(set) var lastHidden: [Float] = []
    /// 先読み用のモデル（つないだときだけ）と、まとめて確かめた結果
    private var drafter: GGUFDrafter?
    private var verified: (logits: [[Float]], hidden: [[Float]]) = ([], [])
    private var verifyStart = 0

    /// - Parameter chunkCount: 並列に計算するときのまとまりの数（nil ならコアの数から決める）
    init(store: GGUFWeightStore, maxContext: Int? = nil, chunkCount: Int? = nil) throws {
        self.store = store
        let config = store.config
        self.config = config
        self.maxContext = max(8, min(config.contextLength, maxContext ?? config.contextLength))
        shapes = config.layers
        var widest = max(config.maxFeedForwardSize, config.embeddingSize, config.maxQuerySize, config.perLayerInputSize)
        if let delta = config.deltaNet { widest = max(widest, delta.channels, delta.valueSize) }
        if config.attentionOutputGate { widest = max(widest, 2 * config.maxQuerySize) }
        // 畳み込みの層の入力の射影は 3 × 埋め込みの大きさ
        workers = GGUFWorkers(chunkCount: chunkCount, widestRow: widest)
        let globals = try GGUFGlobalWeights(store: store, config: config)
        self.globals = globals
        layers = try (0..<config.layerCount).map { try GGUFLayerWeights.load($0, store: store, config: config) }
        let ropeFactors = globals.ropeFactors(context: self.maxContext, config: config)
        fullRope = GGUFRope.table(config: config, sliding: false, factors: ropeFactors)
        slidingRope = GGUFRope.table(config: config, sliding: true, factors: ropeFactors)
        deltaLayers = shapes.map { shape in config.deltaNet.flatMap { shape.deltaNet ? GGUFDeltaNetLayer(sizes: $0) : nil } }
        if let moe = config.moe { expertUse = shapes.map { $0.moe ? [Int](repeating: 0, count: moe.expertCount) : [] } }
        allocateCache()
    }

    deinit { freeCache() }

    var computeDescription: String { "CPU (Accelerate)" }

    // MARK: - KV キャッシュ

    private func allocateCache() {
        keys = []
        values = []
        for (index, shape) in shapes.enumerated() {
            if shape.deltaNet {
                keys.append(nil)
                values.append(nil)
                continue
            }
            if shape.convolution {
                // 畳み込みの層は、位置ごとの b × x を覚えておく（巻き戻しても、その位置から続けられる）
                keys.append(Out.allocate(capacity: config.embeddingSize * maxContext))
                values.append(nil)
                continue
            }
            let owns = shape.kvLayer == index
            keys.append(owns ? Out.allocate(capacity: shape.kvSize * maxContext) : nil)
            values.append(owns ? Out.allocate(capacity: shape.kvSize * maxContext) : nil)
        }
    }

    private func freeCache() {
        for pointer in keys { pointer?.deallocate() }
        for pointer in values { pointer?.deallocate() }
        keys = []
        values = []
    }

    /// KV キャッシュを length トークンまで巻き戻す（それより後ろは次の計算で上書きされる）。
    /// 状態を巻き戻せない層（DeltaNet）がある系列は、覚えておいた状態（無ければ最初）に戻して、次の計算の前に読み直す
    func truncate(to newLength: Int) {
        let target = max(0, min(length, newLength))
        guard config.hasRecurrentState else {
            computed = target
            return
        }
        if target >= computed {
            pending = Array(pending.prefix(target - computed))
            return
        }
        var from = 0
        if let snapshot, snapshot.position <= target {
            restoreStates(snapshot.data)
            from = snapshot.position
        } else {
            snapshot = nil
            for layer in deltaLayers { layer?.reset() }
        }
        pending = Array(history[from..<target])
        history = Array(history.prefix(from))
        computed = from
    }

    /// KV キャッシュを空にして、使っていたメモリを OS に返す（確保し直す。使うまで実メモリにはならない）
    func releaseCache() {
        computed = 0
        pending = []
        history = []
        snapshot = nil
        for layer in deltaLayers { layer?.reset() }
        freeCache()
        allocateCache()
    }

    private func saveStates() -> [Float] {
        let total = deltaLayers.reduce(0) { $0 + ($1?.savedFloats ?? 0) }
        var data = [Float](repeating: 0, count: total)
        data.withUnsafeMutableBufferPointer { buffer in
            guard var target = buffer.baseAddress else { return }
            for layer in deltaLayers.compactMap({ $0 }) {
                layer.save(into: target)
                target += layer.savedFloats
            }
        }
        return data
    }

    private func restoreStates(_ data: [Float]) {
        data.withUnsafeBufferPointer { buffer in
            guard var source = buffer.baseAddress else { return }
            for layer in deltaLayers.compactMap({ $0 }) {
                layer.restore(from: source)
                source += layer.savedFloats
            }
        }
    }

    /// KV キャッシュが今使っているメモリの目安（バイト）
    var cacheBytes: Int { length * config.kvBytesPerToken }

    // MARK: - 計算

    /// tokens を今の系列の後ろに足して計算し、最後のトークンの次の logits を返す。
    /// - Parameters:
    ///   - batch: 1 回にまとめて計算するトークン数
    ///   - progress: 何トークン読めたか（ここでエラーを投げると、そこで止まる。読めた分は KV キャッシュに残る）
    @discardableResult
    func evaluate(_ tokens: [Int], batch: Int, progress: ((Int) throws -> Void)?) throws -> [Float] {
        try validate(tokens)
        // 巻き戻したあとの読み直し
        if !pending.isEmpty {
            let replay = pending
            pending = []
            var offset = 0
            while offset < replay.count {
                let count = min(max(1, batch), replay.count - offset)
                _ = forward(Array(replay[offset..<(offset + count)]), wantsLogits: false)
                offset += count
            }
        }
        defer {
            // まとめて読み込んだ（プロンプトの）終わりの状態を覚えておく
            if config.hasRecurrentState && tokens.count > 1 { snapshot = (computed, saveStates()) }
        }
        var offset = 0
        var logits: [Float] = []
        while offset < tokens.count {
            let count = min(max(1, batch), tokens.count - offset)
            let isLast = offset + count == tokens.count
            let result = forward(Array(tokens[offset..<(offset + count)]), wantsLogits: isLast)
            if isLast { logits = result }
            offset += count
            try progress?(offset)
        }
        return logits
    }

    private func forward(_ tokens: [Int], wantsLogits: Bool) -> [Float] {
        let n = tokens.count, d = config.embeddingSize
        let start = computed
        let x = hidden.reserve(n * d)
        embed(tokens, start: start, into: x)
        let inputs = preparePerLayerInputs(tokens, embedded: x)
        prepareRotations(start: start, count: n)
        for index in layers.indices {
            runLayer(index, x: x, start: start, count: n, perLayerInputs: inputs)
            onLayerFinished?(index)
        }
        computed = start + n
        if config.hasRecurrentState { history.append(contentsOf: tokens) }
        guard wantsLogits else { return [] }
        return logits(from: x + (n - 1) * d)
    }

    private func embed(_ tokens: [Int], start: Int, into x: Out) {
        let d = config.embeddingSize
        for (index, token) in tokens.enumerated() {
            GGUFKernels.embeddingRow(globals.embedding, row: token, scale: config.embeddingScale, into: x + index * d)
        }
        guard let positions = globals.positions else { return }
        let row = scratch.reserve(d)
        for index in tokens.indices {
            GGUFKernels.embeddingRow(positions, row: start + index, scale: 1, into: row)
            MiniVector.add(x + index * d, row, x + index * d, d)
        }
    }

    /// 層ごとの入力（Gemma 4）: [トークン][層][perLayerInputSize]
    private func preparePerLayerInputs(_ tokens: [Int], embedded x: Out) -> In? {
        let size = config.perLayerInputSize
        guard size > 0, let table = globals.perLayerEmbedding, let projection = globals.perLayerProjection else { return nil }
        let n = tokens.count, d = config.embeddingSize, total = size * config.layerCount
        let inputs = perLayerInputs.reserve(n * total)
        // 埋め込みからの射影 × 1/√d を、層ごとに正規化する
        GGUFKernels.linear(projection, input: x, count: n, output: inputs, workers: workers)
        MiniVector.scale(inputs, 1 / Float(d).squareRoot(), inputs, n * total)
        GGUFKernels.rmsNorm(inputs, weight: globals.perLayerProjectionNorm, rows: n * config.layerCount, columns: size,
                            epsilon: config.normEpsilon, into: inputs)
        // トークンごとの表 × √size を足して、1/√2 を掛ける
        let rows = perLayerTokens.reserve(n * total)
        for (index, token) in tokens.enumerated() {
            GGUFKernels.embeddingRow(table, row: token, scale: Float(size).squareRoot(), into: rows + index * total)
        }
        MiniVector.add(inputs, rows, inputs, n * total)
        MiniVector.scale(inputs, 1 / Float(2).squareRoot(), inputs, n * total)
        return In(inputs)
    }

    private func runLayer(_ index: Int, x: Out, start: Int, count n: Int, perLayerInputs: In?) {
        let layer = layers[index]
        let d = config.embeddingSize
        // SmallThinker: 専門家の振り分けは、層の入力（正規化する前）から
        if let moe = layer.moe, let sizes = config.moe, sizes.routesFromLayerInput {
            linear(moe.router, bias: nil, input: x, count: n, output: earlyRouter.reserve(n * sizes.expertCount))
        }
        // 注意
        var attentionInput = In(x)
        if config.hasPreNorms {
            let h = normed.reserve(n * d)
            normalize(x, weight: layer.attentionNorm, bias: layer.attentionNormBias, rows: n, columns: d, into: h)
            attentionInput = In(h)
        }
        let out = projected.reserve(n * d)
        attention(index, input: attentionInput, start: start, count: n, into: out)
        finishBranch(out, postNorm: layer.postAttentionNorm, count: n)

        // FFN
        let ffn = feedForwardOut.reserve(n * d)
        if config.parallelResidual {
            var input = attentionInput
            if let norm = layer.feedForwardNorm {
                let h = normed2.reserve(n * d)
                normalize(x, weight: norm, bias: layer.feedForwardNormBias, rows: n, columns: d, into: h)
                input = In(h)
            }
            feedForward(index, input: input, count: n, into: ffn)
            finishBranch(ffn, postNorm: layer.postFeedForwardNorm, count: n)
            MiniVector.add(x, out, x, n * d)
            MiniVector.add(x, ffn, x, n * d)
        } else {
            MiniVector.add(x, out, x, n * d)
            var input = In(x)
            if config.hasPreNorms {
                let h = normed.reserve(n * d)
                normalize(x, weight: layer.feedForwardNorm, bias: layer.feedForwardNormBias, rows: n, columns: d, into: h)
                input = In(h)
            }
            feedForward(index, input: input, count: n, into: ffn)
            finishBranch(ffn, postNorm: layer.postFeedForwardNorm, count: n)
            MiniVector.add(x, ffn, x, n * d)
        }
        if let perLayerInputs { addPerLayerInput(index, x: x, inputs: perLayerInputs, count: n) }
        if layer.outputScale != 1 { MiniVector.scale(x, layer.outputScale, x, n * d) }
    }

    /// 注意・FFN の出力の仕上げ（後ろの正規化と倍率）
    private func finishBranch(_ out: Out, postNorm: In?, count n: Int) {
        let d = config.embeddingSize
        if let postNorm { normalize(out, weight: postNorm, bias: nil, rows: n, columns: d, into: out) }
        if config.residualScale != 1 { MiniVector.scale(out, config.residualScale, out, n * d) }
    }

    private func normalize(_ x: In, weight: In?, bias: In?, rows: Int, columns: Int, into output: Out, weightStride: Int = 0) {
        switch config.norm {
        case .rms:
            GGUFKernels.rmsNorm(x, weight: weight, rows: rows, columns: columns, epsilon: config.normEpsilon, into: output,
                                weightStride: weightStride)
            // RMSNorm にもバイアスがあれば足す（Phi-3.5-MoE。GPU の rms_norm も同じ）
            if let bias, weightStride == 0 { MiniMath.addBias(bias, to: output, rows: rows, columns: columns) }
        case .layer:
            GGUFKernels.layerNorm(x, weight: weight, bias: bias, rows: rows, columns: columns, epsilon: config.normEpsilon,
                                  into: output, weightStride: weightStride)
        }
    }

    private func linear(_ matrix: GGUFMatrix, bias: In?, input: In, count: Int, output: Out) {
        GGUFKernels.linear(matrix, input: input, count: count, output: output, workers: workers)
        if let bias { MiniMath.addBias(bias, to: output, rows: count, columns: matrix.rows) }
    }

    // MARK: - 注意

    private func attention(_ index: Int, input: In, start: Int, count n: Int, into out: Out) {
        let layer = layers[index], shape = shapes[index]
        if shape.convolution {
            convolve(index, input: input, start: start, count: n, into: out)
            return
        }
        if shape.deltaNet {
            deltaNet(index, input: input, count: n, into: out)
            return
        }
        let q = shape.querySize, kv = shape.kvSize
        let qs = queries.reserve(n * q)
        var outputGate: Out?
        if config.attentionOutputGate {
            // q の射影は、ヘッドごとに [q | ゲート] が並ぶ（Qwen3.5）
            let size = shape.headSize, heads = shape.headCount
            let full = scratch.reserve(n * 2 * q)
            linear(layer.query, bias: layer.queryBias, input: input, count: n, output: full)
            let gate = gateBuffer.reserve(n * q)
            for token in 0..<n {
                for head in 0..<heads {
                    let source = full + (token * heads + head) * 2 * size
                    (qs + (token * heads + head) * size).update(from: source, count: size)
                    (gate + (token * heads + head) * size).update(from: source + size, count: size)
                }
            }
            outputGate = gate
        } else {
            linear(layer.query, bias: layer.queryBias, input: input, count: n, output: qs)
            if config.qkvClamp > 0 { GGUFKernels.clamp(qs, count: n * q, limit: config.qkvClamp) }
        }
        if config.qkNormAfterRope { rotate(qs, heads: shape.headCount, layer: index, count: n) }
        if let norm = layer.queryNorm {
            normalizeHeads(qs, weight: norm, perHead: layer.queryNormPerHead, heads: shape.headCount, size: shape.headSize, count: n)
        }
        if !config.qkNormAfterRope { rotate(qs, heads: shape.headCount, layer: index, count: n) }
        MiniVector.scale(qs, config.attentionScale, qs, n * q)

        if shape.kvLayer == index, let keyMatrix = layer.key {
            let ks = newKeys.reserve(n * kv), vs = newValues.reserve(n * kv)
            linear(keyMatrix, bias: layer.keyBias, input: input, count: n, output: ks)
            if config.qkvClamp > 0 { GGUFKernels.clamp(ks, count: n * kv, limit: config.qkvClamp) }
            if let value = layer.value {
                linear(value, bias: layer.valueBias, input: input, count: n, output: vs)
                if config.qkvClamp > 0 { GGUFKernels.clamp(vs, count: n * kv, limit: config.qkvClamp) }
            } else {
                // Gemma 4: v が無ければ、正規化する前の k を使う
                vs.update(from: ks, count: n * kv)
            }
            if config.qkNormAfterRope { rotate(ks, heads: shape.kvHeadCount, layer: index, count: n) }
            if let norm = layer.keyNorm {
                normalizeHeads(ks, weight: norm, perHead: layer.keyNormPerHead, heads: shape.kvHeadCount, size: shape.headSize, count: n)
            }
            if config.hasValueNorm {
                GGUFKernels.rmsNorm(vs, weight: nil, rows: n * shape.kvHeadCount, columns: shape.headSize,
                                    epsilon: config.normEpsilon, into: vs)
            }
            if !config.qkNormAfterRope { rotate(ks, heads: shape.kvHeadCount, layer: index, count: n) }
            store(ks, vs, layer: index, start: start, count: n)
        }
        let attention = attended.reserve(n * q)
        attend(index, queries: qs, start: start, count: n, into: attention)
        if let outputGate {
            // 出力 × sigmoid(ゲート)
            for index in 0..<(n * q) { attention[index] *= 1 / (1 + Foundation.exp(-outputGate[index])) }
        }
        if let matrix = layer.attentionGate, let gate = config.attentionGate {
            applyAttentionGate(matrix, bias: layer.attentionGateBias, gate: gate, shape: shape, input: input, count: n, into: attention)
        }
        linear(layer.output, bias: layer.outputBias, input: attention, count: n, output: out)
    }

    /// 注意の出力 × f(W · x + ヘッドごとのバイアス)（AFMoE など。f は sigmoid か softplus、要素ごとかヘッドごと）
    private func applyAttentionGate(_ matrix: GGUFMatrix, bias: In?, gate: GGUFModelConfig.AttentionGate, shape: GGUFModelConfig.Layer,
                                    input: In, count n: Int, into attention: Out) {
        let q = shape.querySize, size = shape.headSize, rows = matrix.rows
        let values = attentionGateBuffer.reserve(n * rows)
        linear(matrix, bias: nil, input: input, count: n, output: values)
        for token in 0..<n {
            for index in 0..<q {
                let head = index / size
                var g = rows == q ? values[token * q + index] : values[token * rows + head]
                if let bias { g += bias[head] }
                let f = gate.softplus ? GGUFExperts.softplus(g) : 1 / (1 + Foundation.exp(-g))
                attention[token * q + index] *= f
            }
        }
    }

    /// Gated DeltaNet の層（Qwen3.5）
    private func deltaNet(_ index: Int, input: In, count n: Int, into out: Out) {
        let layer = layers[index]
        guard let state = deltaLayers[index], let weights = layer.delta, let kernel = layer.convolutionKernel else { return }
        let sizes = state.sizes
        let projected = deltaWork.projected.reserve(n * sizes.channels)
        linear(layer.query, bias: nil, input: input, count: n, output: projected)
        let z = deltaWork.z.reserve(n * sizes.valueSize)
        linear(weights.outputGate, bias: nil, input: input, count: n, output: z)
        let beta = deltaWork.beta.reserve(n * sizes.valueHeads)
        linear(weights.beta, bias: nil, input: input, count: n, output: beta)
        let decay = deltaWork.decay.reserve(n * sizes.valueHeads)
        linear(weights.alpha, bias: nil, input: input, count: n, output: decay)
        let core = deltaWork.core.reserve(n * sizes.valueSize)
        state.run(count: n, projected: projected, z: z, betaRaw: beta, alphaRaw: decay, weights: weights, kernel: kernel,
                  epsilon: config.normEpsilon, into: core, work: deltaWork)
        linear(layer.output, bias: nil, input: core, count: n, output: out)
    }

    /// 短い畳み込み（LFM2）: [b, c, x] = 射影、bx = b × x を位置ごとに覚え、
    /// 出力 = c × Σ_j 重み[j] × bx[位置 − (長さ − 1) + j] → 出力の射影
    private func convolve(_ index: Int, input: In, start: Int, count n: Int, into out: Out) {
        let layer = layers[index]
        guard let kernel = layer.convolutionKernel, let history = keys[index] else { return }
        let d = config.embeddingSize, length = config.convolutionLength
        let projected = queries.reserve(n * 3 * d)
        linear(layer.query, bias: nil, input: input, count: n, output: projected)
        for token in 0..<n {
            let row = projected + token * 3 * d
            MiniVector.multiply(row, row + 2 * d, history + (start + token) * d, d)
        }
        let mixed = attended.reserve(n * d)
        for token in 0..<n {
            let position = start + token
            let target = mixed + token * d
            for channel in 0..<d {
                var sum: Float = 0
                for offset in 0..<length {
                    let source = position - (length - 1) + offset
                    if source >= 0 { sum += kernel[channel * length + offset] * history[source * d + channel] }
                }
                target[channel] = sum
            }
            MiniVector.multiply(target, projected + token * 3 * d + d, target, d)
        }
        linear(layer.output, bias: nil, input: mixed, count: n, output: out)
    }

    /// q / k の正規化: 全体（OLMo 2）、ヘッドごとに同じ重み、ヘッドごとに違う重み（StableLM・Command R）
    private func normalizeHeads(_ x: Out, weight: In, perHead: Bool, heads: Int, size: Int, count n: Int) {
        if config.qkNormIsFull {
            normalize(x, weight: weight, bias: nil, rows: n, columns: heads * size, into: x)
        } else if perHead {
            for token in 0..<n {
                let row = x + token * heads * size
                normalize(row, weight: weight, bias: nil, rows: heads, columns: size, into: row, weightStride: size)
            }
        } else {
            normalize(x, weight: weight, bias: nil, rows: n * heads, columns: size, into: x)
        }
    }

    private func store(_ newKeys: In, _ newValues: In, layer: Int, start: Int, count: Int) {
        guard let keyCache = keys[layer], let valueCache = values[layer] else { return }
        let shape = shapes[layer]
        let size = shape.headSize, groups = shape.kvHeadCount
        for group in 0..<groups {
            let keyBase = keyCache + (group * maxContext + start) * size
            let valueBase = valueCache + (group * maxContext + start) * size
            for index in 0..<count {
                (keyBase + index * size).update(from: newKeys + (index * groups + group) * size, count: size)
                (valueBase + index * size).update(from: newValues + (index * groups + group) * size, count: size)
            }
        }
    }

    private func attend(_ layer: Int, queries: In, start: Int, count: Int, into output: Out) {
        let shape = shapes[layer]
        guard let keyCache = keys[shape.kvLayer], let valueCache = values[shape.kvLayer] else {
            output.update(repeating: 0, count: count * shape.querySize)
            return
        }
        let size = shape.headSize, q = shape.querySize
        let total = start + count
        let groupSize = shape.headCount / shape.kvHeadCount
        let window = shape.sliding ? config.slidingWindow : 0
        let score = scores.reserve(count * total)
        for head in 0..<shape.headCount {
            let group = head / groupSize
            let keyBase = keyCache + group * maxContext * size
            let valueBase = valueCache + group * maxContext * size
            // スコア [count × total] = Q · Kᵀ
            MiniMath.gemm(transA: false, transB: true, m: count, n: total, k: size, alpha: 1,
                          a: queries + head * size, lda: q, b: keyBase, ldb: size, beta: 0, c: score, ldc: total)
            for index in 0..<count {
                let position = start + index
                let first = window > 0 ? max(0, position - window + 1) : 0
                let row = score + index * total
                let visible = position - first + 1
                if config.attentionSoftcap > 0 { GGUFKernels.softcap(row + first, count: visible, cap: config.attentionSoftcap) }
                if let sinks = layers[layer].attentionSinks {
                    GGUFKernels.softmax(row + first, count: visible, sink: sinks[head])
                } else {
                    GGUFKernels.softmax(row + first, count: visible)
                }
                // 見えない位置（窓より前・自分より後ろ）は 0
                if first > 0 { MiniVector.fillZero(row, first) }
                if position + 1 < total { MiniVector.fillZero(row + position + 1, total - position - 1) }
            }
            // 出力 [count × size] = 重み · V
            MiniMath.gemm(transA: false, transB: false, m: count, n: size, k: total, alpha: 1,
                          a: score, lda: total, b: valueBase, ldb: size, beta: 0, c: output + head * size, ldc: q)
        }
    }

    // MARK: - FFN

    private func feedForward(_ index: Int, input: In, count n: Int, into out: Out) {
        let layer = layers[index]
        if let moe = layer.moe, let sizes = config.moe {
            mixtureOfExperts(index, weights: moe, sizes: sizes, input: input, count: n, into: out)
            return
        }
        let ff = shapes[index].feedForwardSize
        let work = scratch.reserve(n * ff)
        let up = upBuffer.reserve(n * ff)
        linear(layer.up, bias: layer.upBias, input: input, count: n, output: up)
        if let gateMatrix = layer.gate {
            let gate = gateBuffer.reserve(n * ff)
            linear(gateMatrix, bias: layer.gateBias, input: input, count: n, output: gate)
            GGUFKernels.gatedActivation(config.activation, gate: gate, up: up, count: n * ff, scratch: work)
            linear(layer.down, bias: layer.downBias, input: gate, count: n, output: out)
        } else {
            GGUFKernels.activate(config.activation, up, count: n * ff, scratch: work)
            linear(layer.down, bias: layer.downBias, input: up, count: n, output: out)
        }
    }

    // MARK: - 専門家の混合（MoE）

    /// 振り分けから専門家を選び（GGUFExperts.choose）、その専門家の FFN の出力を重み付きで足す（llama.cpp の build_moe_ffn）。
    /// 専門家ごとに、その専門家を選んだトークンをまとめて計算する。routerLogits があれば、振り分けはそれを使う（SmallThinker）
    private func mixtureOfExperts(_ index: Int, weights moe: GGUFMoEWeights, sizes: GGUFModelConfig.MoE,
                                  input: In, count n: Int, into out: Out) {
        let d = config.embeddingSize, experts = sizes.expertCount
        let used = max(1, min(experts, expertsUsedOverride ?? sizes.expertsUsed))
        let router = routerBuffer.reserve(n * experts)
        if sizes.routesFromLayerInput {
            router.update(from: earlyRouter.pointer, count: n * experts)
        } else {
            linear(moe.router, bias: nil, input: input, count: n, output: router)
        }
        // 専門家ごとに、選んだトークンと重みを集める
        var members = [[GGUFExperts.Choice]](repeating: [], count: experts)
        for token in 0..<n {
            let chosen = GGUFExperts.choose(router + token * experts, sizes: sizes, used: used, routerBias: moe.routerBias,
                                            selectionBias: moe.selectionBias)
            for item in chosen { members[item.expert].append(GGUFExperts.Choice(expert: token, weight: item.weight)) }
        }
        MiniVector.fillZero(out, n * d)
        for expert in 0..<experts where !members[expert].isEmpty {
            runExpert(index, expert: expert, weights: moe, sizes: sizes, members: members[expert], input: input, into: out)
        }
        addSharedExpert(moe, sizes: sizes, input: input, count: n, into: out)
    }

    /// 専門家 1 つの FFN を、それを選んだトークン（members の expert はトークンの番号）について計算して、重み付きで out に足す
    private func runExpert(_ index: Int, expert: Int, weights moe: GGUFMoEWeights, sizes: GGUFModelConfig.MoE,
                           members: [GGUFExperts.Choice], input: In, into out: Out) {
        let d = config.embeddingSize, ff = shapes[index].feedForwardSize, m = members.count
        let rows = gathered.reserve(m * d)
        for (slot, member) in members.enumerated() {
            (rows + slot * d).update(from: input + member.expert * d, count: d)
            // Llama 4: 重みは入力に掛ける
            if sizes.weightsBeforeFeedForward { MiniVector.scale(rows + slot * d, member.weight, rows + slot * d, d) }
        }
        let (gate, up, down) = moe.expert(expert, feedForward: ff, embedding: d)
        let upRows = upBuffer.reserve(m * ff), gateRows = gateBuffer.reserve(m * ff)
        linear(up, bias: nil, input: rows, count: m, output: upRows)
        linear(gate, bias: nil, input: rows, count: m, output: gateRows)
        if let bias = moe.upBias { MiniMath.addBias(bias + expert * ff, to: upRows, rows: m, columns: ff) }
        if let bias = moe.gateBias { MiniMath.addBias(bias + expert * ff, to: gateRows, rows: m, columns: ff) }
        expertActivation(sizes.activation, clampLimit: sizes.clampLimit, clampsGate: sizes.clampsGate, gate: gateRows, up: upRows,
                         count: m * ff)
        let result = expertOut.reserve(m * d)
        linear(down, bias: moe.downBias.map { $0 + expert * d }, input: gateRows, count: m, output: result)
        for (slot, member) in members.enumerated() {
            let weight: Float = sizes.weightsBeforeFeedForward ? 1 : member.weight
            MiniVector.scaleAdd(result + slot * d, weight, out + member.expert * d, out + member.expert * d, d)
        }
        if index < expertUse.count, expert < expertUse[index].count { expertUse[index][expert] += m }
        onExpertFinished?(index, expert)
    }

    /// 共通の専門家（いつも使う）を out に足す（ゲートがあれば sigmoid(w · x) を掛ける）
    private func addSharedExpert(_ moe: GGUFMoEWeights, sizes: GGUFModelConfig.MoE, input: In, count n: Int, into out: Out) {
        guard sizes.sharedFeedForward > 0, let sharedGate = moe.sharedGate, let sharedUp = moe.sharedUp,
              let sharedDown = moe.sharedDown else { return }
        let d = config.embeddingSize, size = sharedUp.rows
        let upRows = upBuffer.reserve(n * size), gateRows = gateBuffer.reserve(n * size)
        linear(sharedUp, bias: nil, input: input, count: n, output: upRows)
        linear(sharedGate, bias: nil, input: input, count: n, output: gateRows)
        let activation: GGUFModelConfig.MoE.Activation = sizes.activation == .swigluOAI ? .silu : sizes.activation
        expertActivation(activation, clampLimit: 0, gate: gateRows, up: upRows, count: n * size)
        let result = expertOut.reserve(n * d)
        linear(sharedDown, bias: nil, input: gateRows, count: n, output: result)
        for token in 0..<n {
            var scale: Float = 1
            if let gateWeights = moe.sharedRouter {
                scale = 1 / (1 + Foundation.exp(-MiniMath.dot(gateWeights, input + token * d, count: d)))
            }
            MiniVector.scaleAdd(result + token * d, scale, out + token * d, out + token * d, d)
        }
        // Cohere2 MoE: (専門家 + 共通の専門家) × 0.5
        if sizes.sharedMixScale != 1 { MiniVector.scale(out, sizes.sharedMixScale, out, n * d) }
    }

    /// gate = act(gate) × up。SiLU（抑えない）と GELU は、まとめて計算する速いほうを使う
    private func expertActivation(_ activation: GGUFModelConfig.MoE.Activation, clampLimit: Float, clampsGate: Bool = false,
                                  gate: Out, up: In, count: Int) {
        switch activation {
        case .silu where clampLimit == 0:
            GGUFKernels.gatedActivation(.silu, gate: gate, up: up, count: count, scratch: scratch.reserve(count))
        case .gelu:
            GGUFKernels.gatedActivation(.gelu, gate: gate, up: up, count: count, scratch: scratch.reserve(count))
        default:
            GGUFExperts.activate(activation, clampLimit: clampLimit, clampsGate: clampsGate, gate: gate, up: up, count: count)
        }
    }

    /// 層ごとの入力を足す（Gemma 4）
    private func addPerLayerInput(_ index: Int, x: Out, inputs: In, count n: Int) {
        let layer = layers[index]
        guard let inputGate = layer.inputGate, let projection = layer.projection else { return }
        let size = config.perLayerInputSize, total = size * config.layerCount, d = config.embeddingSize
        let gate = perLayerWork.reserve(n * size)
        linear(inputGate, bias: nil, input: x, count: n, output: gate)
        GGUFKernels.activate(.gelu, gate, count: n * size, scratch: scratch.reserve(n * size))
        for token in 0..<n {
            MiniVector.multiply(gate + token * size, inputs + token * total + index * size, gate + token * size, size)
        }
        let out = feedForwardOut.reserve(n * d)
        linear(projection, bias: nil, input: gate, count: n, output: out)
        GGUFKernels.rmsNorm(out, weight: layer.perLayerPostNorm, rows: n, columns: d, epsilon: config.normEpsilon, into: out)
        MiniVector.add(x, out, x, n * d)
    }

    // MARK: - 出力

    private func logits(from last: Out) -> [Float] {
        let d = config.embeddingSize
        let h = normed.reserve(d)
        normalize(last, weight: globals.outputNorm, bias: globals.outputNormBias, rows: 1, columns: d, into: h)
        lastHidden = Array(UnsafeBufferPointer(start: h, count: d))
        var result = [Float](repeating: 0, count: max(config.vocabSize, globals.output.rows))
        result.withUnsafeMutableBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return }
            GGUFKernels.linear(globals.output, input: h, count: 1, output: base, workers: workers)
            GGUFLogits.finish(base, computedRows: globals.output.rows, config: config, bias: globals.outputBias)
        }
        if result.count > config.vocabSize { result.removeLast(result.count - config.vocabSize) }
        return result
    }

    // MARK: - 先読み（MTP）

    /// tokens をまとめて計算し、どの位置の logits と隠れ状態（出力層の前）も返す（先読みの確かめに使う）
    func evaluateAll(_ tokens: [Int]) throws -> (logits: [[Float]], hidden: [[Float]]) {
        try validate(tokens)
        guard !tokens.isEmpty else { return ([], []) }
        guard !config.hasRecurrentState else { throw GGUFError.invalid("evaluateAll on a recurrent model") }
        let n = tokens.count, d = config.embeddingSize
        _ = forward(tokens, wantsLogits: false)
        let x = hidden.pointer
        var logits: [[Float]] = [], states: [[Float]] = []
        for row in 0..<n {
            logits.append(self.logits(from: x + row * d))
            states.append(lastHidden)
        }
        return (logits, states)
    }

    // MARK: - RoPE

    /// 位置 start ..< start + count の cos / sin を用意する
    private func prepareRotations(start: Int, count: Int) {
        fill(fullRope, cos: fullCos, sin: fullSin, start: start, count: count)
        fill(slidingRope, cos: slidingCos, sin: slidingSin, start: start, count: count)
    }

    private func fill(_ table: GGUFRope.Table, cos cosBuffer: GGUFBuffer, sin sinBuffer: GGUFBuffer, start: Int, count: Int) {
        let pairs = table.pairs
        guard pairs > 0 else { return }
        let angle = angles.reserve(pairs)
        let cos = cosBuffer.reserve(count * pairs), sin = sinBuffer.reserve(count * pairs)
        table.frequencies.withUnsafeBufferPointer { frequency in
            guard let base = frequency.baseAddress else { return }
            for index in 0..<count {
                MiniVector.scale(base, Float(start + index), angle, pairs)
                GGUFKernels.cosSin(angle, count: pairs, cos: cos + index * pairs, sin: sin + index * pairs)
            }
        }
        if table.magnitude != 1 {
            MiniVector.scale(cos, table.magnitude, cos, count * pairs)
            MiniVector.scale(sin, table.magnitude, sin, count * pairs)
        }
    }

    /// [count][heads][headSize] の各ヘッドを、その位置の角度で回転させる（その層で RoPE を使わなければ何もしない）
    private func rotate(_ vectors: Out, heads: Int, layer: Int, count: Int) {
        let shape = shapes[layer]
        guard shape.usesRope else { return }
        let table = shape.sliding ? slidingRope : fullRope
        let pairs = table.pairs
        guard pairs > 0 else { return }
        let cos = (shape.sliding ? slidingCos : fullCos).pointer
        let sin = (shape.sliding ? slidingSin : fullSin).pointer
        let size = shape.headSize
        let work = scratch.reserve(2 * pairs)
        for index in 0..<count {
            for head in 0..<heads {
                GGUFKernels.rotate(vectors + (index * heads + head) * size, pairs: pairs, split: config.ropePairsAreSplit,
                                   cos: cos + index * pairs, sin: sin + index * pairs, scratch: work)
            }
        }
    }
}

extension GGUFModel: GGUFDraftSource {
    func embeddingRow(_ token: Int, into output: UnsafeMutablePointer<Float>) {
        GGUFKernels.embeddingRow(globals.embedding, row: token, scale: 1, into: output)
    }

    func draftCache(layer: Int) -> (keys: UnsafePointer<Float>, values: UnsafePointer<Float>)? {
        guard layer >= 0, layer < shapes.count, shapes[layer].kvHeadCount == 1 else { return nil }
        let source = shapes[layer].kvLayer
        guard let key = keys[source], let value = values[source] else { return nil }
        return (UnsafePointer(key), UnsafePointer(value))
    }
}

extension GGUFModel: GGUFSpeculativeEvaluator {
    /// 先読み用のモデルをつなぐ
    func attachDrafter(store: GGUFWeightStore) throws {
        drafter = try GGUFDrafter(store: store, target: config)
    }

    var canDraft: Bool { drafter != nil }

    func draft(after token: Int, hidden: [Float], count: Int) throws -> [Int] {
        drafter?.draft(after: token, hidden: hidden, position: length, count: count, target: self) ?? []
    }

    func verify(_ tokens: [Int]) throws {
        verifyStart = length
        verified = try evaluateAll(tokens)
    }

    func verifiedLogits(_ index: Int) -> [Float] {
        index < verified.logits.count ? verified.logits[index] : []
    }

    func accept(_ count: Int) {
        guard count < verified.hidden.count else { return }
        truncate(to: verifyStart + count + 1)
        lastHidden = verified.hidden[count]
    }
}
