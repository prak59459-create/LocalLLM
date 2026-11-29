#if canImport(Metal)
import Foundation
import Metal

/// シェーダーに渡す値（GGUFMetalSource の Args と同じ並び。すべて 4 バイト）
struct GGUFMetalArgs {
    var rows: UInt32 = 0
    var columns: UInt32 = 0
    var count: UInt32 = 0
    var inOffset: UInt32 = 0
    var inStride: UInt32 = 0
    var outOffset: UInt32 = 0
    var outStride: UInt32 = 0
    var weightSkip: UInt32 = 0
    var flags: UInt32 = 0
    var heads: UInt32 = 0
    var kvHeads: UInt32 = 0
    var size: UInt32 = 0
    var total: UInt32 = 0
    var start: UInt32 = 0
    var window: UInt32 = 0
    var pairs: UInt32 = 0
    var epsilon: Float = 0
    var scale: Float = 0
    var softcap: Float = 0
    /// 足し算の倍率など（計算ごとの意味は GGUFMetalSource を見る）
    var extra: Float = 0
    var auxOffset: UInt32 = 0
    var auxStride: UInt32 = 0
    /// 4・5 ビットの線形層: 1 つの行の組の列を分けて受け持つ SIMD グループの数（GGUFMetalSource.split(rows:columns:)）
    var split: UInt32 = 0
}

enum GGUFMetalError: Error, LocalizedError, Equatable {
    /// GPU で計算する用意ができない（GPU が無い・この形のモデルには対応していない など）
    case unavailable(String)
    /// 計算の途中で GPU が失敗した（アプリが裏に回った など）
    case failed(String)

    var errorDescription: String? {
        switch self {
        case .unavailable(let detail):
            return L("GPU で計算できません: \(detail)", "Cannot compute on the GPU: \(detail)")
        case .failed(let detail):
            return L("GPU の計算が失敗しました: \(detail)", "GPU computation failed: \(detail)")
        }
    }
}

/// GGUF から変換した重みで、トランスフォーマーの計算を GPU（Metal）で行う。計算の流れは GGUFModel（CPU）と同じ。
///
/// - 重みは保存ファイルをメモリに対応づけたものを、そのまま GPU から読む（コピーしない）。
/// - 1 回の計算（1 トークン、または読み込みの 1 まとまり）を 1 つの命令列にして GPU に渡し、終わるのを待つ。
/// - 埋め込み・層ごとの入力の表を引くのと、RoPE の表を作るのは CPU で行う。
/// - スレッドセーフではないので、1 つの場所から順番に使う。
final class GGUFMetalModel: GGUFEvaluator {
    typealias Kernel = GGUFMetalSource.Kernel
    private typealias Flag = GGUFMetalSource.Flag

    /// GPU から読む重み
    private struct Weights {
        var buffer: MTLBuffer
        /// バインドする位置（バイト）
        var offset: Int
        /// そこから重みの先頭までのずれ（バイト）
        var skip: Int
        var rows: Int
        var columns: Int
        var isInt8: Bool
        /// vectors の中の位置（Float の個数）。無ければ nil
        var scales: Int?
        var bias: Int?
        /// 4・5 ビット（GGUFGroupQuant）のときの、5 ビット目の面（5 ビットだけ）と倍率・下限の面
        var groupBits = 0
        var high: (buffer: MTLBuffer, offset: Int)? = nil
        var params: (buffer: MTLBuffer, offset: Int)? = nil
    }

    /// 正規化の重み（vectors の中の位置）
    private struct Norm {
        var weight: Int?
        var bias: Int?
        /// ヘッドごとに違う重みのときのヘッド数（1 なら全部の行で同じ）
        var heads = 1
    }

    private struct Layer {
        var attentionNorm: Norm?
        var query: Weights
        var key: Weights?
        var value: Weights?
        var output: Weights
        var queryNorm: Norm?
        var keyNorm: Norm?
        var postAttentionNorm: Norm?
        var feedForwardNorm: Norm?
        var gate: Weights?
        var up: Weights
        var down: Weights
        var postFeedForwardNorm: Norm?
        var inputGate: Weights?
        var projection: Weights?
        var perLayerPostNorm: Norm?
        var outputScale: Float
        /// 短い畳み込みの重み（LFM2。vectors の中の位置）
        var convolutionKernel: Int?
        /// Gated DeltaNet の層（Qwen3.5）の重み（query は q・k・v をまとめた射影、output は出力の射影）
        var delta: DeltaWeights?
        /// 専門家の混合（MoE）の層の重み（このとき gate・up・down は使わない）
        var experts: Experts?
        /// 注意の出力のゲート（attn_gate。AFMoE など）と、そのヘッドごとのバイアス（vectors の中の位置）
        var attentionGate: Weights?
        var attentionGateBias: Int?
        /// 注意のシンク（ヘッドごと。vectors の中の位置）
        var attentionSinks: Int?
    }

    /// 専門家の重み（gate・up・down のどれか。GPU から読む面）
    private struct ExpertMatrix {
        /// 0 = Float32、8 = 8 ビット（行ごとの倍率 scales）、4・5 = 4・5 ビットの組（倍率と下限 params、5 ビット目 high）
        var format: Int
        var data: Binding
        var params: Binding?
        var high: Binding?
        var scales: Binding?
    }

    /// 専門家の混合（MoE）の層の重み（vectors の中の位置は Float の個数）
    private struct Experts {
        /// 振り分け [専門家][d]（Float32）と、そのバイアス・選ぶときだけ足すバイアス
        var router: Weights
        var routerBias: Int?
        var selectionBias: Int?
        var gate: ExpertMatrix
        var up: ExpertMatrix
        var down: ExpertMatrix
        /// gate・up の、専門家 1 つの行の数と、up の行のずれ（まとめてあれば 2ff と ff）
        var expertRows: Int
        var upOffset: Int
        /// 専門家ごとのバイアス（gpt-oss）
        var gateBias: Binding?
        var upBias: Binding?
        var downBias: Binding?
        /// 共通の専門家と、そのゲート（sigmoid(w · x)）
        var sharedGate: Weights?
        var sharedUp: Weights?
        var sharedDown: Weights?
        var sharedRouter: Int?
    }

    /// 専門家の混合の作業用（1 回のまとまりのトークン数 × 使う専門家の数ぶん）
    private struct ExpertWork {
        /// 振り分けの値 [トークン][専門家]・選んだ専門家と重み [トークン][used]・専門家ごとに集めたもの（moe_plan）
        let logits: MTLBuffer, ids: MTLBuffer, weights: MTLBuffer, plan: MTLBuffer
        /// 専門家の gate・up の出力 [トークン × used][ff] と、down の出力 [トークン × used][d]
        let hidden: MTLBuffer, outputs: MTLBuffer
        /// 1 トークンで使う専門家の数
        let used: Int
    }

    /// Gated DeltaNet の層の、注意の代わりの部分の重み（vectors の中の位置は Float の個数）
    private struct DeltaWeights {
        /// z（出力の正規化のあとに silu(z) を掛ける）・β・減衰の射影
        var outputGate: Weights
        var beta: Weights
        var alpha: Weights
        var timeStepBias: Int
        var decay: Int
        /// 出力のヘッドごとの RMSNorm の重み（どのヘッドも同じ）
        var norm: Norm
        /// 短い畳み込みの重み [チャンネル][長さ]
        var kernel: Int
    }

    /// Gated DeltaNet の計算の作業用（1 回のまとまりのトークン数ぶん）
    private struct DeltaWork {
        let projected: MTLBuffer, mixed: MTLBuffer, z: MTLBuffer, beta: MTLBuffer, alpha: MTLBuffer, core: MTLBuffer
    }

    /// GPU に渡したメモリの範囲（同じ範囲を二重に渡さないため）
    private struct Window {
        var start: UInt
        var end: UInt
        var buffer: MTLBuffer
    }

    let config: GGUFModelConfig
    let maxContext: Int
    /// KV キャッシュ（と DeltaNet の状態）に入っているトークン数
    private(set) var computed = 0
    /// 入っているトークン数（DeltaNet のモデルを巻き戻したときは、次の計算の前に読み直す分も含む）
    var length: Int { computed + pending.count }

    /// Gated DeltaNet（Qwen3.5）の層ごとの状態（記憶 S と畳み込みの直前の入力。位置によらない大きさ。ほかの層は nil）。
    /// 状態は巻き戻せないので、読んだトークン（history）を覚えておき、巻き戻すときは、プロンプトを読み終えたときに
    /// 写しておいた状態（無ければ最初）に戻して、そこから読み直す（pending。CPU の GGUFModel と同じ）
    private var deltaStates: [MTLBuffer?] = []
    private var deltaHistories: [MTLBuffer?] = []
    private var deltaWork: DeltaWork?
    private var history: [Int] = []
    private var pending: [Int] = []
    private var snapshot: (position: Int, states: [MTLBuffer?], histories: [MTLBuffer?])?
    /// 注意の出力のゲート（Qwen3.5）: q とゲートをまとめた射影と、分けたゲート
    private let queryGate: MTLBuffer, outputGate: MTLBuffer
    /// 重みをコピーせずに GPU へ渡せたか（false のときはコピーしている）
    private(set) var usesMappedWeights = true
    /// 最後の計算で GPU が動いていた時間（秒。速さを調べる用）
    private(set) var lastGPUSeconds = 0.0
    /// 最後に logits を計算した位置（受け入れたあとは、最後に受け入れた位置）の、出力層の前の隠れ状態（先読みの入力）
    private(set) var lastHidden: [Float] = []
    /// 先読み用のモデル（つないだときだけ）と、まとめて確かめた結果
    private var drafter: Drafter?
    private var verifiedLogitsBuffer: MTLBuffer?
    private var verifiedHidden: [[Float]] = []
    private var verifyStart = 0
    let deviceName: String

    private let store: GGUFWeightStore
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private var pipelines: [Kernel: MTLComputePipelineState] = [:]

    private var windows: [Window] = []
    private var copiedBytes = 0
    /// 層ごとの重みの範囲と、出力層の範囲（RAM に入りきらないとき、計算の前に先に読んでおいてもらう）。
    /// 別のスレッドに渡すので、アドレスを数で持つ
    private typealias Span = (address: UInt, count: Int)
    private var layerSpans: [[Span]] = []
    private var outputSpans: [Span] = []

    private static func spans(_ regions: [GGUFPages.Region]) -> [Span] {
        regions.map { (UInt(bitPattern: $0.start), $0.count) }
    }
    /// 計算のたびに、これから使う重みを先に読んでおくよう OS に頼むか（重みが RAM に入りきらないときだけ。GGUFModelFactory が決める）。
    /// 入りきらないと、OS が捨てた分を GPU が使う直前に読み直すので、そのあいだ GPU が待つ。先に頼んでおけば、
    /// 前の層を計算しているあいだに次の層が読まれる
    var prefetchesWeights = false
    private let prefetchQueue = DispatchQueue(label: "LocalLLM.prefetch", qos: .userInitiated)
    /// 正規化の重み・バイアス・行ごとの倍率をまとめたもの
    private var pool: [Float] = [0, 0, 0, 0]
    private var vectors: MTLBuffer

    private let shapes: [GGUFModelConfig.Layer]
    private var layers: [Layer] = []
    private let globals: GGUFGlobalWeights
    private var outputWeights: Weights?
    private var outputNorm = Norm()
    private var perLayerProjection: Weights?
    private var perLayerProjectionNorm = Norm()

    private let fullRope: GGUFRope.Table
    private let slidingRope: GGUFRope.Table

    /// 1 回の命令列で計算するトークン数の上限
    let batchCapacity: Int
    private let hidden: MTLBuffer, normed: MTLBuffer, normed2: MTLBuffer, queries: MTLBuffer, attended: MTLBuffer
    private let projected: MTLBuffer, feedForwardOut: MTLBuffer
    private let gateBuffer: MTLBuffer, upBuffer: MTLBuffer, logits: MTLBuffer
    private let rotation: MTLBuffer, slidingRotation: MTLBuffer
    /// 層ごとの入力（Gemma 4）: [トークン][層][大きさ] と、トークンごとの表、1 層ぶんの作業用
    private let perLayerInputs: MTLBuffer, perLayerTokens: MTLBuffer, perLayerWork: MTLBuffer
    /// k・v を Float で計算しておく場所（正規化と RoPE のあと、半精度にして KV キャッシュに写す）
    private let stagedKeys: MTLBuffer, stagedValues: MTLBuffer
    private var scores: MTLBuffer
    private var scoresCapacity: Int

    /// 層ごとの KV キャッシュ: [位置][kvHead][headSize]（cacheInHalf なら半精度。畳み込みの層は Float）。借りる層は nil。
    /// 足りなくなったら大きくする
    private var keys: [MTLBuffer?] = []
    private var values: [MTLBuffer?] = []
    private var cacheCapacity = 0
    /// KV キャッシュを用意してあるトークン数（読む前にまとめて用意したかを見る）
    var reservedTokens: Int { cacheCapacity }
    /// KV キャッシュを半精度で置くか（Float の半分のメモリ。llama.cpp の既定と同じ）。作るときの halfPrecisionCache
    let cacheInHalf: Bool
    /// これから作るモデルの KV キャッシュを半精度にするか（ふだんは true。Float の KV キャッシュで計算した正解と比べるテストだけ false）
    static var halfPrecisionCache = true

    /// スコア用のメモリの上限（Float の個数）
    private static let scoresBudget = 16 * 1024 * 1024
    /// 最初に用意する KV キャッシュのトークン数
    private static let initialCache = 512

    static var isAvailable: Bool { MTLCreateSystemDefaultDevice() != nil }

    init(store: GGUFWeightStore, maxContext: Int? = nil, device: MTLDevice? = nil) throws {
        guard let device = device ?? MTLCreateSystemDefaultDevice() else { throw GGUFMetalError.unavailable("no Metal device") }
        guard let queue = device.makeCommandQueue() else { throw GGUFMetalError.unavailable("command queue") }
        let config = store.config
        let shapes = config.layers
        // 専門家の混合（MoE）: 振り分けは threadgroup 1 つで計算するので、専門家・組の数に上限がある
        if let moe = config.moe {
            guard moe.expertCount <= GGUFMetalSource.moeMaxExperts, moe.groupCount <= GGUFMetalSource.moeMaxGroups,
                  config.embeddingSize % 16 == 0, shapes.allSatisfy({ !$0.moe || $0.feedForwardSize % 16 == 0 }) else {
                throw GGUFMetalError.unavailable("mixture of experts (\(moe.expertCount) experts)")
            }
        }
        // Gated DeltaNet（Qwen3.5）: キーのヘッドの大きさは 8〜256 の 2 のべき乗、畳み込みの長さは 9 まで
        if let delta = config.deltaNet {
            guard GGUFMetalSource.deltaRecurrence(keyHeadSize: delta.keyHeadSize) != nil, delta.convolutionLength >= 1,
                  delta.convolutionLength <= 9, delta.keyHeads > 0, delta.valueHeads > 0 else {
                throw GGUFMetalError.unavailable("Gated DeltaNet size \(delta.keyHeadSize)")
            }
        }
        // 注意の足し合わせは、ヘッドの大きさ ÷ 4 個のスレッドを 1 つの threadgroup に入れる（256 まで）
        for shape in shapes where !shape.deltaNet
            && (shape.headSize % 4 != 0 || shape.headSize > 1024 || shape.kvHeadCount == 0 || shape.headCount % shape.kvHeadCount != 0) {
            throw GGUFMetalError.unavailable("head size \(shape.headSize)")
        }
        self.store = store
        self.device = device
        self.queue = queue
        self.config = config
        self.shapes = shapes
        cacheInHalf = Self.halfPrecisionCache
        deviceName = device.name
        self.maxContext = max(8, min(config.contextLength, maxContext ?? config.contextLength))
        let globals = try GGUFGlobalWeights(store: store, config: config)
        self.globals = globals
        let ropeFactors = globals.ropeFactors(context: self.maxContext, config: config)
        fullRope = GGUFRope.table(config: config, sliding: false, factors: ropeFactors)
        slidingRope = GGUFRope.table(config: config, sliding: true, factors: ropeFactors)

        let capacity = Self.batchCapacity(config: config)
        batchCapacity = capacity
        // 共通の専門家の FFN は、層の FFN（専門家 1 つ）より大きいことがある
        let d = config.embeddingSize, ff = max(config.maxFeedForwardSize, config.moe?.sharedFeedForward ?? 0), q = config.maxQuerySize
        let perLayerTotal = config.perLayerInputSize * config.layerCount
        hidden = try Self.floats(device, capacity * d)
        normed = try Self.floats(device, capacity * d)
        normed2 = try Self.floats(device, capacity * d)
        queries = try Self.floats(device, capacity * q)
        attended = try Self.floats(device, capacity * max(q, d))
        projected = try Self.floats(device, capacity * d)
        feedForwardOut = try Self.floats(device, capacity * d)
        gateBuffer = try Self.floats(device, capacity * max(ff, 3 * d))
        upBuffer = try Self.floats(device, capacity * ff)
        logits = try Self.floats(device, max(config.vocabSize, globals.output.rows))
        rotation = try Self.floats(device, capacity * max(fullRope.pairs, 1) * 2)
        slidingRotation = try Self.floats(device, capacity * max(slidingRope.pairs, 1) * 2)
        perLayerInputs = try Self.floats(device, capacity * perLayerTotal)
        perLayerTokens = try Self.floats(device, capacity * perLayerTotal)
        perLayerWork = try Self.floats(device, capacity * config.perLayerInputSize)
        let widestKV = shapes.map(\.kvSize).max() ?? 0
        stagedKeys = try Self.floats(device, capacity * widestKV)
        stagedValues = try Self.floats(device, capacity * widestKV)
        queryGate = try Self.floats(device, config.attentionOutputGate ? capacity * 2 * q : 4)
        let gated = config.attentionOutputGate || config.attentionGate != nil
        outputGate = try Self.floats(device, gated ? capacity * q : 4)
        scoresCapacity = 64 * 1024
        scores = try Self.floats(device, scoresCapacity)
        vectors = try Self.floats(device, 4)

        try makePipelines()
        try bindWeights()
        try makeDeltaNet(capacity: capacity)
        try makeExpertWork()
        try allocateCache(min(self.maxContext, Self.initialCache))
    }

    /// 1 トークンで使う専門家の数を、モデルの既定から変える（MoE だけ。nil なら既定）。
    /// 少なくすると速くなるが、答えの質は下がる
    var expertsUsedOverride: Int? {
        didSet { try? makeExpertWork() }
    }

    private var expertWork: ExpertWork?

    /// 1 トークンで使う専門家の数（振り分けの計算の上限まで）
    private var expertsUsed: Int {
        guard let moe = config.moe else { return 0 }
        let wanted = max(1, expertsUsedOverride ?? moe.expertsUsed)
        return min(moe.expertCount, GGUFMetalSource.moeMaxUsed, wanted)
    }

    /// 専門家の混合の作業用のメモリを用意する（使う専門家の数が変わったら作り直す）
    private func makeExpertWork() throws {
        guard let moe = config.moe else { return }
        let used = expertsUsed, capacity = batchCapacity
        if expertWork?.used == used { return }
        var ff = 0
        for shape in shapes where shape.moe { ff = max(ff, shape.feedForwardSize) }
        let entries: Int = capacity * used
        let logits = try Self.floats(device, capacity * moe.expertCount)
        let ids = try Self.floats(device, entries)
        let weights = try Self.floats(device, entries)
        let plan = try Self.floats(device, 1 + 3 * moe.expertCount + entries)
        let hidden = try Self.floats(device, entries * ff)
        let outputs = try Self.floats(device, entries * config.embeddingSize)
        expertWork = ExpertWork(logits: logits, ids: ids, weights: weights, plan: plan, hidden: hidden, outputs: outputs, used: used)
    }

    /// Gated DeltaNet（Qwen3.5）の状態と作業用のメモリを用意する
    private func makeDeltaNet(capacity: Int) throws {
        deltaStates = Array(repeating: nil, count: shapes.count)
        deltaHistories = Array(repeating: nil, count: shapes.count)
        guard let sizes = config.deltaNet else { return }
        for (index, shape) in shapes.enumerated() where shape.deltaNet {
            deltaStates[index] = try Self.floats(device, sizes.stateFloats)
            deltaHistories[index] = try Self.floats(device, max(1, sizes.convolutionLength - 1) * sizes.channels)
        }
        deltaWork = DeltaWork(projected: try Self.floats(device, capacity * sizes.channels),
                              mixed: try Self.floats(device, capacity * sizes.channels),
                              z: try Self.floats(device, capacity * sizes.valueSize),
                              beta: try Self.floats(device, capacity * sizes.valueHeads),
                              alpha: try Self.floats(device, capacity * sizes.valueHeads),
                              core: try Self.floats(device, capacity * sizes.valueSize))
        resetDeltaStates()
    }

    /// DeltaNet の状態を最初（0）に戻す
    private func resetDeltaStates() {
        for buffer in deltaStates + deltaHistories {
            guard let buffer else { continue }
            buffer.contents().initializeMemory(as: UInt8.self, repeating: 0, count: buffer.length)
        }
    }

    /// DeltaNet の状態を写しておく（プロンプトを読み終えたとき。巻き戻すときはここから読み直す）
    private func saveSnapshot() {
        func copy(_ buffers: [MTLBuffer?], into existing: [MTLBuffer?]?) -> [MTLBuffer?] {
            buffers.enumerated().map { index, buffer in
                guard let buffer else { return nil }
                let target = existing?[index] ?? device.makeBuffer(length: buffer.length, options: .storageModeShared)
                target?.contents().copyMemory(from: buffer.contents(), byteCount: buffer.length)
                return target
            }
        }
        snapshot = (computed, copy(deltaStates, into: snapshot?.states), copy(deltaHistories, into: snapshot?.histories))
    }

    private func restoreSnapshot() {
        guard let snapshot else { return }
        for (source, target) in zip(snapshot.states + snapshot.histories, deltaStates + deltaHistories) {
            guard let source, let target else { continue }
            target.contents().copyMemory(from: source.contents(), byteCount: min(source.length, target.length))
        }
    }

    private static func floats(_ device: MTLDevice, _ count: Int) throws -> MTLBuffer {
        try buffer(device, max(count, 4) * MemoryLayout<Float>.size)
    }

    /// 半精度（2 バイト）を count 個
    private static func halves(_ device: MTLDevice, _ count: Int) throws -> MTLBuffer {
        try buffer(device, max(count, 8) * 2)
    }

    private static func buffer(_ device: MTLDevice, _ bytes: Int) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw GGUFMetalError.unavailable("buffer of \(bytes) bytes")
        }
        return buffer
    }

    /// 1 回の計算でまとめて読むトークン数の上限。1 回の命令列が長くなりすぎないように、モデルが大きいほど少なくする。
    /// まとめて読むと重みを読むのは 1 回なので、多いほど速い（プロンプトの読み込みは、ほぼ重みを読む速さで決まる）。
    /// 命令列は何層かずつに分けて GPU に渡すので、1 つの命令列はこの数のトークンの 1/4 ほど（Gemma 4 E2B の 32 トークンで 16 GFLOP 弱）。
    /// 行列の掛け算は 8 トークンずつなので、8 の倍数にする（前は 4 の倍数で、E2B は 12 トークン = 8 + 半端の 4 だった）
    private static func batchCapacity(config: GGUFModelConfig) -> Int {
        let perToken = config.layers.reduce(0.0) { total, shape in total + layerMultiplies(shape, config: config) }
        let fitting = Int(64e9 / max(perToken, 1))
        let rounded = fitting >= 8 ? fitting / 8 * 8 : fitting / 4 * 4
        return max(4, min(GGUFModel.maxBatch, rounded))
    }

    /// 1 トークン・1 層の掛け算の数（MoE の層は、使う専門家と共通の専門家の分）
    private static func layerMultiplies(_ shape: GGUFModelConfig.Layer, config: GGUFModelConfig) -> Double {
        let d = Double(config.embeddingSize)
        let q = Double(shape.querySize), kv = Double(shape.kvSize)
        var feedForward = Double(shape.feedForwardSize)
        if shape.moe, let moe = config.moe {
            feedForward = feedForward * Double(moe.expertsUsed) + Double(moe.sharedFeedForward)
        }
        return d * (q + 2 * kv) + q * d + 3 * d * feedForward
    }

    // MARK: - 用意

    /// シェーダをコンパイルする設定。言語の版を、CI が iOS の Metal コンパイラで確かめている版に決めておく
    /// （決めないと OS のいちばん新しい版になり、iOS 26 では Metal 4.0 という、確かめていない版でコンパイルされる）
    static func compileOptions() -> MTLCompileOptions {
        let options = MTLCompileOptions()
        #if os(macOS)
        // テストを動かす Mac（macOS 14 から）
        if #available(macOS 15.0, *) {
            options.languageVersion = .version3_2
        } else {
            options.languageVersion = .version3_1
        }
        #else
        // アプリは iOS 18 からなので、確かめずに指定する（#available で確かめると「要らない確認」の警告が出る）
        options.languageVersion = .version3_2
        #endif
        return options
    }

    /// q・k・v の射影の値を ±clamp_kqv に抑える（DBRX・OLMo。抑えないモデルでは何もしない）
    private func clampProjection(_ encoder: MTLComputeCommandEncoder, _ buffer: MTLBuffer, offset: Int, count: Int) {
        guard config.qkvClamp > 0 else { return }
        var arguments = GGUFMetalArgs()
        arguments.count = UInt32(count)
        arguments.outOffset = UInt32(offset)
        arguments.scale = config.qkvClamp
        run(.clampValues, encoder, [(buffer, 0)], arguments, width: count)
    }

    private func makePipelines() throws {
        // simdgroup の行列の計算（まとめての線形層）は Apple7 以降と Mac2 の GPU だけ。コンパイルできなければ使わない
        var library: MTLLibrary?
        let options = Self.compileOptions()
        if Self.supportsMatrices(device) {
            do {
                // code は改行で終わらないので、間に改行を入れる（matrixCode の先頭の #define が行の頭に来るように）
                library = try device.makeLibrary(source: GGUFMetalSource.code + "\n" + GGUFMetalSource.matrixCode, options: options)
                matrixNote = "compiled"
            } catch {
                matrixNote = "compile failed: \(error.localizedDescription)"
            }
        } else {
            matrixNote = "GPU family without simdgroup matrices"
        }
        let withMatrices = library != nil
        if library == nil {
            do {
                library = try device.makeLibrary(source: GGUFMetalSource.code, options: options)
            } catch {
                throw GGUFMetalError.unavailable("shader: \(error.localizedDescription)")
            }
        }
        guard let library else { throw GGUFMetalError.unavailable("shader") }
        for kernel in Kernel.allCases {
            if !withMatrices && Kernel.matrixKernels.contains(kernel) { continue }
            guard let function = library.makeFunction(name: kernel.rawValue) else {
                throw GGUFMetalError.unavailable("kernel \(kernel.rawValue)")
            }
            do {
                pipelines[kernel] = try device.makeComputePipelineState(function: function)
            } catch {
                throw GGUFMetalError.unavailable("pipeline \(kernel.rawValue): \(error.localizedDescription)")
            }
        }
    }

    private func bindWeights() throws {
        for index in 0..<config.layerCount {
            layers.append(try bindLayer(index))
        }
        outputNorm = norm(globals.outputNorm, bias: globals.outputNormBias, count: config.embeddingSize)
        outputWeights = try weights(globals.output, bias: nil)
        outputSpans = Self.spans(globals.output.regions)
        if let projection = globals.perLayerProjection {
            perLayerProjection = try weights(projection, bias: nil)
            perLayerProjectionNorm = norm(globals.perLayerProjectionNorm, bias: nil, count: config.perLayerInputSize)
        }
        let bytes = pool.count * MemoryLayout<Float>.size
        guard let buffer = device.makeBuffer(bytes: pool, length: bytes, options: .storageModeShared) else {
            throw GGUFMetalError.unavailable("vector buffer")
        }
        vectors = buffer
        pool = []
    }

    private func bindLayer(_ index: Int) throws -> Layer {
        let source = try GGUFLayerWeights.load(index, store: store, config: config)
        // 専門家の重みは、選んだものしか読まないので、先に読んでおく範囲に入れない
        var matrices: [GGUFMatrix] = [source.query, source.output]
        if let moe = source.moe {
            matrices += [moe.router] + [moe.sharedGate, moe.sharedUp, moe.sharedDown].compactMap { $0 }
        } else {
            matrices += [source.up, source.down]
        }
        matrices += [source.key, source.value, source.gate, source.inputGate, source.projection, source.attentionGate].compactMap { $0 }
        if let delta = source.delta { matrices += [delta.outputGate, delta.beta, delta.alpha] }
        layerSpans.append(Self.spans(matrices.flatMap(\.regions)))
        let shape = shapes[index]
        let d = config.embeddingSize, size = shape.headSize
        let qNormCount = config.qkNormIsFull || source.queryNormPerHead ? shape.querySize : size
        let kNormCount = config.qkNormIsFull || source.keyNormPerHead ? shape.kvSize : size
        var queryNorm = source.queryNorm.map { norm($0, bias: nil, count: qNormCount) }
        if source.queryNormPerHead { queryNorm?.heads = shape.headCount }
        var keyNorm = source.keyNorm.map { norm($0, bias: nil, count: kNormCount) }
        if source.keyNormPerHead { keyNorm?.heads = shape.kvHeadCount }
        let query = try weights(source.query, bias: source.queryBias)
        let experts = try source.moe.map { try expertWeights($0, feedForward: shape.feedForwardSize) }
        // MoE の層の up・down（専門家の行列）は使わないので、GPU 用にしない（q の重みを入れておく）
        let up = experts == nil ? try weights(source.up, bias: source.upBias) : query
        let down = experts == nil ? try weights(source.down, bias: source.downBias) : query
        return Layer(
            attentionNorm: config.hasPreNorms ? norm(source.attentionNorm, bias: source.attentionNormBias, count: d) : nil,
            query: query,
            key: try source.key.map { try weights($0, bias: source.keyBias) },
            value: try source.value.map { try weights($0, bias: source.valueBias) },
            output: try weights(source.output, bias: source.outputBias),
            queryNorm: queryNorm, keyNorm: keyNorm,
            postAttentionNorm: source.postAttentionNorm.map { norm($0, bias: nil, count: d) },
            feedForwardNorm: source.feedForwardNorm == nil && !config.hasPreNorms ? nil
                : norm(source.feedForwardNorm, bias: source.feedForwardNormBias, count: d),
            gate: try source.gate.map { try weights($0, bias: source.gateBias) },
            up: up,
            down: down,
            postFeedForwardNorm: source.postFeedForwardNorm.map { norm($0, bias: nil, count: d) },
            inputGate: try source.inputGate.map { try weights($0, bias: nil) },
            projection: try source.projection.map { try weights($0, bias: nil) },
            perLayerPostNorm: source.perLayerPostNorm.map { norm($0, bias: nil, count: d) },
            outputScale: source.outputScale,
            convolutionKernel: shape.deltaNet ? nil : source.convolutionKernel.map { pooled($0, d * config.convolutionLength) },
            delta: try deltaWeights(source),
            experts: experts,
            attentionGate: try source.attentionGate.map { try weights($0, bias: nil) },
            attentionGateBias: source.attentionGateBias.map { pooled($0, shape.headCount) },
            attentionSinks: source.attentionSinks.map { pooled($0, shape.headCount) })
    }

    /// 専門家の混合の層の重みを GPU から読めるようにする
    private func expertWeights(_ source: GGUFMoEWeights, feedForward ff: Int) throws -> Experts {
        guard let sizes = config.moe else { throw GGUFMetalError.unavailable("mixture of experts") }
        let count = sizes.expertCount, d = config.embeddingSize
        let gate = try expertMatrix(source.gate)
        let up = source.mergedGateUp ? gate : try expertMatrix(source.up)
        guard gate.format == up.format else { throw GGUFMetalError.unavailable("expert gate / up formats") }
        let router = try weights(source.router, bias: nil)
        let down = try expertMatrix(source.down)
        let upOffset: Int = source.mergedGateUp ? ff : 0
        var experts = Experts(router: router, gate: gate, up: up, down: down, expertRows: source.expertRows(feedForward: ff),
                              upOffset: upOffset)
        if let bias = source.routerBias { experts.routerBias = pooled(bias, count) }
        if let bias = source.selectionBias { experts.selectionBias = pooled(bias, count) }
        experts.gateBias = try source.gateBias.map { try mappedFloats($0, count * ff) }
        experts.upBias = try source.upBias.map { try mappedFloats($0, count * ff) }
        experts.downBias = try source.downBias.map { try mappedFloats($0, count * d) }
        if sizes.sharedFeedForward > 0, let sharedGate = source.sharedGate, let sharedUp = source.sharedUp,
           let sharedDown = source.sharedDown {
            experts.sharedGate = try weights(sharedGate, bias: nil)
            experts.sharedUp = try weights(sharedUp, bias: nil)
            experts.sharedDown = try weights(sharedDown, bias: nil)
            experts.sharedRouter = source.sharedRouter.map { pooled($0, d) }
        }
        return experts
    }

    /// 専門家の gate・up・down の行列（16 個ずつ読むので、列は 16 の倍数）
    private func expertMatrix(_ matrix: GGUFMatrix) throws -> ExpertMatrix {
        guard matrix.columns % 16 == 0 else { throw GGUFMetalError.unavailable("expert width \(matrix.columns)") }
        switch matrix.storage {
        case .q4Groups, .q5Groups:
            let grouped = try groupedWeights(matrix, bias: nil)
            guard let params = grouped.params else { throw GGUFMetalError.unavailable("expert group matrix") }
            let high: Binding? = grouped.high.map { (buffer: $0.buffer, offset: $0.offset) }
            return ExpertMatrix(format: grouped.groupBits, data: (buffer: grouped.buffer, offset: grouped.offset),
                                params: (buffer: params.buffer, offset: params.offset), high: high, scales: nil)
        case .int8Rows:
            guard let scales = matrix.scales else { throw GGUFMetalError.unavailable("expert row scales") }
            let data = try mapped(matrix.data, bytes: matrix.rows * matrix.columns)
            // 16 個ずつ（uint4）読むので、行の先頭は 16 バイトの境目に
            guard data.1 % 16 == 0 else { throw GGUFMetalError.unavailable("expert matrix alignment") }
            return ExpertMatrix(format: 8, data: (buffer: data.0, offset: data.1), params: nil, high: nil,
                                scales: try mappedFloats(scales, matrix.rows))
        case .float32:
            let data = try mapped(matrix.data, bytes: matrix.rows * matrix.columns * MemoryLayout<Float>.size)
            return ExpertMatrix(format: 0, data: (buffer: data.0, offset: data.1), params: nil, high: nil, scales: nil)
        case .raw:
            throw GGUFMetalError.unavailable("raw expert matrix")
        }
    }

    /// 保存ファイルの Float の並びを、コピーせずに GPU から読めるようにする
    private func mappedFloats(_ pointer: UnsafePointer<Float>, _ count: Int) throws -> Binding {
        let window = try mapped(UnsafeRawPointer(pointer), bytes: count * MemoryLayout<Float>.size)
        guard window.1 % 4 == 0 else { throw GGUFMetalError.unavailable("vector alignment") }
        return (buffer: window.0, offset: window.1)
    }

    /// Gated DeltaNet の層の重み（ほかの層は nil）
    private func deltaWeights(_ source: GGUFLayerWeights) throws -> DeltaWeights? {
        guard let delta = source.delta, let sizes = config.deltaNet, let kernel = source.convolutionKernel else { return nil }
        return DeltaWeights(outputGate: try weights(delta.outputGate, bias: nil), beta: try weights(delta.beta, bias: nil),
                            alpha: try weights(delta.alpha, bias: nil),
                            timeStepBias: pooled(delta.timeStepBias, sizes.valueHeads), decay: pooled(delta.decay, sizes.valueHeads),
                            norm: norm(delta.norm, bias: nil, count: sizes.valueHeadSize),
                            kernel: pooled(kernel, sizes.channels * sizes.convolutionLength))
    }

    private func norm(_ weight: UnsafePointer<Float>?, bias: UnsafePointer<Float>?, count: Int) -> Norm {
        Norm(weight: weight.map { pooled($0, count) }, bias: bias.map { pooled($0, count) })
    }

    /// 小さなベクトルをまとめ用のメモリに写し、その位置（Float の個数）を返す
    private func pooled(_ pointer: UnsafePointer<Float>, _ count: Int) -> Int {
        let position = pool.count
        pool.append(contentsOf: UnsafeBufferPointer(start: pointer, count: count))
        // 4 個の倍数にそろえる
        while pool.count % 4 != 0 { pool.append(0) }
        return position
    }

    private func weights(_ matrix: GGUFMatrix, bias: UnsafePointer<Float>?) throws -> Weights {
        guard matrix.columns % 4 == 0 else { throw GGUFMetalError.unavailable("matrix width \(matrix.columns)") }
        guard matrix.storage != .raw else { throw GGUFMetalError.unavailable("raw matrix") }
        if matrix.storage.isGrouped { return try groupedWeights(matrix, bias: bias) }
        let isInt8 = matrix.storage == .int8Rows
        let bytes = matrix.rows * matrix.columns * (isInt8 ? 1 : MemoryLayout<Float>.size)
        let (buffer, offset) = try mapped(matrix.data, bytes: bytes)
        let aligned = offset / 16 * 16
        return Weights(buffer: buffer, offset: aligned, skip: offset - aligned, rows: matrix.rows, columns: matrix.columns,
                       isInt8: isInt8,
                       scales: matrix.scales.map { pooled($0, matrix.rows) },
                       bias: bias.map { pooled($0, matrix.rows) })
    }

    /// 4・5 ビットの行列: 3 つの面をそれぞれ GPU から読めるようにする（どの面も保存ファイルで 64 バイトの境目にそろえてある）
    private func groupedWeights(_ matrix: GGUFMatrix, bias: UnsafePointer<Float>?) throws -> Weights {
        guard matrix.columns % GGUFGroupQuant.groupSize == 0, let groupParams = matrix.groupParams else {
            throw GGUFMetalError.unavailable("group matrix")
        }
        let rows = matrix.rows, columns = matrix.columns
        let nibbles = try mapped(matrix.data, bytes: GGUFGroupQuant.nibbleBytes(rows: rows, columns: columns))
        let params = try mapped(groupParams, bytes: GGUFGroupQuant.paramBytes(rows: rows, columns: columns))
        var high: (buffer: MTLBuffer, offset: Int)?
        if matrix.storage == .q5Groups {
            guard let bits = matrix.highBits else { throw GGUFMetalError.unavailable("group high bits") }
            high = try mapped(bits, bytes: GGUFGroupQuant.highBytes(rows: rows, columns: columns))
        }
        // 読む位置は 16 バイト（uint4）・4 バイトの境目にそろっている必要がある
        guard nibbles.1 % 16 == 0, params.1 % 4 == 0, (high?.1 ?? 0) % 4 == 0 else {
            throw GGUFMetalError.unavailable("group matrix alignment")
        }
        var weights = Weights(buffer: nibbles.0, offset: nibbles.1, skip: 0, rows: rows, columns: columns, isInt8: false,
                              scales: nil, bias: bias.map { pooled($0, rows) })
        weights.groupBits = GGUFGroupQuant.bits(matrix.storage)
        weights.high = high.map { ($0.buffer, $0.offset) }
        weights.params = (params.0, params.1)
        return weights
    }

    /// 保存ファイルを対応づけたメモリを、コピーせずに GPU から読めるようにする（ページの境目にそろえた範囲を渡す）
    private func mapped(_ pointer: UnsafeRawPointer, bytes: Int) throws -> (MTLBuffer, Int) {
        let page = UInt(getpagesize())
        let address = UInt(bitPattern: pointer)
        let start = address / page * page
        let end = (address + UInt(bytes) + page - 1) / page * page
        if let window = windows.first(where: { $0.start <= start && end <= $0.end }) {
            return (window.buffer, Int(address - window.start))
        }
        let length = Int(end - start)
        if length <= device.maxBufferLength, let base = UnsafeMutableRawPointer(bitPattern: start),
           let buffer = device.makeBuffer(bytesNoCopy: base, length: length, options: .storageModeShared, deallocator: nil) {
            windows.append(Window(start: start, end: end, buffer: buffer))
            return (buffer, Int(address - start))
        }
        // そのまま渡せないときは、小さなモデルに限ってコピーする
        let limit = Int(ProcessInfo.processInfo.physicalMemory / 8)
        guard copiedBytes + bytes <= limit, let buffer = device.makeBuffer(bytes: pointer, length: max(bytes, 16), options: .storageModeShared) else {
            throw GGUFMetalError.unavailable("weights of \(bytes) bytes")
        }
        copiedBytes += bytes
        usesMappedWeights = false
        return (buffer, 0)
    }

    // MARK: - KV キャッシュ

    /// KV キャッシュを capacity トークンぶんにする（今入っている分は引き継ぐ）。
    /// k・v は半精度で置く（Float の半分のメモリ。llama.cpp の既定と同じ）。畳み込みの層（LFM2）の記録だけは Float
    private func allocateCache(_ capacity: Int) throws {
        let previous = cacheCapacity
        if keys.count != shapes.count {
            keys = Array(repeating: nil, count: shapes.count)
            values = Array(repeating: nil, count: shapes.count)
        }
        for (index, shape) in shapes.enumerated() where shape.kvLayer == index && !shape.deltaNet {
            // 畳み込みの層（LFM2）は、位置ごとの b × x を keys に覚える（DeltaNet の層は KV キャッシュを使わない）
            let width = shape.convolution ? config.embeddingSize : shape.kvSize
            let half = cacheInHalf && !shape.convolution
            let key = half ? try Self.halves(device, capacity * width) : try Self.floats(device, capacity * width)
            let value = shape.convolution ? try Self.floats(device, 4)
                : (half ? try Self.halves(device, capacity * width) : try Self.floats(device, capacity * width))
            // 今入っている分は引き継ぐ
            let elementBytes = half ? 2 : MemoryLayout<Float>.size
            let used = min(computed, previous, capacity) * width * elementBytes
            if used > 0, let oldKey = keys[index], let oldValue = values[index] {
                key.contents().copyMemory(from: oldKey.contents(), byteCount: used)
                if !shape.convolution { value.contents().copyMemory(from: oldValue.contents(), byteCount: used) }
            }
            // この層の古い分は、ここで手放す（全部の層の古いものと新しいものを同時に持たない）
            keys[index] = key
            values[index] = value
        }
        cacheCapacity = capacity
    }

    private func reserveCache(_ needed: Int) throws {
        guard needed > cacheCapacity else { return }
        try allocateCache(min(maxContext, max(needed, cacheCapacity * 2)))
    }

    /// これから tokens トークンまで読む・書くぶんの KV キャッシュとスコアの置き場所を、先にまとめて用意する。
    /// 読んでいる途中で大きくすると、そのたびに古いものと新しいものの両方を持つことになり、
    /// メモリの見張りも「急に減った」と見なして止めてしまうので、プロンプトを読む前に 1 回で済ませる
    func reserve(_ tokens: Int) throws {
        let needed = min(maxContext, max(tokens, length))
        if cacheCapacity == 0 { try allocateCache(min(maxContext, max(needed, Self.initialCache))) }
        if needed > cacheCapacity {
            // 256 トークンずつの切りのよい大きさに（少しだけ多めに書いても、もう一度大きくしなくてよいように）
            try allocateCache(min(maxContext, (needed + 255) / 256 * 256))
        }
        try reserveScores(min(Self.scoresBudget, batchCapacity * config.maxHeadCount * needed))
    }

    /// KV キャッシュを newLength トークンまで巻き戻す。
    /// DeltaNet の状態は巻き戻せないので、写しておいた状態（無ければ最初）に戻し、そこから newLength までを次の計算の前に読み直す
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
        rewindRecurrentState(to: target)
    }

    /// DeltaNet の状態を target の位置（computed 以下）にする: 写しておいた状態（無ければ最初）に戻し、
    /// そこから target までを、次の計算の前に読み直す
    private func rewindRecurrentState(to target: Int) {
        var from = 0
        if let snapshot, snapshot.position <= target {
            restoreSnapshot()
            from = snapshot.position
        } else {
            snapshot = nil
            resetDeltaStates()
        }
        pending = Array(history[from..<min(target, history.count)])
        history = Array(history.prefix(from))
        computed = from
    }

    /// KV キャッシュを空にして、使っていたメモリを返す（最初の大きさで用意し直す）
    func releaseCache() {
        computed = 0
        pending = []
        history = []
        snapshot = nil
        resetDeltaStates()
        keys = []
        values = []
        cacheCapacity = 0
        try? allocateCache(min(maxContext, Self.initialCache))
    }

    var computeDescription: String { "GPU (Metal・\(deviceName))" }

    // MARK: - 計算

    @discardableResult
    func evaluate(_ tokens: [Int], batch: Int, progress: ((Int) throws -> Void)?) throws -> [Float] {
        try validate(tokens)
        // 巻き戻したあとの読み直し（DeltaNet のモデル）
        if !pending.isEmpty {
            let replay = pending
            pending = []
            var offset = 0
            while offset < replay.count {
                let count = batchCount(wanted: min(batch, replay.count - offset))
                _ = try forward(Array(replay[offset..<(offset + count)]), wantsLogits: false)
                offset += count
            }
        }
        var offset = 0
        var result: [Float] = []
        while offset < tokens.count {
            let count = batchCount(wanted: min(batch, tokens.count - offset))
            let isLast = offset + count == tokens.count
            let part = Array(tokens[offset..<(offset + count)])
            let output = try forward(part, wantsLogits: isLast)
            if isLast { result = output }
            offset += count
            try progress?(offset)
        }
        // まとめて読み込んだ（プロンプトの）終わりの DeltaNet の状態を写しておく（次の発言で、ここまで巻き戻して使う）
        if config.hasRecurrentState && tokens.count > 1 { saveSnapshot() }
        return result
    }

    /// 次に 1 回で計算するトークン数（スコア用のメモリに収まる範囲で）
    private func batchCount(wanted: Int) -> Int {
        var count = max(1, min(wanted, batchCapacity))
        while count > 1 && count * config.maxHeadCount * (computed + count) > Self.scoresBudget { count /= 2 }
        return count
    }

    /// all: どの位置の logits と隠れ状態も計算する（先読みの確かめ。logits は verifiedLogitsBuffer に入る）
    private func forward(_ tokens: [Int], wantsLogits: Bool, all: Bool = false, profile: Commands.Profile? = nil) throws -> [Float] {
        let n = tokens.count
        let start = computed
        if prefetchesWeights { prefetchWeights(wantsLogits: wantsLogits) }
        if cacheCapacity == 0 { try allocateCache(min(maxContext, Self.initialCache)) }
        try reserveCache(start + n)
        try reserveScores(n * config.maxHeadCount * (start + n))
        embed(tokens, start: start)
        fillRotations(start: start, count: n)

        let commands = try Commands(queue: queue, profile: profile)
        try commands.begin("per-layer inputs")
        encodePerLayerInputs(commands.encoder, count: n)
        for index in layers.indices {
            try encodeLayer(commands, layer: index, start: start, count: n)
            // 先頭の 2 層を並べたところと、そのあと 12 層ごとに、そこまでを GPU に渡しておく
            // （1 トークンで 600 個ほどの計算を CPU が並べ終わるのを待たずに、GPU が先に計算を始められる）
            let encoded = index + 1
            if Self.overlapsEncoding && encoded < layers.count && (encoded == 2 || encoded % 12 == 0) { try commands.flush() }
        }
        if wantsLogits {
            try commands.begin("output")
            encodeOutput(commands.encoder, count: n, all: all)
        }
        do {
            try commands.finish()
        } catch {
            // GPU の計算が途中で失敗した: DeltaNet の状態は途中まで書き換わっているかもしれないので、
            // 写しておいた状態から、ここまでを読み直すことにする（KV キャッシュは長さを進めないので、そのままでよい）
            if config.hasRecurrentState { rewindRecurrentState(to: start) }
            throw error
        }
        lastGPUSeconds = commands.gpuSeconds
        computed = start + n
        if config.hasRecurrentState { history.append(contentsOf: tokens) }
        guard wantsLogits else { return [] }
        // 出力層の前の隠れ状態（正規化したもの）を覚えておく
        let d = config.embeddingSize
        let rows = normed.contents().assumingMemoryBound(to: Float.self)
        if all {
            verifiedHidden = (0..<n).map { Array(UnsafeBufferPointer(start: rows + $0 * d, count: d)) }
            return []
        }
        lastHidden = Array(UnsafeBufferPointer(start: rows, count: d))
        return readLogits()
    }

    /// これから使う重み（層の順に、最後に出力層）を、先に読んでおくよう OS に頼む（待たない）。
    /// 頼むのは別のスレッドから、層ごとに順に（GPU が使う順と同じ）
    private func prefetchWeights(wantsLogits: Bool) {
        let order: [[Span]] = layerSpans + [wantsLogits ? outputSpans : []]
        prefetchQueue.async {
            for spans in order {
                let regions: [GGUFPages.Region] = spans.compactMap { span in
                    UnsafeRawPointer(bitPattern: span.address).map { ($0, span.count) }
                }
                GGUFPages.willNeed(regions)
            }
        }
    }

    /// 1 回の計算の、部分ごとの GPU の時間（秒）を測る（速さを調べる用。部分ごとに命令列を分けるので、全体は少し遅くなる）
    func profile(_ tokens: [Int]) throws -> [String: Double] {
        try validate(tokens)
        let profile = Commands.Profile()
        _ = try forward(tokens, wantsLogits: true, profile: profile)
        return profile.seconds
    }

    /// 1 回の計算の命令を、何層かずつ先に GPU に渡すか（false なら全部並べてから渡す。速さを比べるときだけ変える）
    static var overlapsEncoding = true

    /// GPU に渡す命令列。ふだんは 1 つにまとめる（flush で途中まで先に渡せる）。測るときは部分ごとに分けて、それぞれの GPU の時間を足していく
    private final class Commands {
        final class Profile {
            var seconds: [String: Double] = [:]
        }

        private let queue: MTLCommandQueue
        private let profile: Profile?
        private var buffer: MTLCommandBuffer
        private(set) var encoder: MTLComputeCommandEncoder
        private var section = ""
        private(set) var gpuSeconds = 0.0
        /// 先に渡して、まだ終わるのを待っていない命令列
        private var pending: [MTLCommandBuffer] = []

        init(queue: MTLCommandQueue, profile: Profile?) throws {
            guard let buffer = queue.makeCommandBuffer(), let encoder = buffer.makeComputeCommandEncoder() else {
                throw GGUFMetalError.failed("command buffer")
            }
            self.queue = queue
            self.profile = profile
            self.buffer = buffer
            self.encoder = encoder
        }

        /// ここから先を name の部分として測る（測らないときは何もしない）
        func begin(_ name: String) throws {
            guard profile != nil, name != section else { return }
            if section.isEmpty {
                section = name
                return
            }
            try finish()
            guard let buffer = queue.makeCommandBuffer(), let encoder = buffer.makeComputeCommandEncoder() else {
                throw GGUFMetalError.failed("command buffer")
            }
            self.buffer = buffer
            self.encoder = encoder
            section = name
        }

        /// ここまでの命令を GPU に渡しておき（待たない）、続きは新しい命令列に並べる。
        /// 同じキューの命令列は渡した順に動くので、続きは前の結果を使える。部分ごとに測るときは何もしない
        func flush() throws {
            guard profile == nil else { return }
            encoder.endEncoding()
            buffer.commit()
            pending.append(buffer)
            guard let next = queue.makeCommandBuffer(), let nextEncoder = next.makeComputeCommandEncoder() else {
                throw GGUFMetalError.failed("command buffer")
            }
            buffer = next
            encoder = nextEncoder
        }

        /// 命令列を GPU に渡して、（先に渡したものも含めて）終わるまで待つ
        func finish() throws {
            encoder.endEncoding()
            buffer.commit()
            buffer.waitUntilCompleted()
            let all = pending + [buffer]
            pending = []
            for done in all {
                done.waitUntilCompleted()
                if let error = done.error { throw GGUFMetalError.failed(error.localizedDescription) }
                let seconds = max(0, done.gpuEndTime - done.gpuStartTime)
                gpuSeconds += seconds
                profile?.seconds[section, default: 0] += seconds
            }
        }
    }

    private func reserveScores(_ needed: Int) throws {
        guard needed > scoresCapacity else { return }
        let capacity = max(needed, min(Self.scoresBudget, scoresCapacity * 2))
        scores = try Self.floats(device, capacity)
        scoresCapacity = capacity
    }

    /// 埋め込み（と学習した位置、層ごとの入力の表）を CPU で引く
    private func embed(_ tokens: [Int], start: Int) {
        let d = config.embeddingSize
        let x = hidden.contents().assumingMemoryBound(to: Float.self)
        for (index, token) in tokens.enumerated() {
            GGUFKernels.embeddingRow(globals.embedding, row: token, scale: config.embeddingScale, into: x + index * d)
        }
        if let positions = globals.positions {
            var row = [Float](repeating: 0, count: d)
            row.withUnsafeMutableBufferPointer { buffer in
                guard let base = buffer.baseAddress else { return }
                for index in tokens.indices {
                    GGUFKernels.embeddingRow(positions, row: start + index, scale: 1, into: base)
                    MiniVector.add(x + index * d, base, x + index * d, d)
                }
            }
        }
        let size = config.perLayerInputSize
        if size > 0, let table = globals.perLayerEmbedding {
            let total = size * config.layerCount
            let rows = perLayerTokens.contents().assumingMemoryBound(to: Float.self)
            for (index, token) in tokens.enumerated() {
                GGUFKernels.embeddingRow(table, row: token, scale: Float(size).squareRoot(), into: rows + index * total)
            }
        }
    }

    private func readLogits(from buffer: MTLBuffer? = nil, row: Int = 0) -> [Float] {
        let rows = globals.output.rows
        let source = (buffer ?? logits).contents().assumingMemoryBound(to: Float.self) + row * rows
        var result = [Float](repeating: 0, count: max(config.vocabSize, rows))
        result.withUnsafeMutableBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return }
            base.update(from: source, count: rows)
            GGUFLogits.finish(base, computedRows: rows, config: config, bias: globals.outputBias)
        }
        if result.count > config.vocabSize { result.removeLast(result.count - config.vocabSize) }
        return result
    }

    /// 位置 start ..< start + count の cos / sin を表に書く: [トークン][組][cos, sin]
    private func fillRotations(start: Int, count: Int) {
        fill(rotation, fullRope, start: start, count: count)
        fill(slidingRotation, slidingRope, start: start, count: count)
    }

    private func fill(_ buffer: MTLBuffer, _ table: GGUFRope.Table, start: Int, count: Int) {
        let pairs = table.pairs
        guard pairs > 0 else { return }
        let output = buffer.contents().assumingMemoryBound(to: Float.self)
        for index in 0..<count {
            let position = Float(start + index)
            let row = output + index * pairs * 2
            for pair in 0..<pairs {
                let angle: Float = position * table.frequencies[pair]
                row[pair * 2] = Foundation.cos(angle) * table.magnitude
                row[pair * 2 + 1] = Foundation.sin(angle) * table.magnitude
            }
        }
    }

    // MARK: - 命令を並べる

    private typealias Binding = (buffer: MTLBuffer, offset: Int)

    /// 計算を 1 つ並べる。width × height 個のスレッドが動く（範囲の外は計算の側で何もしない）
    private func run(_ kernel: Kernel, _ encoder: MTLComputeCommandEncoder, _ bindings: [Binding], _ arguments: GGUFMetalArgs,
                     width: Int, height: Int = 1) {
        guard let pipeline = pipelines[kernel], width > 0, height > 0 else { return }
        bind(pipeline, encoder, bindings, arguments)
        let group = max(1, pipeline.threadExecutionWidth)
        let groups = MTLSize(width: (width + group - 1) / group, height: height, depth: 1)
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: MTLSize(width: group, height: 1, depth: 1))
    }

    /// threadgroup の数を決めて並べる（1 つの threadgroup に threads 個のスレッド。GPU の上限までに抑える）
    private func run(_ kernel: Kernel, _ encoder: MTLComputeCommandEncoder, _ bindings: [Binding], _ arguments: GGUFMetalArgs,
                     groups: Int, height: Int = 1, threads: Int) {
        guard let pipeline = pipelines[kernel], groups > 0, height > 0 else { return }
        bind(pipeline, encoder, bindings, arguments)
        let limit = max(32, pipeline.maxTotalThreadsPerThreadgroup / 32 * 32)
        encoder.dispatchThreadgroups(MTLSize(width: groups, height: height, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: min(threads, limit), height: 1, depth: 1))
    }

    private func bind(_ pipeline: MTLComputePipelineState, _ encoder: MTLComputeCommandEncoder, _ bindings: [Binding],
                      _ arguments: GGUFMetalArgs) {
        encoder.setComputePipelineState(pipeline)
        for (index, binding) in bindings.enumerated() {
            encoder.setBuffer(binding.buffer, offset: binding.offset, index: index)
        }
        var values = arguments
        encoder.setBytes(&values, length: MemoryLayout<GGUFMetalArgs>.stride, index: bindings.count)
    }

    /// SIMD グループが 32 スレッドの GPU（Apple の GPU）なら、線形層を SIMD グループで何行かずつ計算する
    private var usesSimdRows: Bool {
        let kernels: [Kernel] = [.linearQ8Vector, .linearF32Vector, .linearQ4Rows, .linearQ5Rows, .linearQ4Batch, .linearQ5Batch,
                                 .gateUpQ4, .gateUpQ5, .linearQ8Rows, .linearQ8Tokens, .linearQ4Few2, .linearQ4Few3, .linearQ4Few4,
                                 .linearQ5Few2, .linearQ5Few3, .linearQ5Few4, .linearQ8Few2, .linearQ8Few3, .linearQ8Few4]
        return kernels.allSatisfy { pipelines[$0]?.threadExecutionWidth == 32 }
    }

    /// まとめて（2 トークン以上）の線形層の計算のしかた
    enum BatchKernel {
        /// 1 トークンのときと同じ形で、重みを 1 回だけ取り出してトークンごとに使う（少しまとめるとき。fewTokens 個ずつ）
        case few
        /// simdgroup の行列の掛け算（たくさんまとめるとき。Apple7 以降・Mac2 の GPU）
        case matrix
        /// 前からある形（行の組ごとに入力を読み直す）
        case legacy
    }

    /// 速さを比べるときだけ、まとめての計算のしかたを決め打ちする（nil なら自動）
    static var batchKernelOverride: BatchKernel?

    /// count トークンをまとめて計算するときの選び方: fewTokens 個（4 個）までは few、それより多ければ行列
    /// （使えない GPU では few を何回か）。CI の Mac で測ると、few は 2 トークンで 1 トークンの 1.0 倍ほど・4 トークンで 1.2〜1.6 倍、
    /// 行列はトークンの数によらず 1.3〜2.4 倍だった（GGUFMetalKernelBenchTests）
    private func batchKernel(count: Int) -> BatchKernel {
        if let choice = Self.batchKernelOverride {
            return choice == .matrix && !usesMatrixKernels ? .few : choice
        }
        guard usesSimdRows else { return .legacy }
        if count <= GGUFMetalSource.fewTokens { return .few }
        return usesMatrixKernels ? .matrix : .few
    }

    /// 少しまとめての計算で count トークンを計算する: 1 回で受け持つトークンの数と、回数（threadgroup の y の数）
    private static func fewShape(count: Int) -> (tokens: Int, height: Int) {
        let tokens = min(count, GGUFMetalSource.fewTokens)
        return (tokens, (count + tokens - 1) / tokens)
    }

    /// simdgroup の行列の計算が使える GPU か（iPad・iPhone は A14 以降、Mac は Apple silicon の Mac2）
    static func supportsMatrices(_ device: MTLDevice) -> Bool {
        device.supportsFamily(.apple7) || device.supportsFamily(.mac2)
    }

    /// 行列の計算を用意したときのようす（調べる用）
    private(set) var matrixNote = ""

    /// まとめての線形層を、simdgroup の行列の掛け算で計算できるか（Apple7 以降の GPU）
    var usesMatrixKernels: Bool {
        // 計算の中は 32 スレッドの SIMD グループ 4 つ（128 スレッド）を前提にしている
        Kernel.matrixKernels.allSatisfy { kernel in
            guard let pipeline = pipelines[kernel] else { return false }
            return pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= GGUFMetalSource.matrixThreads
        }
    }

    /// まとめて（2 トークン以上）を行列の掛け算で: threadgroup 1 つで 32 行 × 8 トークン
    private func runMatrix(_ kernel: Kernel, _ encoder: MTLComputeCommandEncoder, _ bindings: [Binding], _ arguments: GGUFMetalArgs,
                           rows: Int, count: Int) {
        let rowsPerGroup = GGUFMetalSource.matrixRows, tokensPerGroup = GGUFMetalSource.matrixTokens
        run(kernel, encoder, bindings, arguments, groups: (rows + rowsPerGroup - 1) / rowsPerGroup,
            height: (count + tokensPerGroup - 1) / tokensPerGroup, threads: GGUFMetalSource.matrixThreads)
    }

    /// 1 行をスレッド全部で計算する計算（正規化など）の、threadgroup のスレッド数
    private static func rowThreads(_ columns: Int) -> Int {
        min(256, max(32, (columns / 4 + 31) / 32 * 32))
    }

    private func vector(_ position: Int?) -> Binding {
        (vectors, (position ?? 0) * MemoryLayout<Float>.size)
    }

    /// 線形層の出力の仕上げ
    private enum Epilogue {
        /// そのまま書く
        case store
        /// 出力に足す（出力 += 値 × scale）
        case add(scale: Float)
        /// gelu(値) × aux（aux の offset から。トークンごとに stride ずつ進む）
        case geluTimes(aux: MTLBuffer, offset: Int, stride: Int)
    }

    private func linear(_ encoder: MTLComputeCommandEncoder, _ weights: Weights, input: MTLBuffer, inOffset: Int = 0, inStride: Int,
                        count: Int, output: MTLBuffer, outOffset: Int = 0, outStride: Int, epilogue: Epilogue = .store) {
        var arguments = GGUFMetalArgs()
        arguments.rows = UInt32(weights.rows)
        arguments.columns = UInt32(weights.columns)
        arguments.count = UInt32(count)
        arguments.inOffset = UInt32(inOffset)
        arguments.inStride = UInt32(inStride)
        arguments.outOffset = UInt32(outOffset)
        arguments.outStride = UInt32(outStride)
        arguments.weightSkip = UInt32(weights.skip)
        if weights.scales != nil { arguments.flags |= Flag.scales }
        if weights.bias != nil { arguments.flags |= Flag.bias }
        var aux = vector(nil)
        switch epilogue {
        case .store:
            break
        case .add(let scale):
            arguments.flags |= Flag.add
            arguments.extra = scale
        case .geluTimes(let buffer, let offset, let stride):
            arguments.flags |= Flag.geluTimesAux
            arguments.auxOffset = UInt32(offset)
            arguments.auxStride = UInt32(stride)
            aux = (buffer, 0)
        }
        let batched = count > 1
        if weights.groupBits > 0, let params = weights.params {
            linearGrouped(encoder, weights, params: params, input: input, output: output, aux: aux, arguments: arguments)
            return
        }
        let bindings: [Binding] = [(weights.buffer, weights.offset), vector(weights.scales), vector(weights.bias), (input, 0),
                                   (output, 0), vector(nil), aux]
        if weights.isInt8 && usesSimdRows && weights.columns % 16 == 0 && weights.skip % 16 == 0 {
            let threads = 32 * GGUFMetalSource.simdGroups
            let choice = batched ? batchKernel(count: count) : .legacy
            if batched && choice == .matrix {
                runMatrix(.linearQ8Matrix, encoder, bindings, arguments, rows: weights.rows, count: count)
            } else if batched && choice == .few {
                let rows = GGUFMetalSource.fewRows * GGUFMetalSource.simdGroups
                let shape = Self.fewShape(count: count)
                run(Kernel.few(bits: 8, tokens: shape.tokens), encoder, bindings, arguments, groups: (weights.rows + rows - 1) / rows,
                    height: shape.height, threads: threads)
            } else if batched {
                let rows = GGUFMetalSource.batchRows * GGUFMetalSource.simdGroups
                let tokens = GGUFMetalSource.batchTokens
                run(.linearQ8Tokens, encoder, bindings, arguments, groups: (weights.rows + rows - 1) / rows,
                    height: (count + tokens - 1) / tokens, threads: threads)
            } else {
                let rows = GGUFMetalSource.q8Rows * GGUFMetalSource.simdGroups
                run(.linearQ8Rows, encoder, bindings, arguments, groups: (weights.rows + rows - 1) / rows, threads: threads)
            }
            return
        }
        if !batched && usesSimdRows {
            // 1 トークン: 32 スレッドで 1 行
            run(weights.isInt8 ? .linearQ8Vector : .linearF32Vector, encoder, bindings, arguments, groups: weights.rows, threads: 32)
            return
        }
        let kernel: Kernel
        if weights.isInt8 {
            kernel = batched ? .linearQ8Batch : .linearQ8
        } else {
            kernel = batched ? .linearF32Batch : .linearF32
        }
        run(kernel, encoder, bindings, arguments, width: weights.rows, height: batched ? (count + 3) / 4 : 1)
    }

    /// 列を split 個の SIMD グループで分けて計算するときの、threadgroup の SIMD グループの数と、受け持つ行
    /// （threadgroup = max(2, split) 個の SIMD グループ。split 個ずつで rowsPerGroup 行の組を 1 つ受け持つ）
    private static func splitShape(split: Int, rowsPerGroup: Int) -> (threads: Int, rows: Int) {
        let simds = max(2, split)
        return (32 * simds, simds / split * rowsPerGroup)
    }

    /// 4・5 ビットの線形層。1 トークンは行の組（2 行）ごと、少しまとめて（4 トークンまで）は 4 行の組ごとで、
    /// どちらも列を GGUFMetalSource.split(rows:columns:) 個の SIMD グループで分ける。たくさんまとめては行列の掛け算
    private func linearGrouped(_ encoder: MTLComputeCommandEncoder, _ weights: Weights, params: Binding, input: MTLBuffer,
                               output: MTLBuffer, aux: Binding, arguments base: GGUFMetalArgs) {
        var arguments = base
        let split = GGUFMetalSource.split(rows: weights.rows, columns: weights.columns)
        arguments.split = UInt32(split)
        let five = weights.groupBits == 5
        // 5 ビット目の面が無い 4 ビットでも、場所は埋めておく（読まない）
        let high: Binding = weights.high.map { ($0.buffer, $0.offset) } ?? params
        let bindings: [Binding] = [(weights.buffer, weights.offset), params, vector(weights.bias), (input, 0), (output, 0), high, aux]
        let count = Int(arguments.count)
        guard usesSimdRows else {
            run(five ? .linearQ5Vector : .linearQ4Vector, encoder, bindings, arguments, width: weights.rows, height: count)
            return
        }
        let threads = 32 * GGUFMetalSource.simdGroups
        if count > 1 {
            switch batchKernel(count: count) {
            case .matrix:
                runMatrix(five ? .linearQ5Matrix : .linearQ4Matrix, encoder, bindings, arguments, rows: weights.rows, count: count)
                return
            case .few:
                let layout = Self.splitShape(split: split, rowsPerGroup: GGUFMetalSource.fewRows)
                let shape = Self.fewShape(count: count)
                run(Kernel.few(bits: five ? 5 : 4, tokens: shape.tokens), encoder, bindings, arguments,
                    groups: (weights.rows + layout.rows - 1) / layout.rows, height: shape.height, threads: layout.threads)
                return
            case .legacy:
                break
            }
        }
        if count == 1 {
            let layout = Self.splitShape(split: split, rowsPerGroup: GGUFMetalSource.vectorRows)
            run(five ? .linearQ5Rows : .linearQ4Rows, encoder, bindings, arguments, groups: (weights.rows + layout.rows - 1) / layout.rows,
                threads: layout.threads)
            return
        }
        let rows = GGUFMetalSource.batchRows * GGUFMetalSource.simdGroups
        let tokens = GGUFMetalSource.batchTokens
        run(five ? .linearQ5Batch : .linearQ4Batch, encoder, bindings, arguments, groups: (weights.rows + rows - 1) / rows,
            height: (count + tokens - 1) / tokens, threads: threads)
    }

    /// FFN の gate と up を一度に計算できるか（1 トークン・どちらも同じ 4・5 ビット・バイアスなし）
    private func canFuseGateUp(_ gate: Weights, _ up: Weights) -> Bool {
        usesSimdRows && gate.groupBits > 0 && gate.groupBits == up.groupBits && gate.params != nil && up.params != nil
            && gate.bias == nil && up.bias == nil && gate.rows == up.rows && gate.columns == up.columns
    }

    /// output = act(gate · input) × (up · input)（1 トークン）
    private func gateUp(_ encoder: MTLComputeCommandEncoder, gate: Weights, up: Weights, input: MTLBuffer, output: MTLBuffer) {
        guard let gateParams = gate.params, let upParams = up.params else { return }
        var arguments = GGUFMetalArgs()
        arguments.rows = UInt32(gate.rows)
        arguments.columns = UInt32(gate.columns)
        arguments.count = 1
        switch config.activation {
        case .gelu: arguments.flags |= Flag.gelu
        case .reluSquared: arguments.flags |= Flag.reluSquared
        case .silu: break
        }
        let five = gate.groupBits == 5
        let gateHigh: Binding = gate.high.map { ($0.buffer, $0.offset) } ?? gateParams
        let upHigh: Binding = up.high.map { ($0.buffer, $0.offset) } ?? upParams
        let bindings: [Binding] = [(gate.buffer, gate.offset), gateParams, (up.buffer, up.offset), upParams, (input, 0), (output, 0),
                                   gateHigh, upHigh]
        let split = GGUFMetalSource.split(rows: gate.rows, columns: gate.columns)
        arguments.split = UInt32(split)
        let layout = Self.splitShape(split: split, rowsPerGroup: GGUFMetalSource.gateUpRows)
        run(five ? .gateUpQ5 : .gateUpQ4, encoder, bindings, arguments, groups: (gate.rows + layout.rows - 1) / layout.rows,
            threads: layout.threads)
    }

    /// 正規化（weight が無ければ、重みを掛けない正規化）。add があれば出力に足す: 出力 = (出力 + 値 × branch) × result
    private func normalize(_ encoder: MTLComputeCommandEncoder, _ input: MTLBuffer, inOffset: Int = 0, _ norm: Norm?,
                           into output: MTLBuffer, outOffset: Int = 0, rows: Int, columns: Int, rms: Bool = false,
                           add: (branch: Float, result: Float)? = nil) {
        var arguments = GGUFMetalArgs()
        arguments.rows = UInt32(rows)
        arguments.columns = UInt32(columns)
        arguments.inOffset = UInt32(inOffset)
        arguments.outOffset = UInt32(outOffset)
        arguments.epsilon = config.normEpsilon
        arguments.heads = UInt32(norm?.heads ?? 1)
        if norm?.weight != nil { arguments.flags |= Flag.normWeight }
        if norm?.bias != nil { arguments.flags |= Flag.normBias }
        if config.norm == .layer && !rms { arguments.flags |= Flag.layerNorm }
        if let add {
            arguments.flags |= Flag.add
            arguments.extra = add.branch
            arguments.scale = add.result
        }
        let bindings: [Binding] = [(input, 0), vector(norm?.weight), vector(norm?.bias), (output, 0)]
        run(.rmsNorm, encoder, bindings, arguments, groups: rows, threads: Self.rowThreads(columns))
    }

    /// out = scale × x + second × y（y が nil なら scale × x だけ）
    private func scaleAdd(_ encoder: MTLComputeCommandEncoder, _ x: MTLBuffer, inOffset: Int = 0, scale: Float = 1,
                          plus y: MTLBuffer? = nil, yOffset: Int = 0, second: Float = 1,
                          into out: MTLBuffer, outOffset: Int = 0, count: Int) {
        var arguments = GGUFMetalArgs()
        arguments.count = UInt32(count)
        arguments.inOffset = UInt32(inOffset)
        arguments.outOffset = UInt32(outOffset)
        arguments.total = UInt32(yOffset)
        arguments.scale = scale
        arguments.softcap = second
        if y != nil { arguments.flags |= Flag.second }
        let bindings: [Binding] = [(x, 0), (y ?? x, 0), (out, 0)]
        run(.scaleAdd, encoder, bindings, arguments, width: count)
    }

    /// gate = act(gate) × up（up が nil なら act(gate) だけ）
    private func activate(_ encoder: MTLComputeCommandEncoder, _ gate: MTLBuffer, up: MTLBuffer?, upOffset: Int = 0,
                          upColumns: Int = 0, upStride: Int = 0, activation: GGUFModelConfig.Activation, count: Int) {
        var arguments = GGUFMetalArgs()
        arguments.count = UInt32(count)
        arguments.inOffset = UInt32(upOffset)
        arguments.inStride = UInt32(upStride)
        arguments.columns = UInt32(max(upColumns, 1))
        switch activation {
        case .gelu: arguments.flags |= Flag.gelu
        case .reluSquared: arguments.flags |= Flag.reluSquared
        case .silu: break
        }
        if up == nil { arguments.flags |= Flag.noUp }
        let bindings: [Binding] = [(gate, 0), (up ?? gate, 0)]
        run(.gatedActivation, encoder, bindings, arguments, width: count)
    }

    private func rotate(_ encoder: MTLComputeCommandEncoder, _ buffer: MTLBuffer, offset: Int, heads: Int, count: Int, layer: Int) {
        let shape = shapes[layer]
        guard shape.usesRope else { return }
        let table = shape.sliding ? slidingRope : fullRope
        guard table.pairs > 0 else { return }
        var arguments = GGUFMetalArgs()
        arguments.count = UInt32(count)
        arguments.heads = UInt32(heads)
        arguments.size = UInt32(shape.headSize)
        arguments.pairs = UInt32(table.pairs)
        arguments.outOffset = UInt32(offset)
        if config.ropePairsAreSplit { arguments.flags |= Flag.splitPairs }
        let bindings: [Binding] = [(buffer, 0), (shape.sliding ? slidingRotation : rotation, 0)]
        run(.rope, encoder, bindings, arguments, width: table.pairs, height: count * heads)
    }

    /// q / k の正規化と RoPE（1 つの計算にできるときはまとめる）
    private func normalizeAndRotate(_ encoder: MTLComputeCommandEncoder, _ buffer: MTLBuffer, offset: Int = 0, _ norm: Norm?,
                                    heads: Int, count n: Int, layer: Int) {
        let shape = shapes[layer]
        let table = shape.sliding ? slidingRope : fullRope
        let afterRope = config.qkNormAfterRope
        guard let norm else {
            rotate(encoder, buffer, offset: offset, heads: heads, count: n, layer: layer)
            return
        }
        // ヘッドごとの RMSNorm なら、RoPE と 1 つの計算にする（RoPE が先のときは、回しても大きさが変わらない表に限る）
        if !config.qkNormIsFull && config.norm == .rms && (!afterRope || table.magnitude == 1 || !shape.usesRope) {
            var arguments = GGUFMetalArgs()
            arguments.heads = UInt32(heads)
            arguments.kvHeads = UInt32(norm.heads)
            arguments.size = UInt32(shape.headSize)
            arguments.pairs = UInt32(shape.usesRope ? table.pairs : 0)
            arguments.outOffset = UInt32(offset)
            arguments.epsilon = config.normEpsilon
            if norm.weight != nil { arguments.flags |= Flag.normWeight }
            if config.ropePairsAreSplit { arguments.flags |= Flag.splitPairs }
            if afterRope { arguments.flags |= Flag.ropeFirst }
            let bindings: [Binding] = [(buffer, 0), vector(norm.weight), (shape.sliding ? slidingRotation : rotation, 0)]
            run(.headNormRope, encoder, bindings, arguments, groups: n * heads, threads: Self.rowThreads(shape.headSize))
            return
        }
        if afterRope { rotate(encoder, buffer, offset: offset, heads: heads, count: n, layer: layer) }
        if config.qkNormIsFull {
            normalize(encoder, buffer, inOffset: offset, norm, into: buffer, outOffset: offset, rows: n, columns: heads * shape.headSize)
        } else {
            normalize(encoder, buffer, inOffset: offset, norm, into: buffer, outOffset: offset, rows: n * heads, columns: shape.headSize)
        }
        if !afterRope { rotate(encoder, buffer, offset: offset, heads: heads, count: n, layer: layer) }
    }

    // MARK: - 層

    private func encodeLayer(_ commands: Commands, layer index: Int, start: Int, count n: Int) throws {
        let layer = layers[index]
        let d = config.embeddingSize
        try commands.begin("attention")
        var encoder = commands.encoder
        // SmallThinker: 専門家の振り分けは、層の入力（正規化する前）から
        if let experts = layer.experts, let sizes = config.moe, sizes.routesFromLayerInput, let work = expertWork {
            linear(encoder, experts.router, input: hidden, inStride: d, count: n, output: work.logits, outStride: sizes.expertCount)
        }
        // 注意の入力
        var attentionInput = hidden
        if let norm = layer.attentionNorm {
            normalize(encoder, hidden, norm, into: normed, rows: n, columns: d)
            attentionInput = normed
        }
        encodeAttention(encoder, layer: index, input: attentionInput, start: start, count: n)
        // 層ごとの入力が無ければ、層の倍率は FFN の足し算のところで掛ける
        let hasPerLayerInput = layer.inputGate != nil && layer.projection != nil
        if config.parallelResidual {
            finishBranch(encoder, projected, postNorm: layer.postAttentionNorm, count: n)
            try commands.begin("feed-forward")
            encoder = commands.encoder
            var input = attentionInput
            if layer.feedForwardNorm?.weight != nil {
                normalize(encoder, hidden, layer.feedForwardNorm, into: normed2, rows: n, columns: d)
                input = normed2
            }
            encodeFeedForward(encoder, layer: index, input: input, count: n)
            finishBranch(encoder, feedForwardOut, postNorm: layer.postFeedForwardNorm, count: n)
            scaleAdd(encoder, hidden, plus: projected, into: hidden, count: n * d)
            scaleAdd(encoder, hidden, plus: feedForwardOut, into: hidden, count: n * d)
            if !hasPerLayerInput && layer.outputScale != 1 {
                scaleAdd(encoder, hidden, scale: layer.outputScale, into: hidden, count: n * d)
            }
        } else {
            addBranch(encoder, projected, postNorm: layer.postAttentionNorm, count: n)
            try commands.begin("feed-forward")
            encoder = commands.encoder
            var input = hidden
            if config.hasPreNorms {
                normalize(encoder, hidden, layer.feedForwardNorm, into: normed, rows: n, columns: d)
                input = normed
            }
            encodeFeedForward(encoder, layer: index, input: input, count: n)
            addBranch(encoder, feedForwardOut, postNorm: layer.postFeedForwardNorm, count: n,
                      resultScale: hasPerLayerInput ? 1 : layer.outputScale)
        }
        if hasPerLayerInput {
            try commands.begin("per-layer input")
            encodePerLayerInput(commands.encoder, layer: index, count: n)
        }
    }

    /// 注意・FFN の出力の仕上げ（後ろの正規化と倍率）
    private func finishBranch(_ encoder: MTLComputeCommandEncoder, _ buffer: MTLBuffer, postNorm: Norm?, count n: Int) {
        let d = config.embeddingSize
        if let postNorm { normalize(encoder, buffer, postNorm, into: buffer, rows: n, columns: d) }
        if config.residualScale != 1 { scaleAdd(encoder, buffer, scale: config.residualScale, into: buffer, count: n * d) }
    }

    /// hidden = (hidden + 仕上げた branch) × resultScale。後ろの正規化があれば、足し算も正規化の中でする
    private func addBranch(_ encoder: MTLComputeCommandEncoder, _ branch: MTLBuffer, postNorm: Norm?, count n: Int,
                           resultScale: Float = 1) {
        let d = config.embeddingSize
        if let postNorm {
            normalize(encoder, branch, postNorm, into: hidden, rows: n, columns: d, add: (config.residualScale, resultScale))
            return
        }
        scaleAdd(encoder, hidden, plus: branch, second: config.residualScale, into: hidden, count: n * d)
        if resultScale != 1 { scaleAdd(encoder, hidden, scale: resultScale, into: hidden, count: n * d) }
    }

    private func attentionArguments(layer: Int, start: Int, count: Int) -> GGUFMetalArgs {
        let shape = shapes[layer]
        var arguments = GGUFMetalArgs()
        arguments.count = UInt32(count)
        arguments.heads = UInt32(shape.headCount)
        arguments.kvHeads = UInt32(shape.kvHeadCount)
        arguments.size = UInt32(shape.headSize)
        arguments.total = UInt32(start + count)
        arguments.start = UInt32(start)
        arguments.window = UInt32(shape.sliding ? config.slidingWindow : 0)
        arguments.scale = config.attentionScale
        arguments.softcap = config.attentionSoftcap
        return arguments
    }

    /// 短い畳み込み（LFM2）: 射影 → bx を記録 → 畳み込み × c → 出力の射影
    private func encodeConvolution(_ encoder: MTLComputeCommandEncoder, layer index: Int, input: MTLBuffer, start: Int, count n: Int) {
        let layer = layers[index]
        guard let history = keys[index], let kernel = layer.convolutionKernel else { return }
        let d = config.embeddingSize
        linear(encoder, layer.query, input: input, inStride: d, count: n, output: gateBuffer, outStride: 3 * d)
        var arguments = GGUFMetalArgs()
        arguments.columns = UInt32(d)
        arguments.count = UInt32(n)
        arguments.start = UInt32(start)
        arguments.size = UInt32(config.convolutionLength)
        let prepare: [Binding] = [(gateBuffer, 0), (history, 0)]
        run(.convolutionPrepare, encoder, prepare, arguments, width: d, height: n)
        let apply: [Binding] = [(gateBuffer, 0), (history, 0), vector(kernel), (attended, 0)]
        run(.convolutionApply, encoder, apply, arguments, width: d, height: n)
        linear(encoder, layer.output, input: attended, inStride: d, count: n, output: projected, outStride: d)
    }

    private func encodeAttention(_ encoder: MTLComputeCommandEncoder, layer index: Int, input: MTLBuffer, start: Int, count n: Int) {
        let layer = layers[index], shape = shapes[index]
        if shape.convolution {
            encodeConvolution(encoder, layer: index, input: input, start: start, count: n)
            return
        }
        if shape.deltaNet {
            encodeDeltaNet(encoder, layer: index, input: input, count: n)
            return
        }
        let d = config.embeddingSize, q = shape.querySize, kv = shape.kvSize, size = shape.headSize
        let heads = shape.headCount, kvHeads = shape.kvHeadCount
        guard let keyBuffer = keys[shape.kvLayer], let valueBuffer = values[shape.kvLayer] else { return }
        let cacheOffset = start * kv

        if config.attentionOutputGate {
            // Qwen3.5: q の射影はヘッドごとに [q | ゲート]。分けて、ゲートは注意の出力に掛ける
            linear(encoder, layer.query, input: input, inStride: d, count: n, output: queryGate, outStride: 2 * q)
            var split = GGUFMetalArgs()
            split.count = UInt32(n * heads)
            split.size = UInt32(size)
            run(.splitQueryGate, encoder, [(queryGate, 0), (queries, 0), (outputGate, 0)], split, width: size, height: n * heads)
        } else {
            linear(encoder, layer.query, input: input, inStride: d, count: n, output: queries, outStride: q)
            clampProjection(encoder, queries, offset: 0, count: n * q)
        }
        normalizeAndRotate(encoder, queries, layer.queryNorm, heads: heads, count: n, layer: index)

        if shape.kvLayer == index, let key = layer.key {
            // 半精度の KV キャッシュには、k と v を Float で計算して正規化・RoPE をしてから、半精度にして続きに書く。
            // Float の KV キャッシュには直接書く
            let half = cacheInHalf
            let keyTarget = half ? stagedKeys : keyBuffer, valueTarget = half ? stagedValues : valueBuffer
            let offset = half ? 0 : cacheOffset
            linear(encoder, key, input: input, inStride: d, count: n, output: keyTarget, outOffset: offset, outStride: kv)
            clampProjection(encoder, keyTarget, offset: offset, count: n * kv)
            if let value = layer.value {
                linear(encoder, value, input: input, inStride: d, count: n, output: valueTarget, outOffset: offset, outStride: kv)
                clampProjection(encoder, valueTarget, offset: offset, count: n * kv)
            } else {
                // Gemma 4: v が無ければ、正規化する前の k を使う
                scaleAdd(encoder, keyTarget, inOffset: offset, into: valueTarget, outOffset: offset, count: n * kv)
            }
            normalizeAndRotate(encoder, keyTarget, offset: offset, layer.keyNorm, heads: kvHeads, count: n, layer: index)
            if config.hasValueNorm {
                normalize(encoder, valueTarget, inOffset: offset, nil, into: valueTarget, outOffset: offset,
                          rows: n * kvHeads, columns: size, rms: true)
            }
            if half {
                var store = GGUFMetalArgs()
                store.count = UInt32(n * kv)
                store.outOffset = UInt32(cacheOffset)
                run(.storeKV, encoder, [(stagedKeys, 0), (stagedValues, 0), (keyBuffer, 0), (valueBuffer, 0)], store, width: n * kv)
            }
        }

        let arguments = attentionArguments(layer: index, start: start, count: n)
        let rows = n * heads
        let scoreBindings: [Binding] = [(queries, 0), (keyBuffer, 0), (scores, 0)]
        run(cacheInHalf ? .attentionScoresHalf : .attentionScores, encoder, scoreBindings, arguments, width: start + n, height: rows)
        let softmaxBindings: [Binding] = [(scores, 0), vector(layer.attentionSinks)]
        var softmaxArguments = arguments
        if layer.attentionSinks != nil { softmaxArguments.flags |= 1 }
        run(.attentionSoftmax, encoder, softmaxBindings, softmaxArguments, groups: rows, threads: Self.rowThreads(4 * (start + n)))
        let combineBindings: [Binding] = [(scores, 0), (valueBuffer, 0), (attended, 0)]
        let quads = size / 4
        run(cacheInHalf ? .attentionCombineHalf : .attentionCombine, encoder, combineBindings, arguments, groups: rows,
            threads: quads * max(1, 256 / quads))
        if config.attentionOutputGate {
            var gate = GGUFMetalArgs()
            gate.count = UInt32(n * q)
            run(.sigmoidGate, encoder, [(attended, 0), (outputGate, 0)], gate, width: n * q)
        }
        if let gate = layer.attentionGate, let kind = config.attentionGate {
            // AFMoE など: 注意の出力 × f(attn_gate · x)
            linear(encoder, gate, input: input, inStride: d, count: n, output: outputGate, outStride: gate.rows)
            var arguments = GGUFMetalArgs()
            arguments.count = UInt32(n * q)
            arguments.size = UInt32(size)
            arguments.heads = UInt32(heads)
            arguments.columns = UInt32(gate.rows)
            if kind.softplus { arguments.flags |= 8192 }
            if layer.attentionGateBias != nil { arguments.flags |= 16384 }
            run(.attentionGate, encoder, [(attended, 0), (outputGate, 0), vector(layer.attentionGateBias)], arguments, width: n * q)
        }

        linear(encoder, layer.output, input: attended, inStride: q, count: n, output: projected, outStride: d)
    }

    /// Gated DeltaNet の層（Qwen3.5）の、注意の代わりの部分: q・k・v の射影 → 短い畳み込みと SiLU → 記憶の更新と出力
    /// → ヘッドごとの RMSNorm × silu(z) → 出力の射影（projected に書く）。GGUFDeltaNetLayer（CPU）と同じ計算
    private func encodeDeltaNet(_ encoder: MTLComputeCommandEncoder, layer index: Int, input: MTLBuffer, count n: Int) {
        let layer = layers[index]
        guard let delta = layer.delta, let sizes = config.deltaNet, let state = deltaStates[index], let history = deltaHistories[index],
              let work = deltaWork, let recurrence = GGUFMetalSource.deltaRecurrence(keyHeadSize: sizes.keyHeadSize) else { return }
        let d = config.embeddingSize, channels = sizes.channels
        linear(encoder, layer.query, input: input, inStride: d, count: n, output: work.projected, outStride: channels)
        linear(encoder, delta.outputGate, input: input, inStride: d, count: n, output: work.z, outStride: sizes.valueSize)
        linear(encoder, delta.beta, input: input, inStride: d, count: n, output: work.beta, outStride: sizes.valueHeads)
        linear(encoder, delta.alpha, input: input, inStride: d, count: n, output: work.alpha, outStride: sizes.valueHeads)

        var convolution = GGUFMetalArgs()
        convolution.columns = UInt32(channels)
        convolution.count = UInt32(n)
        convolution.size = UInt32(sizes.convolutionLength)
        run(.deltaConvolve, encoder, [(work.projected, 0), (history, 0), vector(delta.kernel), (work.mixed, 0)], convolution,
            width: channels, height: n)
        run(.deltaHistory, encoder, [(work.projected, 0), (history, 0)], convolution, width: channels)

        var step = GGUFMetalArgs()
        step.count = UInt32(n)
        step.heads = UInt32(sizes.valueHeads)
        step.kvHeads = UInt32(sizes.keyHeads)
        step.size = UInt32(sizes.keyHeadSize)
        step.pairs = UInt32(sizes.valueHeadSize)
        step.columns = UInt32(channels)
        step.epsilon = config.normEpsilon
        step.scale = 1 / Float(sizes.valueHeadSize).squareRoot()
        // threadgroup 1 つで 32 行（GPU が 256 スレッドを入れられなければ、入るだけの行）
        let limit = pipelines[recurrence]?.maxTotalThreadsPerThreadgroup ?? 256
        let threads = max(32, min(GGUFMetalSource.deltaRows * GGUFMetalSource.deltaLanes, limit / 32 * 32))
        let rowsPerGroup = threads / GGUFMetalSource.deltaLanes
        let blocks = (sizes.valueHeadSize + rowsPerGroup - 1) / rowsPerGroup
        let bindings: [Binding] = [(work.mixed, 0), (work.beta, 0), (work.alpha, 0), vector(delta.timeStepBias), vector(delta.decay),
                                   (state, 0), (work.core, 0)]
        run(recurrence, encoder, bindings, step, groups: sizes.valueHeads * blocks, threads: threads)

        // ヘッドごとの RMSNorm × silu(z)（z = silu(z) × 正規化した出力。どのヘッドも同じ重み）
        normalize(encoder, work.core, delta.norm, into: work.core, rows: n * sizes.valueHeads, columns: sizes.valueHeadSize, rms: true)
        activate(encoder, work.z, up: work.core, activation: .silu, count: n * sizes.valueSize)
        linear(encoder, layer.output, input: work.z, inStride: sizes.valueSize, count: n, output: projected, outStride: d)
    }

    private func encodeFeedForward(_ encoder: MTLComputeCommandEncoder, layer index: Int, input: MTLBuffer, count n: Int) {
        let layer = layers[index]
        if let experts = layer.experts {
            encodeExperts(encoder, experts, layer: index, input: input, count: n)
            return
        }
        let d = config.embeddingSize, ff = shapes[index].feedForwardSize
        if let gate = layer.gate, n == 1, canFuseGateUp(gate, layer.up) {
            gateUp(encoder, gate: gate, up: layer.up, input: input, output: gateBuffer)
            linear(encoder, layer.down, input: gateBuffer, inStride: ff, count: n, output: feedForwardOut, outStride: d)
            return
        }
        linear(encoder, layer.up, input: input, inStride: d, count: n, output: upBuffer, outStride: ff)
        if let gate = layer.gate {
            linear(encoder, gate, input: input, inStride: d, count: n, output: gateBuffer, outStride: ff)
            activate(encoder, gateBuffer, up: upBuffer, activation: config.activation, count: n * ff)
            linear(encoder, layer.down, input: gateBuffer, inStride: ff, count: n, output: feedForwardOut, outStride: d)
        } else {
            activate(encoder, upBuffer, up: nil, activation: config.activation, count: n * ff)
            linear(encoder, layer.down, input: upBuffer, inStride: ff, count: n, output: feedForwardOut, outStride: d)
        }
    }

    // MARK: - 専門家の混合（MoE）

    /// 専門家の混合の FFN（feedForwardOut に書く）: 共通の専門家 → 振り分け → 専門家ごとに集める → gate・up → down → 重み付きで足す。
    /// 選んだ専門家は GPU の中だけで使う（CPU に戻さないので、命令列を途中で止めない）
    private func encodeExperts(_ encoder: MTLComputeCommandEncoder, _ experts: Experts, layer index: Int, input: MTLBuffer, count n: Int) {
        guard let sizes = config.moe, let work = expertWork else { return }
        let d = config.embeddingSize, ff = shapes[index].feedForwardSize, count = sizes.expertCount, used = work.used
        let shared = encodeSharedExpert(encoder, experts, input: input, count: n)
        // SmallThinker は、振り分けを層の入力から先に計算してある
        if !sizes.routesFromLayerInput {
            linear(encoder, experts.router, input: input, inStride: d, count: n, output: work.logits, outStride: count)
        }
        run(.moeRoute, encoder, [(work.logits, 0), vector(experts.routerBias), vector(experts.selectionBias), (work.ids, 0),
                                 (work.weights, 0)], routeArguments(experts, sizes: sizes, used: used), groups: n, threads: 256)
        var plan = GGUFMetalArgs()
        plan.rows = UInt32(count)
        plan.count = UInt32(n * used)
        run(.moePlan, encoder, [(work.ids, 0), (work.plan, 0)], plan, groups: 1, threads: 256)
        // 使う専門家は多くてもトークン数 × used 個（それより後ろの threadgroup は何もしない）
        let active = min(count, n * used)
        let rowsPerGroup = GGUFMetalSource.moeRows * GGUFMetalSource.simdGroups, threads = 32 * GGUFMetalSource.simdGroups
        var gateUp = GGUFMetalArgs()
        gateUp.rows = UInt32(ff)
        gateUp.columns = UInt32(d)
        gateUp.size = UInt32(used)
        gateUp.kvHeads = UInt32(count)
        gateUp.total = UInt32(experts.expertRows)
        gateUp.start = UInt32(experts.upOffset)
        gateUp.inStride = UInt32(d)
        gateUp.epsilon = sizes.clampLimit
        gateUp.flags = Self.expertFlags(sizes)
        if experts.gateBias != nil { gateUp.flags |= 128 }
        if experts.upBias != nil { gateUp.flags |= 256 }
        var gateUpBindings = expertBindings(experts.gate) + expertBindings(experts.up)
        gateUpBindings += [(input, 0), (work.hidden, 0), (work.plan, 0), (work.weights, 0), experts.gateBias ?? vector(nil),
                           experts.upBias ?? vector(nil)]
        run(Kernel.moeGateUp(format: experts.gate.format), encoder, gateUpBindings, gateUp,
            groups: (ff + rowsPerGroup - 1) / rowsPerGroup, height: active, threads: threads)
        var down = GGUFMetalArgs()
        down.rows = UInt32(d)
        down.columns = UInt32(ff)
        down.kvHeads = UInt32(count)
        if experts.downBias != nil { down.flags |= 512 }
        var downBindings = expertBindings(experts.down)
        downBindings += [(work.hidden, 0), (work.outputs, 0), (work.plan, 0), experts.downBias ?? vector(nil)]
        run(Kernel.moeDown(format: experts.down.format), encoder, downBindings, down,
            groups: (d + rowsPerGroup - 1) / rowsPerGroup, height: active, threads: threads)
        var combine = GGUFMetalArgs()
        combine.count = UInt32(n)
        combine.size = UInt32(used)
        combine.columns = UInt32(d)
        if sizes.weightsBeforeFeedForward { combine.flags |= 64 }
        if shared { combine.flags |= 1024 }
        if shared && sizes.sharedMixScale != 1 {
            // Cohere2 MoE: (専門家 + 共通の専門家) × 0.5
            combine.flags |= 2048
            combine.scale = sizes.sharedMixScale
        }
        run(.moeCombine, encoder, [(work.outputs, 0), (work.weights, 0), (feedForwardOut, 0)], combine, width: d, height: n)
    }

    /// 振り分けの計算の値（moe_route）
    private func routeArguments(_ experts: Experts, sizes: GGUFModelConfig.MoE, used: Int) -> GGUFMetalArgs {
        var route = GGUFMetalArgs()
        route.rows = UInt32(sizes.expertCount)
        route.size = UInt32(used)
        switch sizes.gating {
        case .softmax: route.heads = 0
        case .sigmoid: route.heads = 1
        case .softmaxWeight: route.heads = 2
        case .sqrtSoftplus: route.heads = 3
        }
        route.kvHeads = UInt32(sizes.groupCount)
        route.pairs = UInt32(sizes.groupsUsed)
        route.scale = sizes.weightScale
        if experts.routerBias != nil { route.flags |= 1 }
        if experts.selectionBias != nil { route.flags |= 2 }
        if sizes.normalizeWeights { route.flags |= 4 }
        if sizes.selectionBiasOnLogits && experts.selectionBias != nil { route.flags |= 8 }
        return route
    }

    /// 専門家の FFN の活性化と、重みを入力に掛けるかの印（moe_gate_up の flags）
    private static func expertFlags(_ sizes: GGUFModelConfig.MoE) -> UInt32 {
        var flags: UInt32 = 0
        switch sizes.activation {
        case .gelu: flags |= 8
        case .relu: flags |= 16
        case .swigluOAI: flags |= 32
        case .silu: break
        }
        if sizes.weightsBeforeFeedForward { flags |= 64 }
        if sizes.clampsGate { flags |= 2048 }
        return flags
    }

    /// 専門家の行列の 4 つの面（使わない面にも、何かのメモリを入れておく）
    private func expertBindings(_ matrix: ExpertMatrix) -> [Binding] {
        let none = vector(nil)
        return [matrix.data, matrix.params ?? none, matrix.high ?? none, matrix.scales ?? none]
    }

    /// 共通の専門家（いつも使う）を feedForwardOut に書く（無ければ何もせず false）。ゲートがあれば sigmoid(w · x) を掛ける
    private func encodeSharedExpert(_ encoder: MTLComputeCommandEncoder, _ experts: Experts, input: MTLBuffer, count n: Int) -> Bool {
        guard let sizes = config.moe, let gate = experts.sharedGate, let up = experts.sharedUp, let down = experts.sharedDown else {
            return false
        }
        let d = config.embeddingSize, size = up.rows
        linear(encoder, up, input: input, inStride: d, count: n, output: upBuffer, outStride: size)
        linear(encoder, gate, input: input, inStride: d, count: n, output: gateBuffer, outStride: size)
        let activation: GGUFModelConfig.Activation = sizes.activation == .gelu ? .gelu : .silu
        activate(encoder, gateBuffer, up: upBuffer, activation: activation, count: n * size)
        linear(encoder, down, input: gateBuffer, inStride: size, count: n, output: feedForwardOut, outStride: d)
        if let router = experts.sharedRouter {
            var arguments = GGUFMetalArgs()
            arguments.columns = UInt32(d)
            arguments.inStride = UInt32(d)
            run(.moeSharedGate, encoder, [(input, 0), vector(router), (feedForwardOut, 0)], arguments, groups: n,
                threads: Self.rowThreads(d))
        }
        return true
    }

    /// 層ごとの入力の用意（Gemma 4）: 埋め込みからの射影 × 1/√d → 層ごとに正規化 → 表を足して × 1/√2
    private func encodePerLayerInputs(_ encoder: MTLComputeCommandEncoder, count n: Int) {
        let size = config.perLayerInputSize
        guard size > 0, let projection = perLayerProjection else { return }
        let d = config.embeddingSize, total = size * config.layerCount
        linear(encoder, projection, input: hidden, inStride: d, count: n, output: perLayerInputs, outStride: total)
        scaleAdd(encoder, perLayerInputs, scale: 1 / Float(d).squareRoot(), into: perLayerInputs, count: n * total)
        normalize(encoder, perLayerInputs, perLayerProjectionNorm, into: perLayerInputs, rows: n * config.layerCount,
                  columns: size, rms: true)
        let half = 1 / Float(2).squareRoot()
        scaleAdd(encoder, perLayerInputs, scale: half, plus: perLayerTokens, second: half, into: perLayerInputs, count: n * total)
    }

    /// 層ごとの入力を足して、層の倍率を掛ける（Gemma 4）:
    /// hidden = (hidden + norm(射影(gelu(入力のゲート · hidden) × その層の入力))) × 層の倍率
    private func encodePerLayerInput(_ encoder: MTLComputeCommandEncoder, layer index: Int, count n: Int) {
        let layer = layers[index]
        guard let inputGate = layer.inputGate, let projection = layer.projection else { return }
        let size = config.perLayerInputSize, total = size * config.layerCount, d = config.embeddingSize
        linear(encoder, inputGate, input: hidden, inStride: d, count: n, output: perLayerWork, outStride: size,
               epilogue: .geluTimes(aux: perLayerInputs, offset: index * size, stride: total))
        linear(encoder, projection, input: perLayerWork, inStride: size, count: n, output: feedForwardOut, outStride: d)
        normalize(encoder, feedForwardOut, layer.perLayerPostNorm, into: hidden, rows: n, columns: d, rms: true,
                  add: (1, layer.outputScale))
    }

    /// 最後のトークンだけ、出力層を計算する（all ならどのトークンも。verifiedLogitsBuffer に書く）
    private func encodeOutput(_ encoder: MTLComputeCommandEncoder, count n: Int, all: Bool = false) {
        guard let outputWeights else { return }
        let d = config.embeddingSize
        if all, let buffer = verifiedLogitsBuffer {
            normalize(encoder, hidden, outputNorm, into: normed, rows: n, columns: d)
            linear(encoder, outputWeights, input: normed, inStride: d, count: n, output: buffer, outStride: outputWeights.rows)
            return
        }
        normalize(encoder, hidden, inOffset: (n - 1) * d, outputNorm, into: normed, rows: 1, columns: d)
        linear(encoder, outputWeights, input: normed, inStride: d, count: 1, output: logits, outStride: outputWeights.rows)
    }
}

// MARK: - 先読み（MTP）

extension GGUFMetalModel: GGUFSpeculativeEvaluator {
    /// 先読み用のモデル（gemma4-assistant）の重みと作業用のメモリ
    private final class Drafter {
        struct Layer {
            var attentionNorm: Norm
            var query: Weights
            var queryNorm: Norm
            var output: Weights
            var postAttentionNorm: Norm
            var feedForwardNorm: Norm
            var gate: Weights
            var up: Weights
            var down: Weights
            var postFeedForwardNorm: Norm
            var outputScale: Float
        }

        let config: GGUFModelConfig
        let store: GGUFWeightStore
        let layers: [Layer]
        let preProjection: Weights, postProjection: Weights, output: Weights
        let outputNorm: Norm
        /// 使う本体の層（KV キャッシュ）: 直近だけを見る層と、全体を見る層
        let sources: (sliding: Int, full: Int)
        let fullRope: GGUFRope.Table, slidingRope: GGUFRope.Table
        let input: MTLBuffer, current: MTLBuffer, normed: MTLBuffer, projected: MTLBuffer, queries: MTLBuffer, attended: MTLBuffer
        let gate: MTLBuffer, up: MTLBuffer, logits: MTLBuffer, rotation: MTLBuffer, slidingRotation: MTLBuffer
        /// 予想したトークン（0 番目は本体が最後に選んだもの。GPU が 1 つずつ書き足す）
        let tokens: MTLBuffer
        /// 1 回に予想するトークンの数の上限
        static let maxDrafts = 8

        init(config: GGUFModelConfig, store: GGUFWeightStore, layers: [Layer], preProjection: Weights, postProjection: Weights,
             output: Weights, outputNorm: Norm, sources: (sliding: Int, full: Int), ropeFactors: UnsafePointer<Float>?,
             device: MTLDevice) throws {
            self.config = config
            self.store = store
            self.layers = layers
            self.preProjection = preProjection
            self.postProjection = postProjection
            self.output = output
            self.outputNorm = outputNorm
            self.sources = sources
            fullRope = GGUFRope.table(config: config, sliding: false, factors: ropeFactors)
            slidingRope = GGUFRope.table(config: config, sliding: true, factors: ropeFactors)
            let d = config.embeddingSize, outer = config.drafterOutputSize
            input = try GGUFMetalModel.floats(device, 2 * outer)
            current = try GGUFMetalModel.floats(device, d)
            normed = try GGUFMetalModel.floats(device, d)
            projected = try GGUFMetalModel.floats(device, d)
            queries = try GGUFMetalModel.floats(device, config.maxQuerySize)
            attended = try GGUFMetalModel.floats(device, config.maxQuerySize)
            gate = try GGUFMetalModel.floats(device, config.maxFeedForwardSize)
            up = try GGUFMetalModel.floats(device, config.maxFeedForwardSize)
            logits = try GGUFMetalModel.floats(device, output.rows)
            guard let tokens = device.makeBuffer(length: (Self.maxDrafts + 1) * MemoryLayout<UInt32>.size,
                                                 options: .storageModeShared) else {
                throw GGUFMetalError.unavailable("draft token buffer")
            }
            self.tokens = tokens
            rotation = try GGUFMetalModel.floats(device, max(fullRope.pairs, 1) * 2)
            slidingRotation = try GGUFMetalModel.floats(device, max(slidingRope.pairs, 1) * 2)
        }
    }

    /// 先読み用のモデルをつなぐ（組にならなければエラー）
    func attachDrafter(store drafterStore: GGUFWeightStore) throws {
        let drafterConfig = drafterStore.config
        let sources = try GGUFDrafterWeights.cacheLayers(drafter: drafterConfig, target: config)
        guard drafterConfig.normEpsilon == config.normEpsilon, drafterConfig.norm == config.norm else {
            throw GGUFMetalError.unavailable("draft model normalization")
        }
        let source = try GGUFDrafterWeights(store: drafterStore)
        // 小さなベクトルのまとめに、先読みの分を足す（今までの位置はそのまま使える）
        let existing = vectors.contents().assumingMemoryBound(to: Float.self)
        pool = Array(UnsafeBufferPointer(start: existing, count: vectors.length / MemoryLayout<Float>.size))
        let d = drafterConfig.embeddingSize
        var layers: [Drafter.Layer] = []
        for (index, layer) in source.layers.enumerated() {
            let shape = drafterConfig.layers[index]
            layers.append(Drafter.Layer(
                attentionNorm: norm(layer.attentionNorm, bias: nil, count: d), query: try weights(layer.query, bias: nil),
                queryNorm: norm(layer.queryNorm, bias: nil, count: shape.headSize), output: try weights(layer.output, bias: nil),
                postAttentionNorm: norm(layer.postAttentionNorm, bias: nil, count: d),
                feedForwardNorm: norm(layer.feedForwardNorm, bias: nil, count: d),
                gate: try weights(layer.gate, bias: nil), up: try weights(layer.up, bias: nil), down: try weights(layer.down, bias: nil),
                postFeedForwardNorm: norm(layer.postFeedForwardNorm, bias: nil, count: d), outputScale: layer.outputScale))
        }
        let preProjection = try weights(source.preProjection, bias: nil)
        let postProjection = try weights(source.postProjection, bias: nil)
        let output = try weights(source.output, bias: nil)
        let outputNorm = norm(source.outputNorm, bias: nil, count: d)
        let bytes = pool.count * MemoryLayout<Float>.size
        guard let buffer = device.makeBuffer(bytes: pool, length: bytes, options: .storageModeShared) else {
            throw GGUFMetalError.unavailable("vector buffer")
        }
        vectors = buffer
        pool = []
        drafter = try Drafter(config: drafterConfig, store: drafterStore, layers: layers, preProjection: preProjection,
                              postProjection: postProjection, output: output, outputNorm: outputNorm, sources: sources,
                              ropeFactors: source.ropeFactors, device: device)
    }

    var canDraft: Bool { drafter != nil }

    func draft(after token: Int, hidden state: [Float], count: Int) throws -> [Int] {
        guard let drafter, count > 0, computed > 0 else { return [] }
        let position = computed, outer = drafter.config.drafterOutputSize
        let steps = min(count, Drafter.maxDrafts)
        try reserveScores(drafter.config.maxHeadCount * position)
        fill(drafter.rotation, drafter.fullRope, start: position, count: 1)
        fill(drafter.slidingRotation, drafter.slidingRope, start: position, count: 1)
        // 入力: [本体の埋め込み × √(本体の大きさ), 隠れ状態（最初は本体の、あとは前の予想の。予想の計算がそこに書く）]
        let input = drafter.input.contents().assumingMemoryBound(to: Float.self)
        state.withUnsafeBufferPointer { (input + outer).update(from: $0.baseAddress!, count: min(outer, $0.count)) }
        let tokens = drafter.tokens.contents().assumingMemoryBound(to: UInt32.self)
        tokens[0] = UInt32(token)
        let scale = Float(outer).squareRoot()
        // 本体の埋め込みの表が GPU にあれば（出力層と同じ表）、全部の予想を 1 つの命令列で計算する（CPU と往復しない）
        if config.tiedOutput, let embedding = outputWeights {
            let commands = try Commands(queue: queue, profile: nil)
            for step in 0..<steps {
                encodeEmbedding(commands.encoder, embedding, tokens: drafter.tokens, slot: step, scale: scale, into: drafter.input)
                encodeDraftStep(commands.encoder, drafter, position: position)
                encodeArgmax(commands.encoder, drafter.logits, count: drafter.output.rows, into: drafter.tokens, slot: step + 1)
            }
            try commands.finish()
            lastGPUSeconds = commands.gpuSeconds
            return (1...steps).map { Int(tokens[$0]) }
        }
        var drafts: [Int] = []
        var current = token
        for _ in 0..<steps {
            GGUFKernels.embeddingRow(globals.embedding, row: current, scale: scale, into: input)
            let commands = try Commands(queue: queue, profile: nil)
            encodeDraftStep(commands.encoder, drafter, position: position)
            encodeArgmax(commands.encoder, drafter.logits, count: drafter.output.rows, into: drafter.tokens, slot: 1)
            try commands.finish()
            current = Int(tokens[1])
            drafts.append(current)
        }
        return drafts
    }

    /// 埋め込みの表の 1 行（行の番号は GPU の tokens[slot]）× scale を output の先頭に書く
    private func encodeEmbedding(_ encoder: MTLComputeCommandEncoder, _ weights: Weights, tokens: MTLBuffer, slot: Int, scale: Float,
                                 into output: MTLBuffer) {
        var arguments = GGUFMetalArgs()
        arguments.columns = UInt32(weights.columns)
        arguments.start = UInt32(slot)
        arguments.weightSkip = UInt32(weights.skip)
        arguments.scale = scale
        var rowScales: Binding = vector(nil)
        var high: Binding = vector(nil)
        if weights.groupBits > 0, let params = weights.params {
            arguments.size = UInt32(weights.groupBits)
            rowScales = params
            if let bits = weights.high { high = (bits.buffer, bits.offset) }
        } else if weights.isInt8 {
            arguments.size = 8
            rowScales = vector(weights.scales)
            if weights.scales != nil { arguments.flags |= Flag.scales }
        } else {
            arguments.size = 32
        }
        run(.embeddingRow, encoder, [(weights.buffer, weights.offset), rowScales, (tokens, 0), (output, 0), high], arguments,
            width: weights.columns)
    }

    /// values の count 個のうち、いちばん大きいものの位置を result[slot] に書く
    private func encodeArgmax(_ encoder: MTLComputeCommandEncoder, _ values: MTLBuffer, count: Int, into result: MTLBuffer, slot: Int) {
        var arguments = GGUFMetalArgs()
        arguments.count = UInt32(count)
        arguments.outOffset = UInt32(slot)
        run(.argmax, encoder, [(values, 0), (result, 0)], arguments, groups: 1, threads: 1024)
    }

    func verify(_ tokens: [Int]) throws {
        try validate(tokens)
        let rows = globals.output.rows
        if (verifiedLogitsBuffer?.length ?? 0) < tokens.count * rows * MemoryLayout<Float>.size {
            verifiedLogitsBuffer = try Self.floats(device, max(tokens.count, 4) * rows)
        }
        verifyStart = computed
        _ = try forward(tokens, wantsLogits: true, all: true)
    }

    func verifiedLogits(_ index: Int) -> [Float] {
        guard let buffer = verifiedLogitsBuffer, index < verifiedHidden.count else { return [] }
        return readLogits(from: buffer, row: index)
    }

    func accept(_ count: Int) {
        guard count < verifiedHidden.count else { return }
        truncate(to: verifyStart + count + 1)
        lastHidden = verifiedHidden[count]
    }

    /// 先読み 1 回（入力は drafter.input、logits は drafter.logits、次の隠れ状態は drafter.input の後ろ半分）
    private func encodeDraftStep(_ encoder: MTLComputeCommandEncoder, _ drafter: Drafter, position: Int) {
        let config = drafter.config, d = config.embeddingSize, outer = config.drafterOutputSize
        linear(encoder, drafter.preProjection, input: drafter.input, inStride: 2 * outer, count: 1, output: drafter.current, outStride: d)
        for (index, layer) in drafter.layers.enumerated() {
            let shape = config.layers[index], ff = shape.feedForwardSize
            normalize(encoder, drafter.current, layer.attentionNorm, into: drafter.normed, rows: 1, columns: d)
            linear(encoder, layer.query, input: drafter.normed, inStride: d, count: 1, output: drafter.queries, outStride: shape.querySize)
            encodeDraftQueryNorm(encoder, drafter, layer: index)
            encodeDraftAttention(encoder, drafter, layer: index, position: position)
            linear(encoder, layer.output, input: drafter.attended, inStride: shape.querySize, count: 1, output: drafter.projected,
                   outStride: d)
            normalize(encoder, drafter.projected, layer.postAttentionNorm, into: drafter.current, rows: 1, columns: d, add: (1, 1))
            normalize(encoder, drafter.current, layer.feedForwardNorm, into: drafter.normed, rows: 1, columns: d)
            linear(encoder, layer.up, input: drafter.normed, inStride: d, count: 1, output: drafter.up, outStride: ff)
            linear(encoder, layer.gate, input: drafter.normed, inStride: d, count: 1, output: drafter.gate, outStride: ff)
            activate(encoder, drafter.gate, up: drafter.up, activation: .gelu, count: ff)
            linear(encoder, layer.down, input: drafter.gate, inStride: ff, count: 1, output: drafter.projected, outStride: d)
            normalize(encoder, drafter.projected, layer.postFeedForwardNorm, into: drafter.current, rows: 1, columns: d,
                      add: (1, layer.outputScale))
        }
        normalize(encoder, drafter.current, drafter.outputNorm, into: drafter.normed, rows: 1, columns: d)
        linear(encoder, drafter.output, input: drafter.normed, inStride: d, count: 1, output: drafter.logits, outStride: drafter.output.rows)
        // 次の隠れ状態は、そのまま次の予想の入力の後ろ半分に書く
        linear(encoder, drafter.postProjection, input: drafter.normed, inStride: d, count: 1, output: drafter.input, outOffset: outer,
               outStride: outer)
    }

    /// 先読みの q のヘッドごとの正規化と RoPE（位置は本体がまだ読んでいない位置。表の 0 行目）
    private func encodeDraftQueryNorm(_ encoder: MTLComputeCommandEncoder, _ drafter: Drafter, layer index: Int) {
        let config = drafter.config, shape = config.layers[index], norm = drafter.layers[index].queryNorm
        let table = shape.sliding ? drafter.slidingRope : drafter.fullRope
        var arguments = GGUFMetalArgs()
        arguments.heads = UInt32(shape.headCount)
        arguments.kvHeads = UInt32(norm.heads)
        arguments.size = UInt32(shape.headSize)
        arguments.pairs = UInt32(shape.usesRope ? table.pairs : 0)
        arguments.epsilon = config.normEpsilon
        if norm.weight != nil { arguments.flags |= Flag.normWeight }
        if config.ropePairsAreSplit { arguments.flags |= Flag.splitPairs }
        let bindings: [Binding] = [(drafter.queries, 0), vector(norm.weight), (shape.sliding ? drafter.slidingRotation : drafter.rotation, 0)]
        run(.headNormRope, encoder, bindings, arguments, groups: shape.headCount, threads: Self.rowThreads(shape.headSize))
    }

    /// 先読みの注意: 本体の KV キャッシュの位置 0 … position − 1 を見る（直近だけを見る層は、position から窓の大きさ未満）
    private func encodeDraftAttention(_ encoder: MTLComputeCommandEncoder, _ drafter: Drafter, layer index: Int, position: Int) {
        let config = drafter.config, shape = config.layers[index]
        let source = shape.sliding ? drafter.sources.sliding : drafter.sources.full
        guard let keyBuffer = keys[source], let valueBuffer = values[source] else { return }
        var arguments = GGUFMetalArgs()
        arguments.count = 1
        arguments.heads = UInt32(shape.headCount)
        arguments.kvHeads = 1
        arguments.size = UInt32(shape.headSize)
        arguments.total = UInt32(position)
        // q は位置 position にあるが、キャッシュは position − 1 まで: 位置 position − 1 から見ることにして、窓を 1 つ小さくする
        arguments.start = UInt32(position - 1)
        arguments.window = UInt32(shape.sliding && config.slidingWindow > 1 ? config.slidingWindow - 1 : 0)
        arguments.scale = config.attentionScale
        arguments.softcap = config.attentionSoftcap
        let heads = shape.headCount
        run(cacheInHalf ? .attentionScoresHalf : .attentionScores, encoder, [(drafter.queries, 0), (keyBuffer, 0), (scores, 0)],
            arguments, width: position, height: heads)
        run(.attentionSoftmax, encoder, [(scores, 0), vector(nil)], arguments, groups: heads, threads: Self.rowThreads(4 * position))
        let quads = shape.headSize / 4
        run(cacheInHalf ? .attentionCombineHalf : .attentionCombine, encoder, [(scores, 0), (valueBuffer, 0), (drafter.attended, 0)],
            arguments, groups: heads, threads: quads * max(1, 256 / quads))
    }
}
#endif
