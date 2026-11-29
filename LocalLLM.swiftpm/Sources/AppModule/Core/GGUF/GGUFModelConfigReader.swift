import Foundation

/// GGUF のメタデータと重みの一覧から、モデルの構造を読み取る（llama.cpp の load_hparams / build_graph と同じ規則）。
extension GGUFModelConfig {
    /// 系列ごとの、計算の流れの違い
    private struct Rules {
        var splitPairs = true
        var norm: Norm = .rms
        var feedForward: FeedForward = .gated
        var activation: Activation = .silu
        var parallel = false
        var preNorms = true
        var gemmaEmbedding = false
        var rope = true
        var learnedPositions = false
    }

    private static func rules(_ family: Family, file: GGUFFile) -> Rules {
        var rules = Rules()
        switch family {
        case .llama, .mistral3, .internlm2, .xverse, .baichuan, .ernie45, .granite, .granitemoe, .minicpm, .smollm3, .maincoder, .chatglm,
             .deepseek, .bailingmoe, .ernie45moe, .graniteSWA, .llama4:
            rules.splitPairs = false
        case .glm4:
            // 画像も扱う版（GLM-4V）は M-RoPE（文章だけなら NEOX と同じ）
            rules.splitPairs = file.metadata["glm4.rope.dimension_sections"] != nil
        case .arcee:
            rules.splitPairs = false
            rules.feedForward = .sequential
            rules.activation = .reluSquared
        case .commandR, .cohere2:
            rules.splitPairs = false
            rules.norm = .layer
            rules.parallel = true
        case .cohere2moe:
            // 注意と FFN を同じ正規化の出力から並べて計算する。正規化は RMS の値があれば RMSNorm、無ければ LayerNorm
            rules.splitPairs = false
            rules.norm = file.archDouble("attention.layer_norm_rms_epsilon") != nil ? .rms : .layer
            rules.parallel = true
        case .olmo:
            rules.splitPairs = false
            rules.norm = .layer
        case .dbrx:
            rules.norm = .layer
        case .qwen, .qwen2, .qwen2vl, .qwen3, .qwen3vl, .phi3, .exaone, .seedOSS, .openelm, .lfm2, .qwen35, .qwen2moe, .qwen3moe, .olmoe,
             .qwen3vlmoe, .glm4moe, .dots1, .smallthinker, .lfm2moe, .qwen35moe, .hunyuanMoE, .minimaxM2, .bailingmoe2, .exaoneMoE,
             .hyV3, .mellum, .afmoe, .gptOSS, .flint, .kolibri1, .maple, .phimoe:
            break
        case .plamo:
            rules.parallel = true
        case .gemma, .gemma2, .gemma3, .gemma4, .gemma4Assistant:
            rules.activation = .gelu
            rules.gemmaEmbedding = true
        case .olmo2, .exaone4:
            rules.preNorms = false
        case .phi2, .falcon:
            rules.norm = .layer
            rules.feedForward = .sequential
            rules.activation = .gelu
            rules.parallel = true
        case .gptneox:
            rules.norm = .layer
            rules.feedForward = .sequential
            rules.activation = .gelu
            rules.parallel = file.bool("gptneox.use_parallel_residual") ?? true
        case .gpt2, .starcoder:
            rules.norm = .layer
            rules.feedForward = .sequential
            rules.activation = .gelu
            rules.rope = false
            rules.learnedPositions = true
        case .starcoder2, .codeshell:
            rules.norm = .layer
            rules.feedForward = .sequential
            rules.activation = .gelu
        case .stablelm:
            rules.norm = .layer
            rules.parallel = !file.has("blk.0.ffn_norm.weight")
        case .orion:
            rules.norm = .layer
        case .nemotron, .jais2:
            rules.norm = .layer
            rules.feedForward = .sequential
            rules.activation = .reluSquared
        }
        return rules
    }

    /// メタデータと重みの一覧から構造を決める。対応していない構造なら GGUFError を投げる。
    init(file: GGUFFile) throws {
        let arch = file.architecture
        let (family, embedding) = try Self.checkSupported(file)
        let rules = Self.rules(family, file: file)
        architecture = arch
        self.family = family
        name = file.name
        quantization = file.dominantQuantization
        // 最後の nextn_predict_layers 層は先読み（MTP）用で、ふつうの計算には使わない（llama.cpp の n_layer()）。
        // 先読み用のモデル（gemma4-assistant）は、全部の層がその先読みの層
        let nextn = family == .gemma4Assistant ? 0 : max(0, file.archInt("nextn_predict_layers") ?? 0)
        layerCount = try Self.require(file, "block_count") - nextn
        embeddingSize = try Self.require(file, "embedding_length")
        guard layerCount > 0, embedding.columns == embeddingSize else { throw GGUFError.invalid("token_embd shape") }
        vocabSize = embedding.rows
        contextLength = max(8, file.archInt("context_length") ?? 2048)
        norm = rules.norm
        let epsilonKey = rules.norm == .rms ? "attention.layer_norm_rms_epsilon" : "attention.layer_norm_epsilon"
        normEpsilon = Float(file.archDouble(epsilonKey) ?? 1e-5)
        feedForward = rules.feedForward
        activation = rules.activation
        parallelResidual = rules.parallel
        hasPreNorms = rules.preNorms
        learnedPositions = rules.learnedPositions
        ropePairsAreSplit = rules.splitPairs
        tiedOutput = !file.has("output.weight")
        // DeltaNet の層（Qwen3.5）も attn_qkv を持つので、注意の層だけを見る
        let deltaLayers = Self.deltaNetLayers(file, family: family, layers: layerCount)
        let firstAttention = (0..<layerCount).first {
            !deltaLayers[$0] && (file.has("blk.\($0).attn_q.weight") || file.has("blk.\($0).attn_qkv.weight"))
        } ?? 0
        hasFusedQKV = file.has("blk.\(firstAttention).attn_qkv.weight")
        hasFusedGateUp = rules.feedForward == .gated && !file.has("blk.0.ffn_gate.weight")

        // 直近だけを見る層
        (slidingWindow, slidingLayers) = Self.sliding(family: family, file: file, layers: layerCount)

        // 層ごとの形
        let read = try Self.readShapes(file, family: family, rules: rules, layers: layerCount, embeddingSize: embeddingSize,
                                       slidingWindow: slidingWindow, slidingLayers: slidingLayers, deltaLayers: deltaLayers)
        deltaNet = try Self.deltaNetSizes(file, family: family)
        moe = try Self.moeSizes(file, family: family, layers: layerCount)
        attentionOutputGate = Self.qwen35Families.contains(family)
        // AFMoE: 注意の出力 × sigmoid(attn_gate · x)（要素ごと）
        attentionGate = family == .afmoe ? AttentionGate() : nil
        // 注意のシンク（gpt-oss・Flint）
        hasAttentionSinks = Self.sinkFamilies.contains(family) && file.has("blk.0.attn_sinks.weight")
        let shapes = read.shapes, fullHead = read.fullHead, slidingHead = read.slidingHead
        layerShapes = shapes
        headCount = shapes.map(\.headCount).max() ?? 1
        kvHeadCount = shapes.map(\.kvHeadCount).max() ?? 1
        headSize = max(fullHead, slidingHead)
        feedForwardSize = shapes.map(\.feedForwardSize).max() ?? 0

        // RoPE
        let rope = try Self.rope(file, family: family, fullHead: fullHead, slidingHead: slidingHead)
        ropeDimensions = rope.dimensions
        slidingRopeDimensions = rope.slidingDimensions
        ropeBase = rope.base
        slidingRopeBase = rope.slidingBase
        ropeFactorsOnSlidingLayers = family != .gemma4 && family != .gemma4Assistant
        ropeScale = rope.scale
        yarn = rope.yarn
        slidingRopeScale = rope.slidingScale
        // llama.cpp は attn_factor を cos / sin に掛ける（YaRN のときは YaRN の倍率に入れてある）
        ropeAttentionFactor = rope.yarn == nil ? Float(file.archDouble("rope.scaling.attn_factor") ?? 1) : 1
        ropeOriginalContext = file.archInt("rope.scaling.original_context_length") ?? (file.archInt("context_length") ?? 0)
        contextLength = try Self.usableContext(file, family: family, trained: contextLength, yarn: yarn,
                                               learnedPositions: rules.learnedPositions)

        // 倍率（あとで applyScales が系列ごとに決める）
        attentionScale = 1
        embeddingScale = 1
        residualScale = 1
        logitScale = 1
        attentionSoftcap = 0
        finalSoftcap = 0

        // 正規化
        (hasPostNorms, hasQKNorm, qkNormIsFull) = Self.normalization(file, family: family, layer: firstAttention,
                                                                     shape: shapes[firstAttention])
        convolutionLength = Self.lfm2Families.contains(family) ? (file.archInt("shortconv.l_cache") ?? 3) : 0
        hasValueNorm = family == .gemma4
        qkNormAfterRope = family == .maincoder || family == .hunyuanMoE || family == .llama4
        if family == .llama4 {
            // Llama 4: RoPE を使う層の q・k を、重みのない RMSNorm で（RoPE のあと）。128 個の専門家の Maverick は使わない
            unitQKNorm = (moe?.expertCount ?? 0) != 128
            if unitQKNorm { (hasQKNorm, qkNormIsFull) = (true, false) }
        }
        perLayerInputSize = file.has("per_layer_token_embd.weight") ? (file.archInt("embedding_length_per_layer_input") ?? 0) : 0
        if family == .gemma4Assistant {
            drafterOutputSize = try Self.require(file, "embedding_length_out")
        }
        applyScales(family: family, file: file, headSize: fullHead, gemmaEmbedding: rules.gemmaEmbedding)

        if family == .llama4 {
            // sliding_window = 0 の Llama 4 は、llama.cpp でも温度の調整の値が無くて動かない。直近を見る層の底が違うものは扱えない
            if file.archInt("attention.sliding_window") == 0 {
                throw GGUFError.unsupportedArchitecture("llama4 (sliding_window = 0)")
            }
            if let swaBase = file.archDouble("rope.freq_base_swa"), Float(swaBase) != ropeBase {
                throw GGUFError.unsupportedArchitecture("llama4 (rope.freq_base_swa)")
            }
        }
        if family == .baichuan && layerCount != 32 {
            // llama.cpp は 7B（32 層）だけ RoPE、それ以外は ALiBi
            throw GGUFError.unsupportedArchitecture("baichuan (ALiBi)")
        }
        // q・k・v の射影の値を ±clamp_kqv に抑える（llama.cpp の build_qkv。DBRX・OLMo）
        let clamp = Float(file.archDouble("attention.clamp_kqv") ?? 0)
        qkvClamp = clamp > 0 ? clamp : 0
        try validateTensors(file)
    }

    /// 対応している構造か（系列と、埋め込みの表）
    private static func checkSupported(_ file: GGUFFile) throws -> (Family, GGUFTensorInfo) {
        let arch = file.architecture
        guard let family = supportedArchitectures[arch] else {
            throw GGUFError.unsupportedArchitecture(arch.isEmpty ? "?" : arch)
        }
        guard let embedding = file.tensor("token_embd.weight"), embedding.dimensions.count == 2 else {
            throw GGUFError.missingTensor("token_embd.weight")
        }
        // 混合エキスパート（MoE）は、対応している系列だけ
        if !moeFamilies.contains(family), file.has("blk.0.ffn_gate_inp.weight") || (file.archInt("expert_count") ?? 0) > 0 {
            throw GGUFError.unsupportedArchitecture("\(arch) (MoE)")
        }
        return (family, embedding)
    }

    /// RoPE の次元・底・倍率
    private static func rope(_ file: GGUFFile, family: Family, fullHead: Int, slidingHead: Int) throws
        -> (dimensions: Int, slidingDimensions: Int, base: Float, slidingBase: Float, scale: Float, yarn: YaRN?, slidingScale: Float) {
        let dimensions = file.archInt("rope.dimension_count") ?? fullHead
        let slidingDimensions = file.archInt("rope.dimension_count_swa") ?? min(dimensions, slidingHead)
        guard dimensions % 2 == 0, dimensions <= fullHead, slidingDimensions % 2 == 0,
              slidingDimensions <= slidingHead else { throw GGUFError.invalid("rope dimensions") }
        let base = Float(file.archDouble("rope.freq_base") ?? 10000)
        var slidingBase = Float(file.archDouble("rope.freq_base_swa") ?? (family == .gemma3 ? 10000 : Double(base)))
        // EXAONE MoE の直近だけを見る層は、全体と同じ底（llama.cpp の get_rope_params）
        if family == .exaoneMoE { slidingBase = base }
        // Flint は直近だけを見る層の底を読まず、llama.cpp の既定（10000）のまま
        if family == .flint || family == .graniteSWA { slidingBase = 10000 }
        // Kolibri-1 は直近だけを見る層の底を読まず、全体と同じ底
        if family == .kolibri1 { slidingBase = base }
        let (scale, yarn) = ropeScaling(file)
        // llama.cpp: 直近だけを見る層は、系列によって全体と同じ倍率か、伸ばさない（1）
        let scalesSliding: Set<Family> = [.gemma2, .cohere2, .exaone4, .exaoneMoE, .gptOSS, .kolibri1, .maple, .cohere2moe]
        return (dimensions, slidingDimensions, base, slidingBase, scale, yarn, scalesSliding.contains(family) ? scale : 1)
    }

    /// 層ごとの形（ヘッドの数・大きさ・FFN・RoPE を使うか・KV キャッシュを持つ層）
    private static func readShapes(_ file: GGUFFile, family: Family, rules: Rules, layers: Int, embeddingSize: Int,
                                   slidingWindow: Int, slidingLayers: [Bool], deltaLayers: [Bool]) throws
        -> (shapes: [Layer], fullHead: Int, slidingHead: Int) {
        let arch = file.architecture
        let heads = try perLayer(file, "attention.head_count", layers: layers)
        let kvHeads = perLayerOptional(file, "attention.head_count_kv", layers: layers) ?? heads
        let fullHead = file.archInt("attention.key_length") ?? (embeddingSize / max(heads[0], 1))
        let slidingHead = file.archInt("attention.key_length_swa") ?? fullHead
        if let value = file.archInt("attention.value_length"), value != fullHead {
            throw GGUFError.unsupportedArchitecture("\(arch) (key_length != value_length)")
        }
        if let value = file.archInt("attention.value_length_swa"), value != slidingHead {
            throw GGUFError.unsupportedArchitecture("\(arch) (key_length_swa != value_length_swa)")
        }
        let shared = family == .gemma4 ? (file.archInt("attention.shared_kv_layers") ?? 0) : 0
        let ownCache = layers - shared
        var shapes: [Layer] = []
        for index in 0..<layers {
            // LFM2: KV のヘッドが 0 の層は、注意の代わりに短い畳み込み
            let convolution = lfm2Families.contains(family) && kvHeads[index] == 0
            let sliding = slidingWindow > 0 && slidingLayers[index] && !convolution
            let rope = rules.rope && usesRope(family: family, file: file, layer: index, sliding: sliding, hasSliding: slidingWindow > 0)
            let kvLayer = index >= ownCache ? ownCache - (sliding ? 2 : 1) : index
            // MoE の層は、専門家 1 つの大きさ
            let moe = file.has("blk.\(index).ffn_gate_inp.weight")
            let ff = moe ? (expertFeedForward(file, layer: index) ?? 0) : try feedForwardSize(file, layer: index)
            let delta = deltaLayers[index]
            shapes.append(Layer(headCount: heads[index], kvHeadCount: convolution ? heads[index] : kvHeads[index],
                                headSize: sliding ? slidingHead : fullHead, feedForwardSize: ff,
                                usesRope: rope && !convolution && !delta, sliding: sliding, kvLayer: kvLayer,
                                convolution: convolution, deltaNet: delta, moe: moe))
        }
        try validateShapes(shapes)
        return (shapes, fullHead, slidingHead)
    }

    private static func validateShapes(_ shapes: [Layer]) throws {
        for (index, shape) in shapes.enumerated() where !shape.isRecurrent {
            guard shape.headCount > 0, shape.kvHeadCount > 0, shape.headCount % shape.kvHeadCount == 0,
                  shape.kvLayer >= 0, shape.kvLayer <= index else { throw GGUFError.invalid("head counts") }
            let source = shapes[shape.kvLayer]
            guard source.kvLayer == shape.kvLayer, source.kvSize == shape.kvSize, source.sliding == shape.sliding else {
                throw GGUFError.invalid("shared KV layer \(index)")
            }
        }
    }

    /// 専門家の混合（MoE）の大きさと選び方（llama.cpp の各系列の build_moe_ffn の引数と同じ）
    private static func moeSizes(_ file: GGUFFile, family: Family, layers: Int) throws -> MoE? {
        guard moeFamilies.contains(family), let up = firstExperts(file) else { return nil }
        let count = try require(file, "expert_count")
        let used = try require(file, "expert_used_count")
        guard count > 0, used > 0, used <= count, up.dimensions.count == 3 else {
            throw GGUFError.unsupportedArchitecture("\(file.architecture) (experts)")
        }
        let merged = up.name.hasSuffix("ffn_gate_up_exps.weight")
        // 共通の専門家は、llama.cpp がそれを足す系列だけ（ファイルにあっても使わない系列がある）
        var shared = 0
        if sharedExpertFamilies.contains(family) {
            shared = (0..<layers).lazy.compactMap { file.tensor("blk.\($0).ffn_up_shexp.weight")?.dimensions.dropFirst().first }.first ?? 0
            // gate と up が 1 つにまとまっている（ffn_gate_shexp が無く、ffn_up_shexp が 2 × ff 行。Granite 4.1）
            if shared > 0, Self.hasFusedSharedExpert(file, layers: layers) { shared /= 2 }
        }
        let gated = shared > 0 && (0..<layers).contains { file.has("blk.\($0).ffn_gate_inp_shexp.weight") }
        let ff: Int = merged ? up.dimensions[1] / 2 : up.dimensions[1]
        let normalize = normalizesExpertWeights(family, file: file)
        // llama.cpp が倍率を 1 に決めている系列は、メタデータに書いてあっても使わない
        let scale = unitScaleFamilies.contains(family) ? 0 : Float(file.archDouble("expert_weights_scale") ?? 0)
        var moe = MoE(expertCount: count, expertsUsed: used, expertFeedForward: ff, sharedFeedForward: shared, sharedGated: gated,
                      normalizeWeights: normalize, weightScale: scale)
        moe.gating = expertGating(family, file: file)
        if family == .gptOSS { moe.activation = .swigluOAI }
        if family == .smallthinker {
            // SmallThinker: ReLU の FFN、振り分けは層の入力（正規化する前）から
            moe.activation = .relu
            moe.routesFromLayerInput = true
        }
        // Kolibri-1: 選ぶときは振り分けの値 + バイアスの上位、重みはバイアスを足さない値の sigmoid
        if family == .kolibri1 { moe.selectionBiasOnLogits = true }
        // Cohere2 MoE: 共通の専門家がある層は (専門家 + 共通の専門家) × 0.5
        if family == .cohere2moe { moe.sharedMixScale = 0.5 }
        // Llama 4: sigmoid で 1 つ選び、重みは専門家の FFN の入力に掛ける（合計で割らない）
        if family == .llama4 {
            moe.gating = .sigmoid
            moe.weightsBeforeFeedForward = true
        }
        if family == .maple {
            // Maple: silu(min(gate, l)) × clamp(up, ±l)（l は swiglu_clamp_exp。層ごとの値が同じときだけ）
            moe.clampLimit = try swigluClamp(file, layers: layers)
            moe.clampsGate = moe.clampLimit > 0
        }
        if let groups = file.archInt("expert_group_count"), groups > 1 {
            guard count % groups == 0 else { throw GGUFError.unsupportedArchitecture("\(file.architecture) (expert groups)") }
            moe.groupCount = groups
            moe.groupsUsed = min(groups, max(1, file.archInt("expert_group_used_count") ?? groups))
        }
        return moe
    }

    /// swiglu_clamp_exp（1 つの値か、層ごとの並び）。層ごとに違う値には対応していない
    private static func swigluClamp(_ file: GGUFFile, layers: Int) throws -> Float {
        let key = "\(file.architecture).swiglu_clamp_exp"
        if let values = file.metadata[key]?.floatArray {
            let used = values.prefix(layers).filter { $0 > 1e-6 }
            guard let first = used.first else { return 0 }
            guard used.count == min(values.count, layers), used.allSatisfy({ $0 == first }) else {
                throw GGUFError.unsupportedArchitecture("\(file.architecture) (swiglu_clamp_exp per layer)")
            }
            return first
        }
        let value = file.double(key) ?? 0
        return value > 1e-6 ? Float(value) : 0
    }

    /// 専門家の gate・up の重み（どれか 1 つ。gate と up がまとまっているものも）
    private static func firstExperts(_ file: GGUFFile) -> GGUFTensorInfo? {
        file.tensors.first { $0.name.hasSuffix("ffn_up_exps.weight") || $0.name.hasSuffix("ffn_gate_up_exps.weight") }
    }

    /// 層の専門家 1 つの FFN の大きさ（MoE の層でなければ nil）
    private static func expertFeedForward(_ file: GGUFFile, layer: Int) -> Int? {
        if let up = file.tensor("blk.\(layer).ffn_up_exps.weight"), up.dimensions.count == 3 { return up.dimensions[1] }
        if let merged = file.tensor("blk.\(layer).ffn_gate_up_exps.weight"), merged.dimensions.count == 3 { return merged.dimensions[1] / 2 }
        return nil
    }

    /// 選んだ専門家の重みを合計で割るか（llama.cpp の各系列の norm_w）
    private static func normalizesExpertWeights(_ family: Family, file: GGUFFile) -> Bool {
        switch family {
        case .qwen2moe, .olmoe, .deepseek, .gptOSS, .llama4:
            return false
        case .bailingmoe, .glm4moe, .dots1, .bailingmoe2, .exaoneMoE, .hyV3, .afmoe, .flint, .kolibri1, .cohere2moe:
            return file.bool("\(file.architecture).expert_weights_norm") ?? false
        case .mellum:
            return file.bool("mellum.expert_weights_norm") ?? true
        default:
            return true
        }
    }

    /// 振り分けの値から確率を出す方法（llama.cpp の expert_gating_func。決まっている系列はその値）
    private static func expertGating(_ family: Family, file: GGUFFile) -> MoE.Gating {
        switch family {
        case .glm4moe, .hyV3, .afmoe, .kolibri1, .cohere2moe:
            // GLM-4.5・HY V3・AFMoE・Kolibri-1・Cohere2 MoE は書いていなければ sigmoid
            return gatingKey(file, otherwise: .sigmoid)
        case .dots1, .smallthinker, .lfm2moe, .minimaxM2, .bailingmoe2, .exaoneMoE, .mellum, .flint:
            return gatingKey(file, otherwise: .softmax)
        case .gptOSS:
            return .softmaxWeight
        default:
            return .softmax
        }
    }

    /// メタデータの expert_gating_func（1 softmax・2 sigmoid・3 選んだ重みを softmax・4 √softplus）
    private static func gatingKey(_ file: GGUFFile, otherwise fallback: MoE.Gating) -> MoE.Gating {
        switch file.archInt("expert_gating_func") {
        case 1: return .softmax
        case 2: return .sigmoid
        case 3: return .softmaxWeight
        case 4: return .sqrtSoftplus
        default: return fallback
        }
    }

    /// 専門家の混合に対応している系列
    static let moeFamilies: Set<Family> = [.qwen2moe, .qwen3moe, .olmoe, .granitemoe, .llama, .qwen3vlmoe, .deepseek, .ernie45moe,
                                           .bailingmoe, .glm4moe, .dots1, .smallthinker, .lfm2moe, .qwen35moe, .hunyuanMoE, .minimaxM2,
                                           .bailingmoe2, .exaoneMoE, .hyV3, .mellum, .afmoe, .gptOSS, .flint, .kolibri1, .maple,
                                           .phimoe, .graniteSWA, .cohere2moe, .dbrx, .llama4]

    /// 専門家の重みの倍率を llama.cpp が 1 に決めている系列（expert_weights_scale を読まない）
    private static let unitScaleFamilies: Set<Family> = [.kolibri1, .maple]

    /// 共通の専門家（ffn_*_shexp）を足す系列
    private static let sharedExpertFamilies: Set<Family> = [.qwen2moe, .granitemoe, .deepseek, .ernie45moe, .bailingmoe, .glm4moe,
                                                            .dots1, .qwen35moe, .hunyuanMoE, .bailingmoe2, .exaoneMoE, .hyV3,
                                                            .afmoe, .flint, .kolibri1, .graniteSWA, .cohere2moe, .llama4]

    /// 共通の専門家の gate と up が 1 つにまとまっているか（ffn_gate_shexp が無い）
    static func hasFusedSharedExpert(_ file: GGUFFile, layers: Int) -> Bool {
        guard let layer = (0..<layers).first(where: { file.has("blk.\($0).ffn_up_shexp.weight") }) else { return false }
        return !file.has("blk.\(layer).ffn_gate_shexp.weight")
    }

    /// 注意のシンクを使う系列
    private static let sinkFamilies: Set<Family> = [.gptOSS, .flint, .graniteSWA]

    /// LFM2 の形（短い畳み込みの層と注意の層）・Qwen3.5 の形（Gated DeltaNet と、出力にゲートがある注意）の系列
    private static let lfm2Families: Set<Family> = [.lfm2, .lfm2moe]
    private static let qwen35Families: Set<Family> = [.qwen35, .qwen35moe]

    /// Gated DeltaNet の層（Qwen3.5: メタデータの層の並びか、full_attention_interval 層ごとに 1 層だけ注意）
    private static func deltaNetLayers(_ file: GGUFFile, family: Family, layers: Int) -> [Bool] {
        guard qwen35Families.contains(family) else { return [Bool](repeating: false, count: layers) }
        if let flags = file.metadata["\(file.architecture).attention.recurrent_layers"]?.intArray, flags.count >= layers {
            return (0..<layers).map { flags[$0] != 0 }
        }
        let interval = max(1, file.archInt("full_attention_interval") ?? 4)
        return (0..<layers).map { ($0 + 1) % interval != 0 }
    }

    /// Gated DeltaNet の大きさ（ssm.state_size = キーのヘッドの大きさ、group_count = キーのヘッドの数、
    /// time_step_rank = バリューのヘッドの数、inner_size = バリュー全体の大きさ）
    private static func deltaNetSizes(_ file: GGUFFile, family: Family) throws -> DeltaNet? {
        guard qwen35Families.contains(family) else { return nil }
        let keyHeadSize = try require(file, "ssm.state_size")
        let keyHeads = try require(file, "ssm.group_count")
        let valueHeads = try require(file, "ssm.time_step_rank")
        let inner = try require(file, "ssm.inner_size")
        guard keyHeads > 0, valueHeads > 0, inner % valueHeads == 0, valueHeads % keyHeads == 0,
              inner / valueHeads == keyHeadSize else {
            throw GGUFError.unsupportedArchitecture("\(file.architecture) (DeltaNet sizes)")
        }
        return DeltaNet(convolutionLength: try require(file, "ssm.conv_kernel"), keyHeads: keyHeads, keyHeadSize: keyHeadSize,
                        valueHeads: valueHeads, valueHeadSize: inner / valueHeads)
    }

    /// 使える文脈の長さ（伸ばす仕組みのうち使わないものがあれば、その元の長さまで）
    private static func usableContext(_ file: GGUFFile, family: Family, trained: Int, yarn: YaRN?, learnedPositions: Bool) throws -> Int {
        var context = trained
        if yarn == nil, !file.has("rope_factors_long.weight"), let original = file.archInt("rope.scaling.original_context_length"),
           original > 0 {
            // 学習時より長い文脈に伸ばす仕組みのうち、YaRN と LongRoPE（rope_factors_long）以外は使わないので、学習時の長さまでにする
            context = min(context, original)
        }
        if family == .llama4 {
            // Llama 4 の、8192 トークンずつに区切る注意と、RoPE を使わない層の温度の調整は、8191 番目より前の位置では効かない。
            // それより長い文脈は使わない（その中では、ふつうの注意と同じ計算になる）
            context = min(context, 8191)
        }
        if family == .mistral3, (file.archDouble("attention.temperature_scale") ?? 0) != 0 {
            // 長い文脈で q を強める仕組みは、元の長さの中では効かないので、その長さまでにする
            context = min(context, yarn?.originalContext ?? context)
        }
        if learnedPositions {
            guard let positions = file.tensor("position_embd.weight") else { throw GGUFError.missingTensor("position_embd.weight") }
            context = min(context, positions.rows)
        }
        return context
    }

    private static func require(_ file: GGUFFile, _ suffix: String) throws -> Int {
        guard let value = file.archInt(suffix) else { throw GGUFError.missingMetadata("\(file.architecture).\(suffix)") }
        return value
    }

    /// 1 つの値か、層ごとの配列
    private static func perLayerOptional(_ file: GGUFFile, _ suffix: String, layers: Int) -> [Int]? {
        let key = "\(file.architecture).\(suffix)"
        if let values = file.metadata[key]?.intArray, values.count >= layers { return Array(values.prefix(layers)) }
        if let value = file.int(key) { return [Int](repeating: value, count: layers) }
        return nil
    }

    private static func perLayer(_ file: GGUFFile, _ suffix: String, layers: Int) throws -> [Int] {
        guard let values = perLayerOptional(file, suffix, layers: layers) else {
            throw GGUFError.missingMetadata("\(file.architecture).\(suffix)")
        }
        return values
    }

    private static func feedForwardSize(_ file: GGUFFile, layer: Int) throws -> Int {
        if let down = file.tensor("blk.\(layer).ffn_down.weight") { return down.columns }
        if let sizes = perLayerOptional(file, "feed_forward_length", layers: layer + 1) { return sizes[layer] }
        throw GGUFError.missingMetadata("\(file.architecture).feed_forward_length")
    }

    /// 直近だけを見る層の窓と並び
    private static func sliding(family: Family, file: GGUFFile, layers: Int) -> (Int, [Bool]) {
        let window = file.archInt("attention.sliding_window") ?? 0
        let period: Int
        switch family {
        case .gemma2: return (window > 0 ? window : 4096, slidingPattern(file: file, layers: layers, defaultPeriod: 2))
        case .gemma3: period = 6
        case .gemma4, .gemma4Assistant: period = 5
        case .cohere2, .olmo2: period = 4
        case .cohere2moe:
            // 4 層ごとに最初の 1 層が全体を見る（メタデータに並びがあればそれ）
            guard window > 0 else { return (0, []) }
            return (window, slidingPattern(file: file, layers: layers, defaultPeriod: 4, denseFirst: true))
        case .lfm2, .lfm2moe:
            // 注意の層はすべて直近だけを見る
            guard window > 0 else { return (0, []) }
            return (window, [Bool](repeating: true, count: layers))
        case .exaone4:
            // llama.cpp は 32B（64 層）だけ直近を見る層を使う
            guard layers == 64 else { return (0, []) }
            return (window > 0 ? window : 4096, slidingPattern(file: file, layers: layers, defaultPeriod: 4))
        case .exaoneMoE, .mellum, .afmoe:
            period = 4
        case .gptOSS:
            period = 2
        case .flint, .kolibri1, .maple, .graniteSWA:
            // 層ごとの並び（メタデータにある）
            period = 0
        case .smallthinker:
            // llama.cpp は窓を 4096 に決め打ちし、4 層ごとに最初の 1 層が全体を見る（その層は RoPE を使わない）
            guard window > 0 else { return (0, []) }
            return (4096, slidingPattern(file: file, layers: layers, defaultPeriod: 4, denseFirst: true))
        default: return (0, [])
        }
        guard window > 0 else { return (0, []) }
        return (window, slidingPattern(file: file, layers: layers, defaultPeriod: period))
    }

    /// 直近だけを見る層の並び（メタデータに無ければ、period 層ごとに最後の 1 層だけ全体を見る。denseFirst なら最初の 1 層）
    private static func slidingPattern(file: GGUFFile, layers: Int, defaultPeriod: Int, denseFirst: Bool = false) -> [Bool] {
        let key = "\(file.architecture).attention.sliding_window_pattern"
        if let flags = file.metadata[key]?.intArray, flags.count >= layers {
            return (0..<layers).map { flags[$0] != 0 }
        }
        let period = file.int(key) ?? defaultPeriod
        if denseFirst { return (0..<layers).map { period == 0 || $0 % period != 0 } }
        return (0..<layers).map { period == 0 || ($0 % period) < (period - 1) }
    }

    /// その層で位置の回転（RoPE）を使うか
    private static func usesRope(family: Family, file: GGUFFile, layer: Int, sliding: Bool, hasSliding: Bool) -> Bool {
        switch family {
        case .smollm3, .llama4:
            // 4 層ごとに 1 層は回転しない（NoPE）
            return (layer + 1) % 4 != 0
        case .afmoe:
            // 4 層ごとに最後の 1 層（全体を見る層）は回転しない
            return (layer + 1) % 4 != 0
        case .flint, .graniteSWA:
            // 層ごとの並び（メタデータの attention.rope_pattern。無ければすべての層）
            guard let flags = file.metadata["\(file.architecture).attention.rope_pattern"]?.intArray, layer < flags.count else {
                return true
            }
            return flags[layer] != 0
        case .smallthinker:
            // 直近だけを見る層があるモデルは、4 層ごとに最初の 1 層が回転しない
            return !hasSliding || layer % 4 != 0
        case .cohere2moe:
            // 直近だけを見る層と、先頭のふつうの FFN の層が回転する
            return sliding || layer < (file.archInt("leading_dense_block_count") ?? 0)
        case .cohere2, .exaoneMoE, .kolibri1, .maple:
            // 直近だけを見る層だけ回転する（Kolibri-1・Maple は rope_pattern = 直近を見る層の並び）
            return sliding
        case .exaone4:
            return sliding || !hasSliding
        case .granite:
            return file.bool("granite.rope.scaling.finetuned") ?? true
        default:
            return true
        }
    }

    /// RoPE の周波数の倍率と YaRN の値
    private static func ropeScaling(_ file: GGUFFile) -> (Float, YaRN?) {
        let factor = file.archDouble("rope.scaling.factor") ?? file.archDouble("rope.scale_linear") ?? 0
        let type = file.string("\(file.architecture).rope.scaling.type") ?? (factor > 0 ? "linear" : "none")
        guard type != "none", factor > 0 else { return (1, nil) }
        let scale = Float(1 / factor)
        guard type == "yarn", factor > 1 else { return (type == "linear" ? scale : 1, nil) }
        let original = file.archInt("rope.scaling.original_context_length") ?? (file.archInt("context_length") ?? 2048)
        // llama.cpp: cos / sin に (1 + 0.1 ln f) を掛ける（log_mul があれば、その分を割る）
        let logFactor = Float(Foundation.log(factor))
        var magnitude = 1 + 0.1 * logFactor
        if let logMul = file.archDouble("rope.scaling.yarn_log_multiplier"), logMul != 0 {
            magnitude /= 1 + 0.1 * Float(logMul) * logFactor
        }
        magnitude *= Float(file.archDouble("rope.scaling.attn_factor") ?? 1)
        let yarn = YaRN(originalContext: original,
                        betaFast: Float(file.archDouble("rope.scaling.yarn_beta_fast") ?? 32),
                        betaSlow: Float(file.archDouble("rope.scaling.yarn_beta_slow") ?? 1),
                        magnitude: magnitude)
        return (scale, yarn)
    }

    /// 後ろの正規化・q / k の正規化（全体か、ヘッドごとか）
    private static func normalization(_ file: GGUFFile, family: Family, layer: Int, shape: Layer) -> (Bool, Bool, Bool) {
        let prefix = "blk.\(layer)."
        let post = family != .seedOSS && file.has(prefix + "post_attention_norm.weight") && file.has(prefix + "post_ffw_norm.weight")
        guard let qNorm = file.tensor(prefix + "attn_q_norm.weight") else { return (post, false, false) }
        let full = qNorm.dimensions.count == 1 && qNorm.elementCount == shape.querySize && shape.headCount > 1
        return (post, true, full)
    }

    /// 系列ごとの倍率（注意・埋め込み・FFN の出力・logits・tanh の上限）
    private mutating func applyScales(family: Family, file: GGUFFile, headSize: Int, gemmaEmbedding: Bool) {
        attentionScale = 1 / Float(headSize).squareRoot()
        if let scale = file.archDouble("attention.scale"), scale != 0 { attentionScale = Float(scale) }
        if family == .gemma4 || family == .gemma4Assistant { attentionScale = 1 }
        if gemmaEmbedding { embeddingScale = Float(embeddingSize).squareRoot() }
        switch family {
        case .gemma2:
            attentionSoftcap = Float(file.archDouble("attn_logit_softcapping") ?? 50)
            finalSoftcap = Float(file.archDouble("final_logit_softcapping") ?? 30)
        case .gemma3, .gemma4:
            finalSoftcap = Float(file.archDouble("final_logit_softcapping") ?? 0)
        case .commandR, .cohere2, .cohere2moe:
            let scale = Float(file.archDouble("logit_scale") ?? 0)
            logitScale = scale == 0 ? 1 : scale
        case .granite, .granitemoe, .graniteSWA:
            let logit = Float(file.archDouble("logit_scale") ?? 1)
            logitScale = logit == 0 ? 1 : 1 / logit
            let residual = Float(file.archDouble("residual_scale") ?? 0)
            residualScale = residual == 0 ? 1 : residual
            let embedding = Float(file.archDouble("embedding_scale") ?? 0)
            embeddingScale = embedding == 0 ? 1 : embedding
        case .afmoe:
            // MuP: 埋め込み × √d
            embeddingScale = Float(embeddingSize).squareRoot()
        case .minicpm:
            let logit = Float(file.archDouble("logit_scale") ?? Double(256 / Float(embeddingSize)))
            logitScale = logit == 0 ? 1 : 1 / logit
            residualScale = Float(file.archDouble("residual_scale") ?? Double(1.4 / Float(layerCount).squareRoot()))
            embeddingScale = Float(file.archDouble("embedding_scale") ?? 12)
        default:
            break
        }
    }

    // MARK: - 重みの確認

    /// 必要な重みがそろっていて、形が合っているかを確かめる
    private func validateTensors(_ file: GGUFFile) throws {
        try check(file, Self.lfm2Families.contains(family) ? "token_embd_norm.weight" : "output_norm.weight", rows: 1, columns: embeddingSize,
                  optional: family == .olmo)
        if let output = file.tensor("output.weight") {
            guard output.columns == embeddingSize, output.rows <= vocabSize else { throw GGUFError.invalid("output.weight shape") }
        }
        if drafterOutputSize > 0 {
            // 先読み用: 入力（本体の埋め込みと隠れ状態をつなげたもの）の射影と、次の隠れ状態の射影
            try check(file, "nextn.pre_projection.weight", rows: embeddingSize, columns: 2 * drafterOutputSize)
            try check(file, "nextn.post_projection.weight", rows: drafterOutputSize, columns: embeddingSize)
        }
        if perLayerInputSize > 0 {
            try check(file, "per_layer_token_embd.weight", rows: vocabSize, columns: perLayerInputSize * layerCount)
            try check(file, "per_layer_model_proj.weight", rows: perLayerInputSize * layerCount, columns: embeddingSize)
            try check(file, "per_layer_proj_norm.weight", rows: 1, columns: perLayerInputSize)
        }
        for (layer, shape) in layers.enumerated() {
            try validateLayer(file, layer: layer, shape: shape)
        }
    }

    private func validateLayer(_ file: GGUFFile, layer: Int, shape: Layer) throws {
        let prefix = "blk.\(layer)."
        let d = embeddingSize, q = shape.querySize, kv = shape.kvSize, ff = shape.feedForwardSize
        // 先読み用のモデルは k・v を持たない（本体の KV キャッシュを使う）
        let ownsCache = shape.kvLayer == layer && drafterOutputSize == 0
        if shape.deltaNet, let delta = deltaNet {
            try validateDeltaNet(file, prefix: prefix, delta: delta)
            try validateGatedFeedForward(file, prefix: prefix, shape: shape)
            return
        }
        if shape.convolution {
            try check(file, prefix + "attn_norm.weight", rows: 1, columns: d)
            try check(file, prefix + "shortconv.in_proj.weight", rows: 3 * d, columns: d)
            try check(file, prefix + "shortconv.out_proj.weight", rows: d, columns: d)
            try check(file, prefix + "shortconv.conv.weight", rows: d, columns: convolutionLength)
            try check(file, prefix + "ffn_norm.weight", rows: 1, columns: d)
            try validateGatedFeedForward(file, prefix: prefix, shape: shape)
            return
        }
        if hasPreNorms && family != .olmo {
            try check(file, prefix + (family == .falcon && file.has(prefix + "attn_norm_2.weight") ? "attn_norm_2.weight" : "attn_norm.weight"),
                      rows: 1, columns: d)
        }
        if hasFusedQKV {
            try check(file, prefix + "attn_qkv.weight", rows: q + 2 * kv, columns: d)
        } else {
            try check(file, prefix + "attn_q.weight", rows: attentionOutputGate ? 2 * q : q, columns: d)
            if ownsCache {
                try check(file, prefix + "attn_k.weight", rows: kv, columns: d)
                // Gemma 4 は v が無ければ k を使う
                try check(file, prefix + "attn_v.weight", rows: kv, columns: d, optional: family == .gemma4)
            }
        }
        try check(file, prefix + "attn_output.weight", rows: d, columns: q)
        if let gate = attentionGate {
            try check(file, prefix + "attn_gate.weight", rows: gate.perHead ? shape.headCount : q, columns: d)
        }
        if shape.moe, let moe {
            try validateExperts(file, prefix: prefix, moe: moe, feedForward: ff)
            return
        }
        switch feedForward {
        case .gated where hasFusedGateUp:
            try check(file, prefix + "ffn_up.weight", rows: 2 * ff, columns: d)
        case .gated:
            try check(file, prefix + "ffn_gate.weight", rows: ff, columns: d)
            try check(file, prefix + "ffn_up.weight", rows: ff, columns: d)
        case .sequential:
            try check(file, prefix + "ffn_up.weight", rows: ff, columns: d)
        }
        try check(file, prefix + "ffn_down.weight", rows: d, columns: ff)
        if hasQKNorm && !unitQKNorm {
            let width = qkNormIsFull ? q : shape.headSize
            try checkVector(file, prefix + "attn_q_norm.weight", width: width, orPerHead: q)
            if ownsCache { try checkVector(file, prefix + "attn_k_norm.weight", width: qkNormIsFull ? kv : shape.headSize, orPerHead: kv) }
        }
        if hasPostNorms {
            try check(file, prefix + "post_attention_norm.weight", rows: 1, columns: d)
            try check(file, prefix + "post_ffw_norm.weight", rows: 1, columns: d)
        }
        if perLayerInputSize > 0 {
            try check(file, prefix + "inp_gate.weight", rows: perLayerInputSize, columns: d)
            try check(file, prefix + "proj.weight", rows: d, columns: perLayerInputSize)
            try check(file, prefix + "post_norm.weight", rows: 1, columns: d)
        }
    }

    /// 専門家の重み: 振り分け [専門家][d]、gate・up [専門家 × ff][d]（まとめてあれば [専門家 × 2ff][d]）、down [専門家 × d][ff]、
    /// 共通の専門家
    private func validateExperts(_ file: GGUFFile, prefix: String, moe: MoE, feedForward ff: Int) throws {
        let d = embeddingSize, count = moe.expertCount
        try check(file, prefix + "ffn_gate_inp.weight", rows: count, columns: d)
        if file.has(prefix + "ffn_gate_up_exps.weight") {
            try check(file, prefix + "ffn_gate_up_exps.weight", rows: count * 2 * ff, columns: d)
        } else {
            try check(file, prefix + "ffn_gate_exps.weight", rows: count * ff, columns: d)
            try check(file, prefix + "ffn_up_exps.weight", rows: count * ff, columns: d)
        }
        try check(file, prefix + "ffn_down_exps.weight", rows: count * d, columns: ff)
        try check(file, prefix + "ffn_gate_inp.bias", rows: 1, columns: count, optional: true)
        try check(file, prefix + "exp_probs_b.bias", rows: 1, columns: count, optional: true)
        try check(file, prefix + "exp_probs_b", rows: 1, columns: count, optional: true)
        try check(file, prefix + "ffn_gate_exps.bias", rows: count, columns: ff, optional: true)
        try check(file, prefix + "ffn_up_exps.bias", rows: count, columns: ff, optional: true)
        try check(file, prefix + "ffn_down_exps.bias", rows: count, columns: d, optional: true)
        if moe.sharedFeedForward > 0, file.has(prefix + "ffn_up_shexp.weight") {
            let shared = moe.sharedFeedForward
            if file.has(prefix + "ffn_gate_shexp.weight") {
                try check(file, prefix + "ffn_gate_shexp.weight", rows: shared, columns: d)
                try check(file, prefix + "ffn_up_shexp.weight", rows: shared, columns: d)
            } else {
                try check(file, prefix + "ffn_up_shexp.weight", rows: 2 * shared, columns: d)
            }
            try check(file, prefix + "ffn_down_shexp.weight", rows: d, columns: shared)
        }
    }

    /// gate のある FFN（畳み込み・DeltaNet の層）か、その層の専門家
    private func validateGatedFeedForward(_ file: GGUFFile, prefix: String, shape: Layer) throws {
        let d = embeddingSize, ff = shape.feedForwardSize
        if shape.moe, let moe {
            try validateExperts(file, prefix: prefix, moe: moe, feedForward: ff)
            return
        }
        try check(file, prefix + "ffn_gate.weight", rows: ff, columns: d)
        try check(file, prefix + "ffn_up.weight", rows: ff, columns: d)
        try check(file, prefix + "ffn_down.weight", rows: d, columns: ff)
    }

    private func validateDeltaNet(_ file: GGUFFile, prefix: String, delta: DeltaNet) throws {
        let d = embeddingSize
        try check(file, prefix + "attn_norm.weight", rows: 1, columns: d)
        try check(file, prefix + "post_attention_norm.weight", rows: 1, columns: d)
        try check(file, prefix + "attn_qkv.weight", rows: delta.channels, columns: d)
        try check(file, prefix + "attn_gate.weight", rows: delta.valueSize, columns: d)
        try check(file, prefix + "ssm_conv1d.weight", rows: delta.channels, columns: delta.convolutionLength)
        try check(file, prefix + "ssm_dt.bias", rows: 1, columns: delta.valueHeads)
        try check(file, prefix + "ssm_a", rows: 1, columns: delta.valueHeads)
        try check(file, prefix + "ssm_beta.weight", rows: delta.valueHeads, columns: d)
        try check(file, prefix + "ssm_alpha.weight", rows: delta.valueHeads, columns: d)
        try check(file, prefix + "ssm_norm.weight", rows: 1, columns: delta.valueHeadSize)
        try check(file, prefix + "ssm_out.weight", rows: d, columns: delta.valueSize)
    }

    private func check(_ file: GGUFFile, _ name: String, rows: Int, columns: Int, optional: Bool = false) throws {
        guard let tensor = file.tensor(name) else {
            if optional { return }
            throw GGUFError.missingTensor(name)
        }
        let actualRows = tensor.dimensions.count >= 2 ? tensor.rows : 1
        let actualColumns = tensor.dimensions.count >= 2 ? tensor.columns : tensor.elementCount
        guard actualRows == rows, actualColumns == columns else {
            throw GGUFError.invalid("\(name) shape \(tensor.dimensions)")
        }
        guard let type = tensor.type, type.isSupported else {
            throw GGUFError.unsupportedTensorType(tensor.type?.name ?? "type \(tensor.typeCode)")
        }
    }

    /// 正規化の重み（width 個、またはヘッドごとに違う重みで perHead 個）
    private func checkVector(_ file: GGUFFile, _ name: String, width: Int, orPerHead perHead: Int) throws {
        guard let tensor = file.tensor(name) else { throw GGUFError.missingTensor(name) }
        guard tensor.elementCount == width || tensor.elementCount == perHead else {
            throw GGUFError.invalid("\(name) shape \(tensor.dimensions)")
        }
    }

    /// 実行に使う重みの名前（この順に変換して保存する）
    func tensorNames(in file: GGUFFile) -> [String] {
        var names = ["token_embd.weight"]
        let optional = ["output_norm.weight", "output_norm.bias", "token_embd_norm.weight", "output.weight", "output.bias", "rope_freqs.weight",
                        "rope_factors_short.weight", "rope_factors_long.weight",
                        "position_embd.weight", "per_layer_token_embd.weight", "per_layer_model_proj.weight",
                        "per_layer_proj_norm.weight", "nextn.pre_projection.weight", "nextn.post_projection.weight"]
        names.append(contentsOf: optional.filter { file.has($0) })
        let perLayer = [
            "attn_norm.weight", "attn_norm.bias", "attn_norm_2.weight", "attn_norm_2.bias",
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight",
            "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_qkv.bias", "attn_output.weight", "attn_output.bias",
            "attn_q_norm.weight", "attn_k_norm.weight", "post_attention_norm.weight",
            "ffn_norm.weight", "ffn_norm.bias", "attn_output_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
            "ffn_gate.bias", "ffn_up.bias", "ffn_down.bias", "post_ffw_norm.weight",
            "inp_gate.weight", "proj.weight", "post_norm.weight", "layer_output_scale.weight",
            "shortconv.conv.weight", "shortconv.in_proj.weight", "shortconv.out_proj.weight",
            "attn_gate.weight", "attn_gate.bias", "attn_sinks.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_beta.weight", "ssm_alpha.weight",
            "ssm_norm.weight", "ssm_out.weight",
            "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
            "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight",
            "ffn_gate_up_exps.weight", "ffn_gate_inp.bias", "exp_probs_b.bias", "exp_probs_b", "ffn_gate_exps.bias", "ffn_up_exps.bias",
            "ffn_down_exps.bias",
        ]
        for layer in 0..<layerCount {
            for suffix in perLayer where file.has("blk.\(layer).\(suffix)") { names.append("blk.\(layer).\(suffix)") }
        }
        return names
    }

    /// 行列でも、Float32 のベクトルとして置く重み（正規化の重み・層ごとの倍率）
    static func isVectorTensor(_ name: String) -> Bool {
        name.hasSuffix("norm.weight") || name.hasSuffix("norm.bias") || name.hasSuffix("layer_output_scale.weight")
            || name.hasSuffix("shortconv.conv.weight") || name.hasSuffix("ssm_conv1d.weight")
            // 専門家ごとのバイアス [専門家][ff]（行列の形でも、足すだけ）
            || name.hasSuffix("_exps.bias")
    }

    /// 量子化したまま置く重み（行ごとに取り出すだけで、掛け算には使わない大きな表）
    static func isRawTensor(_ name: String) -> Bool {
        name == "per_layer_token_embd.weight"
    }
}
