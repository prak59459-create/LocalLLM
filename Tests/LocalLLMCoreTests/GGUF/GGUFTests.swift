import XCTest
@testable import LocalLLMCore

/// GGUF のテスト用ファイル（Tests/GGUFFixtures。Tools/gguf/make_fixtures.py が作る。リポジトリに入っている）
enum GGUFFixtures {
    static var root: URL {
        URL(fileURLWithPath: #filePath).resolvingSymlinksInPath()
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("GGUFFixtures")
    }

    static func json(_ name: String) throws -> [String: Any] {
        let data = try Data(contentsOf: root.appendingPathComponent(name))
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    static func floats(_ base64: Any?) throws -> [Float] {
        let data = try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(base64 as? String)))
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    static func temporaryFile(_ name: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("gguf-test-\(UUID().uuidString)-\(name)")
    }

    /// 本物のモデルを置いたフォルダ（環境変数 LOCALLLM_GGUF_MODELS。無ければそのテストは飛ばす）
    static var realModels: URL? {
        ProcessInfo.processInfo.environment["LOCALLLM_GGUF_MODELS"].map { URL(fileURLWithPath: $0) }
    }
}

final class GGUFQuantTests: XCTestCase {
    /// どの量子化形式も、gguf パッケージ（Python）と同じ値に戻る
    func testDequantizationMatchesReference() throws {
        let entries = try XCTUnwrap(try GGUFFixtures.json("quant_blocks.json")["entries"] as? [[String: Any]])
        XCTAssertGreaterThanOrEqual(entries.count, 20)
        for entry in entries {
            let name = entry["name"] as? String ?? "?"
            let type = try XCTUnwrap(GGUFTensorType(rawValue: UInt32(try XCTUnwrap(entry["type"] as? Int))), name)
            let count = try XCTUnwrap(entry["count"] as? Int)
            let bytes = try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(entry["bytes"] as? String)))
            let expected = try GGUFFixtures.floats(entry["expected"])
            XCTAssertEqual(expected.count, count, name)
            XCTAssertEqual(bytes.count, count / type.block.elements * type.block.bytes, name)
            var output = [Float](repeating: .nan, count: count)
            try bytes.withUnsafeBytes { raw in
                try output.withUnsafeMutableBufferPointer { buffer in
                    try GGUFQuant.dequantize(type, source: raw.baseAddress!, count: count, into: buffer.baseAddress!)
                }
            }
            var mismatches = 0
            for index in 0..<count {
                let a = output[index], b = expected[index]
                if a.isNaN && b.isNaN { continue }
                if a == b { continue }
                if abs(a - b) <= 1e-5 * max(1, abs(b)) { continue }
                mismatches += 1
                if mismatches <= 3 { XCTFail("\(name)[\(index)]: \(a) != \(b)") }
            }
            XCTAssertEqual(mismatches, 0, name)
        }
    }

    func testHalfConversion() {
        XCTAssertEqual(GGUFQuant.half(0x3C00), 1)
        XCTAssertEqual(GGUFQuant.half(0xC000), -2)
        XCTAssertEqual(GGUFQuant.half(0x0001), 5.9604645e-8)
        XCTAssertEqual(GGUFQuant.half(0x7C00), .infinity)
        XCTAssertTrue(GGUFQuant.half(0x7E00).isNaN)
        XCTAssertEqual(GGUFQuant.half(0x3555), 0.33325195)
    }
}

final class GGUFModelTests: XCTestCase {
    static let families = ["llama", "qwen2", "qwen3", "gemma", "gemma2", "gemma3", "phi3"]
    /// Tools/gguf/make_arch_fixtures.py で作った、ほかの構造
    static let moreFamilies = [
        "mistral3", "internlm2", "xverse", "ernie4_5", "granite", "minicpm", "arcee", "smollm3", "maincoder",
        "qwen", "qwen2vl", "qwen3vl", "exaone", "exaone4", "olmo", "olmo2", "seed_oss", "plamo", "openelm",
        "phi2", "gpt2", "starcoder", "starcoder2", "stablelm", "stablelm-par", "gptneox", "gptneox-seq", "falcon",
        "falcon-40b", "codeshell", "orion", "nemotron", "jais2", "command-r", "cohere2", "chatglm", "glm4",
        "llama-yarn", "llama-linear", "gemma4", "lfm2", "qwen35", "qwen3moe", "qwen2moe", "olmoe", "granitemoe",
        "phi3-longrope", "phi3-longrope-long",
    ] + moeFamilies
    /// あとから足した専門家の混合（MoE）の構造
    static let moeFamilies = ["llama-moe", "qwen3vlmoe", "deepseek", "bailingmoe", "ernie4_5-moe", "glm4moe", "dots1", "hunyuan-moe",
                              "minimax-m2", "smallthinker", "smallthinker-swa", "lfm2moe", "qwen35moe", "bailingmoe2", "exaone-moe",
                              "hy_v3", "mellum", "mellum-swa", "afmoe", "gpt-oss", "flint", "kolibri1", "maple",
                              "phimoe", "granite_swa", "cohere2moe", "dbrx", "llama4"]
    static var allFamilies: [String] { families + moreFamilies }

    // llama.cpp の正解は Float32 の KV キャッシュで計算してあるので、読み込みの入口が GPU 用を作るテスト（Mac）も、
    // Float の KV キャッシュで比べる（GPU のふだんの半精度の KV キャッシュは GGUFMetalTests で確かめている）
    override func setUp() {
        super.setUp()
        #if canImport(Metal)
        GGUFMetalModel.halfPrecisionCache = false
        #endif
    }

    override func tearDown() {
        #if canImport(Metal)
        GGUFMetalModel.halfPrecisionCache = true
        #endif
        super.tearDown()
    }

    private func load(_ family: String, compact: Bool, chunks: Int? = nil) throws -> (GGUFModel, URL) {
        let source = GGUFFixtures.root.appendingPathComponent("tiny-\(family).gguf")
        let destination = GGUFFixtures.temporaryFile("\(family).llw")
        try GGUFConverter.convert(gguf: source, to: destination, compact: compact)
        return (try GGUFModel(store: try GGUFWeightStore(url: destination), chunkCount: chunks), destination)
    }

    /// exact: llama.cpp の代わりに、正確な GELU で計算した numpy の値（ある構造だけ。Gemma 4）
    private func reference(_ family: String, exact: Bool = false) throws -> (tokens: [Int], logits: [[Float]]) {
        let json = try GGUFFixtures.json("tiny-\(family).json")
        let tokens = try XCTUnwrap(json["tokens"] as? [Int])
        let vocab = try XCTUnwrap(json["vocab"] as? Int)
        let flat = try GGUFFixtures.floats(exact ? json["exact"] : json["logits"])
        XCTAssertEqual(flat.count, tokens.count * vocab)
        return (tokens, (0..<tokens.count).map { Array(flat[($0 * vocab)..<(($0 + 1) * vocab)]) })
    }

    private func maxDifference(_ a: [Float], _ b: [Float]) -> Float {
        XCTAssertEqual(a.count, b.count)
        return zip(a, b).map { abs($0 - $1) }.max() ?? .infinity
    }

    /// Float32 のまま変換したモデルは、どの構造でも llama.cpp と同じ logits になる（1 トークンずつ計算）
    func testEveryFamilyMatchesLlamaCppTokenByToken() throws {
        for family in Self.families {
            let (model, file) = try load(family, compact: false)
            defer { try? FileManager.default.removeItem(at: file) }
            let expected = try reference(family)
            // Gemma 系は GELU を llama.cpp が半精度の表で計算するので、その分だけずれる
            let tolerance: Float = family.hasPrefix("gemma") ? 0.01 : 0.001
            for (position, token) in expected.tokens.enumerated() {
                let logits = try model.evaluate([token])
                let difference = maxDifference(logits, expected.logits[position])
                XCTAssertLessThan(difference, tolerance, "\(family) position \(position)")
            }
            XCTAssertEqual(model.length, expected.tokens.count)
        }
    }

    /// ほかの構造も、llama.cpp と同じ logits になる（1 トークンずつと、まとめての読み込み）
    func testMoreArchitecturesMatchLlamaCpp() throws {
        var failures: [String] = []
        for family in Self.moreFamilies {
            let (model, file) = try load(family, compact: false)
            defer { try? FileManager.default.removeItem(at: file) }
            // Gemma 4 は GELU を多く使うので、llama.cpp の半精度の表との差が大きい。正確な GELU の numpy の値と比べる
            let hasExact = (try GGUFFixtures.json("tiny-\(family).json"))["exact"] != nil
            let expected = try reference(family, exact: hasExact)
            let tolerance: Float = hasExact ? 1e-4 : 0.002 * max(1, expected.logits[0].map { abs($0) }.max() ?? 1)
            var worst: Float = 0
            for (position, token) in expected.tokens.enumerated() {
                worst = max(worst, maxDifference(try model.evaluate([token]), expected.logits[position]))
            }
            model.releaseCache()
            let batched = maxDifference(try model.evaluate(expected.tokens, batch: 5), expected.logits[expected.tokens.count - 1])
            if worst > tolerance || batched > tolerance { failures.append("\(family): \(worst) / \(batched)") }
            print("GGUF \(family): worst difference from llama.cpp \(worst), batched \(batched)")
        }
        XCTAssertEqual(failures, [])
    }

    /// メモリの置き方を変えても（先に全部読む・使う分だけ置く）、結果は変わらない。専門家の数を変えると結果が変わる
    func testMemoryOptionsKeepResults() throws {
        for family in ["qwen3moe", "qwen2moe", "llama"] {
            let source = GGUFFixtures.root.appendingPathComponent("tiny-\(family).gguf")
            let store = GGUFFixtures.temporaryFile("\(family)-memory.llw")
            defer { try? FileManager.default.removeItem(at: store) }
            try GGUFConverter.convert(gguf: source, to: store, compact: false)
            let expected = try reference(family)
            let last = expected.logits[expected.tokens.count - 1]
            let options: [GGUFMemoryOptions] = [
                GGUFMemoryOptions(residency: .preload),
                GGUFMemoryOptions(residency: .activeOnly, keptExperts: 1, keptLayers: 0),
                GGUFMemoryOptions(residency: .activeOnly, keptLayers: -1),
            ]
            for option in options {
                let made = try GGUFModelFactory.make(store: store, context: 64, useGPU: true, memory: option, availableBytes: 1 << 20)
                if option.residency == .activeOnly { XCTAssertFalse(made.isMetal) }
                // 1 トークンずつ（使う分だけ置くと、毎回ページを手放す）
                var logits: [Float] = []
                for token in expected.tokens { logits = try made.model.evaluate([token]) }
                XCTAssertLessThan(maxDifference(logits, last), 0.002, "\(family) \(option.residency)")
            }
            guard family != "llama" else { continue }
            // 専門家を 1 つだけ使うと、結果が変わる（でも数としては正しい）
            let fewer = try GGUFModelFactory.make(store: store, context: 64, useGPU: false,
                                                  memory: GGUFMemoryOptions(expertsUsed: 1))
            let logits = try fewer.model.evaluate(expected.tokens)
            XCTAssertTrue(logits.allSatisfy(\.isFinite))
            XCTAssertGreaterThan(maxDifference(logits, last), 0.01, family)
        }
    }

    /// まとめて読み込んでも（プロンプトの読み込み）、途中で巻き戻しても同じ結果になる
    func testBatchedAndRewoundEvaluationMatch() throws {
        for family in Self.families {
            let (model, file) = try load(family, compact: false, chunks: 3)
            defer { try? FileManager.default.removeItem(at: file) }
            let expected = try reference(family)
            let count = expected.tokens.count
            let tolerance: Float = family.hasPrefix("gemma") ? 0.01 : 0.001
            var logits = try model.evaluate(expected.tokens)
            XCTAssertLessThan(maxDifference(logits, expected.logits[count - 1]), tolerance, "\(family) batch")
            // 5 トークンまで巻き戻して、残りを 2 回に分けて読む
            model.truncate(to: 5)
            _ = try model.evaluate(Array(expected.tokens[5..<9]))
            XCTAssertLessThan(maxDifference(try model.evaluate([expected.tokens[9]]), expected.logits[9]), tolerance, "\(family) rewind")
            logits = try model.evaluate(Array(expected.tokens[10...]))
            XCTAssertLessThan(maxDifference(logits, expected.logits[count - 1]), tolerance, "\(family) rewind tail")
            // KV キャッシュを手放したあとも、最初から読み直せる
            model.releaseCache()
            XCTAssertEqual(model.length, 0)
            logits = try model.evaluate(expected.tokens)
            XCTAssertLessThan(maxDifference(logits, expected.logits[count - 1]), tolerance, "\(family) after release")
        }
    }

    /// 状態を巻き戻せない層（Qwen3.5 の DeltaNet）がある系列も、巻き戻して読み直すと同じ logits になる
    /// （プロンプトの終わりの状態から読み直す場合と、最初から読み直す場合）
    func testRecurrentModelRewinds() throws {
        let (model, file) = try load("qwen35", compact: false)
        defer { try? FileManager.default.removeItem(at: file) }
        let expected = try reference("qwen35")
        let tokens = expected.tokens, count = tokens.count
        let tolerance: Float = 0.002 * max(1, expected.logits[0].map { abs($0) }.max() ?? 1)
        _ = try model.evaluate(Array(tokens[0..<8]))
        for position in 8..<11 { _ = try model.evaluate([tokens[position]]) }
        XCTAssertEqual(model.length, 11)
        // プロンプトの終わり（8）より後ろへ: そこから 1 トークン読み直す
        model.truncate(to: 9)
        XCTAssertEqual(model.length, 9)
        XCTAssertLessThan(maxDifference(try model.evaluate([tokens[9]]), expected.logits[9]), tolerance, "after snapshot")
        XCTAssertLessThan(maxDifference(try model.evaluate(Array(tokens[10...])), expected.logits[count - 1]), tolerance, "tail")
        // プロンプトの終わりより前へ: 最初から読み直す
        model.truncate(to: 3)
        XCTAssertEqual(model.length, 3)
        XCTAssertLessThan(maxDifference(try model.evaluate([tokens[3]]), expected.logits[3]), tolerance, "before snapshot")
        XCTAssertLessThan(maxDifference(try model.evaluate(Array(tokens[4...]), batch: 3), expected.logits[count - 1]), tolerance,
                          "replayed tail")
        model.releaseCache()
        XCTAssertEqual(model.length, 0)
        XCTAssertLessThan(maxDifference(try model.evaluate(tokens), expected.logits[count - 1]), tolerance, "after release")
    }

    /// 8 ビットにした重みでも、ほぼ同じ logits になる
    func testCompactWeightsStayClose() throws {
        for family in Self.families {
            let (model, file) = try load(family, compact: true)
            defer { try? FileManager.default.removeItem(at: file) }
            let expected = try reference(family)
            let logits = try model.evaluate(expected.tokens)
            let reference = expected.logits[expected.tokens.count - 1]
            // logits のばらつき（標準偏差 4 前後）に比べて十分小さい
            XCTAssertLessThan(maxDifference(logits, reference), 0.6, family)
            let best = try XCTUnwrap(reference.indices.max { reference[$0] < reference[$1] })
            let ranked = logits.indices.sorted { logits[$0] > logits[$1] }
            XCTAssertTrue(ranked.prefix(3).contains(best), family)
        }
    }

    func testConfigIsReadFromMetadata() throws {
        let file = try GGUFFile.open(GGUFFixtures.root.appendingPathComponent("tiny-gemma3.gguf"))
        XCTAssertEqual(file.architecture, "gemma3")
        let config = try GGUFModelConfig(file: file)
        XCTAssertEqual(config.family, .gemma3)
        XCTAssertEqual(config.layerCount, 3)
        XCTAssertEqual(config.headSize, 16)
        XCTAssertEqual(config.slidingWindow, 5)
        XCTAssertEqual(config.slidingLayers, [true, false, true])
        XCTAssertEqual(config.ropeBase, 1_000_000)
        XCTAssertEqual(config.slidingRopeBase, 10_000)
        XCTAssertTrue(config.tiedOutput)
        XCTAssertEqual(file.dominantQuantization, "F32")

        let phi = try GGUFModelConfig(file: try GGUFFile.open(GGUFFixtures.root.appendingPathComponent("tiny-phi3.gguf")))
        XCTAssertTrue(phi.hasFusedQKV)
        XCTAssertTrue(phi.hasFusedGateUp)
        XCTAssertFalse(phi.tiedOutput)
    }

    func testTruncatedHeaderAsksForMoreBytes() throws {
        let data = try Data(contentsOf: GGUFFixtures.root.appendingPathComponent("tiny-llama.gguf"))
        XCTAssertThrowsError(try GGUFFile.parse(data.prefix(300))) { error in
            guard case GGUFError.truncated = error else { return XCTFail("\(error)") }
        }
        XCTAssertThrowsError(try GGUFFile.parse(Data("not a gguf file".utf8))) { error in
            XCTAssertEqual(error as? GGUFError, .notGGUF)
        }
        // 先頭部分だけあれば、重みの中身が無くても読める
        let header = try GGUFFile.parse(data.prefix(try GGUFFile.parse(data).dataOffset))
        XCTAssertEqual(header.tensors.count, try GGUFFile.parse(data).tensors.count)
    }

    /// 本物のモデル（SmolLM2 135M）で、llama.cpp と同じ続きを生成する
    func testRealModelsMatchLlamaCpp() throws {
        guard let directory = GGUFFixtures.realModels else { throw XCTSkip("set LOCALLLM_GGUF_MODELS to run") }
        // 正解のある本物のモデルのうち、フォルダに置いてあるものを確かめる（CI では SmolLM2 だけ）
        var names = ["smollm2-135m-q4_k_m", "smollm2-135m-q8_0", "qwen2.5-0.5b-q4_k_m", "qwen3-0.6b-q4_k_m",
                     "gemma-3-1b-q4_k_m", "llama-3.2-1b-q4_k_m", "qwen2.5-1.5b-q4_k_m", "gemma-4-e2b-q4_0",
                     "qwen3.5-0.8b-q4_k_m", "granite-3.1-1b-a400m-q4_k_m"]
        // LOCALLLM_GGUF_ONLY で、確かめるモデルを絞れる（カンマ区切り）
        if let only = ProcessInfo.processInfo.environment["LOCALLLM_GGUF_ONLY"] {
            let wanted = Set(only.split(separator: ",").map(String.init))
            names = names.filter { wanted.contains($0) }
        }
        var checked = 0
        defer { print("GGUF real models checked: \(checked)") }
        for name in names {
            let json = try GGUFFixtures.json("real-\(name).json")
            let source = directory.appendingPathComponent(try XCTUnwrap(json["file"] as? String))
            guard FileManager.default.fileExists(atPath: source.path) else { continue }
            let destination = GGUFFixtures.temporaryFile("\(name).llw")
            defer { try? FileManager.default.removeItem(at: destination) }
            let started = Date()
            try GGUFConverter.convert(gguf: source, to: destination)
            print("converted \(name) in \(Date().timeIntervalSince(started)) s")
            let model = try GGUFModel(store: try GGUFWeightStore(url: destination), maxContext: 256)
            var logits = try model.evaluate(try XCTUnwrap(json["tokens"] as? [Int]))
            let top = try XCTUnwrap(json["top"] as? [Int])
            let topLogits = try XCTUnwrap(json["topLogits"] as? [Double])
            let std = try XCTUnwrap(json["std"] as? Double)
            XCTAssertEqual(logits.indices.max { logits[$0] < logits[$1] }, top[0], name)
            var worst = 0.0
            for (token, value) in zip(top, topLogits) {
                // 重みを 8 ビットにし直した分のずれ（1 行あたり約 40 dB）。元の 4 ビット量子化のずれより小さい
                XCTAssertEqual(Double(logits[token]), value, accuracy: 0.35 * std, "\(name) token \(token)")
                worst = max(worst, abs(Double(logits[token]) - value))
            }
            print("DIFF \(name) worst top-logit difference \(worst) (std \(std))")
            var generated: [Int] = []
            let decodeStart = Date()
            for _ in 0..<8 {
                let next = try XCTUnwrap(logits.indices.max { logits[$0] < logits[$1] })
                generated.append(next)
                logits = try model.evaluate([next])
            }
            let decodeSeconds = Date().timeIntervalSince(decodeStart)
            XCTAssertEqual(generated, try XCTUnwrap(json["greedy"] as? [Int]), name)
            // 速さの目安（CI のログで見る）: 1 トークンずつの生成と、64 トークンまとめての読み込み
            let prompt = (0..<64).map { 100 + $0 }
            let prefillStart = Date()
            _ = try model.evaluate(prompt)
            let prefillSeconds = Date().timeIntervalSince(prefillStart)
            print(String(format: "SPEED %@: decode %.1f tok/s, prefill %.1f tok/s", name, 8 / decodeSeconds, 64 / prefillSeconds))
            checked += 1
        }
    }
}
