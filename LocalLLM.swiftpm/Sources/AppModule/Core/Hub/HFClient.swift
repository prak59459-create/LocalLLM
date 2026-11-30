import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// 検索結果のモデル 1 つ。
struct HFModelSummary: Codable, Hashable, Identifiable, Sendable {
    var id: String
    var downloads: Int?
    var likes: Int?
    var pipelineTag: String?
    var libraryName: String?
    var tags: [String]
    var lastModified: Date?
    var gated: Bool
}

/// 検索結果の 1 ページ。
struct HFSearchPage: Sendable {
    var models: [HFModelSummary]
    var next: URL?
}

/// どこから探すか。
enum HFSearchSource: String, CaseIterable, Identifiable, Sendable {
    case coreML     // coreml タグの付いたモデル
    case anemll     // ANEMLL の分割モデル
    case gguf       // GGUF（llama.cpp 形式）。Hugging Face と ModelScope の両方
    case modelScope // ModelScope（GGUF だけ）
    case all        // すべて（Hugging Face と ModelScope）

    var id: String { rawValue }

    var label: String {
        switch self {
        case .coreML: return L("Core ML", "Core ML")
        case .anemll: return L("分割モデル（ANEMLL）", "Split models (ANEMLL)")
        case .gguf: return "GGUF"
        case .modelScope: return "ModelScope"
        case .all: return L("すべて", "All")
        }
    }
}

enum HFSearchSort: String, CaseIterable, Identifiable, Sendable {
    case downloads, likes, trendingScore, lastModified

    var id: String { rawValue }

    var label: String {
        switch self {
        case .downloads: return L("ダウンロード数", "Downloads")
        case .likes: return L("いいね", "Likes")
        case .trendingScore: return L("話題", "Trending")
        case .lastModified: return L("更新が新しい", "Recently updated")
        }
    }
}

/// リポジトリ内のファイル 1 つ。
struct HFFileEntry: Codable, Hashable, Sendable {
    var path: String
    var size: Int64
    var lfsSHA256: String?
}

/// モデルの詳細情報。
struct HFModelInfo: Codable, Hashable, Sendable {
    var id: String
    var sha: String?
    var tags: [String]
    var pipelineTag: String?
    var libraryName: String?
    var gated: Bool
    var baseModels: [String]
    var siblings: [String]
}

enum HFError: Error, LocalizedError {
    case http(status: Int, url: URL)
    case invalidResponse(String)
    case network(String)

    var errorDescription: String? {
        switch self {
        case .http(let status, _):
            switch status {
            case 401, 403:
                return L("アクセスが拒否されました（\(status)）。ゲート付きのモデルなら、Hugging Face で利用規約に同意し、設定にトークンを入力してください。",
                         "Access denied (\(status)). For gated models, accept the terms on Hugging Face and enter your token in Settings.")
            case 404:
                return L("見つかりませんでした（404）。リポジトリ名やファイル名を確認してください。",
                         "Not found (404). Check the repository or file name.")
            case 429:
                return L("アクセスが集中しています（429）。少し待ってからもう一度試してください。",
                         "Too many requests (429). Please wait a moment and try again.")
            case 500...599:
                return L("Hugging Face のサーバーでエラーが起きました（\(status)）。時間をおいて試してください。",
                         "Hugging Face server error (\(status)). Please try again later.")
            default:
                return L("通信エラー（HTTP \(status)）", "HTTP error \(status)")
            }
        case .invalidResponse(let detail):
            return L("想定外の応答です: \(detail)", "Unexpected response: \(detail)")
        case .network(let detail):
            return L("ネットワークに接続できません: \(detail)", "Network error: \(detail)")
        }
    }
}

/// Hugging Face の API クライアント。
final class HFClient: @unchecked Sendable {
    static let defaultEndpoint = URL(string: "https://huggingface.co")!
    static let userAgent = "LocalLLM-iPad/0.1"

    let token: String?
    let endpoint: URL
    private let session: URLSession

    init(token: String? = nil, endpoint: URL = HFClient.defaultEndpoint, session: URLSession = .shared) {
        let trimmed = token?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.token = (trimmed?.isEmpty ?? true) ? nil : trimmed
        self.endpoint = endpoint
        self.session = session
    }

    /// ダウンロードに付けるヘッダ（Hugging Face 用。トークンを含む）
    var authorizationHeaders: [String: String] {
        var headers = ["User-Agent": Self.userAgent]
        if let token { headers["Authorization"] = "Bearer \(token)" }
        return headers
    }

    /// そのリポジトリのダウンロードに付けるヘッダ（Hugging Face のトークンは、Hugging Face にだけ送る）
    func headers(forRepo repo: String) -> [String: String] {
        ModelScope.isModelScope(repo) ? ["User-Agent": Self.userAgent] : authorizationHeaders
    }

    /// その URL に送ってよいヘッダ
    private func headers(for url: URL) -> [String: String] {
        url.host == endpoint.host ? authorizationHeaders : ["User-Agent": Self.userAgent]
    }

    // MARK: - API

    func searchModels(query: String, coreMLOnly: Bool, textGenerationOnly: Bool, limit: Int) async throws -> [HFModelSummary] {
        try await searchModels(query: query, source: coreMLOnly ? .coreML : .all, textGenerationOnly: textGenerationOnly,
                               sort: .downloads, limit: limit).models
    }

    /// 検索の 1 ページ目。続きは `searchPage(_:)` に `next` を渡して取る。
    func searchModels(query: String, source: HFSearchSource, textGenerationOnly: Bool, sort: HFSearchSort,
                      limit: Int) async throws -> HFSearchPage {
        try await searchPage(searchURL(query: query, source: source, textGenerationOnly: textGenerationOnly,
                                       sort: sort, limit: limit))
    }

    func searchURL(query: String, source: HFSearchSource, textGenerationOnly: Bool, sort: HFSearchSort, limit: Int) -> URL {
        switch source {
        case .modelScope:
            return ModelScope.searchURL(query: query, sort: sort, page: 1, limit: limit)
        case .gguf, .all:
            // Hugging Face と ModelScope をまとめて探す
            let huggingFace = huggingFaceSearchURL(query: query, source: source, textGenerationOnly: textGenerationOnly,
                                                   sort: sort, limit: limit)
            return ModelScope.combinedURL(huggingFace: huggingFace,
                                          modelScope: ModelScope.searchURL(query: query, sort: sort, page: 1, limit: limit / 2))!
        case .coreML, .anemll:
            return huggingFaceSearchURL(query: query, source: source, textGenerationOnly: textGenerationOnly, sort: sort, limit: limit)
        }
    }

    private func huggingFaceSearchURL(query: String, source: HFSearchSource, textGenerationOnly: Bool, sort: HFSearchSort,
                                      limit: Int) -> URL {
        var components = URLComponents(url: endpoint.appendingPathComponent("api/models"), resolvingAgainstBaseURL: false)!
        var items = [
            URLQueryItem(name: "sort", value: sort.rawValue),
            URLQueryItem(name: "direction", value: "-1"),
            URLQueryItem(name: "limit", value: String(limit)),
        ]
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty { items.append(URLQueryItem(name: "search", value: trimmed)) }
        switch source {
        case .coreML:
            items.append(URLQueryItem(name: "filter", value: "coreml"))
            if textGenerationOnly { items.append(URLQueryItem(name: "pipeline_tag", value: "text-generation")) }
        case .anemll:
            // ANEMLL（Neural Engine 向けに分割したモデル）はタグが付いていないので、作者で探す
            items.append(URLQueryItem(name: "author", value: "anemll"))
        case .gguf:
            items.append(URLQueryItem(name: "filter", value: "gguf"))
            if textGenerationOnly { items.append(URLQueryItem(name: "pipeline_tag", value: "text-generation")) }
        case .all, .modelScope:
            if textGenerationOnly { items.append(URLQueryItem(name: "pipeline_tag", value: "text-generation")) }
        }
        components.queryItems = items
        return components.url!
    }

    /// 検索結果の 1 ページ（Link ヘッダに次のページがあれば next に入る）
    func searchPage(_ url: URL) async throws -> HFSearchPage {
        if url.scheme == ModelScope.combinedScheme { return try await combinedPage(url) }
        if ModelScope.isSearchURL(url) {
            let (data, _) = try await send(url, method: "PUT", body: ModelScope.searchBody(for: url))
            return try ModelScope.parseSearch(data, requestURL: url)
        }
        let (data, response) = try await get(url)
        guard let array = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            throw HFError.invalidResponse("models")
        }
        let models = array.compactMap { item -> HFModelSummary? in
            guard let id = item["id"] as? String ?? item["modelId"] as? String else { return nil }
            return HFModelSummary(id: id,
                                  downloads: item["downloads"] as? Int,
                                  likes: item["likes"] as? Int,
                                  pipelineTag: item["pipeline_tag"] as? String,
                                  libraryName: item["library_name"] as? String,
                                  tags: item["tags"] as? [String] ?? [],
                                  lastModified: (item["lastModified"] as? String).flatMap(Self.parseDate),
                                  gated: Self.isGated(item["gated"]))
        }
        return HFSearchPage(models: models, next: response.value(forHTTPHeaderField: "Link").flatMap(Self.nextLink))
    }

    /// Hugging Face と ModelScope の両方の続き。片方が失敗しても、もう片方の結果は出す
    private func combinedPage(_ url: URL) async throws -> HFSearchPage {
        let parts = ModelScope.combinedParts(url)
        async let first = optionalPage(parts.huggingFace)
        async let second = optionalPage(parts.modelScope)
        let (huggingFace, modelScope) = await (first, second)
        var pages: [HFSearchPage?] = [nil, nil]
        var failure: Error?
        for (index, result) in [huggingFace, modelScope].enumerated() {
            switch result {
            case .success(let page): pages[index] = page
            case .failure(let error): failure = failure ?? error
            case nil: break
            }
        }
        if pages.allSatisfy({ $0 == nil }), let failure { throw failure }
        return HFSearchPage(models: ModelScope.interleave(pages[0]?.models ?? [], pages[1]?.models ?? []),
                            next: ModelScope.combinedURL(huggingFace: pages[0]?.next, modelScope: pages[1]?.next))
    }

    private func optionalPage(_ url: URL?) async -> Result<HFSearchPage, Error>? {
        guard let url else { return nil }
        do { return .success(try await searchPage(url)) } catch { return .failure(error) }
    }

    func modelInfo(repo: String) async throws -> HFModelInfo {
        if ModelScope.isModelScope(repo) {
            return try ModelScope.parseInfo(try await get(ModelScope.infoURL(repo: repo)).0, repo: repo)
        }
        let (data, _) = try await get(endpoint.appendingPathComponent("api/models").appendingPathComponent(repo))
        guard let item = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw HFError.invalidResponse("model info")
        }
        var baseModels: [String] = []
        if let card = item["cardData"] as? [String: Any] {
            if let single = card["base_model"] as? String {
                baseModels = [single]
            } else if let list = card["base_model"] as? [String] {
                baseModels = list
            }
        }
        let siblings = (item["siblings"] as? [[String: Any]] ?? []).compactMap { $0["rfilename"] as? String }
        return HFModelInfo(id: item["id"] as? String ?? repo,
                           sha: item["sha"] as? String,
                           tags: item["tags"] as? [String] ?? [],
                           pipelineTag: item["pipeline_tag"] as? String,
                           libraryName: item["library_name"] as? String,
                           gated: Self.isGated(item["gated"]),
                           baseModels: baseModels,
                           siblings: siblings)
    }

    /// リポジトリの全ファイル（再帰的に、ページングもたどる）
    func listFiles(repo: String, revision: String) async throws -> [HFFileEntry] {
        if ModelScope.isModelScope(repo) {
            return try ModelScope.parseFiles(try await get(ModelScope.filesURL(repo: repo, revision: revision)).0)
        }
        var url: URL? = treeURL(repo: repo, revision: revision)
        var files: [HFFileEntry] = []
        var pages = 0
        while let current = url, pages < 50 {
            pages += 1
            let (data, response) = try await get(current)
            files.append(contentsOf: try Self.parseTree(data))
            url = (response.value(forHTTPHeaderField: "Link")).flatMap(Self.nextLink)
        }
        return files
    }

    func treeURL(repo: String, revision: String) -> URL {
        var components = URLComponents(url: endpoint.appendingPathComponent("api/models").appendingPathComponent(repo)
            .appendingPathComponent("tree").appendingPathComponent(revision), resolvingAgainstBaseURL: false)!
        components.queryItems = [URLQueryItem(name: "recursive", value: "true")]
        return components.url!
    }

    /// https://huggingface.co/{repo}/resolve/{revision}/{path}
    func resolveURL(repo: String, path: String, revision: String) -> URL {
        if ModelScope.isModelScope(repo) { return ModelScope.resolveURL(repo: repo, path: path, revision: revision) }
        let allowed = CharacterSet.urlPathAllowed.subtracting(CharacterSet(charactersIn: "/?#[]@!$&'()*+,;="))
        let encodedPath = path.split(separator: "/", omittingEmptySubsequences: false)
            .map { String($0).addingPercentEncoding(withAllowedCharacters: allowed) ?? String($0) }
            .joined(separator: "/")
        let encodedRevision = revision.addingPercentEncoding(withAllowedCharacters: allowed) ?? revision
        let base = endpoint.absoluteString.hasSuffix("/") ? String(endpoint.absoluteString.dropLast()) : endpoint.absoluteString
        return URL(string: "\(base)/\(repo)/resolve/\(encodedRevision)/\(encodedPath)")!
    }

    /// 小さいファイルを取得する
    func fetchData(repo: String, path: String, revision: String) async throws -> Data {
        try await get(resolveURL(repo: repo, path: path, revision: revision)).0
    }

    /// ファイルの先頭 count バイトだけを取得する（サーバーが範囲指定に対応していなければ、全体が返ることがある）
    func fetchPrefix(repo: String, path: String, revision: String, count: Int) async throws -> Data {
        try await get(resolveURL(repo: repo, path: path, revision: revision), range: 0..<count).0
    }

    /// GGUF の先頭部分（メタデータと重みの一覧）だけを取ってきて読む。重みの中身は取らない。
    func fetchGGUFHeader(repo: String, path: String, revision: String = "main") async throws -> GGUFFile {
        var count = 4 << 20
        while true {
            let data = try await fetchPrefix(repo: repo, path: path, revision: revision, count: count)
            do {
                return try GGUFFile.parse(data)
            } catch GGUFError.truncated(let needed) {
                // 語彙の大きなモデルは先頭部分が大きい。足りなければ増やして取り直す（上限 96MB）
                guard data.count >= count, count < 96 << 20 else { throw GGUFError.truncated(needed: needed) }
                count = min(96 << 20, max(count * 2, needed))
            }
        }
    }

    // MARK: - 補助

    private func get(_ url: URL, range: Range<Int>? = nil) async throws -> (Data, HTTPURLResponse) {
        try await send(url, range: range)
    }

    private func send(_ url: URL, method: String = "GET", body: Data? = nil, range: Range<Int>? = nil) async throws -> (Data, HTTPURLResponse) {
        var request = URLRequest(url: url)
        request.timeoutInterval = 30
        request.httpMethod = method
        if let body {
            request.httpBody = body
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        if let range { request.setValue("bytes=\(range.lowerBound)-\(range.upperBound - 1)", forHTTPHeaderField: "Range") }
        for (key, value) in headers(for: url) { request.setValue(value, forHTTPHeaderField: key) }
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: request)
        } catch {
            if error is CancellationError { throw error }
            if (error as? URLError)?.code == .cancelled { throw CancellationError() }
            throw HFError.network(error.localizedDescription)
        }
        guard let http = response as? HTTPURLResponse else { throw HFError.invalidResponse("not HTTP") }
        guard (200..<300).contains(http.statusCode) else { throw HFError.http(status: http.statusCode, url: url) }
        return (data, http)
    }

    static func parseTree(_ data: Data) throws -> [HFFileEntry] {
        guard let array = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            throw HFError.invalidResponse("tree")
        }
        return array.compactMap { item in
            guard (item["type"] as? String) == "file", let path = item["path"] as? String else { return nil }
            let lfs = item["lfs"] as? [String: Any]
            let size = (lfs?["size"] as? Int) ?? (item["size"] as? Int) ?? 0
            return HFFileEntry(path: path, size: Int64(size), lfsSHA256: lfs?["oid"] as? String)
        }
    }

    /// Link: <https://...>; rel="next"
    static func nextLink(_ header: String) -> URL? {
        for part in header.components(separatedBy: ",") where part.contains("rel=\"next\"") {
            guard let start = part.firstIndex(of: Character("<")), let end = part.firstIndex(of: Character(">")), start < end else { continue }
            return URL(string: String(part[part.index(after: start)..<end]))
        }
        return nil
    }

    static func isGated(_ value: Any?) -> Bool {
        if let flag = value as? Bool { return flag }
        if let text = value as? String { return !text.isEmpty && text != "false" }
        return false
    }

    static func parseDate(_ text: String) -> Date? {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = formatter.date(from: text) { return date }
        formatter.formatOptions = [.withInternetDateTime]
        return formatter.date(from: text)
    }
}
