import Foundation
import StowawayPage
import WebKit

/// Answers the window's page at `stowaway://app/`: the page's own files, the
/// history under `/history/`, and this Mac's readings at `/mac`. Nothing listens on the network for this, so
/// no other program or web page can ask.
@MainActor
public final class PageSchemeHandler: NSObject, WKURLSchemeHandler {
    public static let scheme = "stowaway"
    public static let home = URL(string: "stowaway://app/")

    private let page: DashboardFiles
    private let history: HistoryTool
    private let layouts: LayoutTool
    private let watch: MacWatch
    /// The questions still wanted: WebKit forbids answering a stopped one, and
    /// cancelling its task terminates any backing Python subprocess.
    private var waiting: [ObjectIdentifier: Task<Void, Never>] = [:]

    public init(resources: AppResources, watch: MacWatch) {
        self.watch = watch
        page = resources.page
        history = HistoryTool(script: resources.historyScript)
        layouts = LayoutTool(script: resources.layoutScript)
    }

    struct Response: Equatable, Sendable {
        var status: Int
        var contentType: String
        var body: Data
    }

    public func webView(_ webView: WKWebView, start task: any WKURLSchemeTask) {
        guard let url = task.request.url else { return }
        let id = ObjectIdentifier(task)
        waiting[id] = Task {
            let response = await response(to: url)
            guard waiting.removeValue(forKey: id) != nil,
                  !Task.isCancelled,
                  let head = HTTPURLResponse(url: url, statusCode: response.status, httpVersion: "HTTP/1.1",
                                             headerFields: ["Content-Type": response.contentType,
                                                            "Content-Length": String(response.body.count),
                                                            "Cache-Control": "no-store"]) else { return }
            task.didReceive(head)
            task.didReceive(response.body)
            task.didFinish()
        }
    }

    public func webView(_ webView: WKWebView, stop task: any WKURLSchemeTask) {
        waiting.removeValue(forKey: ObjectIdentifier(task))?.cancel()
    }

    func response(to url: URL) async -> Response {
        if url.path == "/mac" {
            let port = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems?
                .first { $0.name == "port" }?.value.flatMap(Int.init)
            let answer = await watch.answer(following: port)
            return Response(status: 200, contentType: "application/json",
                            body: (try? JSONEncoder().encode(answer)) ?? Data("{}".utf8))
        }
        if url.path.hasPrefix("/layouts/") {
            guard let arguments = LayoutTool.arguments(for: url) else {
                return Response(status: 400, contentType: "application/json",
                                body: HistoryTool.Answer.failure("No such layout action.").json)
            }
            let answer = await layouts.answer(arguments)
            return Response(status: answer.succeeded ? 200 : 400, contentType: "application/json", body: answer.json)
        }
        guard url.path.hasPrefix("/history/") else {
            guard let file = page.file(at: url.path.isEmpty ? "/" : url.path) else {
                return Response(status: 404, contentType: "text/plain", body: Data())
            }
            return Response(status: 200, contentType: file.contentType, body: file.data)
        }
        guard let arguments = HistoryTool.arguments(for: url) else {
            return Response(status: 400, contentType: "application/json",
                            body: HistoryTool.Answer.failure("No such question.").json)
        }
        let answer = await history.answer(arguments)
        return Response(status: answer.succeeded ? 200 : 500, contentType: "application/json", body: answer.json)
    }
}
