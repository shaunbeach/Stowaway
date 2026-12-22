import AppKit
import StowawayAppCore
import WebKit

/// One window that shows the page. Closing it ends the app; the model server
/// is a program of its own and is not touched.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    /// The page's own names for its tabs (`ui/src/App.tsx`).
    static let pages = [(name: "live", title: "Live"), (name: "layers", title: "Layers"),
                        (name: "requests", title: "Requests")]

    private let web: WKWebView
    private let handler: PageSchemeHandler
    private var window: NSWindow?

    init(resources: AppResources) {
        handler = PageSchemeHandler(resources: resources)
        let configuration = WKWebViewConfiguration()
        configuration.setURLSchemeHandler(handler, forURLScheme: PageSchemeHandler.scheme)
        web = WKWebView(frame: .zero, configuration: configuration)
        super.init()
        web.navigationDelegate = self
        web.allowsMagnification = true
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1240, height: 820),
                              styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                              backing: .buffered, defer: false)
        window.title = "Stowaway"
        // The page draws up to the top edge; the empty toolbar gives the
        // window's buttons the room the page leaves for them.
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.toolbar = NSToolbar()
        window.toolbarStyle = .unified
        window.titlebarSeparatorStyle = .none
        window.minSize = NSSize(width: 860, height: 560)
        window.isReleasedWhenClosed = false
        window.contentView = web
        window.center()
        window.setFrameAutosaveName("Stowaway")
        window.makeKeyAndOrderFront(nil)
        self.window = window
        load()
        NSApp.activate()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    @objc func reload(_ sender: Any?) { load() }

    @objc func showPage(_ sender: NSMenuItem) {
        guard let name = sender.representedObject as? String else { return }
        web.evaluateJavaScript("window.dispatchEvent(new CustomEvent('stowaway:show', { detail: '\(name)' }))")
    }

    private func load() {
        guard let home = PageSchemeHandler.home else { return }
        web.load(URLRequest(url: home))
    }
}

extension AppDelegate: WKNavigationDelegate, WKDownloadDelegate {
    /// The window shows its own page and nothing else. The page saves a
    /// recording as a download.
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction) async -> WKNavigationActionPolicy {
        if action.shouldPerformDownload { return .download }
        return action.request.url?.scheme == PageSchemeHandler.scheme ? .allow : .cancel
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) { load() }

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse,
                  suggestedFilename: String) async -> URL? {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename
        guard let window, await panel.beginSheetModal(for: window) == .OK, let url = panel.url else { return nil }
        // The panel has asked about replacing; WebKit will not write over a file.
        try? FileManager.default.removeItem(at: url)
        return url
    }
}
