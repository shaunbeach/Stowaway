import AppKit
import StowawayAppCore
import WebKit

/// One window that shows the page. Closing it ends the app; the model server
/// is a program of its own and is not touched.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    /// The page's own names for its tabs (`ui/src/App.tsx`).
    static let pages = [(name: "live", title: "Live"), (name: "layers", title: "Layers"),
                        (name: "requests", title: "Requests"), (name: "trends", title: "Trends"),
                        (name: "compare", title: "Compare"), (name: "explore", title: "Explore"),
                        (name: "engine", title: "Engine Bay")]

    private static let themeKey = "theme"
    private static let recordKey = "recordSamples"

    private let web: WKWebView
    private let handler: PageSchemeHandler
    private let watch: MacWatch
    /// Keeps the readings coming while the window is behind others.
    private var activity: (any NSObjectProtocol)?
    private var window: NSWindow?
    private var visibility = WindowVisibilityTracker()
    private var windowObservers: [any NSObjectProtocol] = []

    init(resources: AppResources) {
        UserDefaults.standard.register(defaults: [Self.recordKey: true])
        watch = MacWatch(recording: UserDefaults.standard.bool(forKey: Self.recordKey))
        handler = PageSchemeHandler(resources: resources, watch: watch)
        let configuration = WKWebViewConfiguration()
        configuration.setURLSchemeHandler(handler, forURLScheme: PageSchemeHandler.scheme)
        web = WKWebView(frame: .zero, configuration: configuration)
        super.init()
        web.configuration.userContentController.add(WeakScriptHandler(self), name: Self.themeKey)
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
        window.appearance = Self.appearance(UserDefaults.standard.string(forKey: Self.themeKey))
        window.center()
        window.setFrameAutosaveName("Stowaway")
        window.makeKeyAndOrderFront(nil)
        self.window = window
        observeVisibility(of: window)
        load()
        NSApp.activate()
        activity = ProcessInfo.processInfo.beginActivity(
            options: .userInitiatedAllowingIdleSystemSleep, reason: "Watching the model server")
        Task { await watch.start() }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) {
        watch.stop()
        for observer in windowObservers {
            NotificationCenter.default.removeObserver(observer)
        }
        windowObservers.removeAll()
        web.configuration.userContentController.removeScriptMessageHandler(forName: Self.themeKey)
        if let activity {
            ProcessInfo.processInfo.endActivity(activity)
            self.activity = nil
        }
    }

    var recordsSamples: Bool { UserDefaults.standard.bool(forKey: Self.recordKey) }

    @objc func toggleSamples(_ sender: NSMenuItem) {
        let record = !recordsSamples
        UserDefaults.standard.set(record, forKey: Self.recordKey)
        sender.state = record ? .on : .off
        Task { await watch.record(record) }
    }

    @objc func reload(_ sender: Any?) { load() }

    @objc func showPage(_ sender: NSMenuItem) {
        guard let name = sender.representedObject as? String else { return }
        web.evaluateJavaScript("window.dispatchEvent(new CustomEvent('stowaway:show', { detail: '\(name)' }))")
    }

    /// Light or dark as chosen on the page; nil follows the Mac.
    private static func appearance(_ theme: String?) -> NSAppearance? {
        switch theme {
        case "light": NSAppearance(named: .aqua)
        case "dark": NSAppearance(named: .darkAqua)
        default: nil
        }
    }

    private func load() {
        guard let home = PageSchemeHandler.home else { return }
        web.load(URLRequest(url: home))
    }

    private func observeVisibility(of window: NSWindow) {
        let center = NotificationCenter.default
        let specs: [(Notification.Name, AnyObject, Bool, Bool)] = [
            (NSWindow.didChangeOcclusionStateNotification, window, false, false),
            (NSWindow.willMiniaturizeNotification, window, true, true),
            (NSWindow.didMiniaturizeNotification, window, true, true),
            (NSWindow.didDeminiaturizeNotification, window, false, false),
            (NSApplication.didHideNotification, NSApp, false, true),
            (NSApplication.didUnhideNotification, NSApp, false, false),
        ]
        for (name, object, forceMiniaturized, forceEmitWhenHidden) in specs {
            let token = center.addObserver(forName: name, object: object, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    self?.forwardVisibility(
                        forceMiniaturized: forceMiniaturized,
                        forceEmitWhenHidden: forceEmitWhenHidden
                    )
                }
            }
            windowObservers.append(token)
        }
        // Seed initial visible state so the first hide/minimize emits an immediate transition.
        _ = visibility.transition(
            occluded: !window.occlusionState.contains(.visible),
            miniaturized: window.isMiniaturized,
            appHidden: NSApp.isHidden
        )
    }

    private func forwardVisibility(forceMiniaturized: Bool = false, forceEmitWhenHidden: Bool = false) {
        guard let window else { return }
        guard let script = visibility.transition(
            occluded: !window.occlusionState.contains(.visible),
            miniaturized: forceMiniaturized || window.isMiniaturized,
            appHidden: NSApp.isHidden,
            forceEmitWhenHidden: forceEmitWhenHidden
        ) else { return }
        web.evaluateJavaScript(script)
    }
}

/// Breaks the strong `WKUserContentController -> AppDelegate` retain cycle.
@MainActor
private final class WeakScriptHandler: NSObject, WKScriptMessageHandler {
    weak var target: (any WKScriptMessageHandler)?
    init(_ target: any WKScriptMessageHandler) { self.target = target }
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        target?.userContentController(controller, didReceive: message)
    }
}

extension AppDelegate: WKScriptMessageHandler {
    /// The page says which appearance was chosen. It is kept, so that the next
    /// window opens in it.
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == Self.themeKey, let theme = message.body as? String else { return }
        UserDefaults.standard.set(theme, forKey: Self.themeKey)
        window?.appearance = Self.appearance(theme)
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
