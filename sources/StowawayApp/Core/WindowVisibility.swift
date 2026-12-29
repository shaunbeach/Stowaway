import Foundation

/// Tracks native macOS window visibility so the embedded web page receives
/// immediate visibility-loss events when minimized, hidden, or occluded behind
/// another Space/app — even when `WKWebView` defers `document.visibilitychange`.
public struct WindowVisibilityTracker: Sendable, Equatable {
    public private(set) var lastVisible: Bool?

    public init() {}

    /// Evaluates current AppKit visibility flags and returns the JavaScript
    /// `stowaway:visibility` dispatch snippet when visibility changes (or
    /// unconditionally when `forceEmitWhenHidden` is true for explicit
    /// minimize/hide notifications).
    public mutating func transition(
        occluded: Bool,
        miniaturized: Bool,
        appHidden: Bool,
        forceEmitWhenHidden: Bool = false
    ) -> String? {
        let visible = !occluded && !miniaturized && !appHidden
        let changed = lastVisible != visible
        lastVisible = visible
        guard changed || (!visible && forceEmitWhenHidden) else { return nil }
        let reason = visible
            ? "visible"
            : (miniaturized ? "miniaturized" : (appHidden ? "app_hidden" : "occluded"))
        return Self.eventScript(visible: visible, reason: reason)
    }

    public static func eventScript(visible: Bool, reason: String) -> String {
        let flag = visible ? "true" : "false"
        return "window.dispatchEvent(new CustomEvent('stowaway:visibility', { detail: { visible: \(flag), reason: '\(reason)' } }))"
    }
}
