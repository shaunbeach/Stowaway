import AppKit

/// The menu bar. A Mac app has to say itself that Command-C copies.
@MainActor
enum AppMenu {
    static func build(target: AppDelegate) -> NSMenu {
        let bar = NSMenu()
        let record = item("Record Memory and Temperature", #selector(AppDelegate.toggleSamples(_:)))
        record.target = target
        record.state = target.recordsSamples ? .on : .off
        add(to: bar, "Stowaway", [
            item("About Stowaway", #selector(NSApplication.orderFrontStandardAboutPanel(_:))),
            .separator(), record, .separator(),
            item("Hide Stowaway", #selector(NSApplication.hide(_:)), "h"),
            item("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]),
            .separator(),
            item("Quit Stowaway", #selector(NSApplication.terminate(_:)), "q"),
        ])
        add(to: bar, "Edit", [
            item("Undo", Selector(("undo:")), "z"),
            item("Redo", Selector(("redo:")), "z", [.command, .shift]),
            .separator(),
            item("Cut", #selector(NSText.cut(_:)), "x"),
            item("Copy", #selector(NSText.copy(_:)), "c"),
            item("Paste", #selector(NSText.paste(_:)), "v"),
            item("Select All", #selector(NSText.selectAll(_:)), "a"),
        ])
        let pages = AppDelegate.pages.enumerated().map { index, page in
            let entry = item(page.title, #selector(AppDelegate.showPage(_:)), String(index + 1))
            entry.representedObject = page.name
            entry.target = target
            return entry
        }
        let reload = item("Reload", #selector(AppDelegate.reload(_:)), "r")
        reload.target = target
        add(to: bar, "View", pages + [
            .separator(), reload,
            item("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control]),
        ])
        NSApp.windowsMenu = add(to: bar, "Window", [
            item("Close", #selector(NSWindow.performClose(_:)), "w"),
            item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
            item("Zoom", #selector(NSWindow.performZoom(_:))),
        ])
        return bar
    }

    @discardableResult
    private static func add(to bar: NSMenu, _ title: String, _ items: [NSMenuItem]) -> NSMenu {
        let menu = NSMenu(title: title)
        items.forEach(menu.addItem)
        let holder = NSMenuItem()
        holder.submenu = menu
        bar.addItem(holder)
        return menu
    }

    private static func item(_ title: String, _ action: Selector, _ key: String = "",
                             _ modifiers: NSEvent.ModifierFlags = .command) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
        item.keyEquivalentModifierMask = modifiers
        return item
    }
}
