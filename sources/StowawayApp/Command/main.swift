import AppKit
import StowawayAppCore

let app = NSApplication.shared
guard let resources = AppResources() else {
    FileHandle.standardError.write(Data("""
        Stowaway's page is not built. Run tools/install_optimized.sh, or in a checkout: \
        cd ui && npm ci && npm run build

        """.utf8))
    exit(1)
}
let delegate = AppDelegate(resources: resources)
app.delegate = delegate
app.setActivationPolicy(.regular)
app.mainMenu = AppMenu.build(target: delegate)
app.run()
