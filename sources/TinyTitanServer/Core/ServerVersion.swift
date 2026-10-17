/// The version literals in the tree.
///
/// `current` is Stowaway's own version; `upstreamBase` is the upstream
/// TinyTitan release the fork was taken from, which stays fixed. Both are
/// printed in the ready banner, the one line every launch shows.
///
/// It used to be `CFBundleVersion` in the `Info.plist`
/// `tools/install_tinytitan.sh` wrote when it wrapped the Mac app into a
/// bundle. That app is gone, so the server carries the version instead.
/// Upstream's `tools/release.sh` still checks a tag against `current`;
/// Stowaway cuts no releases, so it is not run here.
public enum ServerVersion {
    public static let current = "1.0"
    public static let upstreamBase = "TinyTitan 5.10"
}
