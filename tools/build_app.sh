#!/bin/sh
# Puts Stowaway.app together from a finished build: the window's program, the
# built page (ui/dist) and the two scripts that read the recorded requests.
#
#   tools/build_app.sh <folder>      # writes <folder>/Stowaway.app
#
# tools/install_optimized.sh calls it. It carries everything it needs, so it
# goes on working when this checkout is moved.
set -e
repo=$(cd "$(dirname "$0")/.." && pwd)
folder="${1:?usage: tools/build_app.sh <folder>}"
case "$folder" in /*) ;; *) folder="$PWD/$folder" ;; esac
app="$folder/Stowaway.app"
new="$folder/.Stowaway.new.app"

cd "$repo"
program="$(swift build -c release --show-bin-path)/StowawayApp"
[ -x "$program" ] || { echo "Not built yet: run swift build -c release first." >&2; exit 1; }
[ -f ui/dist/index.html ] || { echo "ui/dist is missing: cd ui && npm ci && npm run build" >&2; exit 1; }
version=$(sed -n 's/.*static let current = "\([0-9.]*\)".*/\1/p' sources/StowawayServer/Core/ServerVersion.swift)

mkdir -p "$folder"
rm -rf "$new"
mkdir -p "$new/Contents/MacOS" "$new/Contents/Resources/tools"
cp "$program" "$new/Contents/MacOS/Stowaway"
cp -R ui/dist "$new/Contents/Resources/page"
cp tools/stowaway_history.py tools/stowaway_stats.py tools/slot_layout_tool.py "$new/Contents/Resources/tools/"
cp sources/StowawayApp/AppIcon.icns "$new/Contents/Resources/"
# Loopback only: the readings come over plain http from this Mac.
cat > "$new/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>io.github.shaunbeach.Stowaway</string>
  <key>CFBundleName</key><string>Stowaway</string>
  <key>CFBundleExecutable</key><string>Stowaway</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>${version:-1.0}</string>
  <key>CFBundleVersion</key><string>${version:-1.0}</string>
  <key>LSMinimumSystemVersion</key><string>26.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict></plist>
PLIST
codesign --force --sign - "$new" 2>/dev/null
rm -rf "$app"
mv "$new" "$app"
echo "$app"
