#!/bin/sh
# Builds this optimized TinyTitanServer and installs it over an existing
# TinyTitan install (by default ~/.tinytitan/bin, where the official installer
# puts it). The server compiles its GPU code at start-up from
# TinyTitan_TinyTitan.bundle, so the bundle is installed with it; copying only
# the binary would keep the old, slow GPU code.
#
#   tools/install_optimized.sh            build, back up, install
#   tools/install_optimized.sh --restore  put the backed-up server back
#
# The backup is taken once, the first time, and named *.before-optimized.
# Set TINYTITAN_BIN_DIR to install somewhere else.
set -e
repo=$(cd "$(dirname "$0")/.." && pwd)
bin="${TINYTITAN_BIN_DIR:-$HOME/.tinytitan/bin}"
bundle=TinyTitan_TinyTitan.bundle

if [ ! -x "$bin/TinyTitanServer" ]; then
  echo "No TinyTitan install at $bin. Run the official installer first (QUICKSTART.md step 1)." >&2
  exit 1
fi

if [ "$1" = "--restore" ]; then
  if [ ! -f "$bin/TinyTitanServer.before-optimized" ]; then
    echo "No backup to restore in $bin." >&2
    exit 1
  fi
  cp "$bin/TinyTitanServer.before-optimized" "$bin/.TinyTitanServer.new"
  mv "$bin/.TinyTitanServer.new" "$bin/TinyTitanServer"
  rm -rf "$bin/$bundle"
  cp -R "$bin/$bundle.before-optimized" "$bin/$bundle"
  echo "Restored the original server in $bin."
  exit 0
fi

cd "$repo"
echo "Building TinyTitanServer (a few minutes the first time)..."
swift build -c release --product TinyTitanServer

if [ ! -f "$bin/TinyTitanServer.before-optimized" ]; then
  cp "$bin/TinyTitanServer" "$bin/TinyTitanServer.before-optimized"
  cp -R "$bin/$bundle" "$bin/$bundle.before-optimized"
  echo "Backed up the original server as *.before-optimized."
fi

# Copy then rename, so a server that is running keeps its old file intact.
cp .build/release/TinyTitanServer "$bin/.TinyTitanServer.new"
mv "$bin/.TinyTitanServer.new" "$bin/TinyTitanServer"
rm -rf "$bin/$bundle"
cp -R ".build/release/$bundle" "$bin/$bundle"
echo "Installed the optimized server in $bin. Restart TinyTitan to use it."
