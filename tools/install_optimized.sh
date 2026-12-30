#!/bin/sh
# Builds Stowaway and installs every program it ships -- StowawayServer,
# StowawayCLI, StowawayRepack, StowawayBench and Stowaway.app -- with their
# resource bundles into ~/.stowaway/bin, where the `stowaway` command and the
# model tools look for them. The server compiles its GPU code at start-up from
# Stowaway_Stowaway.bundle, so the bundles are installed with the binaries;
# copying only a binary would keep the old, slow GPU code.
#
#   tools/install_optimized.sh
#
# No backup copies are kept: the repository is the backup. To run an older
# version, check out that commit and run this again. Set STOWAWAY_BIN_DIR to
# install somewhere else.
set -e
repo=$(cd "$(dirname "$0")/.." && pwd)
bin="${STOWAWAY_BIN_DIR:-$HOME/.stowaway/bin}"
case "$bin" in /*) ;; *) bin="$PWD/$bin" ;; esac
command_path="${STOWAWAY_COMMAND:-$HOME/.local/bin/stowaway}"
case "$command_path" in /*) ;; *) command_path="$PWD/$command_path" ;; esac
products="StowawayServer StowawayCLI StowawayRepack StowawayBench"

cd "$repo"
echo "Building Stowaway (a few minutes the first time)..."
swift build -c release
built=$(swift build -c release --show-bin-path)

for product in $products StowawayApp; do
  # Apple Silicon only: a fat or x86_64 binary is a build defect.
  archs=$(lipo -archs "$built/$product")
  if [ "$archs" != arm64 ]; then
    echo "$product is built for '$archs', not arm64; not installing." >&2
    exit 1
  fi
done

mkdir -p "$bin" "$HOME/.stowaway/models"
# Copy then rename, so a server that is running keeps its old file intact.
for product in $products; do
  # -p: the file's time is when it was built, which telemetry records.
  cp -p "$built/$product" "$bin/.$product.new"
  mv "$bin/.$product.new" "$bin/$product"
done
for bundle in "$built"/*.bundle; do
  name=$(basename "$bundle")
  case "$name" in *Tests.bundle) continue ;; esac
  # Copied beside the old one first: a full disk then leaves that one in place.
  rm -rf "$bin/.$name.new"
  cp -R "$bundle" "$bin/.$name.new"
  rm -rf "$bin/$name"
  mv "$bin/.$name.new" "$bin/$name"
done
# Remove stale pre-rename resource bundles if upgrading an existing bin folder.
rm -rf "$bin"/TinyTitan_*.bundle
tools/build_app.sh "$bin" > /dev/null
commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
git diff --quiet HEAD -- 2>/dev/null || commit="$commit + uncommitted changes"
echo "Installed Stowaway ($commit) in $bin. Restart the server to use it."

# The `stowaway` command: this checkout's launcher, these programs, the models
# in ~/.stowaway/models, port 8081 (8080 is often taken by llama.cpp). Written
# when there is none, and rewritten only when it is one this script wrote, so a
# command of your own is never replaced. STOWAWAY_COMMAND sets where it goes.
marker="# Written by Stowaway's tools/install_optimized.sh."
if [ ! -e "$command_path" ] || grep -qF "$marker" "$command_path" 2>/dev/null; then
  mkdir -p "$(dirname "$command_path")"
  cat > "$command_path.new" <<EOF
#!/bin/sh
$marker Run it again to update.
# Starts the Stowaway server; every launcher flag passes through
# (stowaway --help). \`stowaway add-model <hf-url>\` adds a model.
export STOWAWAY_BIN_DIR="$bin"
export STOWAWAY_MODELS_DIR="\${STOWAWAY_MODELS_DIR:-\$HOME/.stowaway/models}"
export STOWAWAY_PORT="\${STOWAWAY_PORT:-8081}"
exec "$repo/tools/server_launcher.sh" "\$@"
EOF
  chmod +x "$command_path.new"
  mv "$command_path.new" "$command_path"
  echo "Start it with: stowaway   ($command_path)"
  case ":$PATH:" in
    *":$(dirname "$command_path"):"*) ;;
    *) echo "  $(dirname "$command_path") is not on your PATH; add it with:"
       echo "    echo 'export PATH=\"$(dirname "$command_path"):\$PATH\"' >> ~/.zshrc" ;;
  esac
else
  echo "Left your own $command_path as it is."
fi

# The `stowaway-stats` command, beside it: questions about the telemetry records.
stats_path="$(dirname "$command_path")/stowaway-stats"
if [ ! -e "$stats_path" ] || grep -qF "$marker" "$stats_path" 2>/dev/null; then
  cat > "$stats_path.new" <<EOF
#!/bin/sh
$marker Run it again to update.
exec python3 "$repo/tools/stowaway_stats.py" "\$@"
EOF
  chmod +x "$stats_path.new"
  mv "$stats_path.new" "$stats_path"
  echo "Ask about past runs with: stowaway-stats --help"
else
  echo "Left your own $stats_path as it is."
fi

# The `stowaway-layouts` command: fit, save and manage custom slot layouts.
layouts_path="$(dirname "$command_path")/stowaway-layouts"
if [ ! -e "$layouts_path" ] || grep -qF "$marker" "$layouts_path" 2>/dev/null; then
  cat > "$layouts_path.new" <<EOF
#!/bin/sh
$marker Run it again to update.
exec python3 "$repo/tools/slot_layout_tool.py" "\$@"
EOF
  chmod +x "$layouts_path.new"
  mv "$layouts_path.new" "$layouts_path"
  echo "Manage custom slot layouts with: stowaway-layouts --help"
else
  echo "Left your own $layouts_path as it is."
fi

# The `stowaway-app` command: the window with the live readings and the history.
app_path="$(dirname "$command_path")/stowaway-app"
if [ ! -e "$app_path" ] || grep -qF "$marker" "$app_path" 2>/dev/null; then
  cat > "$app_path.new" <<EOF
#!/bin/sh
$marker Run it again to update.
exec open "$bin/Stowaway.app"
EOF
  chmod +x "$app_path.new"
  mv "$app_path.new" "$app_path"
  echo "Watch it work with: stowaway-app"
else
  echo "Left your own $app_path as it is."
fi
