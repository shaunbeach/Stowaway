#!/bin/sh
# Builds Stowaway and installs every program it ships -- TinyTitanServer,
# TinyTitanCLI, TinyTitanRepack, TinyTitanBench -- with their resource bundles
# into ~/.tinytitan/bin, where the `tinytitan` command and the model tools look
# for them. The server compiles its GPU code at start-up from
# TinyTitan_TinyTitan.bundle, so the bundles are installed with the binaries;
# copying only a binary would keep the old, slow GPU code.
#
#   tools/install_optimized.sh
#
# No backup copies are kept: the repository is the backup. To run an older
# version, check out that commit and run this again. Set TINYTITAN_BIN_DIR to
# install somewhere else.
set -e
repo=$(cd "$(dirname "$0")/.." && pwd)
bin="${TINYTITAN_BIN_DIR:-$HOME/.tinytitan/bin}"
products="TinyTitanServer TinyTitanCLI TinyTitanRepack TinyTitanBench"

cd "$repo"
echo "Building Stowaway (a few minutes the first time)..."
swift build -c release
built=$(swift build -c release --show-bin-path)

for product in $products; do
  # Apple Silicon only: a fat or x86_64 binary is a build defect.
  archs=$(lipo -archs "$built/$product")
  if [ "$archs" != arm64 ]; then
    echo "$product is built for '$archs', not arm64; not installing." >&2
    exit 1
  fi
done

mkdir -p "$bin"
# Copy then rename, so a server that is running keeps its old file intact.
for product in $products; do
  cp "$built/$product" "$bin/.$product.new"
  mv "$bin/.$product.new" "$bin/$product"
done
for bundle in "$built"/*.bundle; do
  name=$(basename "$bundle")
  case "$name" in *Tests.bundle) continue ;; esac
  rm -rf "$bin/$name"
  cp -R "$bundle" "$bin/$name"
done
commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
git diff --quiet HEAD -- 2>/dev/null || commit="$commit + uncommitted changes"
echo "Installed Stowaway ($commit) in $bin. Restart the server to use it."
