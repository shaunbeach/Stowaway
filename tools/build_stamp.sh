#!/bin/sh
# Writes <output dir>/BuildStamp.swift: the commit the build is made from, and
# whether the files that go into it differ from that commit. Run by the
# BuildStamp plugin before each build; never fails one (no git, no repository
# and a source archive all give nil).
#
#   tools/build_stamp.sh <checkout> <output dir>
root=$1 out=$2
# Reading the status must not write the index: a build may not change the
# checkout, and SwiftPM's sandbox would refuse it.
export GIT_OPTIONAL_LOCKS=0
sha=nil dirty=nil
top=$(git -C "$root" rev-parse --show-toplevel 2>/dev/null)
# Only this checkout's own commit: an archive unpacked inside another
# repository would otherwise be stamped with that one's.
if [ -n "$top" ] && [ "$(cd "$top" && pwd -P)" = "$(cd "$root" && pwd -P)" ]; then
  if commit=$(git -C "$root" rev-parse --verify -q HEAD); then
    sha="\"$commit\""
    if changes=$(git -C "$root" status --porcelain -- sources plugins Package.swift Package.resolved 2>/dev/null); then
      if [ -n "$changes" ]; then dirty=true; else dirty=false; fi
    fi
  fi
fi
mkdir -p "$out" || exit 0
new="/// Written by tools/build_stamp.sh before each build.
enum BuildStamp {
    static let gitSHA: String? = $sha
    /// Whether a file that goes into the build differed from the commit.
    static let gitDirty: Bool? = $dirty
}"
[ "$(cat "$out/BuildStamp.swift" 2>/dev/null)" = "$new" ] || printf '%s\n' "$new" > "$out/BuildStamp.swift"
exit 0
