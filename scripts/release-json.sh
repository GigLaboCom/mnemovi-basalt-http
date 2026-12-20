#!/bin/sh
# release.json of a release: companion.json with the version and the archives.
# It leaves here unsigned. MnemoVi takes it only with its owner's signature,
# which is added to the draft on the machine that keeps the key.
#
#   scripts/release-json.sh <version> <folder of the archives> <program> > release.json
set -eu
version=$1 folder=$2 program=$3
for archive in "$folder/$program"-*; do
  name=${archive##*/}
  inside=${name%.tar.gz}
  inside=${inside%.zip}
  platform=${inside#"$program"-}
  case $platform in windows*) exe=$program.exe ;; *) exe=$program ;; esac
  jq -n --arg platform "$platform" --arg name "$name" --arg path "$inside/$exe" \
    --argjson size "$(wc -c < "$archive")" --arg sha256 "$(sha256sum "$archive" | cut -d' ' -f1)" \
    '{$platform, $name, $size, $sha256, $path}'
done | jq -s --arg version "$version" --slurpfile about companion.json \
  '$about[0] + {$version, files: .} | if (.files | length) == 0 then error("no archives") else . end'
