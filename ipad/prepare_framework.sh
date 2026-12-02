#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
commit=$(cat llama_commit.txt)
if ! command -v cmake >/dev/null; then
    echo "Install CMake and make it available on PATH first." >&2
    exit 1
fi
vendor="$root/Dependencies/llama.cpp"
mkdir -p "$root/Dependencies" "$root/Frameworks"
if [[ ! -d "$vendor/.git" ]]; then
    git init "$vendor"
fi
if ! git -C "$vendor" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$vendor" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$commit"
fi
git -C "$vendor" checkout --detach "$commit"
cd "$vendor"
bash ./build-xcframework.sh ios-device ios-sim
cd "$root"
ditto "$vendor/build-apple/llama.xcframework" "$root/Frameworks/llama.xcframework"
