#!/bin/sh
# Build an offline, CPU-only standalone binary. No source tree in the release.
set -eu
cd "$(dirname "$0")/.."
archive=tmp/build/llama-b8192.tar.gz
mkdir -p tmp/build .runtime/bin
if [ ! -f "$archive" ]; then
    curl -qfL --retry 2 --proto '=https' --proto-redir '=https' \
        https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b8192 -o "$archive.part"
    mv "$archive.part" "$archive"
fi
echo "1d9a9b474bb9f768e915f20376d160f677be23e53184bb5983e5475bedb73831  $archive" | sha256sum -c -
tar -xzf "$archive" -C tmp/build
cmake -S tmp/build/llama.cpp-b8192 -B tmp/build/cpu \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DGGML_CCACHE=OFF
cmake --build tmp/build/cpu --config Release --target llama-mtmd-cli --parallel "${JOBS:-4}"
install -m 755 tmp/build/cpu/bin/llama-mtmd-cli .runtime/bin/llama-mtmd-cli
cp tmp/build/llama.cpp-b8192/LICENSE .runtime/llama-LICENSE
