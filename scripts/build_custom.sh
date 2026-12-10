#!/usr/bin/env bash
set -euo pipefail

CU13="/home/anon/bio-dome/lib/python3.14/site-packages/nvidia/cu13"
SHIM="$HOME/bonsai/cuda-shim"
SRC="$HOME/bonsai/src/llama.cpp"
BUILD="$HOME/bonsai/src/build-sm89-zen4"
OUT="$HOME/bonsai/bin/custom"

export PATH="$HOME/.local/bin:/home/anon/bio-dome/bin:$SHIM/bin:$PATH"

# 1. Non-destructive CUDA 13.5 toolkit shim with unversioned .so symlinks for CMake/ld
rm -rf "$SHIM"
mkdir -p "$SHIM/lib64"
ln -s "$CU13/bin" "$SHIM/bin"
ln -s "$CU13/include" "$SHIM/include"
[ -d "$CU13/nvvm" ] && ln -s "$CU13/nvvm" "$SHIM/nvvm"
ln -s "$SHIM/lib64" "$SHIM/lib"

for f in "$CU13/lib/"*; do
  base=$(basename "$f")
  ln -sf "$f" "$SHIM/lib64/$base"
  # Create unversioned .so symlink (e.g. libcudart.so -> libcudart.so.13)
  if [[ "$base" =~ ^(lib[^.]+\.so)\.[0-9]+$ ]]; then
    ln -sf "$f" "$SHIM/lib64/${BASH_REMATCH[1]}"
  fi
done
mkdir -p "$SHIM/lib64/stubs"
ln -sf /usr/lib/x86_64-linux-gnu/libcuda.so "$SHIM/lib64/stubs/libcuda.so"

# 2. Configure with CMake + Ninja targeting Ada Lovelace (sm_89) + Zen 4 AVX-512
cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUDAToolkit_ROOT="$SHIM" \
  -DCMAKE_CUDA_COMPILER="$SHIM/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES="89-real" \
  -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK" \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_QUANTS="f16-f16;q8_0-q8_0;q4_0-q4_0;pq2_0m-pq2_0m;q8_0-q4_0;q4_0-pq2_0m" \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=ON \
  -DGGML_LTO=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DCMAKE_INSTALL_RPATH="\$ORIGIN:$CU13/lib" \
  -DCMAKE_BUILD_RPATH="\$ORIGIN:$CU13/lib"

# 3. Build only the essential binaries (-j 4 to keep nvcc peak RAM comfortable on 14 GiB)
cmake --build "$BUILD" -j 4 --target llama-server llama-cli llama-bench llama-completion

# 4. Copy binaries & shared libs into ~/bonsai/bin/custom
rm -rf "$OUT"
mkdir -p "$OUT"
cp -a "$BUILD/bin/"* "$OUT/"
echo "=== Custom sm_89 + Zen4 build complete in $OUT ==="
ls -lh "$OUT/llama-server" "$OUT/llama-bench" "$OUT/llama-cli"
