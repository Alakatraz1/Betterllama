#!/usr/bin/env bash
# BetterOllama Native C++/CUDA Compute Engine Builder
# Automatically detects exact GPU Compute Capability (SM_XX), host CPU SIMD
# microarchitecture (-march=native), and glibc/nvcc compiler compatibility,
# compiling specialized INT8 DP4A MMQ & Quantized FlashAttention SASS kernels.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="${ROOT_DIR}/vendor/llama.cpp"
TOOLCHAIN_DIR="${ROOT_DIR}/vendor/toolchain"
BUILD_DIR="${VENDOR_DIR}/build"
BIN_DIR="${ROOT_DIR}/bin"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

mkdir -p "${ROOT_DIR}/vendor" "${BIN_DIR}"

echo "[BetterOllama] Checking C++/CUDA engine source tree..."
if [ ! -d "${VENDOR_DIR}/.git" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${VENDOR_DIR}"
fi

CMAKE_ARGS=(
    -DCMAKE_BUILD_TYPE=Release
    -DGGML_NATIVE=ON
    -DLLAMA_CURL=OFF
    -DBUILD_SHARED_LIBS=OFF
)

# Locate system CUDA Toolkit root & nvcc
SYS_CUDA_ROOT=""
NVCC_BIN=""
if command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
    SYS_CUDA_ROOT="$(cd "$(dirname "${NVCC_BIN}")/.." && pwd)"
elif [ -x "/usr/local/cuda/bin/nvcc" ]; then
    NVCC_BIN="/usr/local/cuda/bin/nvcc"
    SYS_CUDA_ROOT="/usr/local/cuda"
else
    for candidate in /usr/local/cuda-*/bin/nvcc; do
        if [ -x "${candidate}" ]; then
            NVCC_BIN="${candidate}"
            SYS_CUDA_ROOT="$(cd "$(dirname "${candidate}")/.." && pwd)"
        fi
    done
fi

if [ -n "${NVCC_BIN}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    SM_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.' || true)"
    SM_ARCH="${CUDA_ARCH:-${SM_RAW:-86}}"
    echo "[BetterOllama] Detected NVIDIA GPU (Compute Capability sm_${SM_ARCH})"

    TMP_CU="$(mktemp --suffix=.cu)"
    TMP_OBJ="$(mktemp --suffix=.o)"
    printf '#include <tuple>\n#include <cmath>\n#include <cuda_runtime.h>\n__global__ void k(float* x){*x=sinf(*x);}\n' > "${TMP_CU}"

    ACTIVE_NVCC="${NVCC_BIN}"
    ACTIVE_CUDA_ROOT="${SYS_CUDA_ROOT}"

    if ! "${ACTIVE_NVCC}" -arch="sm_${SM_ARCH}" -c "${TMP_CU}" -o "${TMP_OBJ}" >/dev/null 2>&1; then
        # Check or provision isolated nvcc 12.6+ toolchain when glibc 2.38+ / GCC 13+ conflicts with older system nvcc
        if [ ! -x "${TOOLCHAIN_DIR}/bin/nvcc" ]; then
            CONDA_BIN=""
            if command -v conda >/dev/null 2>&1; then
                CONDA_BIN="$(command -v conda)"
            elif [ -x "${HOME}/miniconda3/bin/conda" ]; then
                CONDA_BIN="${HOME}/miniconda3/bin/conda"
            elif [ -x "${HOME}/anaconda3/bin/conda" ]; then
                CONDA_BIN="${HOME}/anaconda3/bin/conda"
            fi

            if [ -n "${CONDA_BIN}" ]; then
                echo "[BetterOllama] Provisioning modern nvcc 12.8+ compiler in ${TOOLCHAIN_DIR} for glibc 2.39+ compatibility..."
                "${CONDA_BIN}" create -y -p "${TOOLCHAIN_DIR}" -c conda-forge "cuda-nvcc_linux-64>=12.6,<13" "cuda-cudart-dev_linux-64>=12.6,<13"
            fi
        fi

        if [ -x "${TOOLCHAIN_DIR}/bin/nvcc" ]; then
            if [ -d "${SYS_CUDA_ROOT}/targets/x86_64-linux" ]; then
                for h in "${SYS_CUDA_ROOT}"/targets/x86_64-linux/include/*; do
                    b="$(basename "${h}")"
                    [ -e "${TOOLCHAIN_DIR}/targets/x86_64-linux/include/${b}" ] || ln -s "${h}" "${TOOLCHAIN_DIR}/targets/x86_64-linux/include/${b}"
                done
                for l in "${SYS_CUDA_ROOT}"/targets/x86_64-linux/lib/libcu* "${SYS_CUDA_ROOT}"/targets/x86_64-linux/lib/stubs/*; do
                    [ -e "${l}" ] || continue
                    b="$(basename "${l}")"
                    [ -e "${TOOLCHAIN_DIR}/targets/x86_64-linux/lib/${b}" ] || ln -s "${l}" "${TOOLCHAIN_DIR}/targets/x86_64-linux/lib/${b}"
                    [ -e "${TOOLCHAIN_DIR}/lib/${b}" ] || ln -s "${l}" "${TOOLCHAIN_DIR}/lib/${b}"
                done
            fi
            ACTIVE_NVCC="${TOOLCHAIN_DIR}/bin/nvcc"
            ACTIVE_CUDA_ROOT="${TOOLCHAIN_DIR}"
        fi
    fi
    rm -f "${TMP_CU}" "${TMP_OBJ}"

    echo "[BetterOllama] Using NVIDIA CUDA compiler: ${ACTIVE_NVCC}"
    if command -v gcc-13 >/dev/null 2>&1 && command -v g++-13 >/dev/null 2>&1; then
        CMAKE_ARGS+=(
            -DCMAKE_C_COMPILER=gcc-13
            -DCMAKE_CXX_COMPILER=g++-13
            -DCMAKE_CUDA_HOST_COMPILER=g++-13
        )
    fi

    RPATH_LIST="${ACTIVE_CUDA_ROOT}/lib"
    if [ -d "${SYS_CUDA_ROOT}/targets/x86_64-linux/lib" ]; then
        RPATH_LIST="${SYS_CUDA_ROOT}/targets/x86_64-linux/lib;${RPATH_LIST}"
    fi

    CMAKE_ARGS+=(
        -DGGML_CUDA=ON
        -DCMAKE_CUDA_COMPILER="${ACTIVE_NVCC}"
        -DCUDAToolkit_ROOT="${ACTIVE_CUDA_ROOT}"
        -DCMAKE_BUILD_RPATH="${RPATH_LIST}"
        -DCMAKE_CUDA_ARCHITECTURES="${SM_ARCH}"
        -DGGML_CUDA_FORCE_MMQ=ON
        -DGGML_CUDA_FA_QUANTS="q4_0-q4_0,q8_0-q8_0,bf16-bf16"
    )
elif command -v vulkaninfo >/dev/null 2>&1; then
    echo "[BetterOllama] No CUDA toolkit detected; enabling Vulkan GPU backend."
    CMAKE_ARGS+=(-DGGML_VULKAN=ON)
else
    echo "[BetterOllama] Building native SIMD CPU backend."
fi

echo "[BetterOllama] Configuring CMake build..."
cmake -B "${BUILD_DIR}" -S "${VENDOR_DIR}" "${CMAKE_ARGS[@]}"

echo "[BetterOllama] Compiling llama-server, llama-cli, and llama-speculative (-j ${JOBS})..."
cmake --build "${BUILD_DIR}" --config Release --target llama-server llama-cli llama-speculative -j "${JOBS}"

for target in llama-server llama-cli llama-speculative; do
    if [ -x "${BUILD_DIR}/bin/${target}" ]; then
        cp -f "${BUILD_DIR}/bin/${target}" "${BIN_DIR}/${target}"
    fi
done

echo "[BetterOllama] Compiling Bare-Metal C++20 + CUDA SASS single binary (betterollama-native)..."
NATIVE_CMAKE_ARGS=(
    -DCMAKE_BUILD_TYPE=Release
)
if [ -n "${ACTIVE_NVCC:-}" ]; then
    if command -v gcc-13 >/dev/null 2>&1 && command -v g++-13 >/dev/null 2>&1; then
        NATIVE_CMAKE_ARGS+=(
            -DCMAKE_C_COMPILER=gcc-13
            -DCMAKE_CXX_COMPILER=g++-13
            -DCMAKE_CUDA_HOST_COMPILER=g++-13
        )
    fi
    NATIVE_CMAKE_ARGS+=(
        -DBETTEROLLAMA_USE_CUDA=ON
        -DCMAKE_CUDA_COMPILER="${ACTIVE_NVCC}"
        -DCUDAToolkit_ROOT="${ACTIVE_CUDA_ROOT}"
        -DCMAKE_CUDA_ARCHITECTURES="${SM_ARCH}"
        -DCMAKE_BUILD_RPATH="${RPATH_LIST}"
    )
else
    NATIVE_CMAKE_ARGS+=(-DBETTEROLLAMA_USE_CUDA=OFF)
fi

cmake -B "${ROOT_DIR}/native/build" -S "${ROOT_DIR}/native" "${NATIVE_CMAKE_ARGS[@]}"
cmake --build "${ROOT_DIR}/native/build" --config Release -j "${JOBS}"
cp -f "${ROOT_DIR}/native/build/betterollama-native" "${BIN_DIR}/betterollama-native"

echo "[BetterOllama] Bare-metal C++20/CUDA engine successfully installed into ${BIN_DIR}/betterollama-native"
