cmake_minimum_required(VERSION 3.20)
project(betterollama_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/llama.cpp")
set(LLAMA_BUILD "${LLAMA_ROOT}/build")

find_package(Threads REQUIRED)
find_package(OpenMP)
find_package(OpenSSL REQUIRED)

option(BETTEROLLAMA_USE_CUDA "Link against compiled ggml-cuda backend and custom CUDA kernels" ON)

set(NATIVE_SOURCES
    src/simd_logit_ops.cpp
    src/linux_memory.cpp
    src/hardware_nvml.cpp
    src/gguf_fast_parser.cpp
    src/planner.cpp
    src/speculative_engine.cpp
    src/registry_downloader.cpp
    src/http_daemon.cpp
    src/main.cpp
)

if(BETTEROLLAMA_USE_CUDA AND EXISTS "${LLAMA_BUILD}/ggml/src/ggml-cuda/libggml-cuda.a")
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    list(APPEND NATIVE_SOURCES src/cuda_kernels.cu)
    add_compile_definitions(BETTEROLLAMA_HAS_CUDA=1)
endif()

add_executable(betterollama-native ${NATIVE_SOURCES})

target_compile_options(betterollama-native PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -fno-math-errno -funroll-loops -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
)

target_compile_definitions(betterollama-native PRIVATE
    CPPHTTPLIB_OPENSSL_SUPPORT=1
)

target_include_directories(betterollama-native PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${LLAMA_ROOT}/include"
    "${LLAMA_ROOT}/ggml/include"
    "${LLAMA_ROOT}/common"
    "${LLAMA_ROOT}/vendor"
    "${LLAMA_ROOT}/vendor/cpp-httplib"
)

set(LLAMA_LIBS
    "${LLAMA_BUILD}/common/libllama-common.a"
    "${LLAMA_BUILD}/common/libllama-common-base.a"
    "${LLAMA_BUILD}/src/libllama.a"
    "${LLAMA_BUILD}/ggml/src/libggml.a"
    "${LLAMA_BUILD}/ggml/src/libggml-cpu.a"
    "${LLAMA_BUILD}/ggml/src/libggml-base.a"
    "${LLAMA_BUILD}/vendor/cpp-httplib/libcpp-httplib.a"
)

if(BETTEROLLAMA_USE_CUDA AND EXISTS "${LLAMA_BUILD}/ggml/src/ggml-cuda/libggml-cuda.a")
    find_package(CUDAToolkit REQUIRED)
    list(INSERT LLAMA_LIBS 4 "${LLAMA_BUILD}/ggml/src/ggml-cuda/libggml-cuda.a")
    list(APPEND LLAMA_LIBS
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
        CUDA::cuda_driver
    )
endif()

target_link_libraries(betterollama-native PRIVATE
    ${LLAMA_LIBS}
    OpenSSL::SSL
    OpenSSL::Crypto
    Threads::Threads
    dl
    rt
    m
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(betterollama-native PRIVATE OpenMP::OpenMP_CXX)
endif()
