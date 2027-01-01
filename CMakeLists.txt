cmake_minimum_required(VERSION 3.20)
project(tuff LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Fixed target: RTX 3070 Laptop (sm_86) + Ryzen 9 5900HX (Zen 3, AVX2)
set(CMAKE_CUDA_ARCHITECTURES 86)
set(CMAKE_C_FLAGS_RELEASE "-O3 -march=znver3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=znver3 -mavx2 -mfma -mf16c -DNDEBUG")
# Omit --use_fast_math for deterministic/exact FP32 where needed
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -arch=sm_86 --expt-relaxed-constexpr")

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_library(tuff_core STATIC
    src/vmm_arena.cu
    src/expert_cache.cpp
    src/cpu_miss_pool.cpp
    src/suffix_drafter.cpp
    src/draft_policy.cpp
    src/kernels_sm86_moe.cu
    src/kernels_sm86_dense.cu
    src/kernels_gdn_qsa.cu
    src/dflash2_drafter.cu
    src/engine.cu
    src/models/config_check.cpp
)

target_include_directories(tuff_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(tuff_core PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
    Threads::Threads
)

target_compile_options(tuff_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=znver3 -mavx2 -mfma -mf16c -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -arch=sm_86 -Xcompiler=-march=znver3,-mavx2,-mfma,-mf16c>
)

# Standalone CLI binary (formerly leanlab)
add_executable(tuff src/main.cpp)
target_link_libraries(tuff PRIVATE tuff_core)
target_compile_options(tuff PRIVATE -O3 -march=znver3 -mavx2 -mfma -mf16c -Wall -Wextra)

# OpenAI-compatible HTTP server helpers (tokenizer, Qwen4 chat template, JSON, tool parser, sampler)
add_library(tuff_srv STATIC
    src/srv/gguf_parser.c
    src/srv/tokenizer.c
    src/srv/q35_json.c
    src/srv/q35_template.c
    src/srv/q35_toolparse.c
    src/srv/q35_sample.c
)
target_include_directories(tuff_srv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/srv)
target_link_libraries(tuff_srv PUBLIC m)
target_compile_options(tuff_srv PRIVATE -O3 -march=znver3 -Wno-unused-parameter -Wno-sign-compare)

add_executable(tuff-server src/server_main.cpp)
target_link_libraries(tuff-server PRIVATE tuff_core tuff_srv)
target_compile_options(tuff-server PRIVATE -O3 -march=znver3 -mavx2 -mfma -mf16c -Wall -Wextra -Wno-unused-parameter)

# Dory 2.0-4B runtime
add_library(tuff_dory2 STATIC
    src/dory2_kernels.cu
    src/dory2_gemv.cu
    src/dory2_engine.cu
    src/dory2_cartridge.cpp
)
target_link_libraries(tuff_dory2 PUBLIC tuff_core)
target_compile_options(tuff_dory2 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=znver3 -mavx2 -mfma -mf16c -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -arch=sm_86 -Xcompiler=-march=znver3,-mavx2,-mfma,-mf16c>
)

add_executable(tuff-dory2 src/dory2_main.cpp)
target_link_libraries(tuff-dory2 PRIVATE tuff_dory2)
target_compile_options(tuff-dory2 PRIVATE -O3 -march=znver3 -mavx2 -mfma -mf16c -Wall -Wextra)
