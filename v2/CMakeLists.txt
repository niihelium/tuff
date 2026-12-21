cmake_minimum_required(VERSION 3.20)
project(leanlab LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Fixed target: RTX 3070 Laptop (sm_86) + Ryzen 9 5900HX (Zen 3, AVX2)
set(CMAKE_CUDA_ARCHITECTURES 86)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=znver3 -mavx2 -mfma -mf16c -DNDEBUG")
# Omit --use_fast_math for deterministic/exact FP32 where needed
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -arch=sm_86 --expt-relaxed-constexpr")

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_library(leanlab_core STATIC
    src/vmm_arena.cu
    src/expert_cache.cpp
    src/cpu_miss_pool.cpp
    src/suffix_drafter.cpp
    src/draft_policy.cpp
    src/kernels_sm86_moe.cu
    src/kernels_sm86_dense.cu
    src/kernels_gdn_qsa.cu
    src/engine.cu
)

target_include_directories(leanlab_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(leanlab_core PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
    Threads::Threads
)

target_compile_options(leanlab_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=znver3 -mavx2 -mfma -mf16c -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -arch=sm_86 -Xcompiler=-march=znver3,-mavx2,-mfma,-mf16c>
)

add_executable(leanlab src/main.cpp)
target_link_libraries(leanlab PRIVATE leanlab_core)
target_compile_options(leanlab PRIVATE -O3 -march=znver3 -mavx2 -mfma -mf16c -Wall -Wextra)
