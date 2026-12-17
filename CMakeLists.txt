cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(vram-architect LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

# ── CUDA architectures ──
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90)
endif()

# ── Options ──
option(KVC_BUILD_TESTS      "Build unit tests"       ON)
option(KVC_BUILD_BENCHMARKS  "Build benchmarks"       OFF)

# ── Core library ──
add_library(kvc_core STATIC
    src/cuda/cache_kernels.cu
    src/block_allocator.cpp
    src/page_table.cpp
    src/cache_manager.cpp
    src/defragmenter.cpp
    src/scheduler.cpp
    src/metrics.cpp
)

target_include_directories(kvc_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(kvc_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# ── Demo executable ──
add_executable(kvc_demo src/main.cpp)
target_link_libraries(kvc_demo PRIVATE kvc_core)

# ── Tests ──
if(KVC_BUILD_TESTS)
    add_executable(test_cache tests/test_cache.cpp)
    target_link_libraries(test_cache PRIVATE kvc_core)
endif()