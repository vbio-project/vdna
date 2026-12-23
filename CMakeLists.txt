cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120" CACHE STRING "Target CUDA architectures")
endif()
project(vdna LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(VDNA_STATIC_CUDART "Link CUDA runtime statically for portable binaries" ON)

find_package(CUDAToolkit REQUIRED)
set(CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
if(VDNA_STATIC_CUDART)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  set(VDNA_CUDART_TARGET CUDA::cudart_static)
else()
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  set(VDNA_CUDART_TARGET CUDA::cudart)
endif()

add_library(vdna_common INTERFACE)
target_include_directories(vdna_common INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
)
target_link_libraries(vdna_common INTERFACE
  ${VDNA_CUDART_TARGET}
  CUDA::cublas
  CUDA::cublasLt
  CUDA::cufft
  ${CMAKE_DL_LIBS}
)
target_compile_options(vdna_common INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

add_library(vdna_evo2 STATIC
  csrc/models/evo2/evo2_engine.cu
  csrc/models/evo2/evo2_pipeline.cu
)
target_include_directories(vdna_evo2 PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/models/evo2"
)
target_link_libraries(vdna_evo2 PUBLIC vdna_common)

add_library(vdna_dnabert2 STATIC
  csrc/models/dnabert2/dnabert2_engine.cu
)
target_include_directories(vdna_dnabert2 PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/models/dnabert2"
)
target_link_libraries(vdna_dnabert2 PUBLIC vdna_common)

add_library(vdna_enformer STATIC
  csrc/models/enformer/enformer_engine.cu
)
target_include_directories(vdna_enformer PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/models/enformer"
)
target_link_libraries(vdna_enformer PUBLIC vdna_common)

add_library(vdna_borzoi STATIC
  csrc/models/borzoi/borzoi_engine.cu
)
target_include_directories(vdna_borzoi PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/models/borzoi"
)
target_link_libraries(vdna_borzoi PUBLIC vdna_common)

add_executable(vdna
  csrc/main.cu
)
target_link_libraries(vdna PRIVATE vdna_evo2 vdna_dnabert2 vdna_enformer vdna_borzoi)

add_executable(vdna-test-kernels
  csrc/tests/test_evo2_kernels.cu
)
target_link_libraries(vdna-test-kernels PRIVATE vdna_evo2)

message(STATUS "vdna configured for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
