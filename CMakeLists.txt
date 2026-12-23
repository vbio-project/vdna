cmake_minimum_required(VERSION 3.24)
if(APPLE)
  project(vdna LANGUAGES CXX OBJCXX)
else()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120" CACHE STRING "Target CUDA architectures")
  endif()
  project(vdna LANGUAGES CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(APPLE)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)

  function(vdna_embed_metal out_cpp symbol_name metal_file)
    set(abs_metal "${CMAKE_CURRENT_SOURCE_DIR}/${metal_file}")
    set(gen_cpp "${CMAKE_CURRENT_BINARY_DIR}/generated/${out_cpp}")
    add_custom_command(
      OUTPUT "${gen_cpp}"
      COMMAND "${Python3_EXECUTABLE}"
              "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common/embed_msl.py"
              "${symbol_name}" "${abs_metal}" "${gen_cpp}"
      DEPENDS "${abs_metal}" "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common/embed_msl.py"
      COMMENT "Embedding Metal shader ${metal_file} -> ${symbol_name}"
      VERBATIM
    )
    set(${out_cpp}_PATH "${gen_cpp}" PARENT_SCOPE)
  endfunction()

  vdna_embed_metal(common_ops_msl.cpp COMMON_OPS_MSL csrc/metal/common/common_ops.metal)
  vdna_embed_metal(dnabert2_msl.cpp DNABERT2_MSL csrc/metal/dnabert2/dnabert2.metal)
  vdna_embed_metal(conv_relpos_msl.cpp CONV_RELPOS_MSL csrc/metal/conv_relpos/conv_relpos.metal)
  vdna_embed_metal(evo2_msl.cpp EVO2_MSL csrc/metal/evo2/evo2.metal)

  add_library(vdna_metal_common STATIC
    csrc/metal/common/metal_ctx.mm
    "${common_ops_msl.cpp_PATH}"
  )
  target_include_directories(vdna_metal_common PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common"
  )
  target_compile_definitions(vdna_metal_common PUBLIC VDNA_METAL_BACKEND=1)
  target_compile_options(vdna_metal_common PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra -Wno-unused-function>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
  target_link_libraries(vdna_metal_common PUBLIC
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework Accelerate"
    "-framework Foundation"
  )

  add_library(vdna_metal_models STATIC
    csrc/metal/dnabert2/dnabert2_metal.mm
    csrc/metal/enformer/enformer_metal.mm
    csrc/metal/borzoi/borzoi_metal.mm
    csrc/metal/evo2/evo2_metal.mm
    "${dnabert2_msl.cpp_PATH}"
    "${conv_relpos_msl.cpp_PATH}"
    "${evo2_msl.cpp_PATH}"
  )
  target_link_libraries(vdna_metal_models PUBLIC vdna_metal_common)
  target_compile_options(vdna_metal_models PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra -Wno-unused-function>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  add_executable(vdna
    csrc/metal/main_metal.mm
  )
  target_link_libraries(vdna PRIVATE vdna_metal_models)
  target_compile_options(vdna PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra>
  )

  message(STATUS "vdna configured for Apple Silicon Metal (OBJCXX + MPS)")
  return()
endif()

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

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
