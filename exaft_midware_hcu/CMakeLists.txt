cmake_minimum_required(VERSION 3.18)

set(_default_hip_path "${HIP_PATH}")
if(NOT _default_hip_path)
  set(_default_hip_path "$ENV{HIP_PATH}")
endif()

find_program(HIPCC_EXECUTABLE
  NAMES hipcc
  HINTS "${_default_hip_path}/bin" "$ENV{DTKROOT}/hip/bin" "$ENV{ROCM_PATH}/bin"
)
if(HIPCC_EXECUTABLE AND NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER "${HIPCC_EXECUTABLE}" CACHE FILEPATH "HIP C++ compiler")
endif()

project(exaft_midware_hcu LANGUAGES CXX)
# Keep the actual HIP definitions out of routine Makefile progress output.
set(CMAKE_VERBOSE_MAKEFILE OFF)
# Even verbose builds should print the response file, not the HIP library path.
if(CMAKE_GENERATOR STREQUAL "Unix Makefiles")
  set(CMAKE_CXX_USE_RESPONSE_FILE_FOR_LIBRARIES ON)
elseif(CMAKE_GENERATOR MATCHES "^Ninja")
  set(CMAKE_NINJA_FORCE_RESPONSE_FILE ON)
endif()
find_package(MPI REQUIRED COMPONENTS CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(EXAFT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(RCCL_ROOT "${EXAFT_REPO_ROOT}/custom-rccl-dtk-26.04/build" CACHE PATH "Custom RCCL/ExaFT build prefix")
set(HIP_PATH "${_default_hip_path}" CACHE PATH "HIP install prefix")
set(ROCM_PATH "$ENV{ROCM_PATH}" CACHE PATH "ROCm/DTK install prefix")
if(NOT HIP_PATH)
  message(FATAL_ERROR "Set HIP_PATH to the HIP installation prefix")
endif()
if(NOT ROCM_PATH)
  message(FATAL_ERROR "Set ROCM_PATH to the ROCm/DTK installation prefix")
endif()

find_library(RCCL_LIBRARY
  NAMES rccl nccl
  HINTS "${RCCL_ROOT}" "${RCCL_ROOT}/lib" "${RCCL_ROOT}/lib64"
  REQUIRED
)
find_library(HIP_RUNTIME_LIBRARY
  NAMES amdhip64
  HINTS "${HIP_PATH}/lib" "${ROCM_PATH}/lib" "${ROCM_PATH}/lib64"
)
if(NOT HIP_RUNTIME_LIBRARY)
  message(FATAL_ERROR "HIP runtime library not found. Check HIP_PATH and ROCM_PATH.")
endif()

set(EXAFT_HCU_RPATH
  "${RCCL_ROOT}"
  "${RCCL_ROOT}/lib"
  "${RCCL_ROOT}/lib64"
  "${HIP_PATH}/lib"
  "${ROCM_PATH}/lib"
  "${ROCM_PATH}/lib64"
)

function(exaft_hcu_target target)
  target_include_directories(${target} PRIVATE
    "${RCCL_ROOT}/include"
    "${RCCL_ROOT}/include/rccl"
    "${HIP_PATH}/include"
  )
  target_link_libraries(${target} PRIVATE
    "${RCCL_LIBRARY}"
    "${HIP_RUNTIME_LIBRARY}"
  )
  target_compile_definitions(${target} PRIVATE __HIP_PLATFORM_AMD__=1)
  set_target_properties(${target} PROPERTIES
    BUILD_RPATH "${EXAFT_HCU_RPATH}"
  )
endfunction()

add_library(exaft_midware SHARED
  src/exaft_midware.cpp
)
exaft_hcu_target(exaft_midware)
target_link_libraries(exaft_midware PRIVATE dl pthread)
set_target_properties(exaft_midware PROPERTIES
  OUTPUT_NAME "exaft_midware"
)

add_executable(exaft_allreduce_smoke
  tests/exaft_allreduce_smoke.cpp
)
exaft_hcu_target(exaft_allreduce_smoke)

add_executable(exaft_hsdp_allreduce_smoke
  tests/exaft_hsdp_allreduce_smoke.cpp
)
set_source_files_properties(
  tests/exaft_hsdp_allreduce_smoke.cpp
  PROPERTIES COMPILE_FLAGS "-x hip"
)
exaft_hcu_target(exaft_hsdp_allreduce_smoke)
target_link_libraries(exaft_hsdp_allreduce_smoke PRIVATE MPI::MPI_CXX)
