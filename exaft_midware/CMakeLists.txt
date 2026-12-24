cmake_minimum_required(VERSION 3.18)
project(exaft_midware LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(EXAFT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(EXAFT_NCCL_HOME "${EXAFT_REPO_ROOT}/exaft_lib/build" CACHE PATH "ExaFT/NCCL install prefix")
set(CUDA_HOME "/usr/local/cuda" CACHE PATH "CUDA install prefix")

add_library(exaft_midware SHARED
  src/exaft_midware.cu
)
target_include_directories(exaft_midware PRIVATE
  ${EXAFT_NCCL_HOME}/include
  ${CUDA_HOME}/include
)
target_link_directories(exaft_midware PRIVATE
  ${EXAFT_NCCL_HOME}/lib
  ${EXAFT_NCCL_HOME}/lib64
  ${CUDA_HOME}/lib64
)
target_link_libraries(exaft_midware PRIVATE nccl cudart dl pthread)
set_target_properties(exaft_midware PROPERTIES
  OUTPUT_NAME "exaft_midware"
  BUILD_RPATH "${EXAFT_NCCL_HOME}/lib;${EXAFT_NCCL_HOME}/lib64;${CUDA_HOME}/lib64"
)

add_executable(exaft_allreduce_smoke
  tests/exaft_allreduce_smoke.cu
)
target_include_directories(exaft_allreduce_smoke PRIVATE
  ${EXAFT_NCCL_HOME}/include
  ${CUDA_HOME}/include
)
target_link_directories(exaft_allreduce_smoke PRIVATE
  ${EXAFT_NCCL_HOME}/lib
  ${EXAFT_NCCL_HOME}/lib64
  ${CUDA_HOME}/lib64
)
target_link_libraries(exaft_allreduce_smoke PRIVATE nccl cudart)
set_target_properties(exaft_allreduce_smoke PROPERTIES
  BUILD_RPATH "${EXAFT_NCCL_HOME}/lib;${EXAFT_NCCL_HOME}/lib64;${CUDA_HOME}/lib64"
)


add_executable(exaft_hsdp_allreduce_smoke
  tests/exaft_hsdp_allreduce_smoke.cu
)
target_include_directories(exaft_hsdp_allreduce_smoke PRIVATE
  ${EXAFT_NCCL_HOME}/include
  ${CUDA_HOME}/include
)
target_link_directories(exaft_hsdp_allreduce_smoke PRIVATE
  ${EXAFT_NCCL_HOME}/lib
  ${EXAFT_NCCL_HOME}/lib64
  ${CUDA_HOME}/lib64
)
target_link_libraries(exaft_hsdp_allreduce_smoke PRIVATE nccl cudart)
set_target_properties(exaft_hsdp_allreduce_smoke PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
  BUILD_RPATH "${EXAFT_NCCL_HOME}/lib;${EXAFT_NCCL_HOME}/lib64;${CUDA_HOME}/lib64"
)
