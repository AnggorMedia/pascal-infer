cmake_minimum_required(VERSION 3.22)
project(pascal_sm61 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CUDA_ARCHITECTURES 61)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -lineinfo -Xcompiler -fPIC")
set(CMAKE_CXX_STANDARD 17)

find_package(CUDAToolkit REQUIRED)

file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu)
add_library(pascal_sm61 SHARED ${KERNEL_SRC})
target_include_directories(pascal_sm61 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pascal_sm61 PRIVATE CUDA::cudart CUDA::cublas CUDA::cuda_driver)
# AGENTS Jebakan #1: /usr/lib/x86_64-linux-gnu/nvidia/current/libcuda.so.1 adalah stub 550 (dipasang
# nvidia-container-toolkit). Tanpa rpath eksplisit, loader memilih stub itu dan cuInit gagal dengan
# CUDA_ERROR_SYSTEM_DRIVER_MISMATCH. Paksa direktori driver 580 (usrmerge symlink).
set(PASCAL_DRIVER_DIR /usr/lib/x86_64-linux-gnu)
target_link_options(pascal_sm61 PRIVATE "-Wl,-rpath,${PASCAL_DRIVER_DIR}")
set_target_properties(pascal_sm61 PROPERTIES BUILD_RPATH "${PASCAL_DRIVER_DIR}" INSTALL_RPATH "${PASCAL_DRIVER_DIR}")

add_executable(vmm_probe tests/vmm_probe.cu)
target_link_libraries(vmm_probe PRIVATE CUDA::cuda_driver)
target_link_options(vmm_probe PRIVATE "-Wl,-rpath,${PASCAL_DRIVER_DIR}")

add_executable(parity tests/parity_main.cpp)
set_source_files_properties(tests/parity_main.cpp PROPERTIES LANGUAGE CUDA)
target_link_libraries(parity PRIVATE pascal_sm61 CUDA::cudart)
target_link_options(parity PRIVATE "-Wl,-rpath,${PASCAL_DRIVER_DIR}")
set_target_properties(parity PROPERTIES BUILD_RPATH "$ORIGIN;${PASCAL_DRIVER_DIR}" INSTALL_RPATH "$ORIGIN;${PASCAL_DRIVER_DIR}")

add_executable(bench_qact tests/bench_qact.cu)
set_source_files_properties(tests/bench_qact.cu PROPERTIES LANGUAGE CUDA)
target_link_libraries(bench_qact PRIVATE pascal_sm61 CUDA::cudart)
target_link_options(bench_qact PRIVATE "-Wl,-rpath,${PASCAL_DRIVER_DIR}")
set_target_properties(bench_qact PROPERTIES BUILD_RPATH "$ORIGIN;${PASCAL_DRIVER_DIR}" INSTALL_RPATH "$ORIGIN;${PASCAL_DRIVER_DIR}")
