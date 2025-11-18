cmake_minimum_required(VERSION 3.5)
project(GTS LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CUDA_STANDARD 11) 
set(CUDA_SEPARABLE_COMPILATION ON)

set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/bin)

# 包含 include/ 目录，以便找到 .cuh 头文件
include_directories(include)

# 显式创建原始的可执行文件
add_executable(GTS src/main.cu)

# 显式创建新的、带分析功能的可执行文件
add_executable(GTS_Profiled src/main_profiling.cu)

# 显式创建新的、带分析功能的可执行文件
add_executable(GTS_Profiled_v1 src/main_profiling_v1.cu)

# 为两个目标都应用编译选项
target_compile_options(GTS PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O2>)
target_compile_options(GTS_Profiled PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O2>)
target_compile_options(GTS_Profiled_v1 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O2>)