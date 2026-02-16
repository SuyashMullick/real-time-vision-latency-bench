cmake_minimum_required(VERSION 3.20)
project(latency_bench VERSION 1.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_compile_options(-Wall -Wextra -O3 -pthread)

option(USE_GPU "Build with ONNX Runtime GPU support" OFF)
find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

include_directories(third_party)
include_directories(src)

set(SOURCES
    src/main.cpp
    src/pipeline/pipeline.cpp
    src/pipeline/stages/capture.cpp
    src/pipeline/stages/preprocess.cpp
    src/pipeline/stages/tracker_sort.cpp
    src/pipeline/stages/command_out.cpp
    src/pipeline/messaging/spsc_ring.cpp
    src/pipeline/timing/trace.cpp
    src/pipeline/timing/stats.cpp
)

if(USE_GPU)
    message(STATUS "Building with ONNX Runtime GPU Support")
    add_compile_definitions(USE_GPU_BACKEND)
    # ONNX Runtime headers
    include_directories(/opt/onnxruntime/include)
    link_directories(/opt/onnxruntime/lib)
    
    list(APPEND SOURCES src/pipeline/stages/inference_onnx_gpu.cpp)
    
    add_executable(latency_bench ${SOURCES})
    target_link_libraries(latency_bench
        PRIVATE
        ${OpenCV_LIBS}
        onnxruntime
        Threads::Threads
    )
else()
    message(STATUS "Building with OpenVINO CPU Support")
    find_package(OpenVINO REQUIRED)
    list(APPEND SOURCES src/pipeline/stages/inference_openvino.cpp)
    
    add_executable(latency_bench ${SOURCES})
    target_link_libraries(latency_bench
        PRIVATE
        ${OpenCV_LIBS}
        openvino::runtime
        Threads::Threads
    )
endif()

add_executable(check_pipeline src/test_main.cpp src/pipeline/stages/tracker_sort.cpp)
target_link_libraries(check_pipeline PRIVATE ${OpenCV_LIBS} Threads::Threads)

