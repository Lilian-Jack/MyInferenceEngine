cmake_minimum_required(VERSION 3.20)

project(MyInferenceEngine)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)


add_subdirectory(engine)
add_subdirectory(tools)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
add_subdirectory(bindings)

