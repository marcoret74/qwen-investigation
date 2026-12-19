cmake_minimum_required(VERSION 3.20)
project(semantic_geometry VERSION 1.2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -flto -funroll-loops -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -fsanitize=address,undefined")

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Compiler: ${CMAKE_CXX_COMPILER}")

add_executable(semantic_cube_v1.2 src/semantic_cube_v1.2.cpp)
target_include_directories(semantic_cube_v1.2 PRIVATE include)

add_executable(semantic_cube_v1.3 src/semantic_cube_v1.3.cpp)
target_include_directories(semantic_cube_v1.3 PRIVATE include)

add_executable(semantic_cube_v1.4 src/semantic_cube_v1.4.cpp)
target_include_directories(semantic_cube_v1.4 PRIVATE include)

add_executable(semantic_gguf_v2.0 src/semantic_gguf_v2.0.cpp)
target_include_directories(semantic_gguf_v2.0 PRIVATE include)

include(GNUInstallDirs)
install(TARGETS semantic_cube_v1.2 semantic_cube_v1.3 semantic_cube_v1.4 semantic_gguf_v2.0 DESTINATION ${CMAKE_INSTALL_BINDIR})
