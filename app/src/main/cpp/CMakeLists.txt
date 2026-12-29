cmake_minimum_required(VERSION 3.22.1)
project(photomaniak_ml_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Offline vendored google/sentencepiece v0.2.1 (zero FetchContent / network calls).
set(SPM_ENABLE_SHARED OFF CACHE BOOL "" FORCE)
set(SPM_PROTOBUF_PROVIDER "internal" CACHE STRING "" FORCE)
set(SPM_ABSL_PROVIDER "internal" CACHE STRING "" FORCE)
set(SPM_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(SPM_ENABLE_TCMALLOC OFF CACHE BOOL "" FORCE)
set(SPM_ENABLE_NFKC_COMPILE OFF CACHE BOOL "" FORCE)

add_subdirectory(
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/sentencepiece
    ${CMAKE_CURRENT_BINARY_DIR}/sentencepiece
    EXCLUDE_FROM_ALL
)

add_library(sentencepiece_jni SHARED
    sentencepiece_jni.cpp
)

target_compile_features(sentencepiece_jni PRIVATE cxx_std_20)

target_include_directories(sentencepiece_jni PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/sentencepiece/src
)

target_link_libraries(sentencepiece_jni PRIVATE
    sentencepiece-static
    log
)

target_link_options(sentencepiece_jni PRIVATE
    "-Wl,-z,max-page-size=16384"
)
