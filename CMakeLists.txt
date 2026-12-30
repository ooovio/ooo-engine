cmake_minimum_required(VERSION 3.22)

if(APPLE)
    project(ooovio-engine LANGUAGES C CXX OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
else()
    project(ooovio-engine LANGUAGES C CXX)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(OOOVIO_ENABLE_CUDA "Enable CUDA compute RHI backend" OFF)
option(OOOVIO_ENABLE_VULKAN "Enable direct Vulkan SDK link" OFF)
option(OOOVIO_BUILD_TESTS "Build ooovio-tests unit test suite" ON)

# Core C sources
set(OOOVIO_C_SRCS
    src/core/uuid7.c
    src/core/blake3.c
)

# Core C++ sources (matching Makefile)
file(GLOB OOOVIO_ASSETS_SRCS  CONFIGURE_DEPENDS "src/assets/*.cpp")
file(GLOB OOOVIO_AUDIO_SRCS   CONFIGURE_DEPENDS "src/audio/*.cpp")
file(GLOB OOOVIO_UI_SRCS      CONFIGURE_DEPENDS "src/ui/*.cpp")
file(GLOB OOOVIO_AI_SRCS      CONFIGURE_DEPENDS "src/ai/*.cpp")
file(GLOB OOOVIO_NET_SRCS     CONFIGURE_DEPENDS "src/net/*.cpp")
file(GLOB OOOVIO_PHYSICS_SRCS CONFIGURE_DEPENDS "src/physics/*.cpp")
file(GLOB OOOVIO_ENGINE_SRCS  CONFIGURE_DEPENDS "src/engine/*.cpp")
file(GLOB OOOVIO_RHI_SRCS     CONFIGURE_DEPENDS "src/rhi/*.cpp")
file(GLOB OOOVIO_CUDA_SRCS    CONFIGURE_DEPENDS "src/rhi/cuda/*.cpp")

set(OOOVIO_CPP_SRCS
    src/core/telemetry.cpp
    src/core/gc.cpp
    src/core/job_system.cpp
    src/core/core_runtime.cpp
    ${OOOVIO_ASSETS_SRCS}
    ${OOOVIO_AUDIO_SRCS}
    ${OOOVIO_UI_SRCS}
    ${OOOVIO_AI_SRCS}
    ${OOOVIO_NET_SRCS}
    ${OOOVIO_PHYSICS_SRCS}
    ${OOOVIO_ENGINE_SRCS}
    ${OOOVIO_RHI_SRCS}
    ${OOOVIO_CUDA_SRCS}
    src/rhi/dx12/rhi_dx12.cpp
    src/rhi/vulkan/rhi_vulkan.cpp
    src/tools/ooovio_uht.cpp
    src/tools/ooovio_build.cpp
    src/tools/hot_reload.cpp
    src/tools/agent_api.cpp
    src/tools/mcp_server.cpp
)

set(OOOVIO_OBJCXX_SRCS "")
set(OOOVIO_PLATFORM_SRCS "")
if(APPLE)
    file(GLOB OOOVIO_OBJCXX_SRCS CONFIGURE_DEPENDS "src/rhi/metal/*.mm" "src/engine/*.mm")
    set_source_files_properties(${OOOVIO_OBJCXX_SRCS} PROPERTIES COMPILE_FLAGS "-fobjc-arc")
elseif(WIN32)
    set(OOOVIO_PLATFORM_SRCS "src/rhi/dx12/window_win32.cpp")
endif()

add_library(ooovio SHARED
    ${OOOVIO_C_SRCS}
    ${OOOVIO_CPP_SRCS}
    ${OOOVIO_OBJCXX_SRCS}
    ${OOOVIO_PLATFORM_SRCS}
)

target_include_directories(ooovio PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/include/ue"
)

target_compile_definitions(ooovio PUBLIC
    OOOVIO_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

if(MSVC)
    target_compile_options(ooovio PRIVATE /W3 /EHsc /bigobj /utf-8)
    target_compile_definitions(ooovio PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    set_target_properties(ooovio PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
else()
    target_compile_options(ooovio PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
endif()

# Platform libraries & GPU backends
if(APPLE)
    target_link_libraries(ooovio PUBLIC
        "-framework Metal"
        "-weak_framework MetalFX"
        "-weak_framework GameController"
        "-framework QuartzCore"
        "-framework Cocoa"
        "-framework CoreGraphics"
        "-framework ImageIO"
        "-framework Foundation"
        "-framework AudioToolbox"
        "-framework AVFoundation"
        "-framework CoreMedia"
        "-framework CoreVideo"
        sqlite3
        z
    )
elseif(WIN32)
    target_link_libraries(ooovio PUBLIC
        d3d12
        dxgi
        d3dcompiler
        ws2_32
        winmm
        bcrypt
        psapi
    )
    find_package(ZLIB QUIET)
    if(ZLIB_FOUND)
        target_link_libraries(ooovio PUBLIC ZLIB::ZLIB)
    endif()
    find_package(SQLite3 QUIET)
    if(SQLite3_FOUND)
        target_link_libraries(ooovio PUBLIC SQLite::SQLite3)
    endif()

    find_program(OOOVIO_DXC_EXECUTABLE dxc)
    if(OOOVIO_DXC_EXECUTABLE)
        set(OOOVIO_HLSL "${CMAKE_SOURCE_DIR}/src/rhi/dx12/shaders/ooovio_dx12.hlsl")
        add_custom_target(validate_hlsl_shaders
            COMMAND ${OOOVIO_DXC_EXECUTABLE} -T cs_6_5 -E skin_and_morph_cs -Fo "${CMAKE_BINARY_DIR}/skin_and_morph_cs.dxil" "${OOOVIO_HLSL}"
            COMMAND ${OOOVIO_DXC_EXECUTABLE} -T vs_6_5 -E pbr_vs -Fo "${CMAKE_BINARY_DIR}/pbr_vs.dxil" "${OOOVIO_HLSL}"
            COMMAND ${OOOVIO_DXC_EXECUTABLE} -T ps_6_5 -E pbr_mrt_ps -Fo "${CMAKE_BINARY_DIR}/pbr_mrt_ps.dxil" "${OOOVIO_HLSL}"
            COMMAND ${OOOVIO_DXC_EXECUTABLE} -T vs_6_5 -E sky_atmosphere_vs -Fo "${CMAKE_BINARY_DIR}/sky_vs.dxil" "${OOOVIO_HLSL}"
            COMMAND ${OOOVIO_DXC_EXECUTABLE} -T ps_6_5 -E sky_atmosphere_mrt_ps -Fo "${CMAKE_BINARY_DIR}/sky_mrt_ps.dxil" "${OOOVIO_HLSL}"
            COMMAND ${OOOVIO_DXC_EXECUTABLE} -T vs_6_5 -E shadow_vs -Fo "${CMAKE_BINARY_DIR}/shadow_vs.dxil" "${OOOVIO_HLSL}"
            COMMENT "Validate DX12 HLSL SM 6.5 shaders via dxc"
        )
    endif()
else()
    find_package(Threads REQUIRED)
    target_link_libraries(ooovio PUBLIC
        Threads::Threads
        ${CMAKE_DL_LIBS}
        sqlite3
        z
    )
endif()

if(OOOVIO_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(ooovio PUBLIC OOOVIO_ENABLE_CUDA=1)
    target_link_libraries(ooovio PUBLIC CUDA::cudart CUDA::cuda_driver)
endif()

if(OOOVIO_ENABLE_VULKAN)
    find_package(Vulkan REQUIRED)
    target_compile_definitions(ooovio PUBLIC OOOVIO_ENABLE_VULKAN=1)
    target_link_libraries(ooovio PUBLIC Vulkan::Vulkan)
endif()

# CLI executable (`ooovio`)
add_executable(ooovio-cli src/tools/ooovio_cli.cpp)
set_target_properties(ooovio-cli PROPERTIES
    OUTPUT_NAME "ooovio"
    BUILD_RPATH "$ORIGIN;${CMAKE_BINARY_DIR}"
)
if(APPLE)
    set_target_properties(ooovio-cli PROPERTIES
        BUILD_RPATH "@executable_path;${CMAKE_BINARY_DIR}"
    )
endif()
target_link_libraries(ooovio-cli PRIVATE ooovio)
if(NOT MSVC)
    target_compile_options(ooovio-cli PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
endif()

# Unit test suite (`ooovio-tests`)
if(OOOVIO_BUILD_TESTS)
    file(GLOB OOOVIO_TEST_SRCS CONFIGURE_DEPENDS "tests/*.cpp")
    add_executable(ooovio-tests ${OOOVIO_TEST_SRCS})
    if(APPLE)
        set_target_properties(ooovio-tests PROPERTIES
            BUILD_RPATH "@executable_path;${CMAKE_BINARY_DIR}"
        )
    else()
        set_target_properties(ooovio-tests PROPERTIES
            BUILD_RPATH "$ORIGIN;${CMAKE_BINARY_DIR}"
        )
    endif()
    target_link_libraries(ooovio-tests PRIVATE ooovio)
    if(NOT MSVC)
        target_compile_options(ooovio-tests PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    endif()

    enable_testing()
    add_test(NAME ooovio_unit_tests COMMAND ooovio-tests)
endif()
