cmake_minimum_required(VERSION 3.22)

if(APPLE)
    project(ooo-engine LANGUAGES C CXX OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
else()
    project(ooo-engine LANGUAGES C CXX)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_MACOSX_RPATH ON)

option(OOO_ENABLE_CUDA "Enable CUDA compute RHI backend" OFF)
option(OOO_ENABLE_VULKAN "Enable direct Vulkan SDK link" OFF)
option(OOO_BUILD_TESTS "Build ooo-tests unit test suite" ON)

# Core C sources
set(OOO_C_SRCS
    src/core/uuid7.c
    src/core/blake3.c
    src/third_party/monocypher/monocypher.c
)

# Core C++ sources (matching Makefile)
file(GLOB OOO_ASSETS_SRCS  CONFIGURE_DEPENDS "src/assets/*.cpp")
file(GLOB OOO_AUDIO_SRCS   CONFIGURE_DEPENDS "src/audio/*.cpp")
file(GLOB OOO_UI_SRCS      CONFIGURE_DEPENDS "src/ui/*.cpp")
file(GLOB OOO_AI_SRCS      CONFIGURE_DEPENDS "src/ai/*.cpp")
file(GLOB OOO_NET_SRCS     CONFIGURE_DEPENDS "src/net/*.cpp")
file(GLOB OOO_PHYSICS_SRCS CONFIGURE_DEPENDS "src/physics/*.cpp")
file(GLOB OOO_ENGINE_SRCS  CONFIGURE_DEPENDS "src/engine/*.cpp")
file(GLOB OOO_RHI_SRCS     CONFIGURE_DEPENDS "src/rhi/*.cpp")
file(GLOB OOO_CUDA_SRCS    CONFIGURE_DEPENDS "src/rhi/cuda/*.cpp")

set(OOO_CPP_SRCS
    src/core/telemetry.cpp
    src/core/gc.cpp
    src/core/job_system.cpp
    src/core/core_runtime.cpp
    ${OOO_ASSETS_SRCS}
    ${OOO_AUDIO_SRCS}
    ${OOO_UI_SRCS}
    ${OOO_AI_SRCS}
    ${OOO_NET_SRCS}
    ${OOO_PHYSICS_SRCS}
    ${OOO_ENGINE_SRCS}
    ${OOO_RHI_SRCS}
    ${OOO_CUDA_SRCS}
    src/rhi/dx12/rhi_dx12.cpp
    src/rhi/vulkan/rhi_vulkan.cpp
    src/tools/ooo_uht.cpp
    src/tools/ooo_build.cpp
    src/tools/hot_reload.cpp
    src/tools/agent_api.cpp
    src/tools/mcp_server.cpp
)

set(OOO_OBJCXX_SRCS "")
set(OOO_PLATFORM_SRCS "")
if(APPLE)
    file(GLOB OOO_OBJCXX_SRCS CONFIGURE_DEPENDS "src/rhi/metal/*.mm" "src/engine/*.mm")
    set_source_files_properties(${OOO_OBJCXX_SRCS} PROPERTIES COMPILE_FLAGS "-fobjc-arc")
elseif(WIN32)
    set(OOO_PLATFORM_SRCS
        "src/rhi/dx12/window_win32.cpp"
    )
else()
    set(OOO_PLATFORM_SRCS
        "src/rhi/linux/window_linux.cpp"
    )
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)

file(GLOB_RECURSE OOO_ABI_UE_HDRS CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/include/ue/*.h"
    "${CMAKE_SOURCE_DIR}/include/ue/*.hpp"
)
set(OOO_ABI_INPUTS
    ${OOO_ABI_UE_HDRS}
    "${CMAKE_SOURCE_DIR}/include/ooo/rhi.h"
    "${CMAKE_SOURCE_DIR}/include/ooo/uuid7.h"
    "${CMAKE_SOURCE_DIR}/include/ooo/material_compiler.h"
    "${CMAKE_SOURCE_DIR}/src/tools/ooo_uht.cpp"
    "${CMAKE_SOURCE_DIR}/scripts/gen_engine_abi.py"
)
set(OOO_ABI_HEADER "${CMAKE_BINARY_DIR}/generated/ooo_engine_abi.h")
execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/gen_engine_abi.py"
            --root "${CMAKE_SOURCE_DIR}"
            --out "${OOO_ABI_HEADER}"
    RESULT_VARIABLE OOO_ABI_GEN_RC
)
if(NOT OOO_ABI_GEN_RC EQUAL 0)
    message(FATAL_ERROR "scripts/gen_engine_abi.py failed with exit code ${OOO_ABI_GEN_RC}")
endif()
add_custom_command(
    OUTPUT "${OOO_ABI_HEADER}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/gen_engine_abi.py"
            --root "${CMAKE_SOURCE_DIR}"
            --out "${OOO_ABI_HEADER}"
    DEPENDS ${OOO_ABI_INPUTS}
    COMMENT "Generate build-time engine ABI signature (ooo_engine_abi.h)"
)
add_custom_target(ooo_gen_engine_abi DEPENDS "${OOO_ABI_HEADER}")

add_library(ooo SHARED
    ${OOO_C_SRCS}
    ${OOO_CPP_SRCS}
    ${OOO_OBJCXX_SRCS}
    ${OOO_PLATFORM_SRCS}
)
add_dependencies(ooo ooo_gen_engine_abi)

target_include_directories(ooo PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/include/ue"
)
target_include_directories(ooo PRIVATE
    "${CMAKE_BINARY_DIR}/generated"
)

if(MSVC)
    target_compile_options(ooo PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:/W3>
        $<$<COMPILE_LANGUAGE:C,CXX>:/EHsc>
        $<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>
        $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:C,CXX>:/MP>
    )
    target_compile_definitions(ooo PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    set(OOO_DEF_FILE "${CMAKE_BINARY_DIR}/ooo.dir/$<CONFIG>/ooo_exports.def")
    target_link_options(ooo PRIVATE "/DEF:${OOO_DEF_FILE}")
    add_custom_command(TARGET ooo PRE_LINK
        COMMAND powershell -NoProfile -ExecutionPolicy Bypass -File "${CMAKE_SOURCE_DIR}/scripts/gen_win64_exports.ps1" -CmakeExe "${CMAKE_COMMAND}" -ObjDir "${CMAKE_BINARY_DIR}/ooo.dir/$<CONFIG>" -DefFile "${OOO_DEF_FILE}"
        COMMENT "Generate filtered Win64 DLL export table (<65,535 COFF limit)"
    )
else()
    target_compile_options(ooo PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:-O2>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:C,CXX>:-ffile-prefix-map=${CMAKE_SOURCE_DIR}=.>
        $<$<COMPILE_LANGUAGE:C,CXX>:-ffile-prefix-map=${CMAKE_BINARY_DIR}=build_cmake>
    )
endif()

# Platform libraries & GPU backends
if(APPLE)
    target_link_libraries(ooo PUBLIC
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
    execute_process(
        COMMAND xcrun -sdk macosx metal --version
        RESULT_VARIABLE OOO_METAL_CLI_RC
        OUTPUT_QUIET ERROR_QUIET
    )
    if(OOO_METAL_CLI_RC EQUAL 0)
        set(OOO_METAL_SRC "${CMAKE_SOURCE_DIR}/src/rhi/metal/shaders/ooo_metal.metal")
        set(OOO_METAL_COMMON "${CMAKE_SOURCE_DIR}/src/rhi/metal/shaders/ooo_metal_common.metal")
        set(OOO_METAL_AIR "${CMAKE_BINARY_DIR}/ooo_metal.air")
        set(OOO_METAL_LIB "${CMAKE_BINARY_DIR}/ooo_metal.metallib")
        add_custom_command(
            OUTPUT "${OOO_METAL_LIB}"
            COMMAND xcrun -sdk macosx metal -std=metal3.0 -O2 -ffast-math -I "${CMAKE_SOURCE_DIR}/src/rhi/metal/shaders" -c "${OOO_METAL_SRC}" -o "${OOO_METAL_AIR}"
            COMMAND xcrun -sdk macosx metallib "${OOO_METAL_AIR}" -o "${OOO_METAL_LIB}"
            COMMAND "${CMAKE_COMMAND}" -E remove -f "${OOO_METAL_AIR}"
            DEPENDS "${OOO_METAL_SRC}" "${OOO_METAL_COMMON}"
            COMMENT "Compile Metal 3 shader library (ooo_metal.metallib)"
        )
        add_custom_target(ooo_metal_lib ALL DEPENDS "${OOO_METAL_LIB}")
        add_dependencies(ooo ooo_metal_lib)
    endif()
elseif(WIN32)
    target_link_libraries(ooo PUBLIC
        d3d12
        dxgi
        d3dcompiler
        ws2_32
        winmm
        bcrypt
        psapi
        ole32
        mfplat
        mfreadwrite
        mfuuid
        windowscodecs
    )
    find_package(ZLIB QUIET)
    if(ZLIB_FOUND)
        target_link_libraries(ooo PUBLIC ZLIB::ZLIB)
    endif()
    find_package(SQLite3 QUIET)
    if(SQLite3_FOUND)
        if(TARGET SQLite3::SQLite3)
            target_link_libraries(ooo PUBLIC SQLite3::SQLite3)
        else()
            target_link_libraries(ooo PUBLIC SQLite::SQLite3)
        endif()
    endif()

    file(GLOB OOO_DXC_SDK_HINTS "$ENV{ProgramFiles\(x86\)}/Windows Kits/10/bin/*/x64")
    list(SORT OOO_DXC_SDK_HINTS ORDER DESCENDING)
    find_program(OOO_DXC_EXECUTABLE dxc HINTS ${OOO_DXC_SDK_HINTS})
    if(OOO_DXC_EXECUTABLE)
        set(OOO_HLSL "${CMAKE_SOURCE_DIR}/src/rhi/dx12/shaders/ooo_dx12.hlsl")
        add_custom_target(validate_hlsl_shaders
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E skin_and_morph_cs -WX -Fo "${CMAKE_BINARY_DIR}/skin_and_morph_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T vs_6_5 -E pbr_vs -WX -Fo "${CMAKE_BINARY_DIR}/pbr_vs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T ps_6_5 -E pbr_mrt_ps -WX -Fo "${CMAKE_BINARY_DIR}/pbr_mrt_ps.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T ps_6_5 -E pick_vel_mrt_ps -WX -Fo "${CMAKE_BINARY_DIR}/pick_vel_mrt_ps.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T vs_6_5 -E sky_atmosphere_vs -WX -Fo "${CMAKE_BINARY_DIR}/sky_vs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T ps_6_5 -E sky_atmosphere_mrt_ps -WX -Fo "${CMAKE_BINARY_DIR}/sky_mrt_ps.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T vs_6_5 -E shadow_vs -WX -Fo "${CMAKE_BINARY_DIR}/shadow_vs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E visbuf_clear_cs -WX -Fo "${CMAKE_BINARY_DIR}/visbuf_clear_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E visbuf_sw_raster_cs -WX -Fo "${CMAKE_BINARY_DIR}/visbuf_sw_raster_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E visbuf_classify_cs -WX -Fo "${CMAKE_BINARY_DIR}/visbuf_classify_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E visbuf_shade_cs -WX -Fo "${CMAKE_BINARY_DIR}/visbuf_shade_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E sparse_sdf_gi_cs -WX -Fo "${CMAKE_BINARY_DIR}/sparse_sdf_gi_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E sparse_gi_atrous_cs -WX -Fo "${CMAKE_BINARY_DIR}/sparse_gi_atrous_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E cloth_predict_cs -WX -Fo "${CMAKE_BINARY_DIR}/cloth_predict_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E cloth_solve_cs -WX -Fo "${CMAKE_BINARY_DIR}/cloth_solve_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E cloth_apply_cs -WX -Fo "${CMAKE_BINARY_DIR}/cloth_apply_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E hair_sim_cs -WX -Fo "${CMAKE_BINARY_DIR}/hair_sim_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E fluid3d_advect_cs -WX -Fo "${CMAKE_BINARY_DIR}/fluid3d_advect_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E ocean_fft_pass_cs -WX -Fo "${CMAKE_BINARY_DIR}/ocean_fft_pass_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E indirect_cull_cs -WX -Fo "${CMAKE_BINARY_DIR}/indirect_cull_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T ps_6_5 -E bloom_down_ps -WX -Fo "${CMAKE_BINARY_DIR}/bloom_down_ps.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T ps_6_5 -E bloom_up_ps -WX -Fo "${CMAKE_BINARY_DIR}/bloom_up_ps.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E rt_refl_ao_cs -WX -Fo "${CMAKE_BINARY_DIR}/rt_refl_ao_cs.dxil" "${OOO_HLSL}"
            COMMAND ${OOO_DXC_EXECUTABLE} -T cs_6_5 -E rt_refl_ao_denoise_cs -WX -Fo "${CMAKE_BINARY_DIR}/rt_refl_ao_denoise_cs.dxil" "${OOO_HLSL}"
            COMMENT "Validate DX12 HLSL SM 6.5 shaders via dxc (-WX)"
        )
    endif()
else()
    find_package(Threads REQUIRED)
    target_link_libraries(ooo PUBLIC
        Threads::Threads
        ${CMAKE_DL_LIBS}
        sqlite3
        z
    )
endif()

if(OOO_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "86;89;90;100")
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    file(GLOB OOO_CUDA_KERNELS CONFIGURE_DEPENDS "src/rhi/cuda/kernels/*.cu")
    target_sources(ooo PRIVATE ${OOO_CUDA_KERNELS})
    target_compile_definitions(ooo PUBLIC OOO_ENABLE_CUDA=1)
    target_compile_options(ooo PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)
    if(MSVC)
        target_compile_options(ooo PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>
        )
    endif()
    target_link_libraries(ooo PUBLIC CUDA::cudart CUDA::cuda_driver)
endif()

if(OOO_ENABLE_VULKAN)
    find_package(Vulkan REQUIRED)
    target_compile_definitions(ooo PUBLIC OOO_ENABLE_VULKAN=1)
    target_link_libraries(ooo PUBLIC Vulkan::Vulkan)
endif()

# CLI executable (`ooo`)
add_executable(ooo-cli src/tools/ooo_cli.cpp)
set_target_properties(ooo-cli PROPERTIES OUTPUT_NAME "ooo")
if(APPLE)
    set_target_properties(ooo-cli PROPERTIES SKIP_BUILD_RPATH ON)
    target_link_options(ooo-cli PRIVATE "-Wl,-rpath,@executable_path")
elseif(UNIX)
    set_target_properties(ooo-cli PROPERTIES
        BUILD_RPATH "$ORIGIN"
        BUILD_RPATH_USE_ORIGIN ON
    )
endif()
if(MSVC)
    set_target_properties(ooo-cli PROPERTIES
        ARCHIVE_OUTPUT_NAME "ooo-cli"
    )
    target_link_options(ooo-cli PRIVATE "/IMPLIB:${CMAKE_CURRENT_BINARY_DIR}/ooo-cli.lib")
endif()
target_link_libraries(ooo-cli PRIVATE ooo)
if(MSVC)
    target_compile_options(ooo-cli PRIVATE /MP /EHsc /utf-8)
else()
    target_compile_options(ooo-cli PRIVATE
        -O2 -Wall -Wextra -Wno-unused-parameter
        "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=."
        "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build_cmake"
    )
endif()

# Unit test suite (`ooo-tests`)
if(OOO_BUILD_TESTS)
    file(GLOB OOO_TEST_SRCS CONFIGURE_DEPENDS "tests/*.cpp")
    add_executable(ooo-tests ${OOO_TEST_SRCS})
    if(APPLE)
        set_target_properties(ooo-tests PROPERTIES SKIP_BUILD_RPATH ON)
        target_link_options(ooo-tests PRIVATE "-Wl,-rpath,@executable_path")
    elseif(UNIX)
        set_target_properties(ooo-tests PROPERTIES
            BUILD_RPATH "$ORIGIN"
            BUILD_RPATH_USE_ORIGIN ON
        )
    endif()
    target_link_libraries(ooo-tests PRIVATE ooo)
    if(MSVC)
        target_compile_options(ooo-tests PRIVATE /MP /EHsc /bigobj /utf-8)
    else()
        target_compile_options(ooo-tests PRIVATE
            -O2 -Wall -Wextra -Wno-unused-parameter
            "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=."
            "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build_cmake"
        )
    endif()

    enable_testing()
    add_test(NAME ooo_unit_tests COMMAND ooo-tests)
endif()

# Optional DirectX 12 Agility SDK bundling (provides D3D12Core.dll + d3d12SDKLayers.dll for live Debug/GBV validation)
if(WIN32)
    if(NOT D3D12_LIB AND CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION)
        set(_winsdk_um_x64 "$ENV{ProgramFiles\(x86\)}/Windows Kits/10/Lib/${CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION}/um/x64")
        if(EXISTS "${_winsdk_um_x64}/d3d12.lib")
            set(D3D12_LIB "${_winsdk_um_x64}/d3d12.lib" CACHE FILEPATH "Windows SDK d3d12.lib" FORCE)
        endif()
    endif()
    find_package(directx12-agility CONFIG QUIET)
    if(TARGET Microsoft::DirectX12-Agility)
        set(OOO_AGILITY_SDK_VERSION 621)
        target_compile_definitions(ooo-cli PRIVATE OOO_D3D12_AGILITY_SDK_VERSION=${OOO_AGILITY_SDK_VERSION})
        add_custom_command(TARGET ooo-cli POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ooo-cli>/D3D12"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_PROPERTY:Microsoft::DirectX12-Core,IMPORTED_LOCATION_RELEASE>" "$<TARGET_FILE_DIR:ooo-cli>/D3D12/D3D12Core.dll"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_PROPERTY:Microsoft::DirectX12-Layers,IMPORTED_LOCATION_DEBUG>" "$<TARGET_FILE_DIR:ooo-cli>/D3D12/d3d12SDKLayers.dll"
            COMMAND_EXPAND_LISTS
        )
        if(TARGET ooo-tests)
            target_compile_definitions(ooo-tests PRIVATE OOO_D3D12_AGILITY_SDK_VERSION=${OOO_AGILITY_SDK_VERSION})
            add_custom_command(TARGET ooo-tests POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ooo-tests>/D3D12"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_PROPERTY:Microsoft::DirectX12-Core,IMPORTED_LOCATION_RELEASE>" "$<TARGET_FILE_DIR:ooo-tests>/D3D12/D3D12Core.dll"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_PROPERTY:Microsoft::DirectX12-Layers,IMPORTED_LOCATION_DEBUG>" "$<TARGET_FILE_DIR:ooo-tests>/D3D12/d3d12SDKLayers.dll"
                COMMAND_EXPAND_LISTS
            )
        endif()
        message(STATUS "DirectX 12 Agility SDK enabled (SDKVersion=${OOO_AGILITY_SDK_VERSION}, D3D12Core + d3d12SDKLayers bundled)")
    endif()
endif()
