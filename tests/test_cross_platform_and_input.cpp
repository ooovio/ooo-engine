#include "test_framework.h"
#include "ooovio/engine_paths.h"
#include "ooovio/builder.h"
#include "ooovio/rhi.h"
#include "ooovio/bvh.h"
#include "ooovio/window.h"
#include "ooovio/vio_anim_ext.h"
#include "ooovio/audio.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Components/SkeletalMeshComponent.h"

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

OOOVIO_TEST(XPlat_MsvcAndClangBuildCommandFormatting) {
    using namespace ooovio;

    // 1. Native Windows MSVC cl.exe + link.exe
    FModuleCompileCommandSpec msvc_c;
    msvc_c.toolchain = EToolchainKind::MsvcWindows;
    msvc_c.api_macro = "ACTIONROGUELIKE_API=DLLEXPORT";
    msvc_c.standalone_gen_cpp = true;
    msvc_c.include_dirs = {"C:/ooovio/include", "C:/ooovio/include/ue"};
    msvc_c.src_path = "C:/proj/Source/ActionRoguelike/Foo.cpp";
    msvc_c.obj_path = "C:/proj/Obj/Foo.cpp.obj";
    std::string msvc_ccmd = FormatModuleCompileCommand(msvc_c);
    CHECK(msvc_ccmd.find("cl.exe") != std::string::npos);
    CHECK(msvc_ccmd.find("/nologo /c /O2 /std:c++20 /EHsc /MD /W3 /bigobj /utf-8") != std::string::npos);
    CHECK(msvc_ccmd.find("/DACTIONROGUELIKE_API=DLLEXPORT") != std::string::npos);
    CHECK(msvc_ccmd.find("/DOOOVIO_STANDALONE_GEN_CPP=1") != std::string::npos);
    CHECK(msvc_ccmd.find("/Fo\"C:/proj/Obj/Foo.cpp.obj\"") != std::string::npos);

    FModuleLinkCommandSpec msvc_l;
    msvc_l.toolchain = EToolchainKind::MsvcWindows;
    msvc_l.module_name = "ActionRoguelike";
    msvc_l.obj_paths = {"C:/proj/Obj/Foo.cpp.obj"};
    msvc_l.engine_lib_dir = "C:/ooovio/build";
    msvc_l.out_lib_path = "C:/proj/Binaries/ActionRoguelike.dll";
    std::string msvc_lcmd = FormatModuleLinkCommand(msvc_l);
    CHECK(msvc_lcmd.find("link.exe") != std::string::npos);
    CHECK(msvc_lcmd.find("/nologo /DLL /OUT:\"C:/proj/Binaries/ActionRoguelike.dll\"") != std::string::npos);
    CHECK(msvc_lcmd.find("ooo.lib") != std::string::npos);

    // 2. Windows clang-cl + lld-link
    FModuleCompileCommandSpec ccl = msvc_c;
    ccl.toolchain = EToolchainKind::ClangClWindows;
    std::string ccl_cmd = FormatModuleCompileCommand(ccl);
    CHECK(ccl_cmd.find("clang-cl.exe") != std::string::npos);
    CHECK(ccl_cmd.find("/std:c++20") != std::string::npos);

    FModuleLinkCommandSpec lld = msvc_l;
    lld.toolchain = EToolchainKind::ClangClWindows;
    std::string lld_cmd = FormatModuleLinkCommand(lld);
    CHECK(lld_cmd.find("lld-link.exe") != std::string::npos);
    CHECK(lld_cmd.find("/DLL") != std::string::npos);

    // 3. macOS Clang + -dynamiclib
    FModuleCompileCommandSpec mac_c;
    mac_c.toolchain = EToolchainKind::ClangMacOS;
    mac_c.compiler_path = "/usr/bin/clang++";
    mac_c.sdk_path = "/SDKs/MacOSX.sdk";
    mac_c.api_macro = "SAMPLEGAME_API=DLLEXPORT";
    mac_c.include_dirs = {"/engine/include"};
    mac_c.src_path = "/proj/Bar.cpp";
    mac_c.obj_path = "/proj/Bar.cpp.o";
    std::string mac_ccmd = FormatModuleCompileCommand(mac_c);
    CHECK(mac_ccmd.find("-std=c++20") != std::string::npos);
    CHECK(mac_ccmd.find("-isysroot") != std::string::npos);

    FModuleLinkCommandSpec mac_l;
    mac_l.toolchain = EToolchainKind::ClangMacOS;
    mac_l.module_name = "SampleGame";
    mac_l.obj_paths = {"/proj/Bar.cpp.o"};
    mac_l.engine_lib_dir = "/engine/build";
    mac_l.out_lib_path = "/proj/libSampleGame.dylib";
    std::string mac_lcmd = FormatModuleLinkCommand(mac_l);
    CHECK(mac_lcmd.find("-dynamiclib") != std::string::npos);
    CHECK(mac_lcmd.find("-looo") != std::string::npos);

    // 4. Linux Clang + -shared
    FModuleLinkCommandSpec lin_l = mac_l;
    lin_l.toolchain = EToolchainKind::ClangLinux;
    lin_l.out_lib_path = "/proj/libSampleGame.so";
    std::string lin_lcmd = FormatModuleLinkCommand(lin_l);
    CHECK(lin_lcmd.find("-shared") != std::string::npos);
    CHECK(lin_lcmd.find("-looo") != std::string::npos);
}

OOOVIO_TEST(XPlat_GamepadInputToCharacterMovement) {
    using namespace ooovio;

    auto world = std::make_unique<UWorld>();
    auto* pc = world->SpawnActor<APlayerController>();
    auto* chr = world->SpawnActor<ACharacter>(FVector(0.0, 0.0, 100.0), FRotator::ZeroRotator);
    pc->Possess(chr);

    GamepadPrevState prev{};

    // 1. Deadzone suppression: tiny stick drift (< 0.15) produces zero key presses and zero mouse delta
    GamepadInputState drift{};
    drift.left_x = 0.08f;
    drift.left_y = 0.10f;
    drift.right_x = -0.05f;
    drift.right_y = 0.09f;
    ApplyGamepadStateToPlayerController(pc, drift, prev, 0.15f);
    CHECK(!pc->IsInputKeyDown(EKeys::W));
    CHECK(!pc->IsInputKeyDown(EKeys::D));
    CHECK_NEAR(pc->MouseDeltaX, 0.0f, 1e-5f);
    CHECK_NEAR(pc->MouseDeltaY, 0.0f, 1e-5f);

    // 2. Active left stick forward + right stick look + jump + right trigger fire
    GamepadInputState active{};
    active.left_y = 0.9f;
    active.right_x = 0.5f;
    active.face_bottom = true;
    active.right_trigger = 0.85f;
    ApplyGamepadStateToPlayerController(pc, active, prev, 0.15f);

    CHECK(pc->IsInputKeyDown(EKeys::W));
    CHECK(pc->IsInputKeyDown(EKeys::Gamepad_FaceButton_Bottom));
    CHECK(pc->IsInputKeyDown(EKeys::SpaceBar));
    CHECK(pc->IsInputKeyDown(EKeys::Gamepad_RightTrigger));
    CHECK(pc->IsInputKeyDown(EKeys::LeftMouseButton));
    CHECK(pc->MouseDeltaX > 1.0f);

    // Drive character movement directly from gamepad W key press and verify forward displacement
    const FVector p0 = chr->GetActorLocation();
    for (int i = 0; i < 15; ++i) {
        if (pc->IsInputKeyDown(EKeys::W)) {
            chr->AddMovementInput(FVector::ForwardVector, 1.0f);
        }
        world->Tick(1.0f / 60.0f);
    }
    CHECK(chr->GetActorLocation().X > p0.X + 5.0);

    // 3. Releasing gamepad cleanly releases all gamepad-driven keys
    GamepadInputState neutral{};
    ApplyGamepadStateToPlayerController(pc, neutral, prev, 0.15f);
    CHECK(!pc->IsInputKeyDown(EKeys::W));
    CHECK(!pc->IsInputKeyDown(EKeys::SpaceBar));
    CHECK(!pc->IsInputKeyDown(EKeys::LeftMouseButton));
    CHECK(!pc->IsInputKeyDown(EKeys::Gamepad_RightTrigger));
}

OOOVIO_TEST(XPlat_AnimNotifySpatialAudio3D) {
    using namespace ooovio;

    auto& audio = AudioEngine::Get();
    audio.StopAll();
    audio.SetMasterVolume(1.0f);
    audio.SetListenerTransform(FVector::ZeroVector, FVector::RightVector);

    auto world = std::make_unique<UWorld>();
    auto* actor = world->SpawnActor<AActor>(FVector(300.0, 200.0, 0.0), FRotator::ZeroRotator);
    auto* skc = NewObject<USkeletalMeshComponent>(actor);
    actor->SetRootComponent(skc);
    skc->SetWorldLocation(FVector(300.0, 200.0, 0.0));
    skc->RegisterComponent();

    TArray<FAnimNotifyEvent> notifies;
    TArray<FAnimNotifyStateEvent> notify_states;
    FAnimNotifyEvent footstep;
    footstep.NotifyName = FName("Footstep_Left");
    footstep.TriggerTime = 0.25f;
    // Note: no lambda callback required — named audio notifies automatically trigger 3D spatial sound!
    notifies.Add(footstep);

    const size_t before_voices = audio.ActiveVoiceCount();
    DispatchAnimNotifies(notifies, notify_states, 0.20f, 0.30f, 1.0f, false, skc);
    CHECK(audio.ActiveVoiceCount() > before_voices);

    std::vector<float> stereo(512 * 2, 0.0f);
    audio.MixBlock(stereo.data(), 512, FVector::ZeroVector, FVector::RightVector);
    double energy_l = 0.0, energy_r = 0.0;
    for (size_t i = 0; i < 512; ++i) {
        energy_l += static_cast<double>(stereo[i * 2]) * stereo[i * 2];
        energy_r += static_cast<double>(stereo[i * 2 + 1]) * stereo[i * 2 + 1];
    }
    CHECK(energy_l + energy_r > 1e-4);
    // Sound is to the right (+Y = 200 cm, listener right = +Y), so right channel should be louder than left
    CHECK(energy_r > energy_l);

    audio.StopAll();
}

OOOVIO_TEST(XPlat_HlslDx12CudaCbufferAndWinLinuxPortabilityAudit) {
    using namespace ooovio;

    // 1. Exact GPU & BVH POD ABI sizes across Metal 3, DX12 HLSL & CUDA
    CHECK_EQ(sizeof(GpuVertex), 32u);
    CHECK_EQ(sizeof(GpuSkinVertex), 64u);
    CHECK_EQ(sizeof(GpuDrawUniforms), 128u);
    CHECK_EQ(sizeof(GpuPointShadowInfo), 144u);
    CHECK_EQ(sizeof(GpuCustomMaterialParams), 512u);
    CHECK_EQ(sizeof(GpuMpcUniforms), 1024u);
    CHECK_EQ(sizeof(GpuFrameConstants), 2240u);
    CHECK_EQ(sizeof(BVHNode), 32u);

    auto readAll = [](const std::string& rel) -> std::string {
        std::string full = ooovio::ResolveEngineFilePath(rel);
        std::ifstream ifs(full);
        if (!ifs.is_open()) return {};
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return oss.str();
    };

    // 2. DX12 HLSL structural parity & shader entry points
    const std::string hlsl = readAll("src/rhi/dx12/shaders/ooovio_dx12.hlsl");
    CHECK(!hlsl.empty());
    CHECK(hlsl.find("struct GpuVertex") != std::string::npos);
    CHECK(hlsl.find("struct GpuSkinVertex") != std::string::npos);
    CHECK(hlsl.find("struct GpuFrameConstants") != std::string::npos);
    CHECK(hlsl.find("float4        gi_sh[4];") != std::string::npos);
    CHECK(hlsl.find("struct GpuDrawUniforms") != std::string::npos);
    CHECK(hlsl.find("cbuffer MpcConstants") != std::string::npos);
    CHECK(hlsl.find("skin_and_morph_cs") != std::string::npos);
    CHECK(hlsl.find("pbr_vs") != std::string::npos);
    CHECK(hlsl.find("pbr_ps") != std::string::npos);

    // 3. CUDA compute kernel structural parity
    const std::string cuda_meshlet = readAll("src/rhi/cuda/kernels/meshlet_cull.cu");
    const std::string cuda_skin = readAll("src/rhi/cuda/kernels/skinning_morph.cu");
    const std::string cuda_bvh = readAll("src/rhi/cuda/kernels/bvh_query.cu");
    CHECK(cuda_meshlet.find("cull_meshlets_kernel") != std::string::npos);
    CHECK(cuda_meshlet.find("clustered_light_cull_cuda_kernel") != std::string::npos);
    CHECK(cuda_meshlet.find("particle_sim_cuda_kernel") != std::string::npos);
    CHECK(cuda_skin.find("skin_and_morph_cuda_kernel") != std::string::npos);
    CHECK(cuda_bvh.find("bvh_raycast_batch_kernel") != std::string::npos);

    // 4. Windows MSVC & Linux portability audit on core runtime files
    const std::string uuid7_src = readAll("src/core/uuid7.c");
    CHECK(uuid7_src.find("#elif defined(_WIN32)") != std::string::npos);
    CHECK(uuid7_src.find("BCryptGenRandom") != std::string::npos);
    CHECK(uuid7_src.find("GetSystemTimeAsFileTime") != std::string::npos);
    CHECK(uuid7_src.find("SRWLOCK") != std::string::npos);

    const std::string telemetry_src = readAll("src/core/telemetry.cpp");
    CHECK(telemetry_src.find("clock_gettime") == std::string::npos);

    const std::string core_rt_src = readAll("src/core/core_runtime.cpp");
    CHECK(core_rt_src.find("clock_gettime") == std::string::npos);

    // 5. Cross-platform build & CI packaging verification
    const std::string cmake_src = readAll("CMakeLists.txt");
    CHECK(cmake_src.find("window_win32.cpp") != std::string::npos);
    CHECK(cmake_src.find("validate_hlsl_shaders") != std::string::npos);
    CHECK(cmake_src.find("bcrypt") != std::string::npos);

    const std::string dockerfile = readAll("Dockerfile.linux");
    CHECK(dockerfile.find("FROM ubuntu:24.04") != std::string::npos);
    CHECK(dockerfile.find("ooo-tests") != std::string::npos);
    // Verify phased `namespace ooo = ooovio;` alias (Issue #22)
    ooo::Uuid7 alias_id = ooo::Uuid7::New();
    CHECK(alias_id.IsValid());

    const std::string ci_yml = readAll(".github/workflows/ci.yml");
    CHECK(ci_yml.find("macos-15") != std::string::npos);
    CHECK(ci_yml.find("ubuntu-24.04") != std::string::npos);
    CHECK(ci_yml.find("windows-2022") != std::string::npos);
    CHECK(ci_yml.find("validate_hlsl_shaders") != std::string::npos);
}
