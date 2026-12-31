#include "test_framework.h"
#include "ooovio/builder.h"
#include "ooovio/vio_online.h"
#include "ooovio/vio_control_rig.h"
#include "ooovio/vio_media.h"
#include "ooovio/vio_xr.h"
#include "ue/AbilitySystemComponent.h"
#include "ue/OnlineSubsystem.h"
#include "ue/ControlRig.h"
#include "ue/MediaPlayer.h"
#include "ue/MediaTexture.h"
#include "ue/HeadMountedDisplayFunctionLibrary.h"
#include "ue/Engine/World.h"

#include <cmath>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
static inline void* TestDlOpen(const char* path) { return reinterpret_cast<void*>(LoadLibraryA(path)); }
static inline void* TestDlSym(void* h, const char* sym) { return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(h), sym)); }
static inline void TestDlClose(void* h) { if (h) FreeLibrary(reinterpret_cast<HMODULE>(h)); }
#else
#include <dlfcn.h>
static inline void* TestDlOpen(const char* path) { return dlopen(path, RTLD_NOW | RTLD_GLOBAL); }
static inline void* TestDlSym(void* h, const char* sym) { return dlsym(h, sym); }
static inline void TestDlClose(void* h) { if (h) dlclose(h); }
#endif
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

OOOVIO_TEST(P3_OutOfTreeBuildLeavesSourceProjectUntouched) {
    using namespace ooovio;

    fs::path src_dir = fs::temp_directory_path() / ("ooovio_oot_src_" + Uuid7::New().ToString());
    fs::path out_dir = fs::temp_directory_path() / ("ooovio_oot_out_" + Uuid7::New().ToString());
    fs::create_directories(src_dir / "Source" / "OotMod");
    fs::path uproj = src_dir / "OotTest.uproject";

    {
        std::ofstream f(uproj);
        f << "{\n"
          << "  \"FileVersion\": 3,\n"
          << "  \"EngineAssociation\": \"5.9\",\n"
          << "  \"Modules\": [{\"Name\":\"OotMod\",\"Type\":\"Runtime\",\"LoadingPhase\":\"Default\"}]\n"
          << "}\n";
    }
    {
        std::ofstream f(src_dir / "Source" / "OotMod" / "OotMod.cpp");
        f << "#include \"Modules/ModuleManager.h\"\n"
          << "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, OotMod, \"OotMod\");\n";
    }

    BuildOptions bo;
    bo.uproject_path = uproj.string();
    bo.output_dir = out_dir.string();
    bo.clean = true;
    BuildResult br = BuildProject(bo);
    CHECK(br.ok);
    CHECK(fs::is_regular_file(br.output_dylib));
    // Verify ZERO build artifacts were created inside src_dir!
    CHECK(!fs::exists(src_dir / "Binaries"));
    CHECK(!fs::exists(src_dir / "Intermediate"));

    std::error_code ec;
    fs::remove_all(src_dir, ec);
    fs::remove_all(out_dir, ec);
}

OOOVIO_TEST(P3_ActionRoguelikeOutOfTreeCompiledDylibLoadsCleanly) {
    using namespace ooovio;

    const std::string ar_uproj = ooovio_test::ActionRoguelikeRoot() + "/ActionRoguelike.uproject";
    const std::string ar_out   = ooovio_test::TempFilePath("ar_ooovio_build");
#ifdef _WIN32
    const std::string ar_dylib = ar_out + "/Binaries/Ooovio/ActionRoguelike.dll";
#elif defined(__APPLE__)
    const std::string ar_dylib = ar_out + "/Binaries/Ooovio/libActionRoguelike.dylib";
#else
    const std::string ar_dylib = ar_out + "/Binaries/Ooovio/libActionRoguelike.so";
#endif
    std::error_code ec;
    if (!fs::is_regular_file(ar_uproj, ec)) OOOVIO_SKIP_TEST("optional sample project not present");

    void* h = nullptr;
    if (fs::is_regular_file(ar_dylib, ec)) {
        h = TestDlOpen(ar_dylib.c_str());
    }
    if (h == nullptr) {
        BuildOptions bo;
        bo.uproject_path = ar_uproj;
        bo.output_dir = ar_out;
        bo.clean = fs::is_regular_file(ar_dylib, ec);
        BuildResult br = BuildProject(bo);
        CHECK(br.ok);
        CHECK(fs::is_regular_file(ar_dylib, ec));
        h = TestDlOpen(ar_dylib.c_str());
    }
    CHECK(h != nullptr);
    CHECK(TestDlSym(h, "ooovio_create_primary_module") != nullptr);
}

OOOVIO_TEST(P3_OnlineSubsystemControlRigMediaXrAndGasExtensions) {
    using namespace ooovio;

    // 1. Online Subsystems (UUIDv7 sessions, identity, leaderboards, achievements)
    auto& online = FVioOnlineSubsystem::Get();
    online.Reset();
    Uuid7 user_id = online.Login("agent_01");
    CHECK(user_id.IsValid());

    FVioSessionSettings sset;
    sset.max_public_connections = 4;
    sset.map_name = "TestLevel";
    Uuid7 sess_id = online.CreateSession(user_id, sset);
    CHECK(sess_id.IsValid());
    auto found = online.FindSessions();
    CHECK(!found.empty());

    Uuid7 lb_id = online.CreateLeaderboard("HighScore");
    CHECK(lb_id.IsValid());
    CHECK(online.WriteLeaderboardScore(lb_id, user_id, 9500));
    auto entries = online.ReadLeaderboard(lb_id, 10);
    CHECK(!entries.empty());
    CHECK_EQ(entries[0].score, 9500);
    Uuid7 ach_id = Uuid7::New();
    CHECK(online.UnlockAchievement(user_id, ach_id, 100.0f));
    CHECK(online.IsAchievementUnlocked(user_id, ach_id));
    CHECK(online.DestroySession(sess_id));

    // 2. Control Rig VM (DAG + TwoBoneIK + AimConstraint + FABRIK + SpringInterpolate)
    auto* rig = NewObject<UVioControlRig>(nullptr, TEXT("TestRig"));
    TArray<FTransform> pose;
    pose.Add(FTransform(FQuat::Identity, FVector(0, 0, 0)));
    pose.Add(FTransform(FQuat::Identity, FVector(0, 0, 50)));
    pose.Add(FTransform(FQuat::Identity, FVector(0, 0, 100)));
    pose.Add(FTransform(FQuat::Identity, FVector(0, 0, 150)));

    Uuid7 n_mod = rig->AddModifyTransformNode(0, FTransform(FQuat::Identity, FVector(10, 0, 0)));
    Uuid7 n_ik  = rig->AddTwoBoneIKNode(0, 1, 2, FVector(45, 0, 75), FVector(0, 100, 50));
    Uuid7 n_aim = rig->AddAimConstraintNode(3, FVector::ForwardVector, FVector(200, 50, 150));
    CHECK(n_mod.IsValid() && n_ik.IsValid() && n_aim.IsValid());
    CHECK(rig->AddDependency(n_ik, n_mod));
    CHECK(rig->AddDependency(n_aim, n_ik));
    std::vector<Uuid7> exec_order;
    CHECK(rig->BuildExecutionOrder(exec_order));
    CHECK_EQ(exec_order.size(), static_cast<size_t>(3));
    rig->EvaluatePose(pose, 1.0f / 60.0f);
    CHECK((pose[2].GetTranslation() - FVector(45, 0, 75)).Size() < 15.0);

    // 3. Media Framework (UVioMediaPlayer + UVioMediaTexture)
    auto* player = NewObject<UVioMediaPlayer>(nullptr, TEXT("TestMediaPlayer"));
    auto* mtex   = NewObject<UVioMediaTexture>(nullptr, TEXT("TestMediaTex"));
    mtex->SetMediaPlayer(player);
    player->SetProceduralPattern(EVioProceduralVideoPattern::ColorBars);
    CHECK(player->OpenSource(TEXT("procedural://colorbars"), 64, 32, 30.0f, 2.0f));
    CHECK(player->Play());
    player->Tick(0.1f);
    CHECK(mtex->UpdateResourceFromPlayer());
    CHECK_EQ(mtex->SizeX, 64);
    CHECK_EQ(mtex->SizeY, 32);
    CHECK_EQ(mtex->RGBA8Pixels.size(), static_cast<size_t>(64 * 32 * 4));
    CHECK(player->Seek(1.0));
    CHECK_NEAR(player->GetTimeSeconds(), 1.0, 1e-3);

    // 4. XR / VR Runtime (6-DOF HMD, stereo IPD eyes, asymmetric frustum, controllers, haptics)
    auto& xr = FVioXRSystem::Get();
    CHECK(xr.Initialize(0.064f, 100.0f));
    FVioXRPose hpose{};
    hpose.position = FVector(0, 0, 170);
    hpose.orientation = FQuat::Identity;
    xr.UpdateHeadPose(hpose);
    FTransform left_eye = xr.GetEyeViewTransform(EVioXREye::Left);
    FTransform right_eye = xr.GetEyeViewTransform(EVioXREye::Right);
    CHECK_NEAR((right_eye.GetTranslation() - left_eye.GetTranslation()).Size(), 6.4, 0.2); // 0.064m = 6.4cm
    FVioXRMat4 proj_l = xr.GetStereoProjectionMatrix(EVioXREye::Left, 10.0f, 10000.0f);
    CHECK(std::fabs(proj_l.m[0]) > 0.1f);
    Uuid7 hap_id = xr.EnqueueHapticImpulse(EVioXRHand::Right, 0.8f, 160.0f, 0.15f);
    CHECK(hap_id.IsValid());
    xr.TickHaptics(0.20f);
    xr.Shutdown();

    // 5. GAS Extensions (UGameplayAbility lifecycle, cost/cooldown, WaitDelay, GameplayCue, AttributeSet hooks)
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("P3GasWorld"));
    auto* hero = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* asc = NewObject<UAbilitySystemComponent>(hero, TEXT("ASC"));
    asc->RegisterComponent();
    asc->InitAbilityActorInfo(hero, hero);

    struct FTestAttrSet : public UAttributeSet {
        float LastPreNew = 0.0f;
        bool PostExecCalled = false;
        void PreAttributeChange(const FName&, float& NewValue) override {
            if (NewValue < 0.0f) NewValue = 0.0f;
            LastPreNew = NewValue;
        }
        void PostGameplayEffectExecute(const FGameplayEffectModCallbackData&) override {
            PostExecCalled = true;
        }
    };
    auto* attr_set = NewObject<FTestAttrSet>(hero, TEXT("Attrs"));
    asc->AddAttributeSetSubobject(attr_set);
    asc->SetNumericAttributeBase(FName(TEXT("Mana")), 100.0f);

    auto* cost_ge = NewObject<UGameplayEffect>(hero, TEXT("GE_CostMana"));
    cost_ge->DurationPolicy = EGameplayEffectDurationType::Instant;
    cost_ge->Modifiers.Add({FName(TEXT("Mana")), EGameplayModOp::Additive, -25.0f});

    auto* cd_ge = NewObject<UGameplayEffect>(hero, TEXT("GE_Cooldown"));
    cd_ge->DurationPolicy = EGameplayEffectDurationType::HasDuration;
    cd_ge->DurationMagnitude = 1.5f;
    cd_ge->GrantedTags.AddTag(FGameplayTag::RequestGameplayTag(FName(TEXT("Cooldown.Fireball"))));

    auto* ab = NewObject<UGameplayAbility>(hero, TEXT("FireballAbility"));
    ab->AbilityTags.AddTag(FGameplayTag::RequestGameplayTag(FName(TEXT("Ability.Fireball"))));
    ab->CostGameplayEffect = cost_ge;
    ab->CooldownGameplayEffect = cd_ge;
    ab->OnActivatedCallback = [](UGameplayAbility* self,
                                 const FGameplayAbilitySpecHandle h,
                                 const FGameplayAbilityActorInfo* info) {
        self->CommitAbility(h, info, self->CurrentActivationInfo);
    };
    FGameplayAbilitySpecHandle spec_h = asc->GiveAbility(ab);
    CHECK(spec_h.IsValid());

    CHECK(asc->TryActivateAbility(spec_h));
    CHECK_NEAR(asc->GetNumericAttribute(FName(TEXT("Mana"))), 75.0f, 1e-3f);
    CHECK(attr_set->PostExecCalled);
    ab->EndAbility(spec_h, &asc->AbilityActorInfo, ab->CurrentActivationInfo);
    // Still on cooldown -> second activation fails until cooldown ticks down
    CHECK(!asc->TryActivateAbility(spec_h));
    asc->TickEffects(2.0f);
    CHECK(asc->TryActivateAbility(spec_h));

    // GameplayCueManager UUIDv7 handler dispatch
    bool cue_fired = false;
    Uuid7 cue_id = UGameplayCueManager::Get().RegisterCueHandler(
        FGameplayTag::RequestGameplayTag(FName(TEXT("GameplayCue.Explosion"))),
        [&](AActor*, const FGameplayTag&, EGameplayCueEvent, const FGameplayCueParameters&) { cue_fired = true; });
    CHECK(cue_id.IsValid());
    asc->ExecuteGameplayCue(FGameplayTag::RequestGameplayTag(FName(TEXT("GameplayCue.Explosion"))));
    CHECK(cue_fired);
    UGameplayCueManager::Get().UnregisterCueHandler(cue_id);

    // UAbilityTask_WaitDelay
    bool delay_done = false;
    auto* wait_task = UAbilityTask_WaitDelay::WaitDelay(ab, 0.25f);
    wait_task->OnFinish = [&]() { delay_done = true; };
    wait_task->ReadyForActivation();
    wait_task->TickTask(0.10f);
    CHECK(!delay_done);
    wait_task->TickTask(0.20f);
    CHECK(delay_done);
}

OOOVIO_TEST(P3_AbiSignatureAutoOutOfTreeRebuildAndAppBundlePackage) {
    using namespace ooovio;

    // 1. Deterministic 64-hex BLAKE3 engine ABI signature
    std::string sig1 = ComputeEngineAbiSignature();
    std::string sig2 = ComputeEngineAbiSignature();
    CHECK_EQ(sig1.size(), static_cast<size_t>(64));
    CHECK_EQ(sig1, sig2);

    // 2. Build out-of-tree and verify embedded ooovio_module_abi_signature() symbol + .abi sidecar
    fs::path src_dir = fs::temp_directory_path() / ("ooovio_abi_src_" + Uuid7::New().ToString());
    fs::path out_dir = fs::temp_directory_path() / ("ooovio_abi_out_" + Uuid7::New().ToString());
    fs::path pkg_dir = fs::temp_directory_path() / ("ooovio_pkg_out_" + Uuid7::New().ToString());
    fs::create_directories(src_dir / "Source" / "AbiMod");
    fs::create_directories(src_dir / "Content");
    fs::path uproj = src_dir / "AbiSample.uproject";
    {
        std::ofstream f(uproj);
        f << "{\n  \"FileVersion\": 3,\n  \"EngineAssociation\": \"5.9\",\n"
          << "  \"Modules\": [{\"Name\":\"AbiMod\",\"Type\":\"Runtime\",\"LoadingPhase\":\"Default\"}]\n}\n";
    }
    {
        std::ofstream f(src_dir / "Source" / "AbiMod" / "AbiMod.cpp");
        f << "#include \"Modules/ModuleManager.h\"\n"
          << "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, AbiMod, \"AbiMod\");\n";
    }
    {
        std::ofstream f(src_dir / "Content" / "dummy.txt");
        f << "ooovio-package-payload";
    }

    BuildOptions bo;
    bo.uproject_path = uproj.string();
    bo.output_dir = out_dir.string();
    bo.clean = true;
    BuildResult br = BuildProject(bo);
    CHECK(br.ok);
    CHECK(fs::is_regular_file(br.output_dylib));
    CHECK(fs::is_regular_file(br.output_dylib + ".abi"));

    void* h = TestDlOpen(br.output_dylib.c_str());
    CHECK(h != nullptr);
    using AbiFn = const char* (*)();
    auto fn = reinterpret_cast<AbiFn>(TestDlSym(h, "ooovio_module_abi_signature"));
    CHECK(fn != nullptr);
    if (fn) {
        CHECK_EQ(std::string(fn()), sig1);
    }
    TestDlClose(h);

    // 3. Corrupt sidecar .abi in explicit dir -> ResolveOrBuildProjectModules auto-rebuilds out-of-tree into cache
    {
        std::ofstream sf(br.output_dylib + ".abi", std::ios::trunc);
        sf << "0000000000000000000000000000000000000000000000000000000000000000\n";
    }
    std::string rerr;
    bool rebuilt = false;
    std::string resolved = ResolveOrBuildProjectModules(uproj.string(), (out_dir / "Binaries" / "Ooovio").string(), &rerr, &rebuilt);
    CHECK(rerr.empty());
    CHECK(rebuilt);
    CHECK(!resolved.empty());
#ifdef _WIN32
    const char* abi_lib_name = "AbiMod.dll";
#elif defined(__APPLE__)
    const char* abi_lib_name = "libAbiMod.dylib";
#else
    const char* abi_lib_name = "libAbiMod.so";
#endif
    CHECK(fs::is_regular_file(fs::path(resolved) / abi_lib_name));
    CHECK(!fs::exists(src_dir / "Binaries")); // source project remains untouched!

    // Second call hits cache with rebuilt == false!
    bool rebuilt2 = true;
    std::string resolved2 = ResolveOrBuildProjectModules(uproj.string(), "", &rerr, &rebuilt2);
    CHECK(!rebuilt2);
    CHECK_EQ(resolved2, resolved);

    // 4. Standalone PackageProject with run.sh + macOS .app bundle + IoStore
    FPackageOptions po;
    po.uproject_path = uproj.string();
    po.output_dir = pkg_dir.string();
    po.module_dir_override = resolved;
    po.create_app_bundle = true;
    FPackageResult pr = PackageProject(po);
    CHECK(pr.ok);
    CHECK(fs::is_regular_file(pr.manifest_path));
    CHECK(fs::is_regular_file(pr.launcher_path));
    CHECK(fs::is_regular_file(fs::path(pr.app_bundle_path) / "Contents" / "Info.plist"));
    CHECK(fs::is_regular_file(fs::path(pr.app_bundle_path) / "Contents" / "MacOS" / "AbiSample"));
    CHECK(fs::is_regular_file(pkg_dir / "Binaries" / abi_lib_name));

    std::error_code ec;
    fs::remove_all(src_dir, ec);
    fs::remove_all(out_dir, ec);
    fs::remove_all(pkg_dir, ec);
    fs::remove_all(fs::path(resolved).parent_path().parent_path(), ec);
}
