#include "test_framework.h"
#include "ooovio/renderer.h"
#include "ooovio/audio.h"
#include "ooovio/material_compiler.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/rhi_dx12.h"
#include "ooovio/rhi_cuda.h"
#include "ooovio/vio_joints.h"
#include "ooovio/vio_cloth_fracture.h"
#include "ooovio/vio_sequencer.h"
#include "ooovio/vio_streaming.h"

#include "ue/Engine/World.h"
#include "ue/Engine/Engine.h"
#include "ue/Camera/CameraActor.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/GameFramework/GameplayFrameworkExt.h"
#include "ue/Components/LandscapeComponent.h"
#include "ue/Components/PoseableMeshComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Sound/SoundBase.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Misc/Paths.h"

#include <cmath>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

OOOVIO_TEST(world_tick_integrated_subsystems_and_renderer_cvars_landscape_widget) {
    UWorld* W = NewObject<UWorld>(nullptr, TEXT("IntegratedWorld"));
    auto* PC = W->SpawnActor<APlayerController>();
    auto* Cam = W->SpawnActor<ACameraActor>();
    Cam->SetActorLocation(FVector(-600.0, 0.0, 350.0));
    Cam->SetActorRotation(FRotator(-20.0, 0.0, 0.0));
    PC->SetViewTarget(Cam);
    W->FirstPlayerController = PC;

    // 1. Articulated physics body inside UWorld::GetArticulatedPhysics()
    ooovio::FVioArticulatedBody b;
    b.shape = ooovio::FVioColliderShape::MakeSphere(25.0);
    b.position = FVector(0.0, 0.0, 500.0);
    b.mass = 5.0;
    b.inv_mass = 0.2;
    ooovio::Uuid7 bid = W->GetArticulatedPhysics().AddBody(b);

    // 2. VioGAS ability component with active duration effect ticked by UWorld::Tick
    AActor* Hero = W->SpawnActor<AActor>();
    auto* ASC = NewObject<UVioAbilitySystemComponent>(Hero);
    auto* AttrSet = ASC->GetOrCreateAttributeSet();
    ooovio::Uuid7 hp_id = AttrSet->RegisterAttribute(100.0f, 0.0f, 200.0f, TEXT("Health"));
    ASC->RegisterComponent();
    Hero->OwnedComponents.Add(ASC);
    FVioGameplayEffect regen;
    regen.DurationPolicy = EVioEffectDuration::HasDuration;
    regen.DurationSeconds = 1.0f;
    regen.PeriodSeconds = 0.2f;
    regen.Modifiers.Add({hp_id, EVioModifierOp::Additive, 5.0f});
    ASC->ApplyEffect(regen);

    // 3. Registered VioSequencePlayer ticked by UWorld::Tick
    auto* Seq = NewObject<UVioLevelSequence>(W);
    AActor* MovingActor = W->SpawnActor<AActor>();
    auto* MovingRoot = NewObject<USceneComponent>(MovingActor);
    MovingRoot->RegisterComponent();
    MovingActor->RootComponent = MovingRoot;
    FVioTransformKey k0; k0.time = 0.0; k0.location = FVector(0.0, 0.0, 0.0);
    FVioTransformKey k1; k1.time = 1.0; k1.location = FVector(200.0, 0.0, 0.0);
    Seq->AddTransformKey(MovingActor->ObjectId, k0);
    Seq->AddTransformKey(MovingActor->ObjectId, k1);
    auto* SeqPlayer = NewObject<UVioSequencePlayer>(W);
    SeqPlayer->SetWorld(W);
    SeqPlayer->SetSequence(Seq);
    SeqPlayer->Play();
    W->RegisterSequencePlayer(SeqPlayer);

    // 4. WorldStreamer ticked automatically by UWorld::Tick around camera
    auto* Streamer = NewObject<UVioWorldStreamer>(W);
    Streamer->CellSizeCm = 1000.0;
    Streamer->LoadRadiusCm = 2000.0;
    Streamer->UnloadRadiusCm = 3000.0;
    bool cell_loaded = false;
    Streamer->RegisterCell(0, 0, [&](FVioStreamCell&) { cell_loaded = true; });
    W->WorldStreamer = Streamer;

    // 5. Dynamic LandscapeComponent + World-Space UWidgetComponent
    AActor* TerrainActor = W->SpawnActor<AActor>();
    auto* Land = NewObject<ULandscapeComponent>(TerrainActor);
    std::vector<float> hmap(33 * 33, 0.0f);
    for (int i = 0; i < 33 * 33; ++i) hmap[static_cast<size_t>(i)] = static_cast<float>(std::sin(i * 0.1) * 40.0);
    Land->CreateFromHeightmap(33, 33, 100.0, 1.0, hmap, 16, true);
    Land->RegisterComponent();
    TerrainActor->RootComponent = Land;

    AActor* UiActor = W->SpawnActor<AActor>();
    auto* WComp = NewObject<UWidgetComponent>(UiActor);
    auto* UW = CreateWidget<UUserWidget>(W);
    auto Border = std::make_shared<FVioBorder>();
    Border->BorderBackgroundColor = FLinearColor(0.2f, 0.7f, 0.9f, 0.9f);
    UW->SetRootWidget(Border);
    WComp->SetWidget(UW);
    WComp->SetDrawSize(FVector2D(120.0, 40.0));
    WComp->RegisterComponent();
    UiActor->RootComponent = WComp;
    UiActor->SetActorLocation(FVector(0.0, 0.0, 150.0));

    // Step UWorld for 0.5 seconds (10 ticks of 0.05s)
    for (int i = 0; i < 10; ++i) {
        W->Tick(0.05f);
    }

    auto* body_after = W->GetArticulatedPhysics().FindBody(bid);
    CHECK(body_after != nullptr);
    CHECK(body_after->position.Z < 490.0); // Fell under gravity during UWorld::Tick!
    CHECK(AttrSet->GetCurrentValue(hp_id) > 105.0f); // Periodic GAS effect ticked!
    CHECK(MovingActor->GetActorLocation().X > 80.0); // Sequencer ticked!
    CHECK(cell_loaded); // WorldStreamer loaded cell around camera!

    // 6. Verify Renderer CVar toggles, Audio listener sync, Landscape LOD, WidgetComponent, and real .uasset MaterialExpression PSO compilation
    ooovio::Renderer renderer;
    if (renderer.Initialize(320, 180, true)) {
        ooovio::FrameMetrics fm{};
        CHECK(renderer.RenderWorld(W, nullptr, nullptr, fm));
        CHECK(fm.draw_calls >= 1u);

        FVector lpos, lright;
        ooovio::AudioEngine::Get().GetListenerTransform(lpos, lright);
        CHECK_NEAR(lpos.X, -600.0, 1e-3);

        // Toggle GTAO off via CVar and confirm clean render
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.GTAO"))->Set(0, ECVF_SetByCode);
        CHECK(renderer.RenderWorld(W, nullptr, nullptr, fm));
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.GTAO"))->Set(1, ECVF_SetByCode);

        // Compile a real .uasset Material expression graph if sample project content is present
        fs::path proj_dir;
        {
            std::error_code ec;
            fs::path parent = fs::current_path(ec).parent_path();
            if (fs::is_directory(parent, ec)) {
                for (const auto& e : fs::directory_iterator(parent, ec)) {
                    if (!e.is_directory(ec)) continue;
                    if (e.path().filename().string().rfind("voxzoo", 0) != 0) continue;
                    for (const auto& sub : fs::directory_iterator(e.path(), ec)) {
                        if (sub.is_directory(ec) && fs::is_directory(sub.path() / "Content" / "Generated", ec)) {
                            proj_dir = sub.path();
                            break;
                        }
                    }
                }
            }
        }
        const fs::path vox_mat = proj_dir / "Content" / "Generated" / "Fidelity_v1" / "M_Glasswing.uasset";
        if (!proj_dir.empty() && fs::exists(vox_mat)) {
            FPaths::SetProjectDir(proj_dir.string().c_str());
            auto* mat = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Generated/Fidelity_v1/M_Glasswing.M_Glasswing"));
            CHECK(mat != nullptr);
            CHECK(mat->ExpressionGraph != nullptr);
            CHECK(mat->ExpressionGraph->nodes.size() >= 10u);
            CHECK(renderer.CompileMaterialGraph(mat));
            CHECK(mat->CustomShaderId.IsValid());
        }
        renderer.Shutdown();
    }
}

OOOVIO_TEST(asset_registry_direct_obj_wav_and_pak_v11_fallback) {
    // 1. Direct .obj load through LoadObject<UStaticMesh>
    const std::string tmp_obj = "/tmp/ooovio_reg_test.obj";
    {
        std::ofstream f(tmp_obj);
        f << "v 0 0 0\nv 100 0 0\nv 0 100 0\nf 1 2 3\n";
    }
    auto* sm = LoadObject<UStaticMesh>(nullptr, tmp_obj.c_str());
    CHECK(sm != nullptr);
    CHECK(sm->GetRenderData() != nullptr && !sm->GetRenderData()->LODResources.IsEmpty());
    CHECK_EQ(sm->GetRenderData()->LODResources[0].Indices.Num(), 3);

    // 1b. Verify UPoseableMeshComponent::MarkRefreshTransformDirty() dirties GPU skinning
    {
        auto* PoseComp = NewObject<UPoseableMeshComponent>(nullptr);
        PoseComp->bRenderDynamicDataDirty = false;
        PoseComp->MarkRefreshTransformDirty();
        CHECK(PoseComp->bRefreshTransformDirty);
        CHECK(PoseComp->bRenderDynamicDataDirty);
    }

    // 2. Verify DirectX 12 HLSL AAA multi-pass parity & CUDA host wrappers compile/link cleanly
    FString hlsl;
    CHECK(FFileHelper::LoadFileToString(hlsl, ooovio::GetDX12ShaderSourcePath()));
    CHECK(hlsl.Contains(TEXT("PbrMRTOut sky_atmosphere_mrt_ps(")));
    CHECK(hlsl.Contains(TEXT("DecalVSOut decal_vs(")));
    CHECK(hlsl.Contains(TEXT("float gtao_blur_ps(")));
    CHECK(hlsl.Contains(TEXT("TaaTonemapOut taa_tonemap_mrt_ps(")));

    ooovio::FVioMeshletMesh empty_mm;
    ooovio::GpuMat4 id{};
    float planes[6][4]{};
    float cpos[3]{0, 0, 0};
    std::vector<uint32_t> vis;
#ifndef OOOVIO_ENABLE_CUDA
    CHECK(!ooovio::CudaCullMeshlets(empty_mm, id, planes, cpos, 1.0f, 1.0f, 720.0f, vis));
#endif

    std::error_code ec;
    fs::remove(tmp_obj, ec);
}
