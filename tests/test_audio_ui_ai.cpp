#include "test_framework.h"
#include "ooovio/audio.h"
#include "ue/Sound/SoundBase.h"
#include "ooovio/vio_ui.h"
#include "ue/UI/UserWidget.h"
#include "ooovio/vio_particles.h"
#include "ue/AI/NavigationSystem.h"
#include "ue/AI/BehaviorTree.h"
#include "ue/ProceduralMeshComponent.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static std::vector<uint8_t> BuildTestWavPCM16Mono(float freq_hz, float duration_sec, uint32_t sample_rate) {
    const uint32_t num_frames = static_cast<uint32_t>(std::round(duration_sec * static_cast<float>(sample_rate)));
    const uint32_t data_bytes = num_frames * sizeof(int16_t);
    const uint32_t riff_size = 36 + data_bytes;

    std::vector<uint8_t> wav;
    wav.reserve(44 + data_bytes);

    auto appendBytes = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        wav.insert(wav.end(), b, b + n);
    };
    auto appendLE16 = [&](uint16_t v) {
        uint8_t b[2] = {static_cast<uint8_t>(v & 0xFFu), static_cast<uint8_t>((v >> 8) & 0xFFu)};
        appendBytes(b, 2);
    };
    auto appendLE32 = [&](uint32_t v) {
        uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8) & 0xFFu),
            static_cast<uint8_t>((v >> 16) & 0xFFu),
            static_cast<uint8_t>((v >> 24) & 0xFFu)
        };
        appendBytes(b, 4);
    };

    appendBytes("RIFF", 4);
    appendLE32(riff_size);
    appendBytes("WAVE", 4);
    appendBytes("fmt ", 4);
    appendLE32(16);                // PCM fmt chunk size
    appendLE16(1);                 // PCM format
    appendLE16(1);                 // Mono
    appendLE32(sample_rate);
    appendLE32(sample_rate * 2);   // Byte rate
    appendLE16(2);                 // Block align
    appendLE16(16);                // Bits per sample
    appendBytes("data", 4);
    appendLE32(data_bytes);

    for (uint32_t i = 0; i < num_frames; ++i) {
        double s = std::sin(2.0 * PI * static_cast<double>(freq_hz) * static_cast<double>(i) / static_cast<double>(sample_rate));
        int16_t pcm = static_cast<int16_t>(FMath::Clamp(std::round(s * 16384.0), -32768.0, 32767.0));
        appendLE16(static_cast<uint16_t>(pcm));
    }
    return wav;
}

static void ComputeStereoRMS(const std::vector<float>& interleaved, double& outRmsL, double& outRmsR) {
    const size_t frames = interleaved.size() / 2;
    if (frames == 0) {
        outRmsL = outRmsR = 0.0;
        return;
    }
    double sum_l = 0.0, sum_r = 0.0;
    for (size_t i = 0; i < frames; ++i) {
        double l = static_cast<double>(interleaved[i * 2 + 0]);
        double r = static_cast<double>(interleaved[i * 2 + 1]);
        sum_l += l * l;
        sum_r += r * r;
    }
    outRmsL = std::sqrt(sum_l / static_cast<double>(frames));
    outRmsR = std::sqrt(sum_r / static_cast<double>(frames));
}

static double ComputeMonoRMS(const std::vector<float>& samples, size_t start_idx = 0) {
    if (samples.size() <= start_idx) return 0.0;
    double sum = 0.0;
    const size_t count = samples.size() - start_idx;
    for (size_t i = start_idx; i < samples.size(); ++i) {
        double s = static_cast<double>(samples[i]);
        sum += s * s;
    }
    return std::sqrt(sum / static_cast<double>(count));
}

static void AddBoxMeshSection(UProceduralMeshComponent* pmc, int32 secIdx,
                              const FVector& bmin, const FVector& bmax) {
    TArray<FVector> verts;
    TArray<int32> tris;
    TArray<FVector> norms;

    auto addQuad = [&](const FVector& a, const FVector& b, const FVector& c, const FVector& d, const FVector& n) {
        int32 base = verts.Num();
        verts.Add(a); verts.Add(b); verts.Add(c); verts.Add(d);
        norms.Add(n); norms.Add(n); norms.Add(n); norms.Add(n);
        tris.Add(base + 0); tris.Add(base + 1); tris.Add(base + 2);
        tris.Add(base + 0); tris.Add(base + 2); tris.Add(base + 3);
    };

    const double x0 = bmin.X, y0 = bmin.Y, z0 = bmin.Z;
    const double x1 = bmax.X, y1 = bmax.Y, z1 = bmax.Z;

    // Top (+Z) and Bottom (-Z)
    addQuad({x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}, FVector::UpVector);
    addQuad({x0, y1, z0}, {x1, y1, z0}, {x1, y0, z0}, {x0, y0, z0}, FVector::DownVector);
    // -X and +X faces
    addQuad({x0, y1, z0}, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, FVector::BackwardVector);
    addQuad({x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, {x1, y0, z1}, FVector::ForwardVector);
    // -Y and +Y faces
    addQuad({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, FVector::LeftVector);
    addQuad({x1, y1, z0}, {x0, y1, z0}, {x0, y1, z1}, {x1, y1, z1}, FVector::RightVector);

    pmc->CreateMeshSection(secIdx, verts, tris, norms, {}, {}, {}, true);
}

} // namespace

// ============================================================================
// 1. Audio Engine: 3D Spatial Panning, Attenuation, WAV Loader, & Biquad DSP
// ============================================================================
OOOVIO_TEST(audio_3d_spatial_panning_attenuation_and_dsp) {
    auto& audio = ooovio::AudioEngine::Get();
    audio.StopAll();
    audio.SetMasterVolume(1.0f);

    // WAV PCM16 loader test
    auto wav_bytes = BuildTestWavPCM16Mono(440.0f, 0.25f, 48000);
    auto* wav_sound = NewObject<USoundWave>();
    CHECK(wav_sound->LoadFromWavBytes(wav_bytes.data(), wav_bytes.size()));
    CHECK_EQ(wav_sound->SampleRate, 48000);
    CHECK_EQ(wav_sound->NumChannels, 1);
    CHECK_EQ(wav_sound->GetNumFrames(), 12000);

    // Sine wave generator + UAudioComponent 3D panning test
    auto* sine = NewObject<USoundWave>();
    sine->GenerateSineWave(440.0f, 1.0f, 48000, 0.8f);
    CHECK(sine->SoundWaveId.IsValid());
    CHECK_EQ(sine->GetNumFrames(), 48000);

    auto* comp = NewObject<UAudioComponent>();
    comp->SetSound(sine);
    comp->SetLooping(true);
    comp->SetInnerRadius(100.0f);
    comp->SetAttenuationRadius(2000.0f);
    comp->SetWorldLocation(FVector(0.0, 400.0, 0.0)); // Strictly to listener's right (+Y)
    comp->Play();
    CHECK(comp->GetVoiceId().IsValid());
    CHECK(comp->IsPlaying());

    constexpr int kFrames = 1024;
    std::vector<float> buf(kFrames * 2, 0.0f);
    audio.MixBlock(buf.data(), kFrames, FVector::ZeroVector, FVector::RightVector);

    double rms_l = 0.0, rms_r = 0.0;
    ComputeStereoRMS(buf, rms_l, rms_r);
    CHECK(rms_r > 0.2);
    CHECK(rms_r > rms_l * 10.0); // Sound to listener's right is much louder in right channel

    // Move sound to listener's left (-Y)
    comp->SetWorldLocation(FVector(0.0, -400.0, 0.0));
    audio.MixBlock(buf.data(), kFrames, FVector::ZeroVector, FVector::RightVector);
    ComputeStereoRMS(buf, rms_l, rms_r);
    CHECK(rms_l > 0.2);
    CHECK(rms_l > rms_r * 10.0);

    // Distance attenuation: near (200cm) > far (1400cm) > outside radius (2500cm -> 0)
    comp->SetWorldLocation(FVector(200.0, 0.0, 0.0)); // straight ahead
    audio.MixBlock(buf.data(), kFrames, FVector::ZeroVector, FVector::RightVector);
    double near_l = 0.0, near_r = 0.0;
    ComputeStereoRMS(buf, near_l, near_r);
    CHECK_NEAR(near_l, near_r, 1e-4); // centered

    comp->SetWorldLocation(FVector(1400.0, 0.0, 0.0));
    audio.MixBlock(buf.data(), kFrames, FVector::ZeroVector, FVector::RightVector);
    double far_l = 0.0, far_r = 0.0;
    ComputeStereoRMS(buf, far_l, far_r);
    CHECK(near_l > far_l * 2.0);
    CHECK(far_l > 0.01);

    comp->SetWorldLocation(FVector(2500.0, 0.0, 0.0)); // beyond attenuation radius
    audio.MixBlock(buf.data(), kFrames, FVector::ZeroVector, FVector::RightVector);
    double silent_l = 0.0, silent_r = 0.0;
    ComputeStereoRMS(buf, silent_l, silent_r);
    CHECK_NEAR(silent_l, 0.0, 1e-6);
    CHECK_NEAR(silent_r, 0.0, 1e-6);

    comp->Stop();
    CHECK(!comp->IsPlaying());
    audio.StopAll();

    // AudioDSPGraph: LowPass biquad attenuates 6000Hz far more than 150Hz
    ooovio::AudioDSPGraph lp_low_graph;
    auto osc_low = lp_low_graph.AddOscillator(ooovio::AudioOscillatorWaveform::Sine, 150.0f, 0.8f);
    auto bq_low = lp_low_graph.AddBiquad(ooovio::AudioBiquadMode::LowPass, 500.0f, 0.7071f);
    auto gain_low = lp_low_graph.AddGain(1.0f);
    auto delay_low = lp_low_graph.AddDelay(5.0f, 0.1f, 0.2f);
    CHECK(lp_low_graph.Connect(osc_low, bq_low));
    CHECK(lp_low_graph.Connect(bq_low, gain_low));
    CHECK(lp_low_graph.Connect(gain_low, delay_low));
    lp_low_graph.SetOutputNode(delay_low);

    ooovio::AudioDSPGraph lp_high_graph;
    auto osc_high = lp_high_graph.AddOscillator(ooovio::AudioOscillatorWaveform::Sine, 6000.0f, 0.8f);
    auto bq_high = lp_high_graph.AddBiquad(ooovio::AudioBiquadMode::LowPass, 500.0f, 0.7071f);
    auto mix_high = lp_high_graph.AddMixer();
    CHECK(lp_high_graph.Connect(osc_high, bq_high));
    CHECK(lp_high_graph.Connect(bq_high, mix_high));
    lp_high_graph.SetOutputNode(mix_high);

    std::vector<float> out_low(2048, 0.0f);
    std::vector<float> out_high(2048, 0.0f);
    lp_low_graph.ProcessMono(out_low.data(), 2048, 48000);
    lp_high_graph.ProcessMono(out_high.data(), 2048, 48000);

    double rms_low_pass = ComputeMonoRMS(out_low, 512);
    double rms_high_atten = ComputeMonoRMS(out_high, 512);
    CHECK(rms_low_pass > 0.3);
    CHECK(rms_high_atten < 0.05);
    CHECK(rms_low_pass > rms_high_atten * 10.0);
}

// ============================================================================
// 2. VioUI / VioUI Layout, Viewport Quad Emission, & Mouse Hit-Testing
// ============================================================================
OOOVIO_TEST(vioui_layout_quads_and_button_click) {
    ooovio::ClearUIViewport();

    UWorld* W = NewObject<UWorld>();
    auto* PC = W->SpawnActor<APlayerController>();
    PC->ViewportWidth = 1280;
    PC->ViewportHeight = 720;
    W->FirstPlayerController = PC;

    auto* Widget = CreateWidget<UUserWidget>(PC);
    CHECK(Widget->bConstructed);

    auto title = std::make_shared<FVioTextBlock>(FString(TEXT("MAIN MENU")), 1.5f, FLinearColor::White);
    auto bar = std::make_shared<FVioProgressBar>(0.75f, FVector2D(240.0, 20.0));
    auto icon = std::make_shared<FVioImage>(FVector2D(32.0, 32.0), FLinearColor(0.2f, 0.8f, 1.0f, 1.0f));
    auto btn_label = std::make_shared<FVioTextBlock>(FString(TEXT("PLAY")), 1.0f, FLinearColor::White);
    auto button = std::make_shared<FVioButton>();
    button->SetContent(btn_label);
    CHECK(button->GetWidgetId().IsValid());

    int32 click_count = 0;
    int32 hover_count = 0;
    button->OnClicked.BindLambda([&]() { ++click_count; });
    button->OnHovered.BindLambda([&]() { ++hover_count; });

    auto hbox = std::make_shared<FVioHorizontalBox>();
    hbox->AddSlot(icon, FMargin(4.0f), VAlign_Center);
    hbox->AddSlot(button, FMargin(8.0f), VAlign_Center);

    auto vbox = std::make_shared<FVioVerticalBox>();
    vbox->AddSlot(title, FMargin(4.0f), HAlign_Left);
    vbox->AddSlot(bar, FMargin(4.0f), HAlign_Left);
    vbox->AddSlot(hbox, FMargin(4.0f), HAlign_Left);

    auto border = std::make_shared<FVioBorder>();
    border->Padding = FMargin(16.0f);
    border->BorderThickness = 2.0f;
    border->SetContent(vbox);

    auto overlay = std::make_shared<FVioOverlay>();
    overlay->AddSlot(border, FMargin(40.0f), HAlign_Left, VAlign_Top);

    Widget->SetRootWidget(overlay);
    Widget->AddToViewport(10);
    CHECK(Widget->IsInViewport());

    // Desired size sanity
    FVector2D vbox_desired = vbox->ComputeDesiredSize();
    CHECK(vbox_desired.X >= 240.0);
    CHECK(vbox_desired.Y >= 50.0);

    // Emit quads -> arranges widget tree and emits solid + text quads
    std::vector<ooovio::GpuHudQuad> quads;
    ooovio::EmitUIViewportQuads(1280, 720, PC, quads);
    CHECK(!quads.empty());

    int solid_quads = 0, text_quads = 0;
    for (const auto& q : quads) {
        if (q.is_text) ++text_quads;
        else ++solid_quads;
    }
    CHECK(solid_quads >= 5); // border bg + 4 outline edges + progress bar bg/fill + icon + button bg
    CHECK(text_quads >= 10); // "MAIN MENU" (8 non-space) + "PLAY" (4) = 12

    // Verify FVioVerticalBox stacked children cleanly without vertical overlap
    CHECK(title->GetArrangedRect().Bottom <= bar->GetArrangedRect().Top + 0.01f);
    CHECK(bar->GetArrangedRect().Bottom <= hbox->GetArrangedRect().Top + 0.01f);

    // Verify clicking outside button does NOT fire OnClicked
    PC->MouseX = 5.0f;
    PC->MouseY = 5.0f;
    PC->OnKeyDown(EKeys::LeftMouseButton);
    quads.clear();
    ooovio::EmitUIViewportQuads(1280, 720, PC, quads);
    PC->EndFrameInput();
    PC->OnKeyUp(EKeys::LeftMouseButton);
    quads.clear();
    ooovio::EmitUIViewportQuads(1280, 720, PC, quads);
    PC->EndFrameInput();
    CHECK_EQ(click_count, 0);
    CHECK(!button->IsHovered());

    // Move mouse to center of button -> hover + press + release fires OnClicked exactly once
    FVector2D btn_center = button->GetArrangedRect().GetCenter();
    PC->MouseX = static_cast<float>(btn_center.X);
    PC->MouseY = static_cast<float>(btn_center.Y);

    PC->OnKeyDown(EKeys::LeftMouseButton);
    quads.clear();
    ooovio::EmitUIViewportQuads(1280, 720, PC, quads);
    CHECK(button->IsHovered());
    CHECK(button->IsPressed());
    CHECK_EQ(hover_count, 1);
    CHECK_EQ(click_count, 0);
    PC->EndFrameInput();

    PC->OnKeyUp(EKeys::LeftMouseButton);
    quads.clear();
    ooovio::EmitUIViewportQuads(1280, 720, PC, quads);
    CHECK(!button->IsPressed());
    CHECK_EQ(click_count, 1);
    PC->EndFrameInput();

    Widget->RemoveFromParent();
    CHECK(!Widget->IsInViewport());
    ooovio::ClearUIViewport();
}

// ============================================================================
// 3. VioParticles SoA Particle Spawning, Gravity, Recycling, & Billboards
// ============================================================================
OOOVIO_TEST(vioparticles_soa_gravity_recycling_and_billboards) {
    auto* Emitter = NewObject<UVioParticleEmitter>();
    Emitter->MaxParticles = 128;
    Emitter->BurstCount = 32;
    Emitter->BurstTime = 0.0f;
    Emitter->SpawnRate = 0.0f;
    Emitter->MinLifetime = 0.5f;
    Emitter->MaxLifetime = 0.5f;
    Emitter->InitialVelocityMin = FVector(0.0, 0.0, 0.0);
    Emitter->InitialVelocityMax = FVector(0.0, 0.0, 0.0);
    Emitter->Gravity = FVector(0.0, 0.0, -980.0);
    Emitter->Drag = 0.0f;
    Emitter->CurlTurbulenceStrength = 0.0f;
    Emitter->StartSize = 20.0f;
    Emitter->EndSize = 10.0f;

    auto* System = NewObject<UVioParticleSystem>();
    System->AddEmitter(Emitter);

    auto* Comp = NewObject<UVioParticleComponent>();
    CHECK_EQ(Comp->PrimitiveKind, EPrimitiveKind::ParticleSystem);
    Comp->SetWorldLocation(FVector(0.0, 0.0, 500.0));
    Comp->SetAsset(System);
    Comp->Activate(true);

    const int32 initial_cap = Comp->GetPoolCapacity(0);
    CHECK_EQ(initial_cap, 128);
    const float* initial_posz_ptr = Comp->GetEmitterPool(0)->PosZ.data();

    // First tick spawns the 32 burst particles
    Comp->TickParticles(0.05f);
    CHECK_EQ(Comp->GetActiveParticleCount(), 32);

    // Billboard geometry: 32 particles -> 128 verts, 128 colors, 192 indices
    std::vector<FVector3f> pos;
    std::vector<FColor> col;
    std::vector<uint32> idx;
    Comp->BuildBillboardGeometry(FVector::RightVector, FVector::UpVector, pos, col, idx);
    CHECK_EQ(static_cast<int32>(pos.size()), 32 * 4);
    CHECK_EQ(static_cast<int32>(col.size()), 32 * 4);
    CHECK_EQ(static_cast<int32>(idx.size()), 32 * 6);

    // Advance 0.25s -> particles fall under negative Z gravity
    const float z_before = Comp->GetEmitterPool(0)->PosZ[0];
    for (int i = 0; i < 5; ++i) Comp->TickParticles(0.05f);
    const float z_after = Comp->GetEmitterPool(0)->PosZ[0];
    CHECK(z_after < z_before - 20.0f);
    CHECK(Comp->GetEmitterPool(0)->Size[0] < 20.0f); // Size-over-life shrinking toward 10

    // Advance past 0.5s lifetime -> all burst particles expire & recycle cleanly
    for (int i = 0; i < 10; ++i) Comp->TickParticles(0.05f);
    CHECK_EQ(Comp->GetActiveParticleCount(), 0);

    // Verify zero heap reallocation of SoA pool during ticks
    CHECK_EQ(Comp->GetPoolCapacity(0), initial_cap);
    CHECK(Comp->GetEmitterPool(0)->PosZ.data() == initial_posz_ptr);

    // Continuous spawn rate + curl turbulence recycles without exceeding MaxParticles
    Emitter->SpawnRate = 400.0f;
    Emitter->MinLifetime = 0.2f;
    Emitter->MaxLifetime = 0.3f;
    Emitter->CurlTurbulenceStrength = 120.0f;
    Comp->ResetSystem();
    for (int i = 0; i < 40; ++i) Comp->TickParticles(0.05f);
    CHECK(Comp->GetActiveParticleCount() > 0);
    CHECK(Comp->GetActiveParticleCount() <= Emitter->MaxParticles);
    CHECK(Comp->GetEmitterPool(0)->PosZ.data() == initial_posz_ptr);
}

// ============================================================================
// 4. NavMesh A* Routing Around Wall Obstacle + Behavior Tree & Blackboard
// ============================================================================
OOOVIO_TEST(navmesh_astar_wall_routing_and_behavior_tree) {
    UWorld* W = NewObject<UWorld>();

    // Walkable floor at Z=0 spanning [-1000, 1000] x [-1000, 1000]
    AActor* LevelActor = W->SpawnActor<AActor>();
    auto* Root = NewObject<USceneComponent>(LevelActor);
    LevelActor->SetRootComponent(Root);
    Root->RegisterComponent();

    auto* FloorMesh = NewObject<UProceduralMeshComponent>(LevelActor);
    FloorMesh->SetupAttachment(Root);
    FloorMesh->RegisterComponent();
    TArray<FVector> floor_verts = {
        {-1000.0, -1000.0, 0.0},
        { 1000.0, -1000.0, 0.0},
        { 1000.0,  1000.0, 0.0},
        {-1000.0,  1000.0, 0.0}
    };
    TArray<int32> floor_tris = {0, 1, 2, 0, 2, 3};
    TArray<FVector> floor_norms = {FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector};
    FloorMesh->CreateMeshSection(0, floor_verts, floor_tris, floor_norms, {}, {}, {}, true);

    // Blocking wall right between Start (-400, 0, 0) and End (400, 0, 0):
    // X in [-40, 40], Y in [-350, 350], Z in [0, 300]
    auto* WallMesh = NewObject<UProceduralMeshComponent>(LevelActor);
    WallMesh->SetupAttachment(Root);
    WallMesh->RegisterComponent();
    AddBoxMeshSection(WallMesh, 0, FVector(-40.0, -350.0, 0.0), FVector(40.0, 350.0, 300.0));

    auto* NavSys = W->GetSubsystem<UNavigationSystemV1>();
    FNavMeshConfig cfg;
    cfg.BoundsMin = FVector(-900.0, -900.0, -200.0);
    cfg.BoundsMax = FVector( 900.0,  900.0,  500.0);
    cfg.CellSize = 50.0;
    cfg.AgentRadius = 30.0;
    NavSys->BuildNavMesh(W, cfg);
    CHECK(NavSys->IsBuilt());
    CHECK(NavSys->GetWalkableCellCount() > 100);

    TArray<FVector> path;
    const FVector start_pt(-400.0, 0.0, 0.0);
    const FVector end_pt(400.0, 0.0, 0.0);
    CHECK(NavSys->FindPathToLocationSynchronously(W, start_pt, end_pt, path));
    CHECK(path.Num() >= 3);
    CHECK_NEAR((path[0] - start_pt).Size2D(), 0.0, 1.0);
    CHECK_NEAR((path.Last() - end_pt).Size2D(), 0.0, 1.0);

    // Verify path detours around the wall (|Y| > 350) and no segment hits the wall at waist height
    double max_abs_y = 0.0;
    for (int32 i = 0; i < path.Num(); ++i) {
        max_abs_y = FMath::Max(max_abs_y, FMath::Abs(path[i].Y));
        if (i + 1 < path.Num()) {
            FVector seg_a = path[i] + FVector(0.0, 0.0, 80.0);
            FVector seg_b = path[i + 1] + FVector(0.0, 0.0, 80.0);
            CHECK(!W->LineTraceTestByChannel(seg_a, seg_b, ECC_WorldStatic));
        }
    }
    CHECK(max_abs_y > 350.0);

    // AAIController MoveToLocation drives possessed APawn cleanly around the wall to destination
    auto* Pawn = W->SpawnActor<APawn>();
    auto* PawnRoot = NewObject<USceneComponent>(Pawn);
    Pawn->SetRootComponent(PawnRoot);
    PawnRoot->RegisterComponent();
    Pawn->SetActorLocation(start_pt);

    auto* AIC = W->SpawnActor<AAIController>();
    AIC->Possess(Pawn);
    AIC->MoveSpeed = 500.0f;
    CHECK(AIC->MoveToLocation(end_pt, 20.0f));
    CHECK(AIC->IsMoving());

    for (int i = 0; i < 300 && AIC->IsMoving(); ++i) {
        W->Tick(1.0f / 60.0f);
    }
    CHECK(!AIC->IsMoving());
    CHECK_NEAR((Pawn->GetActorLocation() - end_pt).Size2D(), 0.0, 25.0);

    // Behavior Tree: Selector + Sequence + Decorator + Blackboard + Multi-tick InProgress Task
    auto* BB = AIC->GetBlackboardComponent();
    CHECK(BB != nullptr);
    BB->SetValueAsBool(FName(TEXT("HasTarget")), false);
    BB->SetValueAsInt(FName(TEXT("PatrolSteps")), 0);

    int32 chase_ticks = 0;
    auto chase_task = std::make_shared<BTTask>(FString(TEXT("ChaseTarget")), [&](FBTExecutionContext& Ctx) {
        ++chase_ticks;
        if (chase_ticks < 2) return EBTNodeResult::InProgress;
        Ctx.Blackboard->SetValueAsString(FName(TEXT("State")), FString(TEXT("Engaged")));
        return EBTNodeResult::Succeeded;
    });

    auto chase_seq = std::make_shared<BTSequence>(FString(TEXT("ChaseSequence")));
    chase_seq->AddChild(std::make_shared<BTTask>(FString(TEXT("LockOn")), [](FBTExecutionContext& Ctx) {
        Ctx.Blackboard->SetValueAsString(FName(TEXT("State")), FString(TEXT("Chasing")));
        return EBTNodeResult::Succeeded;
    }));
    chase_seq->AddChild(chase_task);

    auto chase_branch = BTDecorator::MakeBlackboardBoolCheck(FName(TEXT("HasTarget")), true, chase_seq);

    auto patrol_seq = std::make_shared<BTSequence>(FString(TEXT("PatrolSequence")));
    patrol_seq->AddChild(std::make_shared<BTTask>(FString(TEXT("StepPatrol")), [](FBTExecutionContext& Ctx) {
        int32 n = Ctx.Blackboard->GetValueAsInt(FName(TEXT("PatrolSteps")), 0);
        Ctx.Blackboard->SetValueAsInt(FName(TEXT("PatrolSteps")), n + 1);
        Ctx.Blackboard->SetValueAsString(FName(TEXT("State")), FString(TEXT("Patrolling")));
        return EBTNodeResult::Succeeded;
    }));

    auto root_selector = std::make_shared<BTSelector>(FString(TEXT("RootSelector")));
    root_selector->AddChild(chase_branch);
    root_selector->AddChild(patrol_seq);

    auto* BT = NewObject<UBehaviorTree>();
    BT->SetRootNode(root_selector);

    // Tick 1: HasTarget==false -> chase decorator fails -> Selector falls through to PatrolSequence
    CHECK_EQ(BT->TickTree(AIC, BB, 0.016f), EBTNodeResult::Succeeded);
    CHECK_EQ(BB->GetValueAsInt(FName(TEXT("PatrolSteps"))), 1);
    CHECK(BB->GetValueAsString(FName(TEXT("State"))) == FString(TEXT("Patrolling")));

    // Tick 2: HasTarget==true -> ChaseSequence starts -> ChaseTarget returns InProgress
    BB->SetValueAsBool(FName(TEXT("HasTarget")), true);
    CHECK_EQ(BT->TickTree(AIC, BB, 0.016f), EBTNodeResult::InProgress);
    CHECK(BB->GetValueAsString(FName(TEXT("State"))) == FString(TEXT("Chasing")));

    // Tick 3: Resumes ChaseTarget -> completes with Succeeded & State=="Engaged"
    CHECK_EQ(BT->TickTree(AIC, BB, 0.016f), EBTNodeResult::Succeeded);
    CHECK(BB->GetValueAsString(FName(TEXT("State"))) == FString(TEXT("Engaged")));

    // Off-mesh NavLink across disconnected platforms + incremental RebuildNavMeshRegion
    UWorld* W2 = NewObject<UWorld>();
    auto* PlatA = W2->SpawnActor<AActor>();
    auto* MeshA = NewObject<UProceduralMeshComponent>(PlatA);
    PlatA->SetRootComponent(MeshA);
    MeshA->RegisterComponent();
    MeshA->CreateMeshSection(0,
        {FVector(-600, -300, 0), FVector(-200, -300, 0), FVector(-200, 300, 0), FVector(-600, 300, 0)},
        {0, 1, 2, 0, 2, 3},
        {FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector},
        {}, {}, {}, true);

    auto* PlatB = W2->SpawnActor<AActor>();
    auto* MeshB = NewObject<UProceduralMeshComponent>(PlatB);
    PlatB->SetRootComponent(MeshB);
    MeshB->RegisterComponent();
    MeshB->CreateMeshSection(0,
        {FVector(200, -300, 0), FVector(600, -300, 0), FVector(600, 300, 0), FVector(200, 300, 0)},
        {0, 1, 2, 0, 2, 3},
        {FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector},
        {}, {}, {}, true);

    auto* Nav2 = W2->GetSubsystem<UNavigationSystemV1>();
    FNavMeshConfig cfg2;
    cfg2.BoundsMin = FVector(-700, -400, -100);
    cfg2.BoundsMax = FVector( 700,  400,  300);
    cfg2.CellSize = 50.0;
    Nav2->BuildNavMesh(W2, cfg2);

    TArray<FVector> gap_path;
    CHECK(!Nav2->FindPathToLocationSynchronously(W2, FVector(-400, 0, 0), FVector(400, 0, 0), gap_path));

    ooovio::Uuid7 link_id = Nav2->AddNavLink(FVector(-250, 0, 0), FVector(250, 0, 0), true, 120.0);
    CHECK(link_id.IsValid());
    CHECK(Nav2->FindPathToLocationSynchronously(W2, FVector(-400, 0, 0), FVector(400, 0, 0), gap_path));
    CHECK(gap_path.Num() >= 2);

    // Dynamic obstacle blocks center of PlatA after incremental RebuildNavMeshRegion
    CHECK(Nav2->IsPointWalkable(FVector(-400, 0, 0)));
    auto* Obs = W2->SpawnActor<AActor>();
    auto* ObsMesh = NewObject<UProceduralMeshComponent>(Obs);
    Obs->SetRootComponent(ObsMesh);
    ObsMesh->RegisterComponent();
    AddBoxMeshSection(ObsMesh, 0, FVector(-420, -40, 0), FVector(-380, 40, 360));
    Nav2->RebuildNavMeshRegion(W2, FBox(FVector(-520, -120, -50), FVector(-280, 120, 360)));
    CHECK(!Nav2->IsPointWalkable(FVector(-400, 0, 0)));
    CHECK(Nav2->IsPointWalkable(FVector(-550, 0, 0)));
}
