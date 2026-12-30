#include "test_framework.h"
#include "GameFramework/GameplayFrameworkExt.h"
#include "ooovio/vio_audio_ext.h"
#include "ooovio/vio_net_replay.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static std::vector<float> MakeStereoSine(float FreqHz, int FrameCount, float Amplitude = 0.5f, int SampleRate = 48000) {
    std::vector<float> buf(static_cast<size_t>(FrameCount) * 2u, 0.0f);
    const double step = 2.0 * PI * static_cast<double>(FreqHz) / static_cast<double>(SampleRate);
    for (int i = 0; i < FrameCount; ++i) {
        const float s = static_cast<float>(std::sin(step * static_cast<double>(i)) * static_cast<double>(Amplitude));
        buf[static_cast<size_t>(i) * 2u + 0u] = s;
        buf[static_cast<size_t>(i) * 2u + 1u] = s;
    }
    return buf;
}

static double StereoRms(const std::vector<float>& buf, int StartFrame = 0, int EndFrame = -1) {
    const int totalFrames = static_cast<int>(buf.size() / 2u);
    const int s = std::max(0, StartFrame);
    const int e = (EndFrame < 0 || EndFrame > totalFrames) ? totalFrames : EndFrame;
    if (e <= s) return 0.0;
    double sum = 0.0;
    for (int f = s; f < e; ++f) {
        const double l = static_cast<double>(buf[static_cast<size_t>(f) * 2u + 0u]);
        const double r = static_cast<double>(buf[static_cast<size_t>(f) * 2u + 1u]);
        sum += 0.5 * (l * l + r * r);
    }
    return std::sqrt(sum / static_cast<double>(e - s));
}

static double MonoRms(const std::vector<float>& buf, int StartIdx = 0) {
    if (static_cast<int>(buf.size()) <= StartIdx) return 0.0;
    double sum = 0.0;
    for (size_t i = static_cast<size_t>(StartIdx); i < buf.size(); ++i) {
        const double v = static_cast<double>(buf[i]);
        sum += v * v;
    }
    return std::sqrt(sum / static_cast<double>(buf.size() - static_cast<size_t>(StartIdx)));
}

static AActor* SpawnPositionedActor(UWorld* World, const FVector& Loc) {
    AActor* actor = World->SpawnActor<AActor>();
    USceneComponent* root = NewObject<USceneComponent>(actor);
    actor->SetRootComponent(root);
    World->RegisterSceneComponent(root);
    actor->SetActorLocation(Loc);
    return actor;
}

} // namespace

// ============================================================================
// 1. FVioFDNReverb — Hadamard FDN Reverb Tail, RT60, Damping & Stereo Spread
// ============================================================================
OOOVIO_TEST(audio_ext_fdn_reverb) {
    FVioFDNReverb shortRev;
    shortRev.RoomSize = 0.5f;
    shortRev.DecayRT60 = 0.6f;
    shortRev.DampingHz = 8000.0f;
    shortRev.WetMix = 1.0f;

    FVioFDNReverb longRev;
    longRev.RoomSize = 0.5f;
    longRev.DecayRT60 = 3.0f;
    longRev.DampingHz = 8000.0f;
    longRev.WetMix = 1.0f;

    // Distinct prime delay lengths
    const auto& delays = shortRev.GetDelayLengths();
    CHECK(delays[0] > 0 && delays[0] < delays[1] && delays[1] < delays[2] && delays[2] < delays[3]);

    // Impulse input (1.0 on L & R at frame 0, silence afterwards)
    constexpr int kFrames = 24000; // 0.5s at 48 kHz
    std::vector<float> shortBuf(static_cast<size_t>(kFrames) * 2u, 0.0f);
    std::vector<float> longBuf(static_cast<size_t>(kFrames) * 2u, 0.0f);
    shortBuf[0] = 1.0f; shortBuf[1] = 0.5f;
    longBuf[0] = 1.0f;  longBuf[1] = 0.5f;

    shortRev.ProcessStereo(shortBuf.data(), kFrames, 48000);
    longRev.ProcessStereo(longBuf.data(), kFrames, 48000);

    // Late reverb tail must be non-zero and longer RT60 must sustain significantly more energy
    const double shortLateRms = StereoRms(shortBuf, 12000, kFrames);
    const double longLateRms = StereoRms(longBuf, 12000, kFrames);
    CHECK(shortLateRms > 1e-4);
    CHECK(longLateRms > shortLateRms * 2.0);

    // Verify stereo decorrelation (L != R in wet tail)
    double diffEnergy = 0.0;
    for (int f = 4000; f < 16000; ++f) {
        const double d = static_cast<double>(longBuf[static_cast<size_t>(f) * 2u] -
                                             longBuf[static_cast<size_t>(f) * 2u + 1u]);
        diffEnergy += d * d;
    }
    CHECK(diffEnergy > 1e-4);

    // Verify Reset clears internal delay lines
    longRev.Reset();
    std::vector<float> silence(4096u * 2u, 0.0f);
    longRev.ProcessStereo(silence.data(), 4096, 48000);
    CHECK_NEAR(StereoRms(silence), 0.0, 1e-9);
}

// ============================================================================
// 2. FVioParametricEQ — LowShelf, MidPeak, HighShelf Frequency Response
// ============================================================================
OOOVIO_TEST(audio_ext_parametric_eq) {
    constexpr int kFrames = 8192;

    // Neutral 0 dB EQ should be transparent
    FVioParametricEQ flatEq;
    auto dry = MakeStereoSine(1000.0f, kFrames, 0.5f);
    auto flatOut = dry;
    flatEq.ProcessStereo(flatOut.data(), kFrames, 48000);
    CHECK_NEAR(StereoRms(flatOut, 1024), StereoRms(dry, 1024), 1e-6);

    // LowShelf +12 dB at 250 Hz boosts 80 Hz sine strongly vs 8000 Hz
    FVioParametricEQ lowBoostEq;
    lowBoostEq.SetLowShelf(250.0f, 12.0f, 0.7071f);
    auto low80 = MakeStereoSine(80.0f, kFrames, 0.25f);
    const double dry80Rms = StereoRms(low80, 2048);
    lowBoostEq.ProcessStereo(low80.data(), kFrames, 48000);
    const double wet80Rms = StereoRms(low80, 2048);
    CHECK(wet80Rms > dry80Rms * 2.5);

    lowBoostEq.Reset();
    auto hi8k = MakeStereoSine(8000.0f, kFrames, 0.25f);
    const double dry8kRms = StereoRms(hi8k, 2048);
    lowBoostEq.ProcessStereo(hi8k.data(), kFrames, 48000);
    CHECK_NEAR(StereoRms(hi8k, 2048), dry8kRms, 0.02);

    // MidPeak -12 dB at 1000 Hz cuts 1000 Hz strongly
    FVioParametricEQ midCutEq;
    midCutEq.SetMidPeak(1000.0f, -12.0f, 1.5f);
    auto mid1k = MakeStereoSine(1000.0f, kFrames, 0.5f);
    const double dry1kRms = StereoRms(mid1k, 2048);
    midCutEq.ProcessStereo(mid1k.data(), kFrames, 48000);
    CHECK(StereoRms(mid1k, 2048) < dry1kRms * 0.4);

    // HighShelf +12 dB at 4000 Hz boosts 10 kHz strongly
    FVioParametricEQ highBoostEq;
    highBoostEq.SetHighShelf(4000.0f, 12.0f, 0.7071f);
    auto hi10k = MakeStereoSine(10000.0f, kFrames, 0.25f);
    const double dry10kRms = StereoRms(hi10k, 2048);
    highBoostEq.ProcessStereo(hi10k.data(), kFrames, 48000);
    CHECK(StereoRms(hi10k, 2048) > dry10kRms * 2.5);
}

// ============================================================================
// 3. FVioDynamicsCompressor — Soft-Knee Compression, Envelope & Makeup Gain
// ============================================================================
OOOVIO_TEST(audio_ext_dynamics_compressor) {
    FVioDynamicsCompressor comp;
    comp.ThresholdDb = -18.0f;
    comp.Ratio = 6.0f;
    comp.AttackMs = 5.0f;
    comp.ReleaseMs = 50.0f;
    comp.MakeupGainDb = 0.0f;
    comp.KneeWidthDb = 4.0f;

    // Quiet signal (-30 dBFS, well below -18 dB threshold) -> ~0 dB GR
    auto quiet = MakeStereoSine(440.0f, 4800, 0.03f);
    const double quietInRms = StereoRms(quiet, 2048);
    comp.ProcessStereo(quiet.data(), 4800, 48000);
    CHECK_NEAR(comp.GetLastGainReductionDb(), 0.0f, 0.05);
    CHECK_NEAR(StereoRms(quiet, 2048), quietInRms, 1e-3);

    // Loud signal (~0 dBFS) -> strong gain reduction
    auto loud = MakeStereoSine(440.0f, 9600, 0.9f);
    const double loudInRms = StereoRms(loud, 4800);
    comp.ProcessStereo(loud.data(), 9600, 48000);
    const double loudOutRms = StereoRms(loud, 4800);
    CHECK(comp.GetLastGainReductionDb() > 8.0f);
    CHECK(loudOutRms < loudInRms * 0.45);

    // Makeup gain restores level
    comp.Reset();
    CHECK_NEAR(comp.GetLastGainReductionDb(), 0.0f, 1e-6);
    comp.MakeupGainDb = 6.0f;
    auto loudMakeup = MakeStereoSine(440.0f, 9600, 0.9f);
    comp.ProcessStereo(loudMakeup.data(), 9600, 48000);
    CHECK(StereoRms(loudMakeup, 4800) > loudOutRms * 1.8);
}

// ============================================================================
// 4. AAudioVolume, UVioAudioSubmix & FVioAudioSubmixGraph
// ============================================================================
OOOVIO_TEST(audio_ext_submix_graph_and_audio_volumes) {
    UWorld* world = NewObject<UWorld>();

    AAudioVolume* hallVol = world->SpawnActor<AAudioVolume>();
    hallVol->SetActorLocation(FVector(0.0, 0.0, 0.0));
    hallVol->BoundsExtent = FVector(500.0, 500.0, 500.0);
    hallVol->FadeRadiusCm = 200.0f;
    hallVol->Priority = 1.0f;
    hallVol->ReverbWetSend = 0.6f;
    hallVol->RoomSize = 0.8f;
    hallVol->DecayRT60 = 2.0f;

    AAudioVolume* boothVol = world->SpawnActor<AAudioVolume>();
    boothVol->SetActorLocation(FVector(100.0, 0.0, 0.0));
    boothVol->BoundsExtent = FVector(150.0, 150.0, 150.0);
    boothVol->FadeRadiusCm = 100.0f;
    boothVol->Priority = 10.0f; // Higher priority overrides hallVol
    boothVol->ReverbWetSend = 0.9f;
    boothVol->RoomSize = 0.3f;
    boothVol->DecayRT60 = 0.5f;

    // Spatial blend weights
    CHECK(hallVol->VolumeId.IsValid() && boothVol->VolumeId.IsValid() && hallVol->VolumeId != boothVol->VolumeId);
    CHECK_NEAR(hallVol->ComputeBlendWeight(FVector(0.0, 0.0, 0.0)), 1.0f, 1e-5);
    const float fadeMid = hallVol->ComputeBlendWeight(FVector(600.0, 0.0, 0.0)); // 100 cm outside 500 extent
    CHECK(fadeMid > 0.4f && fadeMid < 0.6f);
    CHECK_NEAR(hallVol->ComputeBlendWeight(FVector(750.0, 0.0, 0.0)), 0.0f, 1e-5);

    // Submix graph preset buses keyed strictly by UUIDv7
    FVioAudioSubmixGraph graph(48000);
    const ooovio::Uuid7 masterId = graph.GetMasterId();
    const ooovio::Uuid7 sfxId = graph.GetSfxId();
    const ooovio::Uuid7 musicId = graph.GetMusicId();
    const ooovio::Uuid7 ambientId = graph.GetAmbientId();
    const ooovio::Uuid7 voiceId = graph.GetVoiceId();
    CHECK(masterId.IsValid() && sfxId.IsValid() && musicId.IsValid() && ambientId.IsValid() && voiceId.IsValid());
    CHECK(sfxId != musicId && ambientId != voiceId && masterId != sfxId);

    // Custom child submix under SFX + cycle rejection
    const ooovio::Uuid7 weaponSfxId = graph.CreateSubmix(sfxId, "Weapons");
    CHECK(weaponSfxId.IsValid());
    CHECK(graph.FindSubmix(weaponSfxId) != nullptr);
    CHECK(!graph.SetParentSubmix(sfxId, weaponSfxId)); // Would create cycle!

    // Bus muting & gain check (outside all audio volumes -> dry only)
    constexpr int kFrames = 2048;
    std::unordered_map<ooovio::Uuid7, std::vector<float>> inputs;
    inputs[weaponSfxId] = MakeStereoSine(440.0f, kFrames, 0.4f);
    inputs[musicId] = MakeStereoSine(880.0f, kFrames, 0.4f);

    std::vector<const AAudioVolume*> vols = {hallVol, boothVol};
    std::vector<float> outDry;
    graph.ProcessGraph(inputs, kFrames, FVector(5000.0, 0.0, 0.0), vols, outDry);
    CHECK_NEAR(graph.GetLastBlendedReverbWet(), 0.0f, 1e-5);
    const double bothRms = StereoRms(outDry, 256);
    CHECK(bothRms > 0.35);

    // Mute music bus -> only weapon SFX remains
    graph.FindSubmix(musicId)->bMuted = true;
    std::vector<float> outMutedMusic;
    graph.ProcessGraph(inputs, kFrames, FVector(5000.0, 0.0, 0.0), vols, outMutedMusic);
    CHECK(StereoRms(outMutedMusic, 256) < bothRms * 0.8);

    // Listener inside boothVol (Priority=10) -> overrides hallVol (Priority=1)
    graph.FindSubmix(musicId)->bMuted = false;
    graph.FindSubmix(sfxId)->ReverbSend = 1.0f;
    std::vector<float> impulse(static_cast<size_t>(12000) * 2u, 0.0f);
    impulse[0] = 1.0f;
    impulse[1] = 1.0f;
    std::unordered_map<ooovio::Uuid7, std::vector<float>> impIn;
    impIn[sfxId] = impulse;

    std::vector<float> outBooth;
    graph.ProcessGraph(impIn, 12000, FVector(100.0, 0.0, 0.0), vols, outBooth);
    CHECK_NEAR(graph.GetLastBlendedReverbWet(), 0.9f, 1e-4);
    CHECK_NEAR(graph.GetLastBlendedRoomSize(), 0.3f, 1e-4);
    CHECK_NEAR(graph.GetLastBlendedDecayRT60(), 0.5f, 1e-4);
    CHECK(StereoRms(outBooth, 2000, 12000) > 1e-4); // Wet reverb tail present!

    // Listener inside hallVol only (outside boothVol + fade) -> hallVol reverb params apply
    graph.ResetAllDsp();
    std::vector<float> outHall;
    graph.ProcessGraph(impIn, 12000, FVector(-300.0, 0.0, 0.0), vols, outHall);
    CHECK_NEAR(graph.GetLastBlendedReverbWet(), 0.6f, 1e-4);
    CHECK_NEAR(graph.GetLastBlendedRoomSize(), 0.8f, 1e-4);
    CHECK_NEAR(graph.GetLastBlendedDecayRT60(), 2.0f, 1e-4);
    CHECK(StereoRms(outHall, 4000, 12000) > 1e-4);
}

// ============================================================================
// 5. FVioAudioSpatialProcessor — BVH Occlusion, Low-Pass & Doppler Pitch
// ============================================================================
OOOVIO_TEST(audio_ext_spatial_occlusion_and_doppler) {
    UWorld* world = NewObject<UWorld>();

    // Place a solid wall at X = 200, spanning Y in [-200, 200], Z in [-200, 200]
    AActor* wallActor = world->SpawnActor<AActor>();
    UBoxComponent* wallBox = NewObject<UBoxComponent>(wallActor);
    wallActor->SetRootComponent(wallBox);
    wallBox->InitBoxExtent(FVector(20.0, 200.0, 200.0));
    wallBox->SetWorldLocation(FVector(200.0, 0.0, 0.0));
    wallBox->RegisterComponent();

    float occ = 0.0f, cutoff = 0.0f, gain = 0.0f;

    // Open line of sight (both in front of wall)
    FVioAudioSpatialProcessor::EvaluateOcclusion(
        world, FVector(0.0, 0.0, 0.0), FVector(100.0, 0.0, 0.0), 0.0f, 0.0f, occ, cutoff, gain);
    CHECK_NEAR(occ, 0.0f, 1e-5);
    CHECK_NEAR(cutoff, 20000.0f, 1e-2);
    CHECK_NEAR(gain, 1.0f, 1e-5);

    // Fully occluded behind wall center (all 5 shoulder probes blocked)
    FVioAudioSpatialProcessor::EvaluateOcclusion(
        world, FVector(0.0, 0.0, 0.0), FVector(400.0, 0.0, 0.0), 0.0f, 0.0f, occ, cutoff, gain);
    CHECK_NEAR(occ, 1.0f, 1e-5);
    CHECK_NEAR(cutoff, 800.0f, 1e-1);
    CHECK(gain < 0.5f);

    // Partial obstruction at edge of wall (Y = 200 -> some shoulder probes pass!)
    FVioAudioSpatialProcessor::EvaluateOcclusion(
        world, FVector(0.0, 200.0, 0.0), FVector(400.0, 200.0, 0.0), 0.0f, 0.0f, occ, cutoff, gain);
    CHECK(occ > 0.05f && occ < 0.95f);
    CHECK(cutoff > 800.0f && cutoff < 20000.0f);

    // Temporal smoothing over Dt
    float smoothedOcc = 0.0f;
    FVioAudioSpatialProcessor::EvaluateOcclusion(
        world, FVector(0.0, 0.0, 0.0), FVector(400.0, 0.0, 0.0), 0.0f, 0.05f, smoothedOcc, cutoff, gain);
    CHECK(smoothedOcc > 0.1f && smoothedOcc < 0.9f);

    // One-pole low-pass filter attenuates 8 kHz much more than 100 Hz at 800 Hz cutoff
    std::vector<float> lowTone(4096);
    std::vector<float> highTone(4096);
    for (int i = 0; i < 4096; ++i) {
        lowTone[static_cast<size_t>(i)] = static_cast<float>(std::sin(2.0 * PI * 100.0 * i / 48000.0));
        highTone[static_cast<size_t>(i)] = static_cast<float>(std::sin(2.0 * PI * 8000.0 * i / 48000.0));
    }
    float lpState1 = 0.0f, lpState2 = 0.0f;
    FVioAudioSpatialProcessor::ApplyOnePoleLowPass(lowTone.data(), 4096, 800.0f, lpState1, 48000);
    FVioAudioSpatialProcessor::ApplyOnePoleLowPass(highTone.data(), 4096, 800.0f, lpState2, 48000);
    CHECK(MonoRms(lowTone, 1024) > 0.6);
    CHECK(MonoRms(highTone, 1024) < 0.15);

    // Doppler pitch shift
    const FVector lPos(0.0, 0.0, 0.0);
    const FVector sPos(1000.0, 0.0, 0.0);
    // Source approaching listener along -X
    const float pitchApproach = FVioAudioSpatialProcessor::ComputeDopplerPitch(
        lPos, FVector::ZeroVector, sPos, FVector(-3430.0, 0.0, 0.0));
    CHECK(pitchApproach > 1.09f && pitchApproach < 1.13f); // 1 / 0.9 = 1.111
    // Source receding along +X
    const float pitchRecede = FVioAudioSpatialProcessor::ComputeDopplerPitch(
        lPos, FVector::ZeroVector, sPos, FVector(3430.0, 0.0, 0.0));
    CHECK(pitchRecede > 0.89f && pitchRecede < 0.93f); // 1 / 1.1 = 0.909
    // Co-moving at identical velocity -> 1.0
    const float pitchSame = FVioAudioSpatialProcessor::ComputeDopplerPitch(
        lPos, FVector(1000.0, 0.0, 0.0), sPos, FVector(1000.0, 0.0, 0.0));
    CHECK_NEAR(pitchSame, 1.0f, 1e-5);
    // Extreme velocity clamping [0.25, 4.0]
    const float pitchMax = FVioAudioSpatialProcessor::ComputeDopplerPitch(
        lPos, FVector(50000.0, 0.0, 0.0), sPos, FVector(-50000.0, 0.0, 0.0));
    CHECK_NEAR(pitchMax, 4.0f, 1e-5);
    const float pitchMin = FVioAudioSpatialProcessor::ComputeDopplerPitch(
        lPos, FVector(-50000.0, 0.0, 0.0), sPos, FVector(50000.0, 0.0, 0.0));
    CHECK_NEAR(pitchMin, 0.25f, 1e-5);
}

// ============================================================================
// 6. FVioPolySynth — Waveforms, FM, LFO, ADSR & Polyphonic Voice Lifecycle
// ============================================================================
OOOVIO_TEST(audio_ext_poly_synth) {
    FVioPolySynth synth;

    // Test every waveform produces clean non-zero bounded stereo output
    const EVioSynthWaveform waveforms[6] = {
        EVioSynthWaveform::Sine,
        EVioSynthWaveform::Saw,
        EVioSynthWaveform::Square,
        EVioSynthWaveform::Triangle,
        EVioSynthWaveform::WhiteNoise,
        EVioSynthWaveform::PinkNoise
    };

    for (EVioSynthWaveform wf : waveforms) {
        FVioPolySynth s;
        FVioSynthPatch patch;
        patch.Waveform = wf;
        patch.AttackS = 0.005f;
        patch.DecayS = 0.02f;
        patch.Sustain = 0.8f;
        patch.ReleaseS = 0.02f;
        patch.FilterCutoffHz = 16000.0f;
        const ooovio::Uuid7 vId = s.NoteOn(440.0f, 0.9f, patch);
        CHECK(vId.IsValid());
        CHECK_EQ(s.ActiveVoiceCount(), 1u);

        std::vector<float> buf(2400u * 2u, 0.0f);
        s.RenderStereo(buf.data(), 2400, 48000);
        const double rms = StereoRms(buf, 400);
        CHECK(rms > 0.02 && rms < 1.5);
    }

    // Polyphonic FM + LFO + ADSR release auto-cleanup
    FVioSynthPatch fmPatch;
    fmPatch.Waveform = EVioSynthWaveform::Sine;
    fmPatch.AttackS = 0.01f;
    fmPatch.DecayS = 0.02f;
    fmPatch.Sustain = 0.7f;
    fmPatch.ReleaseS = 0.03f;
    fmPatch.FmRatio = 2.0f;
    fmPatch.FmIndex = 3.0f;
    fmPatch.LfoRateHz = 6.0f;
    fmPatch.LfoDepth = 0.03f;
    fmPatch.Pan = -0.5f;

    const ooovio::Uuid7 v1 = synth.NoteOn(261.63f, 0.8f, fmPatch);
    fmPatch.Pan = 0.5f;
    const ooovio::Uuid7 v2 = synth.NoteOn(329.63f, 0.8f, fmPatch);
    CHECK(v1.IsValid() && v2.IsValid() && v1 != v2);
    CHECK_EQ(synth.ActiveVoiceCount(), 2u);

    std::vector<float> block(2400u * 2u, 0.0f);
    synth.RenderStereo(block.data(), 2400, 48000); // 50ms -> attack & decay complete, in sustain
    CHECK(StereoRms(block, 1200) > 0.1);

    CHECK(synth.NoteOff(v1));
    synth.RenderStereo(block.data(), 2400, 48000); // 50ms > 30ms release -> v1 finished, v2 still sustaining
    CHECK(!synth.IsVoiceActive(v1));
    CHECK(synth.IsVoiceActive(v2));
    CHECK_EQ(synth.ActiveVoiceCount(), 1u);

    synth.AllNotesOff();
    synth.RenderStereo(block.data(), 2400, 48000);
    CHECK_EQ(synth.ActiveVoiceCount(), 0u);
}

// ============================================================================
// 7. USoundCue & FVioSoundConcurrencyManager
// ============================================================================
OOOVIO_TEST(audio_ext_sound_cue_and_concurrency) {
    USoundWave* w1 = NewObject<USoundWave>();
    USoundWave* w2 = NewObject<USoundWave>();
    USoundWave* w3 = NewObject<USoundWave>();
    w1->GenerateSineWave(220.0f, 0.1f);
    w2->GenerateSineWave(440.0f, 0.1f);
    w3->GenerateSineWave(880.0f, 0.1f);

    // Build cue: Looping -> Modulator -> Mixer(Random(w1, w2), w3)
    USoundCue* cue = NewObject<USoundCue>();
    const ooovio::Uuid7 nW1 = cue->AddWavePlayerNode(w1);
    const ooovio::Uuid7 nW2 = cue->AddWavePlayerNode(w2);
    const ooovio::Uuid7 nW3 = cue->AddWavePlayerNode(w3);
    const ooovio::Uuid7 nRand = cue->AddRandomNode({nW1, nW2}, {0.75f, 0.25f});
    const ooovio::Uuid7 nMix = cue->AddMixerNode({nRand, nW3});
    const ooovio::Uuid7 nMod = cue->AddModulatorNode(nMix, 0.5f, 0.9f, 0.85f, 1.15f);
    const ooovio::Uuid7 nLoop = cue->AddLoopingNode(nMod, true, 0);
    cue->SetRootNode(nLoop);

    float volA = 0.0f, pitchA = 0.0f;
    std::vector<const USoundWave*> wavesA;
    bool loopingA = false;
    CHECK(cue->EvaluateSoundCue(12345ULL, volA, pitchA, wavesA, &loopingA));
    CHECK(loopingA);
    CHECK_EQ(wavesA.size(), 2u);
    CHECK(volA >= 0.5f && volA <= 0.9f);
    CHECK(pitchA >= 0.85f && pitchA <= 1.15f);
    CHECK(wavesA[1] == w3);

    // Deterministic repeatability for same seed
    float volB = 0.0f, pitchB = 0.0f;
    std::vector<const USoundWave*> wavesB;
    CHECK(cue->EvaluateSoundCue(12345ULL, volB, pitchB, wavesB));
    CHECK_NEAR(volA, volB, 1e-6);
    CHECK_NEAR(pitchA, pitchB, 1e-6);
    CHECK(wavesA == wavesB);

    // Weighted random picks both branches across seeds
    int c1 = 0, c2 = 0;
    for (uint64_t seed = 1; seed <= 200; ++seed) {
        float v = 0.0f, p = 0.0f;
        std::vector<const USoundWave*> ws;
        CHECK(cue->EvaluateSoundCue(seed, v, p, ws));
        if (ws[0] == w1) ++c1;
        else if (ws[0] == w2) ++c2;
    }
    CHECK(c1 > c2 && c2 > 15);

    // Concurrency manager — StopOldest, StopQuietest, PreventNew (all UUIDv7-keyed)
    FVioSoundConcurrencyManager cm;
    const ooovio::Uuid7 gOldest = cm.CreateGroup(2, EVioConcurrencyPolicy::StopOldest);
    const ooovio::Uuid7 gQuietest = cm.CreateGroup(2, EVioConcurrencyPolicy::StopQuietest);
    const ooovio::Uuid7 gPrevent = cm.CreateGroup(2, EVioConcurrencyPolicy::PreventNew);

    const ooovio::Uuid7 vA = ooovio::Uuid7::New();
    const ooovio::Uuid7 vB = ooovio::Uuid7::New();
    const ooovio::Uuid7 vC = ooovio::Uuid7::New();
    const ooovio::Uuid7 vD = ooovio::Uuid7::New();
    ooovio::Uuid7 evicted;

    // StopOldest
    CHECK(cm.RequestVoiceSlot(gOldest, vA, 1.0f, 1.0, &evicted));
    CHECK(evicted.IsNil());
    CHECK(cm.RequestVoiceSlot(gOldest, vB, 0.5f, 2.0, &evicted));
    CHECK(cm.RequestVoiceSlot(gOldest, vC, 0.2f, 3.0, &evicted));
    CHECK(evicted == vA);
    CHECK(!cm.IsVoiceActive(gOldest, vA));
    CHECK(cm.IsVoiceActive(gOldest, vB) && cm.IsVoiceActive(gOldest, vC));

    // StopQuietest
    CHECK(cm.RequestVoiceSlot(gQuietest, vA, 0.9f, 1.0, &evicted));
    CHECK(cm.RequestVoiceSlot(gQuietest, vB, 0.3f, 2.0, &evicted));
    // Quieter than all active (0.1 < 0.3) -> rejected
    CHECK(!cm.RequestVoiceSlot(gQuietest, vD, 0.1f, 3.0, &evicted));
    CHECK(evicted.IsNil());
    // Louder than quietest (0.6 >= 0.3) -> evicts vB
    CHECK(cm.RequestVoiceSlot(gQuietest, vC, 0.6f, 4.0, &evicted));
    CHECK(evicted == vB);
    CHECK(cm.IsVoiceActive(gQuietest, vA) && cm.IsVoiceActive(gQuietest, vC));

    // PreventNew
    CHECK(cm.RequestVoiceSlot(gPrevent, vA, 0.5f, 1.0, &evicted));
    CHECK(cm.RequestVoiceSlot(gPrevent, vB, 0.5f, 2.0, &evicted));
    CHECK(!cm.RequestVoiceSlot(gPrevent, vC, 1.0f, 3.0, &evicted));
    CHECK(evicted.IsNil());
    CHECK(cm.ReleaseVoiceSlot(gPrevent, vA));
    CHECK(cm.RequestVoiceSlot(gPrevent, vC, 1.0f, 4.0, &evicted));
    CHECK_EQ(cm.GetActiveVoiceCount(gPrevent), 2u);
}

// ============================================================================
// 8. VioLZ Compression / Decompression Round-Trip (native VioLzDecompress)
// ============================================================================
OOOVIO_TEST(net_ext_violz_roundtrip) {
    // 1. Repetitive structured data (simulating actor replay frames)
    std::vector<uint8_t> raw;
    raw.reserve(32768);
    for (int i = 0; i < 1024; ++i) {
        const char pattern[32] = "OOOVIO_REPLAY_FRAME_STATE_DATA_";
        for (int j = 0; j < 31; ++j) raw.push_back(static_cast<uint8_t>(pattern[j]));
        raw.push_back(static_cast<uint8_t>(i & 0xFF));
    }

    std::vector<uint8_t> compressed;
    CHECK(ooovio::VioLZCompress(raw.data(), raw.size(), compressed));
    CHECK(compressed.size() < raw.size() / 2u); // Genuine LZ77 compression!

    std::vector<uint8_t> decoded;
    CHECK(ooovio::VioLZDecompress(compressed.data(), compressed.size(), raw.size(), decoded));
    CHECK(decoded == raw);

    // 2. Constant fill buffer (6-byte fill quantum)
    std::vector<uint8_t> constantBuf(10000, 0x5Au);
    std::vector<uint8_t> constComp, constDec;
    CHECK(ooovio::VioLZCompress(constantBuf.data(), constantBuf.size(), constComp));
    CHECK(constComp.size() < 32u);
    CHECK(ooovio::VioLZDecompress(constComp.data(), constComp.size(), constantBuf.size(), constDec));
    CHECK(constDec == constantBuf);

    // 3. Multi-block (> 256 KiB) mixed repetitive + pseudo-random payload
    std::vector<uint8_t> largeRaw(300000);
    uint32_t x = 0x12345678u;
    for (size_t i = 0; i < largeRaw.size(); ++i) {
        if ((i & 0xFFu) < 200u) {
            largeRaw[i] = static_cast<uint8_t>((i & 0x1Fu) + 32u);
        } else {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            largeRaw[i] = static_cast<uint8_t>(x & 0xFFu);
        }
    }
    std::vector<uint8_t> largeComp, largeDec;
    CHECK(ooovio::VioLZCompress(largeRaw.data(), largeRaw.size(), largeComp));
    CHECK(largeComp.size() < largeRaw.size());
    CHECK(ooovio::VioLZDecompress(largeComp.data(), largeComp.size(), largeRaw.size(), largeDec));
    CHECK(largeDec == largeRaw);
}

// ============================================================================
// 9. FVioPacketFragmenter & FVioCongestionController
// ============================================================================
OOOVIO_TEST(net_ext_fragmenter_and_congestion_controller) {
    FVioPacketFragmenter frag;
    const ooovio::Uuid7 msgId = ooovio::Uuid7::New();

    std::vector<uint8_t> payload(1500);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    }

    std::vector<std::vector<uint8_t>> fragments;
    constexpr size_t kMtu = 256;
    CHECK(frag.Fragment(msgId, payload, kMtu, fragments));
    CHECK(fragments.size() >= 6u);
    for (const auto& f : fragments) {
        CHECK(f.size() <= kMtu);
    }

    // Deliver out of order with duplicates
    ooovio::Uuid7 outId;
    std::vector<uint8_t> reassembled;
    CHECK(!frag.ReceiveFragment(fragments[3], 1.0, outId, reassembled));
    CHECK(!frag.ReceiveFragment(fragments[3], 1.1, outId, reassembled)); // duplicate suppressed
    CHECK(!frag.ReceiveFragment(fragments[0], 1.2, outId, reassembled));
    for (size_t i = fragments.size(); i-- > 1; ) {
        if (i == 3) continue;
        const bool done = frag.ReceiveFragment(fragments[i], 1.3 + static_cast<double>(i) * 0.01, outId, reassembled);
        if (i == 1) {
            CHECK(done);
        } else {
            CHECK(!done);
        }
    }
    CHECK(outId == msgId);
    CHECK(reassembled == payload);

    // Late duplicate after completion must be suppressed
    CHECK(!frag.ReceiveFragment(fragments[2], 2.0, outId, reassembled));

    // Stale incomplete message pruning
    const ooovio::Uuid7 staleId = ooovio::Uuid7::New();
    std::vector<std::vector<uint8_t>> staleFrags;
    CHECK(frag.Fragment(staleId, payload, kMtu, staleFrags));
    CHECK(!frag.ReceiveFragment(staleFrags[0], 10.0, outId, reassembled));
    CHECK_EQ(frag.PendingMessageCount(), 1u);
    CHECK_EQ(frag.PruneStale(12.0, 5.0), 0u);
    CHECK_EQ(frag.PruneStale(16.0, 5.0), 1u);
    CHECK_EQ(frag.PendingMessageCount(), 0u);

    // Congestion Controller — EWMA RTT, Sliding-Window Loss & AIMD Rate Control
    FVioCongestionController cc;
    const double initialRate = cc.GetTargetSendRateBytesPerSec();

    // 10 healthy acks at ~40 ms RTT -> additive increase & RTT convergence
    for (uint32_t seq = 1; seq <= 10; ++seq) {
        const double tSend = static_cast<double>(seq) * 0.1;
        cc.OnPacketSent(seq, tSend, 500);
        cc.OnPacketAcked(seq, tSend + 0.040);
    }
    CHECK(cc.HasRttSample());
    CHECK_NEAR(cc.GetSmoothedRttMs(), 40.0, 0.5);
    CHECK_NEAR(cc.GetPacketLossRatio(), 0.0, 1e-6);
    CHECK(cc.GetTargetSendRateBytesPerSec() > initialRate + 10000.0);
    CHECK_EQ(cc.GetInFlightCount(), 0u);

    // Packet loss -> multiplicative decrease (0.5x) & non-zero loss ratio
    const double rateBeforeLoss = cc.GetTargetSendRateBytesPerSec();
    cc.OnPacketSent(11, 2.0, 500);
    cc.OnPacketLost(11, 2.2);
    CHECK_NEAR(cc.GetTargetSendRateBytesPerSec(), rateBeforeLoss * 0.5, 1e-3);
    CHECK(cc.GetPacketLossRatio() > 0.08 && cc.GetPacketLossRatio() < 0.11);
}

// ============================================================================
// 10. UVioNetSession — Multi-Client Handshake, Relevancy, Dormancy, Timeout & UDP
// ============================================================================
OOOVIO_TEST(net_ext_unified_session_multi_client_and_dormancy) {
    uint8_t sharedKey[VioNetCrypto::kKeyBytes]{};
    uint8_t wrongKey[VioNetCrypto::kKeyBytes]{};
    for (size_t i = 0; i < VioNetCrypto::kKeyBytes; ++i) {
        sharedKey[i] = static_cast<uint8_t>(0x30u + i);
        wrongKey[i] = static_cast<uint8_t>(0xA0u + i);
    }

    UWorld* serverWorld = NewObject<UWorld>();
    UWorld* client1World = NewObject<UWorld>();
    UWorld* client2World = NewObject<UWorld>();

    AActor* nearActor = SpawnPositionedActor(serverWorld, FVector(100.0, 0.0, 0.0));
    AActor* farActor = SpawnPositionedActor(serverWorld, FVector(20000.0, 0.0, 0.0));
    AActor* dormantAllActor = SpawnPositionedActor(serverWorld, FVector(150.0, 0.0, 0.0));
    AActor* dormantInitActor = SpawnPositionedActor(serverWorld, FVector(180.0, 0.0, 0.0));

    UVioNetSession* server = NewObject<UVioNetSession>();
    server->StartServer(sharedKey, 2000.0);
    server->MtuBytes = 128; // Force multi-fragment packets!
    server->ClientTimeoutSeconds = 3.0;
    server->SetActorRelevancy(nearActor->ObjectId, 2000.0f, 1.0f);
    server->SetActorRelevancy(farActor->ObjectId, 2000.0f, 1.0f);
    server->SetActorRelevancy(dormantAllActor->ObjectId, 2000.0f, 1.0f);
    server->SetActorRelevancy(dormantInitActor->ObjectId, 2000.0f, 1.0f);
    server->SetActorDormancy(dormantAllActor->ObjectId, EVioNetDormancy::DormantAll);
    server->SetActorDormancy(dormantInitActor->ObjectId, EVioNetDormancy::DormantInitial);

    UVioNetSession* client1 = NewObject<UVioNetSession>();
    UVioNetSession* client2 = NewObject<UVioNetSession>();
    UVioNetSession* badClient = NewObject<UVioNetSession>();
    client1->MtuBytes = 128;
    client2->MtuBytes = 128;

    CHECK(client1->ConnectLoopbackToServer(server, sharedKey));
    CHECK(client2->ConnectLoopbackToServer(server, sharedKey));
    CHECK(badClient->ConnectLoopbackToServer(server, wrongKey));

    client1->SetClientViewPosition(FVector(0.0, 0.0, 0.0));
    client2->SetClientViewPosition(FVector(20000.0, 0.0, 0.0));

    // Drive 3-step encrypted handshake (Connect -> Challenge -> Accept)
    double t = 0.0;
    for (int step = 0; step < 5; ++step) {
        t += 0.05;
        client1->TickClient(client1World, t);
        client2->TickClient(client2World, t);
        badClient->TickClient(nullptr, t);
        server->TickServer(serverWorld, t);
    }

    CHECK(client1->IsClientConnected());
    CHECK(client2->IsClientConnected());
    CHECK(!badClient->IsClientConnected()); // Wrong shared key rejected!
    CHECK_EQ(server->GetConnectedClientCount(), 2u);

    // Pump replication ticks so spatial relevancy + dormancy apply
    for (int step = 0; step < 3; ++step) {
        t += 0.1;
        client1->TickClient(client1World, t);
        client2->TickClient(client2World, t);
        server->TickServer(serverWorld, t);
        client1->TickClient(client1World, t + 0.02);
        client2->TickClient(client2World, t + 0.02);
    }

    // Spatial relevancy: client1 sees nearActor, NOT farActor; client2 sees farActor, NOT nearActor
    AActor* c1Near = client1->FindReplicatedActorOnClient(nearActor->ObjectId);
    CHECK(c1Near != nullptr);
    CHECK_NEAR(c1Near->GetActorLocation().X, 100.0, 0.1);
    CHECK(client1->FindReplicatedActorOnClient(farActor->ObjectId) == nullptr);

    AActor* c2Far = client2->FindReplicatedActorOnClient(farActor->ObjectId);
    CHECK(c2Far != nullptr);
    CHECK_NEAR(c2Far->GetActorLocation().X, 20000.0, 0.1);
    CHECK(client2->FindReplicatedActorOnClient(nearActor->ObjectId) == nullptr);

    // Dormancy checks:
    // - DormantAll: never replicated until FlushNetDormancy
    CHECK(client1->FindReplicatedActorOnClient(dormantAllActor->ObjectId) == nullptr);
    CHECK_EQ(server->GetServerReplicatedActorSendCount(dormantAllActor->ObjectId), 0u);

    // - DormantInitial: replicated exactly ONCE to client1 (not repeatedly on every tick)
    CHECK(client1->FindReplicatedActorOnClient(dormantInitActor->ObjectId) != nullptr);
    CHECK_EQ(server->GetServerReplicatedActorSendCount(dormantInitActor->ObjectId), 1u);

    // Flush dormancy on both -> both replicate updated locations on next tick
    dormantAllActor->SetActorLocation(FVector(250.0, 10.0, 0.0));
    dormantInitActor->SetActorLocation(FVector(280.0, 20.0, 0.0));
    server->FlushNetDormancy(dormantAllActor->ObjectId);
    server->FlushNetDormancy(dormantInitActor->ObjectId);
    t += 0.1;
    server->TickServer(serverWorld, t);
    client1->TickClient(client1World, t + 0.01);

    AActor* c1DormantAll = client1->FindReplicatedActorOnClient(dormantAllActor->ObjectId);
    AActor* c1DormantInit = client1->FindReplicatedActorOnClient(dormantInitActor->ObjectId);
    CHECK(c1DormantAll != nullptr);
    CHECK_NEAR(c1DormantAll->GetActorLocation().X, 250.0, 0.1);
    CHECK(c1DormantInit != nullptr);
    CHECK_NEAR(c1DormantInit->GetActorLocation().X, 280.0, 0.1);
    CHECK_EQ(server->GetServerReplicatedActorSendCount(dormantAllActor->ObjectId), 1u);
    CHECK_EQ(server->GetServerReplicatedActorSendCount(dormantInitActor->ObjectId), 2u);

    // Fragmented encrypted custom message (> 4x MTU) client1 -> server -> client2
    std::vector<uint8_t> bigMsg(600);
    for (size_t i = 0; i < bigMsg.size(); ++i) bigMsg[i] = static_cast<uint8_t>(i & 0xFFu);
    const ooovio::Uuid7 sentId = client1->SendMessageToServer(bigMsg);
    CHECK(sentId.IsValid());
    t += 0.05;
    server->TickServer(serverWorld, t);
    std::vector<FVioNetCustomMessage> srvMsgs;
    server->DrainReceivedMessages(srvMsgs);
    CHECK_EQ(srvMsgs.size(), 1u);
    CHECK(srvMsgs[0].MessageId == sentId);
    CHECK(srvMsgs[0].SenderClientId == client1->GetLocalClientId());
    CHECK(srvMsgs[0].Payload == bigMsg);

    // Heartbeat timeout detection: advance time without ticking client2
    t += 4.0;
    client1->TickClient(client1World, t);
    server->TickServer(serverWorld, t);
    CHECK(server->IsClientConnectedOnServer(client1->GetLocalClientId()));
    CHECK(!server->IsClientConnectedOnServer(client2->GetLocalClientId()));
    CHECK_EQ(server->GetClientStateOnServer(client2->GetLocalClientId()), EVioHandshakeState::TimedOut);
    CHECK_EQ(server->GetTimedOutClientCount(), 1u);

    delete badClient;
    delete client2;
    delete client1;
    delete server;
}

// ============================================================================
// 11. UVioReplayDriver — Keyframes, Deltas, Scrubbing, Speed & Authenticated File I/O
// ============================================================================
OOOVIO_TEST(net_ext_replay_driver_scrubbing_and_persistence) {
    UWorld* recWorld = NewObject<UWorld>();
    AActor* hero = SpawnPositionedActor(recWorld, FVector(0.0, 0.0, 0.0));
    AActor* staticProp = SpawnPositionedActor(recWorld, FVector(500.0, 500.0, 0.0));
    AActor* tempCrate = nullptr;
    ooovio::Uuid7 crateId;

    UVioReplayDriver* recorder = NewObject<UVioReplayDriver>();
    recorder->StartRecording(recWorld, 1.0f); // Keyframe every 1.0s

    // Record 30 steps of 0.1s = 3.0s total (keyframes at t=0.0, 1.0, 2.0, 3.0)
    for (int step = 1; step <= 30; ++step) {
        const double curT = static_cast<double>(step) * 0.1;
        hero->SetActorLocation(FVector(curT * 100.0, 0.0, 0.0));
        hero->SetActorRotation(FRotator(0.0, curT * 30.0, 0.0));

        if (step == 12) {
            tempCrate = SpawnPositionedActor(recWorld, FVector(900.0, 100.0, 50.0));
            crateId = tempCrate->ObjectId;
        }
        if (step == 18 && tempCrate) {
            tempCrate->SetActorHiddenInGame(true);
        }
        if (step == 24 && tempCrate) {
            tempCrate->MarkAsGarbage();
            const int32 idx = recWorld->Actors.Find(tempCrate);
            if (idx != INDEX_NONE) recWorld->Actors.RemoveAt(idx);
            tempCrate = nullptr;
        }

        recorder->RecordFrame(recWorld, 0.1f);
    }
    recorder->StopRecording();

    CHECK_EQ(recorder->GetFrameCount(), 31u);
    CHECK_EQ(recorder->GetKeyframeCount(), 4u); // t=0.0, 1.0, 2.0, 3.0
    CHECK_NEAR(recorder->GetDurationSeconds(), 3.0, 1e-4);

    // Verify delta frames omit unchanged staticProp!
    const auto& frames = recorder->GetFrames();
    CHECK(frames[0].bIsKeyframe);
    CHECK(!frames[1].bIsKeyframe);
    CHECK_EQ(frames[1].SpawnedOrUpdatedActors.size(), 1u); // Only hero moved!
    CHECK(frames[1].SpawnedOrUpdatedActors[0].ActorId == hero->ObjectId);
    CHECK(!frames[24].bIsKeyframe);
    CHECK_EQ(frames[24].DestroyedActorIds.size(), 1u);
    CHECK(frames[24].DestroyedActorIds[0] == crateId);

    // Save to file with VioLZ compression + BLAKE3 integrity digest
    const std::string replayPath = ooovio_test::TempFilePath("ooovio_test_replay_" + recorder->GetRecordingId().ToString() + ".vior");
    CHECK(recorder->SaveToFile(replayPath));
    CHECK(!recorder->GetLastFileDigest().IsZero());
    CHECK(recorder->GetLastCompressedBytes() < recorder->GetLastRawBytes());

    // Load into a fresh replay driver and play back in a brand-new UWorld
    UVioReplayDriver* player = NewObject<UVioReplayDriver>();
    CHECK(player->LoadFromFile(replayPath));
    CHECK(player->GetRecordingId() == recorder->GetRecordingId());
    CHECK_EQ(player->GetFrameCount(), 31u);
    CHECK_EQ(player->GetKeyframeCount(), 4u);
    CHECK(player->GetLastFileDigest() == recorder->GetLastFileDigest());

    UWorld* playWorld = NewObject<UWorld>();
    player->StartPlayback(playWorld);
    AActor* pHero = player->FindPlaybackActor(hero->ObjectId);
    AActor* pProp = player->FindPlaybackActor(staticProp->ObjectId);
    CHECK(pHero != nullptr && pProp != nullptr);
    CHECK_NEAR(pHero->GetActorLocation().X, 0.0, 1e-3);
    CHECK(player->FindPlaybackActor(crateId) == nullptr);

    // Forward playback at 2.0x speed for 0.75s -> t = 1.5s (hero at X=150, crate spawned & visible)
    player->SetPlaybackSpeed(2.0f);
    player->TickPlayback(playWorld, 0.75f);
    CHECK_NEAR(player->GetPlaybackTimeSeconds(), 1.5, 1e-4);
    CHECK_NEAR(pHero->GetActorLocation().X, 150.0, 0.5);
    AActor* pCrate = player->FindPlaybackActor(crateId);
    CHECK(pCrate != nullptr && !pCrate->bHidden);

    // Pause check
    player->SetPaused(true);
    player->TickPlayback(playWorld, 0.5f);
    CHECK_NEAR(player->GetPlaybackTimeSeconds(), 1.5, 1e-4);
    player->SetPaused(false);

    // Seek forward to t = 2.6s (after crate destroyed at t = 2.4s)
    CHECK(player->SeekToTime(playWorld, 2.6));
    CHECK_NEAR(pHero->GetActorLocation().X, 260.0, 0.5);
    CHECK(player->FindPlaybackActor(crateId) == nullptr);

    // Seek backward across keyframe boundary to t = 1.9s (crate re-spawns and is hidden!)
    CHECK(player->SeekToTime(playWorld, 1.9));
    CHECK_NEAR(pHero->GetActorLocation().X, 190.0, 0.5);
    pCrate = player->FindPlaybackActor(crateId);
    CHECK(pCrate != nullptr && pCrate->bHidden);

    // Seek all the way back to t = 0.5s (before crate spawned -> crate gone again!)
    CHECK(player->SeekToTime(playWorld, 0.5));
    CHECK_NEAR(pHero->GetActorLocation().X, 50.0, 0.5);
    CHECK(player->FindPlaybackActor(crateId) == nullptr);

    // Tamper 1 byte in saved replay file -> LoadFromFile MUST fail BLAKE3 / VioLZ verification!
    {
        std::fstream fs(replayPath, std::ios::binary | std::ios::in | std::ios::out);
        CHECK(fs.is_open());
        fs.seekg(50, std::ios::beg);
        char b = 0;
        fs.read(&b, 1);
        b ^= static_cast<char>(0xFF);
        fs.seekp(50, std::ios::beg);
        fs.write(&b, 1);
    }
    UVioReplayDriver* tamperedPlayer = NewObject<UVioReplayDriver>();
    CHECK(!tamperedPlayer->LoadFromFile(replayPath));

    std::remove(replayPath.c_str());
    delete tamperedPlayer;
    delete player;
    delete recorder;
}
