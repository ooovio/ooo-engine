#include "ooovio/vio_audio_ext.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

bool IsPrime(size_t n) {
    if (n < 2) return false;
    if (n == 2 || n == 3) return true;
    if ((n % 2) == 0 || (n % 3) == 0) return false;
    for (size_t i = 5; i * i <= n; i += 6) {
        if ((n % i) == 0 || (n % (i + 2)) == 0) return false;
    }
    return true;
}

size_t NextPrime(size_t n) {
    if (n <= 2) return 2;
    if ((n & 1u) == 0) ++n;
    while (!IsPrime(n)) n += 2;
    return n;
}

inline uint64_t SplitMix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline float Uniform01(uint64_t& state) {
    const uint64_t r = SplitMix64(state);
    return static_cast<float>((r >> 40) * (1.0 / 16777216.0));
}

} // namespace

// ============================================================================
// 1. FVioFDNReverb
// ============================================================================
FVioFDNReverb::FVioFDNReverb() {
    ConfigureForRateAndSize(48000);
}

void FVioFDNReverb::ConfigureForRateAndSize(int SampleRate) {
    const int sr = std::max(8000, SampleRate);
    const float clampedRoom = FMath::Clamp(RoomSize, 0.1f, 2.0f);

    if (sr == CachedSampleRate_ && std::fabs(clampedRoom - CachedRoomSize_) < 1e-4f) {
        return;
    }

    static constexpr std::array<size_t, kNumLines> kBasePrimes48k = {1499, 1997, 2503, 3083};
    const double scale = (static_cast<double>(sr) / 48000.0) * static_cast<double>(clampedRoom);

    for (int i = 0; i < kNumLines; ++i) {
        size_t target = static_cast<size_t>(std::max(32.0, std::round(static_cast<double>(kBasePrimes48k[i]) * scale)));
        size_t primeLen = NextPrime(target);
        // Ensure distinct coprime lengths even for tiny room sizes
        for (int j = 0; j < i; ++j) {
            if (primeLen <= DelayLengths_[j]) {
                primeLen = NextPrime(DelayLengths_[j] + 2);
            }
        }
        DelayLengths_[i] = primeLen;
        if (DelayLines_[i].size() < primeLen) {
            DelayLines_[i].resize(primeLen, 0.0f);
        }
        if (WriteHeads_[i] >= primeLen) {
            WriteHeads_[i] %= primeLen;
        }
    }

    CachedSampleRate_ = sr;
    CachedRoomSize_ = clampedRoom;
}

void FVioFDNReverb::Reset() {
    for (int i = 0; i < kNumLines; ++i) {
        std::fill(DelayLines_[i].begin(), DelayLines_[i].end(), 0.0f);
        WriteHeads_[i] = 0;
        DampStates_[i] = 0.0f;
    }
}

void FVioFDNReverb::ProcessStereo(float* ioInterleaved, int FrameCount, int SampleRate) {
    if (!ioInterleaved || FrameCount <= 0) return;

    const int sr = std::max(8000, SampleRate);
    ConfigureForRateAndSize(sr);

    const float rt60 = FMath::Clamp(DecayRT60, 0.05f, 20.0f);
    const float dampHz = FMath::Clamp(DampingHz, 200.0f, static_cast<float>(sr) * 0.45f);
    const float wet = FMath::Clamp(WetMix, 0.0f, 1.0f);
    const float dry = 1.0f - wet;

    // One-pole low-pass coefficient inside each feedback delay loop
    const float dampAlpha = 1.0f - std::exp(-static_cast<float>(kTwoPi) * dampHz / static_cast<float>(sr));

    // Exact per-line RT60 decay gain: g_i = 10^(-3 * M_i / (Fs * RT60))
    std::array<float, kNumLines> lineGains{};
    for (int i = 0; i < kNumLines; ++i) {
        const double exponent = -3.0 * static_cast<double>(DelayLengths_[i]) /
                                (static_cast<double>(sr) * static_cast<double>(rt60));
        lineGains[i] = static_cast<float>(FMath::Clamp(std::pow(10.0, exponent), 0.0, 0.995));
    }

    for (int f = 0; f < FrameCount; ++f) {
        const float xL = ioInterleaved[f * 2 + 0];
        const float xR = ioInterleaved[f * 2 + 1];

        // Read current delayed samples from the 4 prime delay lines
        std::array<float, kNumLines> d{};
        for (int i = 0; i < kNumLines; ++i) {
            d[i] = DelayLines_[i][WriteHeads_[i]];
        }

        // Decorrelated stereo wet taps
        const float wetL = 0.5f * (d[0] + d[1] - d[2] + d[3]);
        const float wetR = 0.5f * (d[0] - d[1] + d[2] + d[3]);

        // 4x4 normalized orthogonal Hadamard feedback matrix: H4 = 0.5 * [[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]]
        const float t0 = d[0] + d[1];
        const float t1 = d[0] - d[1];
        const float t2 = d[2] + d[3];
        const float t3 = d[2] - d[3];

        const std::array<float, kNumLines> mixed = {
            0.5f * (t0 + t2),
            0.5f * (t1 + t3),
            0.5f * (t0 - t2),
            0.5f * (t1 - t3)
        };

        // Stereo input injection across the 4 lines
        const std::array<float, kNumLines> inputInject = {
            0.5f * xL,
            0.5f * xR,
            0.35355339f * (xL + xR),
            0.35355339f * (xL - xR)
        };

        // Apply per-line RT60 decay gain + high-frequency damping low-pass and write back
        for (int i = 0; i < kNumLines; ++i) {
            const float fb = mixed[i] * lineGains[i];
            DampStates_[i] += dampAlpha * (fb - DampStates_[i]);
            DelayLines_[i][WriteHeads_[i]] = inputInject[i] + DampStates_[i];
            WriteHeads_[i] = (WriteHeads_[i] + 1) % DelayLengths_[i];
        }

        ioInterleaved[f * 2 + 0] = dry * xL + wet * wetL;
        ioInterleaved[f * 2 + 1] = dry * xR + wet * wetR;
    }
}

// ============================================================================
// 2. FVioParametricEQ
// ============================================================================
void FVioParametricEQ::SetLowShelf(float FrequencyHz, float GainDb, float Q) {
    LowShelf.FrequencyHz = FrequencyHz;
    LowShelf.GainDb = GainDb;
    LowShelf.Q = Q;
    LowShelf.bEnabled = true;
}

void FVioParametricEQ::SetMidPeak(float FrequencyHz, float GainDb, float Q) {
    MidPeak.FrequencyHz = FrequencyHz;
    MidPeak.GainDb = GainDb;
    MidPeak.Q = Q;
    MidPeak.bEnabled = true;
}

void FVioParametricEQ::SetHighShelf(float FrequencyHz, float GainDb, float Q) {
    HighShelf.FrequencyHz = FrequencyHz;
    HighShelf.GainDb = GainDb;
    HighShelf.Q = Q;
    HighShelf.bEnabled = true;
}

void FVioParametricEQ::Reset() {
    LowState_.z1L = LowState_.z2L = LowState_.z1R = LowState_.z2R = 0.0;
    MidState_.z1L = MidState_.z2L = MidState_.z1R = MidState_.z2R = 0.0;
    HighState_.z1L = HighState_.z2L = HighState_.z1R = HighState_.z2R = 0.0;
}

void FVioParametricEQ::UpdateBandCoeffs(BandType Type, const FVioEQBand& Band, int SampleRate, BiquadState& State) {
    const int sr = std::max(8000, SampleRate);
    const float freq = FMath::Clamp(Band.FrequencyHz, 20.0f, static_cast<float>(sr) * 0.48f);
    const float gainDb = FMath::Clamp(Band.GainDb, -36.0f, 36.0f);
    const float q = FMath::Clamp(Band.Q, 0.1f, 20.0f);

    if (State.valid &&
        State.cachedRate == sr &&
        std::fabs(State.cachedFreq - freq) < 1e-4f &&
        std::fabs(State.cachedGain - gainDb) < 1e-4f &&
        std::fabs(State.cachedQ - q) < 1e-4f) {
        return;
    }

    const double A = std::pow(10.0, static_cast<double>(gainDb) / 40.0);
    const double w0 = kTwoPi * static_cast<double>(freq) / static_cast<double>(sr);
    const double cosw = std::cos(w0);
    const double sinw = std::sin(w0);
    const double alpha = sinw / (2.0 * static_cast<double>(q));
    const double twoSqrtAAlpha = 2.0 * std::sqrt(A) * alpha;

    double b0 = 1.0, b1 = 0.0, b2 = 0.0;
    double a0 = 1.0, a1 = 0.0, a2 = 0.0;

    switch (Type) {
        case BandType::LowShelf:
            b0 = A * ((A + 1.0) - (A - 1.0) * cosw + twoSqrtAAlpha);
            b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cosw);
            b2 = A * ((A + 1.0) - (A - 1.0) * cosw - twoSqrtAAlpha);
            a0 = (A + 1.0) + (A - 1.0) * cosw + twoSqrtAAlpha;
            a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cosw);
            a2 = (A + 1.0) + (A - 1.0) * cosw - twoSqrtAAlpha;
            break;
        case BandType::Peaking:
            b0 = 1.0 + alpha * A;
            b1 = -2.0 * cosw;
            b2 = 1.0 - alpha * A;
            a0 = 1.0 + alpha / A;
            a1 = -2.0 * cosw;
            a2 = 1.0 - alpha / A;
            break;
        case BandType::HighShelf:
            b0 = A * ((A + 1.0) + (A - 1.0) * cosw + twoSqrtAAlpha);
            b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cosw);
            b2 = A * ((A + 1.0) + (A - 1.0) * cosw - twoSqrtAAlpha);
            a0 = (A + 1.0) - (A - 1.0) * cosw + twoSqrtAAlpha;
            a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cosw);
            a2 = (A + 1.0) - (A - 1.0) * cosw - twoSqrtAAlpha;
            break;
    }

    const double invA0 = (std::fabs(a0) > 1e-12) ? (1.0 / a0) : 1.0;
    State.b0 = b0 * invA0;
    State.b1 = b1 * invA0;
    State.b2 = b2 * invA0;
    State.a1 = a1 * invA0;
    State.a2 = a2 * invA0;
    State.cachedFreq = freq;
    State.cachedGain = gainDb;
    State.cachedQ = q;
    State.cachedRate = sr;
    State.valid = true;
}

void FVioParametricEQ::ProcessBandStereo(const FVioEQBand& Band, BiquadState& State,
                                         float* ioInterleaved, int FrameCount) {
    if (!Band.bEnabled || std::fabs(Band.GainDb) < 1e-4f) return;

    const double b0 = State.b0, b1 = State.b1, b2 = State.b2;
    const double a1 = State.a1, a2 = State.a2;
    double z1L = State.z1L, z2L = State.z2L;
    double z1R = State.z1R, z2R = State.z2R;

    for (int f = 0; f < FrameCount; ++f) {
        const double xL = static_cast<double>(ioInterleaved[f * 2 + 0]);
        const double yL = b0 * xL + z1L;
        z1L = b1 * xL - a1 * yL + z2L;
        z2L = b2 * xL - a2 * yL;
        ioInterleaved[f * 2 + 0] = static_cast<float>(yL);

        const double xR = static_cast<double>(ioInterleaved[f * 2 + 1]);
        const double yR = b0 * xR + z1R;
        z1R = b1 * xR - a1 * yR + z2R;
        z2R = b2 * xR - a2 * yR;
        ioInterleaved[f * 2 + 1] = static_cast<float>(yR);
    }

    State.z1L = z1L;
    State.z2L = z2L;
    State.z1R = z1R;
    State.z2R = z2R;
}

void FVioParametricEQ::ProcessStereo(float* ioInterleaved, int FrameCount, int SampleRate) {
    if (!ioInterleaved || FrameCount <= 0) return;

    if (LowShelf.bEnabled && std::fabs(LowShelf.GainDb) >= 1e-4f) {
        UpdateBandCoeffs(BandType::LowShelf, LowShelf, SampleRate, LowState_);
        ProcessBandStereo(LowShelf, LowState_, ioInterleaved, FrameCount);
    }
    if (MidPeak.bEnabled && std::fabs(MidPeak.GainDb) >= 1e-4f) {
        UpdateBandCoeffs(BandType::Peaking, MidPeak, SampleRate, MidState_);
        ProcessBandStereo(MidPeak, MidState_, ioInterleaved, FrameCount);
    }
    if (HighShelf.bEnabled && std::fabs(HighShelf.GainDb) >= 1e-4f) {
        UpdateBandCoeffs(BandType::HighShelf, HighShelf, SampleRate, HighState_);
        ProcessBandStereo(HighShelf, HighState_, ioInterleaved, FrameCount);
    }
}

// ============================================================================
// 3. FVioDynamicsCompressor
// ============================================================================
void FVioDynamicsCompressor::Reset() {
    EnvelopeGrDb_ = 0.0;
    LastGainReductionDb_ = 0.0f;
}

void FVioDynamicsCompressor::ProcessStereo(float* ioInterleaved, int FrameCount, int SampleRate) {
    if (!ioInterleaved || FrameCount <= 0) return;

    const double sr = static_cast<double>(std::max(8000, SampleRate));
    const double ratio = std::max(1.0, static_cast<double>(Ratio));
    const double thresh = static_cast<double>(ThresholdDb);
    const double knee = std::max(0.0, static_cast<double>(KneeWidthDb));
    const double makeupDb = static_cast<double>(MakeupGainDb);

    // Fast path when compressor is identity (1:1 ratio and 0 dB makeup)
    if (ratio <= 1.0001 && std::fabs(makeupDb) < 1e-4) {
        EnvelopeGrDb_ = 0.0;
        LastGainReductionDb_ = 0.0f;
        return;
    }

    const double attackS = std::max(0.00005, static_cast<double>(AttackMs) * 0.001);
    const double releaseS = std::max(0.0005, static_cast<double>(ReleaseMs) * 0.001);
    const double attackCoeff = std::exp(-1.0 / (attackS * sr));
    const double releaseCoeff = std::exp(-1.0 / (releaseS * sr));

    double envGrDb = EnvelopeGrDb_;

    for (int f = 0; f < FrameCount; ++f) {
        const double xL = static_cast<double>(ioInterleaved[f * 2 + 0]);
        const double xR = static_cast<double>(ioInterleaved[f * 2 + 1]);

        const double det = bUseRmsDetector
                               ? std::sqrt(0.5 * (xL * xL + xR * xR))
                               : std::max(std::fabs(xL), std::fabs(xR));
        const double inDb = 20.0 * std::log10(std::max(det, 1e-9));
        const double overshoot = inDb - thresh;

        double targetGrDb = 0.0;
        if (knee > 1e-6 && 2.0 * std::fabs(overshoot) <= knee) {
            const double halfKnee = 0.5 * knee;
            const double delta = overshoot + halfKnee;
            const double outDb = inDb + (1.0 / ratio - 1.0) * (delta * delta) / (2.0 * knee);
            targetGrDb = std::max(0.0, inDb - outDb);
        } else if (2.0 * overshoot > knee) {
            const double outDb = thresh + overshoot / ratio;
            targetGrDb = std::max(0.0, inDb - outDb);
        }

        if (targetGrDb > envGrDb) {
            envGrDb = attackCoeff * envGrDb + (1.0 - attackCoeff) * targetGrDb;
        } else {
            envGrDb = releaseCoeff * envGrDb + (1.0 - releaseCoeff) * targetGrDb;
        }

        const float linearGain = static_cast<float>(std::pow(10.0, (makeupDb - envGrDb) / 20.0));
        ioInterleaved[f * 2 + 0] = static_cast<float>(xL) * linearGain;
        ioInterleaved[f * 2 + 1] = static_cast<float>(xR) * linearGain;
    }

    EnvelopeGrDb_ = envGrDb;
    LastGainReductionDb_ = static_cast<float>(envGrDb);
}

// ============================================================================
// 4. AAudioVolume
// ============================================================================
AAudioVolume::AAudioVolume()
    : VolumeId(ooovio::Uuid7::New()) {
    USceneComponent* root = NewObject<USceneComponent>(this);
    SetRootComponent(root);
}

float AAudioVolume::ComputeBlendWeight(const FVector& ListenerPos) const {
    if (!bEnabled) return 0.0f;

    const FTransform xf = GetActorTransform();
    const FVector delta = ListenerPos - xf.GetLocation();
    const FVector local = xf.GetRotation().Inverse().RotateVector(delta);

    const double ex = std::max(0.0, BoundsExtent.X);
    const double ey = std::max(0.0, BoundsExtent.Y);
    const double ez = std::max(0.0, BoundsExtent.Z);

    const double dx = std::max(0.0, std::fabs(local.X) - ex);
    const double dy = std::max(0.0, std::fabs(local.Y) - ey);
    const double dz = std::max(0.0, std::fabs(local.Z) - ez);
    const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);

    if (dist <= 0.0) return 1.0f;
    if (FadeRadiusCm <= 0.0f || dist >= static_cast<double>(FadeRadiusCm)) return 0.0f;

    const float t = 1.0f - static_cast<float>(dist / static_cast<double>(FadeRadiusCm));
    return t * t * (3.0f - 2.0f * t);
}

// ============================================================================
// 5. UVioAudioSubmix & FVioAudioSubmixGraph
// ============================================================================
UVioAudioSubmix::UVioAudioSubmix()
    : SubmixId(ooovio::Uuid7::New()) {
    // Default submix compressor to transparent 1:1 until explicitly configured
    Compressor.ThresholdDb = 0.0f;
    Compressor.Ratio = 1.0f;
    Compressor.KneeWidthDb = 0.0f;
    Compressor.MakeupGainDb = 0.0f;
}

void UVioAudioSubmix::ResetDsp() {
    EQ.Reset();
    Compressor.Reset();
}

FVioAudioSubmixGraph::FVioAudioSubmixGraph(int SampleRate)
    : SampleRate_(std::max(8000, SampleRate)) {
    UVioAudioSubmix* master = NewObject<UVioAudioSubmix>();
    master->DisplayLabel = "Master";
    master->ParentSubmixId = ooovio::Uuid7::Nil();
    master->ReverbSend = 0.0f;
    MasterId_ = master->SubmixId;
    Submixes_.emplace(MasterId_, master);

    SfxId_ = CreateSubmix(MasterId_, "SFX");
    MusicId_ = CreateSubmix(MasterId_, "Music");
    AmbientId_ = CreateSubmix(MasterId_, "Ambient");
    VoiceId_ = CreateSubmix(MasterId_, "Voice");

    if (auto* sfx = FindSubmix(SfxId_)) sfx->ReverbSend = 0.5f;
    if (auto* amb = FindSubmix(AmbientId_)) amb->ReverbSend = 0.5f;
    if (auto* vox = FindSubmix(VoiceId_)) vox->ReverbSend = 0.25f;
    if (auto* mus = FindSubmix(MusicId_)) mus->ReverbSend = 0.0f;
}

FVioAudioSubmixGraph::~FVioAudioSubmixGraph() {
    for (auto& kv : Submixes_) {
        delete kv.second;
    }
    Submixes_.clear();
}

ooovio::Uuid7 FVioAudioSubmixGraph::CreateSubmix(const ooovio::Uuid7& ParentId, const std::string& DisplayLabel) {
    UVioAudioSubmix* bus = NewObject<UVioAudioSubmix>();
    bus->DisplayLabel = DisplayLabel;
    bus->ParentSubmixId = (ParentId.IsValid() && Submixes_.find(ParentId) != Submixes_.end())
                              ? ParentId
                              : MasterId_;
    const ooovio::Uuid7 id = bus->SubmixId;
    Submixes_.emplace(id, bus);
    return id;
}

UVioAudioSubmix* FVioAudioSubmixGraph::FindSubmix(const ooovio::Uuid7& SubmixId) {
    auto it = Submixes_.find(SubmixId);
    return it != Submixes_.end() ? it->second : nullptr;
}

const UVioAudioSubmix* FVioAudioSubmixGraph::FindSubmix(const ooovio::Uuid7& SubmixId) const {
    auto it = Submixes_.find(SubmixId);
    return it != Submixes_.end() ? it->second : nullptr;
}

bool FVioAudioSubmixGraph::WouldCreateCycle(const ooovio::Uuid7& ChildId, const ooovio::Uuid7& ProposedParentId) const {
    ooovio::Uuid7 cur = ProposedParentId;
    size_t steps = 0;
    while (cur.IsValid() && steps <= Submixes_.size()) {
        if (cur == ChildId) return true;
        auto it = Submixes_.find(cur);
        if (it == Submixes_.end()) break;
        cur = it->second->ParentSubmixId;
        ++steps;
    }
    return false;
}

bool FVioAudioSubmixGraph::SetParentSubmix(const ooovio::Uuid7& SubmixId, const ooovio::Uuid7& NewParentId) {
    if (SubmixId == MasterId_) return false;
    auto it = Submixes_.find(SubmixId);
    if (it == Submixes_.end()) return false;
    if (!NewParentId.IsValid() || Submixes_.find(NewParentId) == Submixes_.end()) return false;
    if (WouldCreateCycle(SubmixId, NewParentId)) return false;
    it->second->ParentSubmixId = NewParentId;
    return true;
}

bool FVioAudioSubmixGraph::RemoveSubmix(const ooovio::Uuid7& SubmixId) {
    if (SubmixId == MasterId_) return false;
    auto it = Submixes_.find(SubmixId);
    if (it == Submixes_.end()) return false;

    const ooovio::Uuid7 reparentTo = it->second->ParentSubmixId.IsValid() ? it->second->ParentSubmixId : MasterId_;
    for (auto& kv : Submixes_) {
        if (kv.second->ParentSubmixId == SubmixId) {
            kv.second->ParentSubmixId = reparentTo;
        }
    }
    delete it->second;
    Submixes_.erase(it);
    return true;
}

void FVioAudioSubmixGraph::SetSampleRate(int SampleRate) {
    SampleRate_ = std::max(8000, SampleRate);
}

void FVioAudioSubmixGraph::ResetAllDsp() {
    for (auto& kv : Submixes_) {
        kv.second->ResetDsp();
    }
    Reverb_.Reset();
}

void FVioAudioSubmixGraph::BuildTopologicalOrder(std::vector<ooovio::Uuid7>& OutOrder) const {
    OutOrder.clear();
    OutOrder.reserve(Submixes_.size());

    // Build parent -> children adjacency keyed strictly by UUIDv7
    std::unordered_map<ooovio::Uuid7, std::vector<ooovio::Uuid7>> children;
    for (const auto& kv : Submixes_) {
        if (kv.first == MasterId_) continue;
        const ooovio::Uuid7 parentId =
            (kv.second->ParentSubmixId.IsValid() && Submixes_.find(kv.second->ParentSubmixId) != Submixes_.end())
                ? kv.second->ParentSubmixId
                : MasterId_;
        children[parentId].push_back(kv.first);
    }

    // Post-order DFS from Master so all children are processed before their parent
    std::unordered_set<ooovio::Uuid7> visited;
    auto dfs = [&](auto& self, const ooovio::Uuid7& id) -> void {
        if (!visited.insert(id).second) return;
        auto it = children.find(id);
        if (it != children.end()) {
            // Deterministic UUIDv7 sort order
            std::vector<ooovio::Uuid7> sortedChildren = it->second;
            std::sort(sortedChildren.begin(), sortedChildren.end());
            for (const auto& c : sortedChildren) {
                self(self, c);
            }
        }
        OutOrder.push_back(id);
    };
    dfs(dfs, MasterId_);
}

void FVioAudioSubmixGraph::ProcessGraph(const std::unordered_map<ooovio::Uuid7, std::vector<float>>& BusInputsStereo,
                                        int FrameCount,
                                        const FVector& ListenerPos,
                                        const std::vector<const AAudioVolume*>& Volumes,
                                        std::vector<float>& OutMasterStereo) {
    if (FrameCount <= 0) {
        OutMasterStereo.clear();
        return;
    }

    const size_t totalSamples = static_cast<size_t>(FrameCount) * 2u;
    OutMasterStereo.assign(totalSamples, 0.0f);

    // 1. Evaluate spatial AAudioVolume priority-weighted reverb blend at ListenerPos
    struct ActiveVol {
        const AAudioVolume* vol = nullptr;
        float weight = 0.0f;
    };
    std::vector<ActiveVol> activeVols;
    activeVols.reserve(Volumes.size());
    for (const AAudioVolume* vol : Volumes) {
        if (!vol) continue;
        const float w = vol->ComputeBlendWeight(ListenerPos);
        if (w > 1e-5f) {
            activeVols.push_back({vol, w});
        }
    }

    std::sort(activeVols.begin(), activeVols.end(), [](const ActiveVol& a, const ActiveVol& b) {
        if (a.vol->Priority != b.vol->Priority) return a.vol->Priority > b.vol->Priority;
        return a.vol->VolumeId < b.vol->VolumeId;
    });

    float blendedWet = 0.0f;
    float blendedRoom = 0.0f;
    float blendedRt60 = 0.0f;
    float blendedDamp = 0.0f;
    float totalAppliedWeight = 0.0f;
    float remainingWeight = 1.0f;

    size_t idx = 0;
    while (idx < activeVols.size() && remainingWeight > 1e-5f) {
        // Group equal-priority volumes and average them cleanly
        const float curPrio = activeVols[idx].vol->Priority;
        size_t end = idx + 1;
        while (end < activeVols.size() && std::fabs(activeVols[end].vol->Priority - curPrio) < 1e-5f) {
            ++end;
        }
        float sumW = 0.0f;
        float maxW = 0.0f;
        for (size_t k = idx; k < end; ++k) {
            sumW += activeVols[k].weight;
            maxW = std::max(maxW, activeVols[k].weight);
        }
        const float groupTake = remainingWeight * FMath::Clamp(maxW, 0.0f, 1.0f);
        if (sumW > 1e-6f && groupTake > 0.0f) {
            for (size_t k = idx; k < end; ++k) {
                const float share = groupTake * (activeVols[k].weight / sumW);
                blendedWet += share * FMath::Clamp(activeVols[k].vol->ReverbWetSend, 0.0f, 1.0f);
                blendedRoom += share * activeVols[k].vol->RoomSize;
                blendedRt60 += share * activeVols[k].vol->DecayRT60;
                blendedDamp += share * activeVols[k].vol->DampingHz;
                totalAppliedWeight += share;
            }
            remainingWeight -= groupTake;
        }
        idx = end;
    }

    if (totalAppliedWeight > 1e-5f) {
        const float invW = 1.0f / totalAppliedWeight;
        LastBlendedReverbWet_ = blendedWet;
        LastBlendedRoomSize_ = blendedRoom * invW;
        LastBlendedDecayRT60_ = blendedRt60 * invW;
        Reverb_.RoomSize = LastBlendedRoomSize_;
        Reverb_.DecayRT60 = LastBlendedDecayRT60_;
        Reverb_.DampingHz = blendedDamp * invW;
        Reverb_.WetMix = 1.0f; // Send bus returns pure wet signal scaled by LastBlendedReverbWet_
    } else {
        LastBlendedReverbWet_ = 0.0f;
    }

    // 2. Process submix tree in topological order (leaves -> Master)
    std::vector<ooovio::Uuid7> order;
    BuildTopologicalOrder(order);

    std::unordered_map<ooovio::Uuid7, std::vector<float>> busBuffers;
    std::vector<float> reverbSendBuf(totalSamples, 0.0f);
    bool hasReverbInput = false;

    for (const ooovio::Uuid7& busId : order) {
        UVioAudioSubmix* bus = FindSubmix(busId);
        if (!bus) continue;

        std::vector<float>& buf = busBuffers[busId];
        if (buf.size() != totalSamples) {
            buf.assign(totalSamples, 0.0f);
        }

        // Mix any direct external input routed into this submix
        auto inIt = BusInputsStereo.find(busId);
        if (inIt != BusInputsStereo.end() && !inIt->second.empty()) {
            const size_t copyCount = std::min(totalSamples, inIt->second.size());
            for (size_t i = 0; i < copyCount; ++i) {
                buf[i] += inIt->second[i];
            }
        }

        // Before processing Master, run shared FDN reverb on accumulated reverb send bus
        if (busId == MasterId_ && hasReverbInput && LastBlendedReverbWet_ > 1e-5f) {
            Reverb_.ProcessStereo(reverbSendBuf.data(), FrameCount, SampleRate_);
            for (size_t i = 0; i < totalSamples; ++i) {
                buf[i] += reverbSendBuf[i] * LastBlendedReverbWet_;
            }
        }

        if (bus->bMuted) {
            std::fill(buf.begin(), buf.end(), 0.0f);
        } else {
            if (bus->bEnableEQ) {
                bus->EQ.ProcessStereo(buf.data(), FrameCount, SampleRate_);
            }
            if (bus->bEnableCompressor) {
                bus->Compressor.ProcessStereo(buf.data(), FrameCount, SampleRate_);
            }
            const float gain = std::max(0.0f, bus->Gain);
            if (std::fabs(gain - 1.0f) > 1e-6f) {
                for (size_t i = 0; i < totalSamples; ++i) {
                    buf[i] *= gain;
                }
            }

            if (busId != MasterId_ && bus->ReverbSend > 1e-5f && LastBlendedReverbWet_ > 1e-5f) {
                const float sendAmt = FMath::Clamp(bus->ReverbSend, 0.0f, 1.0f);
                for (size_t i = 0; i < totalSamples; ++i) {
                    reverbSendBuf[i] += buf[i] * sendAmt;
                }
                hasReverbInput = true;
            }
        }

        if (busId == MasterId_) {
            OutMasterStereo = buf;
        } else {
            const ooovio::Uuid7 parentId =
                (bus->ParentSubmixId.IsValid() && Submixes_.find(bus->ParentSubmixId) != Submixes_.end())
                    ? bus->ParentSubmixId
                    : MasterId_;
            std::vector<float>& parentBuf = busBuffers[parentId];
            if (parentBuf.size() != totalSamples) {
                parentBuf.assign(totalSamples, 0.0f);
            }
            for (size_t i = 0; i < totalSamples; ++i) {
                parentBuf[i] += buf[i];
            }
        }
    }
}

// ============================================================================
// 6. FVioAudioSpatialProcessor
// ============================================================================
void FVioAudioSpatialProcessor::EvaluateOcclusion(UWorld* World,
                                                  const FVector& ListenerPos,
                                                  const FVector& SourcePos,
                                                  float PrevOcclusion,
                                                  float Dt,
                                                  float& OutOcclusion01,
                                                  float& OutLowPassCutoffHz,
                                                  float& OutGainScale,
                                                  ECollisionChannel Channel,
                                                  float SmoothingRate) {
    float rawOcclusion = 0.0f;

    if (World) {
        const FVector delta = SourcePos - ListenerPos;
        const double dist = delta.Size();
        if (dist > 1e-3) {
            const FVector dir = delta / dist;
            const FVector refUp = (std::fabs(dir.Z) < 0.95) ? FVector::UpVector : FVector::RightVector;
            FVector right = FVector::CrossProduct(dir, refUp);
            const double rLen = right.Size();
            right = (rLen > 1e-6) ? (right / rLen) : FVector::RightVector;
            const FVector up = FVector::CrossProduct(right, dir);

            // Multi-point shoulder probes (center + 4 orthogonal offsets) for partial obstruction
            const double offset = std::min(35.0, dist * 0.2);

            struct Probe {
                FVector startOffset;
                FVector endOffset;
                float weight;
            };
            const Probe probes[5] = {
                {FVector::ZeroVector, FVector::ZeroVector, 0.40f},
                {right * offset, right * offset, 0.15f},
                {-right * offset, -right * offset, 0.15f},
                {up * offset, up * offset, 0.15f},
                {-up * offset, -up * offset, 0.15f}
            };

            FCollisionQueryParams params;
            for (const Probe& p : probes) {
                if (World->LineTraceTestByChannel(ListenerPos + p.startOffset,
                                                  SourcePos + p.endOffset,
                                                  Channel,
                                                  params)) {
                    rawOcclusion += p.weight;
                }
            }
            rawOcclusion = FMath::Clamp(rawOcclusion, 0.0f, 1.0f);
        }
    }

    const float clampedPrev = FMath::Clamp(PrevOcclusion, 0.0f, 1.0f);
    if (Dt <= 0.0f || SmoothingRate <= 0.0f) {
        OutOcclusion01 = rawOcclusion;
    } else {
        const float alpha = 1.0f - std::exp(-SmoothingRate * Dt);
        OutOcclusion01 = FMath::Clamp(clampedPrev + (rawOcclusion - clampedPrev) * alpha, 0.0f, 1.0f);
    }

    // Perceptual logarithmic low-pass interpolation: 20000 Hz (open) -> 800 Hz (fully occluded)
    OutLowPassCutoffHz = kOpenCutoffHz * std::pow(kOccludedCutoffHz / kOpenCutoffHz, OutOcclusion01);
    OutGainScale = 1.0f - 0.65f * OutOcclusion01;
}

void FVioAudioSpatialProcessor::ApplyOnePoleLowPass(float* ioSamples,
                                                    int Count,
                                                    float CutoffHz,
                                                    float& State,
                                                    int SampleRate) {
    if (!ioSamples || Count <= 0) return;
    const float sr = static_cast<float>(std::max(8000, SampleRate));
    const float fc = FMath::Clamp(CutoffHz, 20.0f, sr * 0.49f);
    const float alpha = 1.0f - std::exp(-static_cast<float>(kTwoPi) * fc / sr);

    float s = State;
    for (int i = 0; i < Count; ++i) {
        s += alpha * (ioSamples[i] - s);
        ioSamples[i] = s;
    }
    State = s;
}

float FVioAudioSpatialProcessor::ComputeDopplerPitch(const FVector& ListenerPos,
                                                     const FVector& ListenerVel,
                                                     const FVector& SourcePos,
                                                     const FVector& SourceVel,
                                                     float SpeedOfSoundCmS,
                                                     float DopplerScale) {
    const FVector delta = SourcePos - ListenerPos;
    const double distSq = delta.SizeSquared();
    if (distSq < 1e-8 || SpeedOfSoundCmS <= 1.0f || DopplerScale <= 0.0f) {
        return 1.0f;
    }

    const FVector unitListenerToSource = delta / std::sqrt(distSq);
    const double vListenerToward = FVector::DotProduct(ListenerVel, unitListenerToSource) * static_cast<double>(DopplerScale);
    const double vSourceAway = FVector::DotProduct(SourceVel, unitListenerToSource) * static_cast<double>(DopplerScale);

    const double c = static_cast<double>(SpeedOfSoundCmS);
    const double maxRel = 0.9 * c;
    const double vl = FMath::Clamp(vListenerToward, -maxRel, maxRel);
    const double vs = FMath::Clamp(vSourceAway, -maxRel, maxRel);

    const double pitch = (c + vl) / (c + vs);
    return FMath::Clamp(static_cast<float>(pitch), 0.25f, 4.0f);
}

// ============================================================================
// 7. FVioPolySynth
// ============================================================================
float FVioPolySynth::NextWhiteNoise(uint64_t& State) {
    State ^= State >> 12;
    State ^= State << 25;
    State ^= State >> 27;
    const uint64_t val = State * 0x2545F4914F6CDD1DULL;
    const double norm = static_cast<double>(val >> 40) * (1.0 / 16777216.0);
    return static_cast<float>(norm * 2.0 - 1.0);
}

float FVioPolySynth::NextPinkNoise(SynthVoice& Voice) {
    // Paul Kellet 7-pole pink noise filter
    const float white = NextWhiteNoise(Voice.NoiseState);
    Voice.PinkB0 = 0.99886f * Voice.PinkB0 + white * 0.0555179f;
    Voice.PinkB1 = 0.99332f * Voice.PinkB1 + white * 0.0750759f;
    Voice.PinkB2 = 0.96900f * Voice.PinkB2 + white * 0.1538520f;
    Voice.PinkB3 = 0.86650f * Voice.PinkB3 + white * 0.3104856f;
    Voice.PinkB4 = 0.55000f * Voice.PinkB4 + white * 0.5329522f;
    Voice.PinkB5 = -0.7616f * Voice.PinkB5 - white * 0.0168980f;
    const float pink = Voice.PinkB0 + Voice.PinkB1 + Voice.PinkB2 + Voice.PinkB3 +
                       Voice.PinkB4 + Voice.PinkB5 + Voice.PinkB6 + white * 0.5362f;
    Voice.PinkB6 = white * 0.115926f;
    return FMath::Clamp(pink * 0.18f, -1.0f, 1.0f);
}

ooovio::Uuid7 FVioPolySynth::NoteOn(float FreqHz, float Velocity, const FVioSynthPatch& Patch) {
    SynthVoice v;
    v.VoiceId = ooovio::Uuid7::New();
    v.Patch = Patch;
    v.FreqHz = std::max(1.0f, FreqHz);
    v.Velocity = FMath::Clamp(Velocity, 0.0f, 1.0f);
    v.Stage = (Patch.AttackS <= 1e-6f) ? EnvStage::Decay : EnvStage::Attack;
    v.EnvValue = (Patch.AttackS <= 1e-6f) ? 1.0 : 0.0;
    v.NoiseState = 0x9E3779B97F4A7C15ULL ^ (VoiceSeedCounter_++ * 0xBF58476D1CE4E5B9ULL) ^ v.VoiceId.Hash();
    if (v.NoiseState == 0) v.NoiseState = 0x123456789ABCDEFULL;

    const ooovio::Uuid7 id = v.VoiceId;
    Voices_.emplace(id, std::move(v));
    return id;
}

bool FVioPolySynth::NoteOff(const ooovio::Uuid7& VoiceId) {
    auto it = Voices_.find(VoiceId);
    if (it == Voices_.end()) return false;
    if (it->second.Stage != EnvStage::Release && it->second.Stage != EnvStage::Done) {
        it->second.Stage = EnvStage::Release;
        it->second.ReleaseStartValue = it->second.EnvValue;
        it->second.StageElapsedS = 0.0;
    }
    return true;
}

void FVioPolySynth::AllNotesOff() {
    for (auto& kv : Voices_) {
        if (kv.second.Stage != EnvStage::Release && kv.second.Stage != EnvStage::Done) {
            kv.second.Stage = EnvStage::Release;
            kv.second.ReleaseStartValue = kv.second.EnvValue;
            kv.second.StageElapsedS = 0.0;
        }
    }
}

void FVioPolySynth::Reset() {
    Voices_.clear();
}

void FVioPolySynth::RenderStereo(float* OutInterleaved, int FrameCount, int SampleRate) {
    if (!OutInterleaved || FrameCount <= 0) return;

    const size_t totalSamples = static_cast<size_t>(FrameCount) * 2u;
    std::memset(OutInterleaved, 0, totalSamples * sizeof(float));

    const double sr = static_cast<double>(std::max(8000, SampleRate));
    const double dt = 1.0 / sr;

    std::vector<ooovio::Uuid7> finishedVoices;

    for (auto& kv : Voices_) {
        SynthVoice& v = kv.second;
        const FVioSynthPatch& p = v.Patch;

        const float fc = FMath::Clamp(p.FilterCutoffHz, 20.0f, static_cast<float>(sr) * 0.49f);
        const float lpAlpha = 1.0f - std::exp(-static_cast<float>(kTwoPi) * fc / static_cast<float>(sr));

        const double panNorm = (static_cast<double>(FMath::Clamp(p.Pan, -1.0f, 1.0f)) + 1.0) * 0.5;
        const float gainL = static_cast<float>(std::cos(panNorm * PI * 0.5)) * p.Gain * v.Velocity;
        const float gainR = static_cast<float>(std::sin(panNorm * PI * 0.5)) * p.Gain * v.Velocity;

        const double attackS = std::max(0.0, static_cast<double>(p.AttackS));
        const double decayS = std::max(0.0, static_cast<double>(p.DecayS));
        const double sustain = FMath::Clamp(static_cast<double>(p.Sustain), 0.0, 1.0);
        const double releaseS = std::max(0.0, static_cast<double>(p.ReleaseS));

        for (int f = 0; f < FrameCount; ++f) {
            // Advance ADSR envelope
            switch (v.Stage) {
                case EnvStage::Attack:
                    if (attackS <= 1e-6) {
                        v.EnvValue = 1.0;
                        v.Stage = EnvStage::Decay;
                        v.StageElapsedS = 0.0;
                    } else {
                        v.StageElapsedS += dt;
                        v.EnvValue = std::min(1.0, v.StageElapsedS / attackS);
                        if (v.StageElapsedS >= attackS) {
                            v.Stage = EnvStage::Decay;
                            v.StageElapsedS = 0.0;
                        }
                    }
                    break;
                case EnvStage::Decay:
                    if (decayS <= 1e-6) {
                        v.EnvValue = sustain;
                        v.Stage = EnvStage::Sustain;
                        v.StageElapsedS = 0.0;
                    } else {
                        v.StageElapsedS += dt;
                        const double t = std::min(1.0, v.StageElapsedS / decayS);
                        v.EnvValue = 1.0 + (sustain - 1.0) * t;
                        if (v.StageElapsedS >= decayS) {
                            v.EnvValue = sustain;
                            v.Stage = EnvStage::Sustain;
                            v.StageElapsedS = 0.0;
                        }
                    }
                    break;
                case EnvStage::Sustain:
                    v.EnvValue = sustain;
                    break;
                case EnvStage::Release:
                    if (releaseS <= 1e-6) {
                        v.EnvValue = 0.0;
                        v.Stage = EnvStage::Done;
                    } else {
                        v.StageElapsedS += dt;
                        const double t = std::min(1.0, v.StageElapsedS / releaseS);
                        v.EnvValue = v.ReleaseStartValue * (1.0 - t);
                        if (v.StageElapsedS >= releaseS || v.EnvValue <= 1e-6) {
                            v.EnvValue = 0.0;
                            v.Stage = EnvStage::Done;
                        }
                    }
                    break;
                case EnvStage::Done:
                    v.EnvValue = 0.0;
                    break;
            }

            if (v.Stage == EnvStage::Done) {
                break;
            }

            // LFO frequency modulation
            double instFreq = static_cast<double>(v.FreqHz);
            if (p.LfoRateHz > 0.0f && std::fabs(p.LfoDepth) > 1e-6f) {
                const double lfo = std::sin(kTwoPi * v.LfoPhase);
                instFreq = std::max(1.0, instFreq * (1.0 + static_cast<double>(p.LfoDepth) * lfo));
                v.LfoPhase += static_cast<double>(p.LfoRateHz) * dt;
                v.LfoPhase -= std::floor(v.LfoPhase);
            }

            // FM phase modulation
            double fmPhaseCycles = 0.0;
            if (std::fabs(p.FmIndex) > 1e-6f) {
                const double modSample = std::sin(kTwoPi * v.ModPhase);
                fmPhaseCycles = (static_cast<double>(p.FmIndex) * modSample) / kTwoPi;
                v.ModPhase += (instFreq * static_cast<double>(std::max(0.01f, p.FmRatio))) * dt;
                v.ModPhase -= std::floor(v.ModPhase);
            }

            double phase = v.CarrierPhase + fmPhaseCycles;
            phase -= std::floor(phase);

            float osc = 0.0f;
            switch (p.Waveform) {
                case EVioSynthWaveform::Sine:
                    osc = static_cast<float>(std::sin(kTwoPi * phase));
                    break;
                case EVioSynthWaveform::Saw:
                    osc = static_cast<float>(2.0 * phase - 1.0);
                    break;
                case EVioSynthWaveform::Square:
                    osc = (phase < 0.5) ? 1.0f : -1.0f;
                    break;
                case EVioSynthWaveform::Triangle:
                    osc = static_cast<float>(4.0 * std::fabs(phase - 0.5) - 1.0);
                    break;
                case EVioSynthWaveform::WhiteNoise:
                    osc = NextWhiteNoise(v.NoiseState);
                    break;
                case EVioSynthWaveform::PinkNoise:
                    osc = NextPinkNoise(v);
                    break;
            }

            v.CarrierPhase += instFreq * dt;
            v.CarrierPhase -= std::floor(v.CarrierPhase);

            // Per-voice one-pole low-pass filter
            v.FilterState += lpAlpha * (osc - v.FilterState);
            const float shaped = v.FilterState * static_cast<float>(v.EnvValue);

            OutInterleaved[f * 2 + 0] += shaped * gainL;
            OutInterleaved[f * 2 + 1] += shaped * gainR;
        }

        if (v.Stage == EnvStage::Done) {
            finishedVoices.push_back(kv.first);
        }
    }

    for (const ooovio::Uuid7& id : finishedVoices) {
        Voices_.erase(id);
    }
}

// ============================================================================
// 8. USoundCue & FVioSoundConcurrencyManager
// ============================================================================
USoundCue::USoundCue()
    : CueId(ooovio::Uuid7::New()) {}

ooovio::Uuid7 USoundCue::AddWavePlayerNode(const USoundWave* Wave, float Volume, float Pitch) {
    FVioSoundCueNode node;
    node.NodeId = ooovio::Uuid7::New();
    node.Type = EVioSoundCueNodeType::WavePlayer;
    node.Wave = Wave;
    node.VolumeMin = node.VolumeMax = Volume;
    node.PitchMin = node.PitchMax = Pitch;
    const ooovio::Uuid7 id = node.NodeId;
    Nodes.emplace(id, std::move(node));
    return id;
}

ooovio::Uuid7 USoundCue::AddRandomNode(const std::vector<ooovio::Uuid7>& Children,
                                       const std::vector<float>& Weights) {
    FVioSoundCueNode node;
    node.NodeId = ooovio::Uuid7::New();
    node.Type = EVioSoundCueNodeType::Random;
    node.ChildNodeIds = Children;
    node.RandomWeights = Weights;
    const ooovio::Uuid7 id = node.NodeId;
    Nodes.emplace(id, std::move(node));
    return id;
}

ooovio::Uuid7 USoundCue::AddMixerNode(const std::vector<ooovio::Uuid7>& Children) {
    FVioSoundCueNode node;
    node.NodeId = ooovio::Uuid7::New();
    node.Type = EVioSoundCueNodeType::Mixer;
    node.ChildNodeIds = Children;
    const ooovio::Uuid7 id = node.NodeId;
    Nodes.emplace(id, std::move(node));
    return id;
}

ooovio::Uuid7 USoundCue::AddModulatorNode(const ooovio::Uuid7& ChildId,
                                          float VolumeMin, float VolumeMax,
                                          float PitchMin, float PitchMax) {
    FVioSoundCueNode node;
    node.NodeId = ooovio::Uuid7::New();
    node.Type = EVioSoundCueNodeType::Modulator;
    node.ChildNodeIds.push_back(ChildId);
    node.VolumeMin = std::min(VolumeMin, VolumeMax);
    node.VolumeMax = std::max(VolumeMin, VolumeMax);
    node.PitchMin = std::min(PitchMin, PitchMax);
    node.PitchMax = std::max(PitchMin, PitchMax);
    const ooovio::Uuid7 id = node.NodeId;
    Nodes.emplace(id, std::move(node));
    return id;
}

ooovio::Uuid7 USoundCue::AddLoopingNode(const ooovio::Uuid7& ChildId,
                                        bool bLoopIndefinitely,
                                        int32_t LoopCount) {
    FVioSoundCueNode node;
    node.NodeId = ooovio::Uuid7::New();
    node.Type = EVioSoundCueNodeType::Looping;
    node.ChildNodeIds.push_back(ChildId);
    node.bLoopIndefinitely = bLoopIndefinitely;
    node.LoopCount = LoopCount;
    const ooovio::Uuid7 id = node.NodeId;
    Nodes.emplace(id, std::move(node));
    return id;
}

const FVioSoundCueNode* USoundCue::FindNode(const ooovio::Uuid7& NodeId) const {
    auto it = Nodes.find(NodeId);
    return it != Nodes.end() ? &it->second : nullptr;
}

bool USoundCue::EvaluateSoundCue(uint64_t RngSeed,
                                 float& OutVolume,
                                 float& OutPitch,
                                 std::vector<const USoundWave*>& OutWaves,
                                 bool* OutIsLooping) const {
    OutVolume = VolumeMultiplier;
    OutPitch = PitchMultiplier;
    OutWaves.clear();
    bool isLooping = bLooping;
    if (OutIsLooping) *OutIsLooping = isLooping;

    if (!RootNodeId.IsValid() || Nodes.find(RootNodeId) == Nodes.end()) {
        return false;
    }

    uint64_t rng = RngSeed ^ 0xA5A5A5A55A5A5A5AULL;
    std::unordered_set<ooovio::Uuid7> visiting;

    auto evalNode = [&](auto& self, const ooovio::Uuid7& nodeId, float& vol, float& pitch) -> void {
        if (!nodeId.IsValid()) return;
        const FVioSoundCueNode* node = FindNode(nodeId);
        if (!node) return;
        if (!visiting.insert(nodeId).second) return; // Cycle guard

        switch (node->Type) {
            case EVioSoundCueNodeType::WavePlayer: {
                vol *= node->VolumeMin;
                pitch *= node->PitchMin;
                if (node->Wave) {
                    OutWaves.push_back(node->Wave);
                }
                break;
            }
            case EVioSoundCueNodeType::Random: {
                if (!node->ChildNodeIds.empty()) {
                    const size_t n = node->ChildNodeIds.size();
                    double totalWeight = 0.0;
                    for (size_t i = 0; i < n; ++i) {
                        const float w = (i < node->RandomWeights.size()) ? std::max(0.0f, node->RandomWeights[i]) : 1.0f;
                        totalWeight += static_cast<double>(w);
                    }
                    size_t chosen = 0;
                    if (totalWeight > 0.0) {
                        double pick = static_cast<double>(Uniform01(rng)) * totalWeight;
                        double acc = 0.0;
                        chosen = n - 1;
                        for (size_t i = 0; i < n; ++i) {
                            const float w = (i < node->RandomWeights.size()) ? std::max(0.0f, node->RandomWeights[i]) : 1.0f;
                            acc += static_cast<double>(w);
                            if (pick <= acc) {
                                chosen = i;
                                break;
                            }
                        }
                    }
                    self(self, node->ChildNodeIds[chosen], vol, pitch);
                }
                break;
            }
            case EVioSoundCueNodeType::Mixer: {
                for (const ooovio::Uuid7& childId : node->ChildNodeIds) {
                    float branchVol = vol;
                    float branchPitch = pitch;
                    self(self, childId, branchVol, branchPitch);
                }
                break;
            }
            case EVioSoundCueNodeType::Modulator: {
                const float rv = Uniform01(rng);
                const float rp = Uniform01(rng);
                vol *= (node->VolumeMin + (node->VolumeMax - node->VolumeMin) * rv);
                pitch *= (node->PitchMin + (node->PitchMax - node->PitchMin) * rp);
                for (const ooovio::Uuid7& childId : node->ChildNodeIds) {
                    self(self, childId, vol, pitch);
                }
                break;
            }
            case EVioSoundCueNodeType::Looping: {
                if (node->bLoopIndefinitely || node->LoopCount > 1) {
                    isLooping = true;
                }
                for (const ooovio::Uuid7& childId : node->ChildNodeIds) {
                    self(self, childId, vol, pitch);
                }
                break;
            }
        }

        visiting.erase(nodeId);
    };

    evalNode(evalNode, RootNodeId, OutVolume, OutPitch);
    if (OutIsLooping) *OutIsLooping = isLooping;
    return !OutWaves.empty();
}

// --- FVioSoundConcurrencyManager ---
ooovio::Uuid7 FVioSoundConcurrencyManager::CreateGroup(uint32_t MaxActiveVoices, EVioConcurrencyPolicy Policy) {
    ConcurrencyGroup group;
    group.Config.GroupId = ooovio::Uuid7::New();
    group.Config.MaxActiveVoices = MaxActiveVoices;
    group.Config.Policy = Policy;
    const ooovio::Uuid7 id = group.Config.GroupId;
    Groups_.emplace(id, std::move(group));
    return id;
}

bool FVioSoundConcurrencyManager::ConfigureGroup(const ooovio::Uuid7& GroupId,
                                                 uint32_t MaxActiveVoices,
                                                 EVioConcurrencyPolicy Policy) {
    auto it = Groups_.find(GroupId);
    if (it == Groups_.end()) return false;
    it->second.Config.MaxActiveVoices = MaxActiveVoices;
    it->second.Config.Policy = Policy;
    return true;
}

bool FVioSoundConcurrencyManager::RemoveGroup(const ooovio::Uuid7& GroupId) {
    return Groups_.erase(GroupId) > 0;
}

bool FVioSoundConcurrencyManager::RequestVoiceSlot(const ooovio::Uuid7& GroupId,
                                                   const ooovio::Uuid7& VoiceId,
                                                   float PriorityVolume,
                                                   double NowTime,
                                                   ooovio::Uuid7* OutEvictedVoiceId) {
    if (OutEvictedVoiceId) *OutEvictedVoiceId = ooovio::Uuid7::Nil();
    if (!GroupId.IsValid() || !VoiceId.IsValid()) return false;

    auto gIt = Groups_.find(GroupId);
    if (gIt == Groups_.end()) return false;

    ConcurrencyGroup& group = gIt->second;
    if (group.Config.MaxActiveVoices == 0) return false;

    // Updating an already-active voice always succeeds
    auto existingIt = group.ActiveVoices.find(VoiceId);
    if (existingIt != group.ActiveVoices.end()) {
        existingIt->second.PriorityVolume = PriorityVolume;
        existingIt->second.StartTime = NowTime;
        return true;
    }

    if (group.ActiveVoices.size() < group.Config.MaxActiveVoices) {
        group.ActiveVoices.emplace(VoiceId, ActiveVoiceEntry{VoiceId, PriorityVolume, NowTime});
        return true;
    }

    switch (group.Config.Policy) {
        case EVioConcurrencyPolicy::PreventNew:
            return false;

        case EVioConcurrencyPolicy::StopOldest: {
            auto oldestIt = group.ActiveVoices.begin();
            for (auto it = std::next(oldestIt); it != group.ActiveVoices.end(); ++it) {
                if (it->second.StartTime < oldestIt->second.StartTime ||
                    (it->second.StartTime == oldestIt->second.StartTime && it->first < oldestIt->first)) {
                    oldestIt = it;
                }
            }
            if (OutEvictedVoiceId) *OutEvictedVoiceId = oldestIt->first;
            group.ActiveVoices.erase(oldestIt);
            group.ActiveVoices.emplace(VoiceId, ActiveVoiceEntry{VoiceId, PriorityVolume, NowTime});
            return true;
        }

        case EVioConcurrencyPolicy::StopQuietest: {
            auto quietestIt = group.ActiveVoices.begin();
            for (auto it = std::next(quietestIt); it != group.ActiveVoices.end(); ++it) {
                if (it->second.PriorityVolume < quietestIt->second.PriorityVolume ||
                    (it->second.PriorityVolume == quietestIt->second.PriorityVolume &&
                     it->second.StartTime < quietestIt->second.StartTime)) {
                    quietestIt = it;
                }
            }
            if (PriorityVolume < quietestIt->second.PriorityVolume) {
                return false;
            }
            if (OutEvictedVoiceId) *OutEvictedVoiceId = quietestIt->first;
            group.ActiveVoices.erase(quietestIt);
            group.ActiveVoices.emplace(VoiceId, ActiveVoiceEntry{VoiceId, PriorityVolume, NowTime});
            return true;
        }
    }

    return false;
}

bool FVioSoundConcurrencyManager::ReleaseVoiceSlot(const ooovio::Uuid7& GroupId, const ooovio::Uuid7& VoiceId) {
    auto it = Groups_.find(GroupId);
    if (it == Groups_.end()) return false;
    return it->second.ActiveVoices.erase(VoiceId) > 0;
}

void FVioSoundConcurrencyManager::ReleaseVoiceFromAllGroups(const ooovio::Uuid7& VoiceId) {
    for (auto& kv : Groups_) {
        kv.second.ActiveVoices.erase(VoiceId);
    }
}

bool FVioSoundConcurrencyManager::UpdateVoicePriority(const ooovio::Uuid7& GroupId,
                                                      const ooovio::Uuid7& VoiceId,
                                                      float NewPriorityVolume) {
    auto gIt = Groups_.find(GroupId);
    if (gIt == Groups_.end()) return false;
    auto vIt = gIt->second.ActiveVoices.find(VoiceId);
    if (vIt == gIt->second.ActiveVoices.end()) return false;
    vIt->second.PriorityVolume = NewPriorityVolume;
    return true;
}

size_t FVioSoundConcurrencyManager::GetActiveVoiceCount(const ooovio::Uuid7& GroupId) const {
    auto it = Groups_.find(GroupId);
    return it != Groups_.end() ? it->second.ActiveVoices.size() : 0;
}

bool FVioSoundConcurrencyManager::IsVoiceActive(const ooovio::Uuid7& GroupId, const ooovio::Uuid7& VoiceId) const {
    auto it = Groups_.find(GroupId);
    if (it == Groups_.end()) return false;
    return it->second.ActiveVoices.find(VoiceId) != it->second.ActiveVoices.end();
}

// ============================================================================
// 9. FVioMetaSoundGraph — Lock-Free Fixed-Capacity Zero-Alloc Audio DSP Graph
// ============================================================================
FVioMetaSoundGraph::FVioMetaSoundGraph()
    : GraphId_(ooovio::Uuid7::New()) {
    for (auto& dp : DelayPools_) dp.fill(0.0f);
}

int FVioMetaSoundGraph::FindNodeIndex(const ooovio::Uuid7& NodeId) const {
    if (!NodeId.IsValid()) return -1;
    for (size_t i = 0; i < NodeCount_; ++i) {
        if (Nodes_[i].NodeId == NodeId) return static_cast<int>(i);
    }
    return -1;
}

ooovio::Uuid7 FVioMetaSoundGraph::AddNode(EVioMetaSoundNodeType Type,
                                          float P0, float P1, float P2, float P3) {
    if (NodeCount_ >= kMaxNodes || Type == EVioMetaSoundNodeType::None) return ooovio::Uuid7::Nil();
    NodeSlot& slot = Nodes_[NodeCount_];
    slot.NodeId = ooovio::Uuid7::New();
    slot.Type = Type;
    slot.Param[0].store(P0, std::memory_order_relaxed);
    slot.Param[1].store(P1, std::memory_order_relaxed);
    slot.Param[2].store(P2, std::memory_order_relaxed);
    slot.Param[3].store(P3, std::memory_order_relaxed);
    slot.GateState.store(1u, std::memory_order_relaxed);
    slot.WavePtr = nullptr;
    slot.WaveLen = 0;
    slot.Phase = 0.0;
    slot.PlayCursor = 0.0;
    slot.EnvVal = 0.0;
    slot.EnvTime = 0.0;
    slot.EnvStage = 0;
    slot.BqZ1 = 0.0;
    slot.BqZ2 = 0.0;
    slot.DelayWrite = 0;
    slot.DelaySlotIndex = -1;
    slot.LatchedRandomPitch = 1.0f;
    slot.bPitchLatched = false;
    slot.HasStereo = false;
    if (Type == EVioMetaSoundNodeType::DelayLine && NextDelayPool_ < static_cast<int>(DelayPools_.size())) {
        slot.DelaySlotIndex = NextDelayPool_++;
        DelayPools_[static_cast<size_t>(slot.DelaySlotIndex)].fill(0.0f);
    }
    if (OutputNodeIndex_ < 0) OutputNodeIndex_ = static_cast<int>(NodeCount_);
    ++NodeCount_;
    return slot.NodeId;
}

bool FVioMetaSoundGraph::SetWaveBuffer(const ooovio::Uuid7& NodeId, const float* PcmData, size_t FrameCount) {
    const int idx = FindNodeIndex(NodeId);
    if (idx < 0) return false;
    Nodes_[static_cast<size_t>(idx)].WavePtr = PcmData;
    Nodes_[static_cast<size_t>(idx)].WaveLen = FrameCount;
    return true;
}

bool FVioMetaSoundGraph::Connect(const ooovio::Uuid7& SourceNodeId, const ooovio::Uuid7& DestNodeId, float Weight) {
    if (EdgeCount_ >= kMaxEdges) return false;
    const int src = FindNodeIndex(SourceNodeId);
    const int dst = FindNodeIndex(DestNodeId);
    if (src < 0 || dst < 0 || src == dst) return false;
    Edges_[EdgeCount_++] = EdgeSlot{src, dst, Weight};
    return true;
}

bool FVioMetaSoundGraph::SetOutputNode(const ooovio::Uuid7& NodeId) {
    const int idx = FindNodeIndex(NodeId);
    if (idx < 0) return false;
    OutputNodeIndex_ = idx;
    return true;
}

bool FVioMetaSoundGraph::SetParamAtomic(const ooovio::Uuid7& NodeId, int ParamIndex, float Value) {
    if (ParamIndex < 0 || ParamIndex >= 4) return false;
    const int idx = FindNodeIndex(NodeId);
    if (idx < 0) return false;
    Nodes_[static_cast<size_t>(idx)].Param[ParamIndex].store(Value, std::memory_order_release);
    return true;
}

float FVioMetaSoundGraph::GetParamAtomic(const ooovio::Uuid7& NodeId, int ParamIndex) const {
    if (ParamIndex < 0 || ParamIndex >= 4) return 0.0f;
    const int idx = FindNodeIndex(NodeId);
    if (idx < 0) return 0.0f;
    return Nodes_[static_cast<size_t>(idx)].Param[ParamIndex].load(std::memory_order_acquire);
}

void FVioMetaSoundGraph::TriggerNoteAtomic(const ooovio::Uuid7& AdsrNodeId) {
    const int idx = FindNodeIndex(AdsrNodeId);
    if (idx < 0) return;
    Nodes_[static_cast<size_t>(idx)].GateState.store(1u, std::memory_order_release);
}

void FVioMetaSoundGraph::ReleaseNoteAtomic(const ooovio::Uuid7& AdsrNodeId) {
    const int idx = FindNodeIndex(AdsrNodeId);
    if (idx < 0) return;
    Nodes_[static_cast<size_t>(idx)].GateState.store(0u, std::memory_order_release);
}

void FVioMetaSoundGraph::ResetState() {
    for (size_t i = 0; i < NodeCount_; ++i) {
        auto& n = Nodes_[i];
        n.Phase = 0.0;
        n.PlayCursor = 0.0;
        n.EnvVal = 0.0;
        n.EnvTime = 0.0;
        n.EnvStage = 0;
        n.BqZ1 = 0.0;
        n.BqZ2 = 0.0;
        n.DelayWrite = 0;
        n.bPitchLatched = false;
    }
    for (auto& dp : DelayPools_) dp.fill(0.0f);
}

void FVioMetaSoundGraph::ProcessBlock(float* OutStereoInterleaved, int FrameCount, int SampleRate) {
    if (!OutStereoInterleaved || FrameCount <= 0 || OutputNodeIndex_ < 0 ||
        static_cast<size_t>(OutputNodeIndex_) >= NodeCount_) {
        return;
    }
    const int sr = std::max(8000, SampleRate);
    const double dt = 1.0 / static_cast<double>(sr);

    int offset = 0;
    while (offset < FrameCount) {
        const int n = std::min<int>(FrameCount - offset, static_cast<int>(kMaxBlockFrames));

        // Evaluate nodes in topological authoring order with ZERO heap allocations
        for (size_t ni = 0; ni < NodeCount_; ++ni) {
            NodeSlot& node = Nodes_[ni];
            float* out_m = node.MonoOut.data();
            for (int f = 0; f < n; ++f) out_m[f] = 0.0f;
            node.HasStereo = false;

            for (size_t ei = 0; ei < EdgeCount_; ++ei) {
                const EdgeSlot& e = Edges_[ei];
                if (e.DstIndex == static_cast<int>(ni) && e.SrcIndex >= 0 &&
                    static_cast<size_t>(e.SrcIndex) < NodeCount_) {
                    const float* src_m = Nodes_[static_cast<size_t>(e.SrcIndex)].MonoOut.data();
                    const float w = e.Weight;
                    for (int f = 0; f < n; ++f) out_m[f] += src_m[f] * w;
                }
            }

            const float p0 = node.Param[0].load(std::memory_order_acquire);
            const float p1 = node.Param[1].load(std::memory_order_acquire);
            const float p2 = node.Param[2].load(std::memory_order_acquire);
            const float p3 = node.Param[3].load(std::memory_order_acquire);

            switch (node.Type) {
                case EVioMetaSoundNodeType::Oscillator: {
                    const double freq = std::max(1.0, static_cast<double>(p0 > 0.0f ? p0 : 220.0f));
                    const float amp = (p1 > 0.0f) ? p1 : 0.4f;
                    const int wf = static_cast<int>(p2);
                    const double inc = freq * dt;
                    for (int f = 0; f < n; ++f) {
                        const double ph = node.Phase;
                        float s = 0.0f;
                        if (wf == 1) s = static_cast<float>(2.0 * ph - 1.0);
                        else if (wf == 2) s = (ph < 0.5) ? 1.0f : -1.0f;
                        else if (wf == 3) s = static_cast<float>(4.0 * std::fabs(ph - 0.5) - 1.0);
                        else s = static_cast<float>(std::sin(2.0 * PI * ph));
                        out_m[f] += s * amp;
                        node.Phase += inc;
                        if (node.Phase >= 1.0) node.Phase -= std::floor(node.Phase);
                    }
                    break;
                }
                case EVioMetaSoundNodeType::WavePlayer: {
                    if (node.WavePtr && node.WaveLen > 0) {
                        const double pitch = FMath::Clamp(static_cast<double>(p0 > 0.0f ? p0 : 1.0f), 0.1, 4.0);
                        const float gain = (p1 > 0.0f) ? p1 : 1.0f;
                        const bool loop = (p2 > 0.5f);
                        for (int f = 0; f < n; ++f) {
                            if (node.PlayCursor >= static_cast<double>(node.WaveLen)) {
                                if (loop) node.PlayCursor = std::fmod(node.PlayCursor, static_cast<double>(node.WaveLen));
                                else break;
                            }
                            size_t i0 = static_cast<size_t>(node.PlayCursor);
                            size_t i1 = (i0 + 1 < node.WaveLen) ? (i0 + 1) : (loop ? 0 : i0);
                            float frac = static_cast<float>(node.PlayCursor - static_cast<double>(i0));
                            out_m[f] += (node.WavePtr[i0] * (1.0f - frac) + node.WavePtr[i1] * frac) * gain;
                            node.PlayCursor += pitch;
                        }
                    }
                    break;
                }
                case EVioMetaSoundNodeType::RandomPitch: {
                    if (!node.bPitchLatched) {
                        uint64_t s = static_cast<uint64_t>(std::max(1.0f, p2)) * 6364136223846793005ULL + 1442695040888963407ULL;
                        float u = static_cast<float>((s >> 40) & 0xFFFFFFu) / static_cast<float>(1u << 24);
                        float lo = (p0 > 0.0f) ? p0 : 0.9f;
                        float hi = (p1 > lo) ? p1 : 1.1f;
                        node.LatchedRandomPitch = lo + (hi - lo) * u;
                        node.bPitchLatched = true;
                    }
                    for (int f = 0; f < n; ++f) out_m[f] *= node.LatchedRandomPitch;
                    break;
                }
                case EVioMetaSoundNodeType::AdsrEnvelope: {
                    const double att = std::max(1e-4, static_cast<double>(p0 > 0.0f ? p0 : 0.01f));
                    const double dec = std::max(1e-4, static_cast<double>(p1 > 0.0f ? p1 : 0.08f));
                    const double sus = FMath::Clamp(static_cast<double>(p2 > 0.0f ? p2 : 0.7f), 0.0, 1.0);
                    const double rel = std::max(1e-4, static_cast<double>(p3 > 0.0f ? p3 : 0.15f));
                    const bool gate = (node.GateState.load(std::memory_order_acquire) != 0u);
                    if (!gate && node.EnvStage < 3) {
                        node.EnvStage = 3;
                        node.EnvTime = 0.0;
                    }
                    for (int f = 0; f < n; ++f) {
                        if (node.EnvStage == 0) {
                            node.EnvTime += dt;
                            node.EnvVal = std::min(1.0, node.EnvTime / att);
                            if (node.EnvTime >= att) { node.EnvStage = 1; node.EnvTime = 0.0; }
                        } else if (node.EnvStage == 1) {
                            node.EnvTime += dt;
                            const double t = std::min(1.0, node.EnvTime / dec);
                            node.EnvVal = 1.0 + (sus - 1.0) * t;
                            if (node.EnvTime >= dec) { node.EnvStage = 2; node.EnvTime = 0.0; }
                        } else if (node.EnvStage == 2) {
                            node.EnvVal = sus;
                        } else if (node.EnvStage == 3) {
                            node.EnvTime += dt;
                            node.EnvVal = std::max(0.0, node.EnvVal * (1.0 - dt / rel));
                            if (node.EnvTime >= rel || node.EnvVal <= 1e-5) { node.EnvVal = 0.0; node.EnvStage = 4; }
                        } else {
                            node.EnvVal = 0.0;
                        }
                        out_m[f] *= static_cast<float>(node.EnvVal);
                    }
                    break;
                }
                case EVioMetaSoundNodeType::BiquadFilter: {
                    const double fc = FMath::Clamp(static_cast<double>(p0 > 0.0f ? p0 : 1200.0f), 20.0, sr * 0.45);
                    const double q = std::max(0.1, static_cast<double>(p1 > 0.0f ? p1 : 0.7071f));
                    const int mode = static_cast<int>(p2);
                    const double w0 = 2.0 * PI * fc / static_cast<double>(sr);
                    const double cw = std::cos(w0);
                    const double sw = std::sin(w0);
                    const double alpha = sw / (2.0 * q);
                    double b0, b1, b2, a0, a1, a2;
                    if (mode == 1) {
                        b0 = (1.0 + cw) * 0.5; b1 = -(1.0 + cw); b2 = (1.0 + cw) * 0.5;
                    } else if (mode == 2) {
                        b0 = alpha; b1 = 0.0; b2 = -alpha;
                    } else {
                        b0 = (1.0 - cw) * 0.5; b1 = 1.0 - cw; b2 = (1.0 - cw) * 0.5;
                    }
                    a0 = 1.0 + alpha; a1 = -2.0 * cw; a2 = 1.0 - alpha;
                    const double inv_a0 = 1.0 / a0;
                    b0 *= inv_a0; b1 *= inv_a0; b2 *= inv_a0; a1 *= inv_a0; a2 *= inv_a0;
                    double z1 = node.BqZ1, z2 = node.BqZ2;
                    for (int f = 0; f < n; ++f) {
                        const double x = out_m[f];
                        const double y = b0 * x + z1;
                        z1 = b1 * x - a1 * y + z2;
                        z2 = b2 * x - a2 * y;
                        out_m[f] = static_cast<float>(y);
                    }
                    node.BqZ1 = z1; node.BqZ2 = z2;
                    break;
                }
                case EVioMetaSoundNodeType::DelayLine: {
                    if (node.DelaySlotIndex >= 0 && node.DelaySlotIndex < static_cast<int>(DelayPools_.size())) {
                        auto& ring = DelayPools_[static_cast<size_t>(node.DelaySlotIndex)];
                        const size_t delay_samps = std::clamp<size_t>(
                            static_cast<size_t>(std::max(1.0f, p0) * 0.001f * static_cast<float>(sr)),
                            1u, kMaxDelaySamples - 1u);
                        const float fb = FMath::Clamp(p1, 0.0f, 0.92f);
                        const float wet = FMath::Clamp(p2 > 0.0f ? p2 : 0.35f, 0.0f, 1.0f);
                        for (int f = 0; f < n; ++f) {
                            const size_t rpos = (node.DelayWrite + kMaxDelaySamples - delay_samps) % kMaxDelaySamples;
                            const float delayed = ring[rpos];
                            const float in_s = out_m[f];
                            ring[node.DelayWrite] = in_s + delayed * fb;
                            node.DelayWrite = (node.DelayWrite + 1u) % kMaxDelaySamples;
                            out_m[f] = in_s * (1.0f - wet) + delayed * wet;
                        }
                    }
                    break;
                }
                case EVioMetaSoundNodeType::GainMixer: {
                    const float g = (p0 >= 0.0f) ? p0 : 1.0f;
                    for (int f = 0; f < n; ++f) out_m[f] *= g;
                    break;
                }
                case EVioMetaSoundNodeType::SpatialPanner: {
                    const double pan = (static_cast<double>(FMath::Clamp(p0, -1.0f, 1.0f)) + 1.0) * 0.5;
                    const float gain = (p1 > 0.0f) ? p1 : 1.0f;
                    const float gL = static_cast<float>(std::cos(pan * PI * 0.5)) * gain;
                    const float gR = static_cast<float>(std::sin(pan * PI * 0.5)) * gain;
                    for (int f = 0; f < n; ++f) {
                        node.StereoOut[static_cast<size_t>(f * 2 + 0)] = out_m[f] * gL;
                        node.StereoOut[static_cast<size_t>(f * 2 + 1)] = out_m[f] * gR;
                    }
                    node.HasStereo = true;
                    break;
                }
                default: break;
            }
        }

        const NodeSlot& out_node = Nodes_[static_cast<size_t>(OutputNodeIndex_)];
        for (int f = 0; f < n; ++f) {
            if (out_node.HasStereo) {
                OutStereoInterleaved[(offset + f) * 2 + 0] = out_node.StereoOut[static_cast<size_t>(f * 2 + 0)];
                OutStereoInterleaved[(offset + f) * 2 + 1] = out_node.StereoOut[static_cast<size_t>(f * 2 + 1)];
            } else {
                const float s = out_node.MonoOut[static_cast<size_t>(f)];
                OutStereoInterleaved[(offset + f) * 2 + 0] = s;
                OutStereoInterleaved[(offset + f) * 2 + 1] = s;
            }
        }
        offset += n;
    }
}

// ============================================================================
// 10. 6-Ray BVH Room Acoustics Estimator -> Dynamic FDN Reverb
// ============================================================================
FVioRoomAcoustics EstimateRoomAcoustics(UWorld* World,
                                        const FVector& ListenerPos,
                                        float MaxRayDistCm) {
    FVioRoomAcoustics res{};
    if (!World) return res;

    const double max_d = std::max(50.0, static_cast<double>(MaxRayDistCm));
    const FVector dirs[6] = {
        FVector( 1.0,  0.0,  0.0),
        FVector(-1.0,  0.0,  0.0),
        FVector( 0.0,  1.0,  0.0),
        FVector( 0.0, -1.0,  0.0),
        FVector( 0.0,  0.0,  1.0),
        FVector( 0.0,  0.0, -1.0)
    };

    double sum_dist = 0.0;
    int hits = 0;
    for (int i = 0; i < 6; ++i) {
        FHitResult hr;
        if (World->LineTraceSingleByChannel(hr, ListenerPos, ListenerPos + dirs[i] * max_d, ECC_Visibility)) {
            sum_dist += static_cast<double>(hr.Distance);
            ++hits;
        }
    }

    res.HitCount = hits;
    const float enclosed = static_cast<float>(hits) / 6.0f;
    const float avg_cm = (hits > 0) ? static_cast<float>(sum_dist / static_cast<double>(hits)) : static_cast<float>(max_d);
    res.AvgHitDistanceCm = avg_cm;

    const float norm_sz = FMath::Clamp(avg_cm / 1500.0f, 0.10f, 1.80f);
    res.RoomSize = FMath::Clamp(0.20f + norm_sz * 0.95f, 0.15f, 1.85f);
    res.DecayRT60 = FMath::Clamp(0.25f + norm_sz * 2.40f * (0.35f + 0.65f * enclosed), 0.25f, 5.0f);
    res.DampingHz = FMath::Clamp(9500.0f - norm_sz * 3200.0f, 2200.0f, 12000.0f);
    res.WetMix = FMath::Clamp(0.08f + enclosed * 0.42f, 0.05f, 0.55f);
    return res;
}

void ApplyRoomAcousticsToReverb(const FVioRoomAcoustics& Acoustics, FVioFDNReverb& OutReverb) {
    OutReverb.RoomSize = Acoustics.RoomSize;
    OutReverb.DecayRT60 = Acoustics.DecayRT60;
    OutReverb.DampingHz = Acoustics.DampingHz;
    OutReverb.WetMix = Acoustics.WetMix;
}
