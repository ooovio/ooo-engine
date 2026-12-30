#include "ooovio/vio_media.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace fs = std::filesystem;

namespace {

bool LoadPpmFrame(const fs::path& path, FVioVideoFrame& out_frame) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    f >> magic;
    if (magic != "P6") return false;

    auto skipComments = [&]() {
        while (f) {
            int c = f.peek();
            if (std::isspace(c)) { f.get(); continue; }
            if (c == '#') {
                std::string dummy;
                std::getline(f, dummy);
                continue;
            }
            break;
        }
    };

    int w = 0, h = 0, maxval = 0;
    skipComments(); f >> w;
    skipComments(); f >> h;
    skipComments(); f >> maxval;
    f.get(); // single whitespace separator before binary RGB payload
    if (w <= 0 || h <= 0 || maxval <= 0 || maxval > 255) return false;

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    if (!f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()))) {
        return false;
    }

    out_frame.Width = w;
    out_frame.Height = h;
    out_frame.RGBA8.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    const size_t px_count = static_cast<size_t>(w) * static_cast<size_t>(h);
    for (size_t i = 0; i < px_count; ++i) {
        out_frame.RGBA8[i * 4 + 0] = rgb[i * 3 + 0];
        out_frame.RGBA8[i * 4 + 1] = rgb[i * 3 + 1];
        out_frame.RGBA8[i * 4 + 2] = rgb[i * 3 + 2];
        out_frame.RGBA8[i * 4 + 3] = 255u;
    }
    return true;
}

void SynthesizeProceduralFrame(int32 width,
                               int32 height,
                               uint64_t frame_idx,
                               double time_sec,
                               EVioProceduralVideoPattern pattern,
                               std::vector<uint8_t>& out_rgba) {
    if (width <= 0 || height <= 0) {
        out_rgba.clear();
        return;
    }
    out_rgba.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);

    const uint32_t shift_x = static_cast<uint32_t>(frame_idx * 4u);
    const float phase = static_cast<float>(time_sec * 2.0);

    for (int32 y = 0; y < height; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(std::max(1, height - 1));
        for (int32 x = 0; x < width; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(std::max(1, width - 1));
            uint8_t r = 0, g = 0, b = 0;

            if (pattern == EVioProceduralVideoPattern::ColorBars) {
                static const uint8_t kBars[8][3] = {
                    {235, 235, 235}, {235, 235, 16}, {16, 235, 235}, {16, 235, 16},
                    {235, 16, 235},  {235, 16, 16},  {16, 16, 235},  {16, 16, 16}
                };
                const int bar = static_cast<int>(((static_cast<uint32_t>(x) + shift_x) * 8u) / static_cast<uint32_t>(width)) & 7;
                r = kBars[bar][0];
                g = kBars[bar][1];
                b = kBars[bar][2];
            } else if (pattern == EVioProceduralVideoPattern::Checkerboard) {
                const int cx = static_cast<int>((static_cast<uint32_t>(x) + shift_x) / 16u);
                const int cy = static_cast<int>(static_cast<uint32_t>(y) / 16u);
                const bool light = ((cx + cy) & 1) == 0;
                r = light ? 220u : 40u;
                g = light ? 220u : 48u;
                b = light ? 230u : 64u;
            } else {
                // GradientWave
                const float rf = 0.5f + 0.5f * std::sin(u * 6.283185f + phase);
                const float gf = 0.5f + 0.5f * std::cos(v * 6.283185f - phase * 0.7f);
                const float bf = 0.5f + 0.5f * std::sin((u + v) * 3.141593f + phase * 1.3f);
                r = static_cast<uint8_t>(FMath::Clamp(rf * 255.0f, 0.0f, 255.0f));
                g = static_cast<uint8_t>(FMath::Clamp(gf * 255.0f, 0.0f, 255.0f));
                b = static_cast<uint8_t>(FMath::Clamp(bf * 255.0f, 0.0f, 255.0f));
            }

            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
            out_rgba[idx + 0] = r;
            out_rgba[idx + 1] = g;
            out_rgba[idx + 2] = b;
            out_rgba[idx + 3] = 255u;
        }
    }
}

} // namespace

bool UVioMediaPlayer::OpenSource(const FString& SourceUri,
                                 int32 Width,
                                 int32 Height,
                                 float FrameRate,
                                 float DurationSeconds) {
    Close();
    if (SourceUri.IsEmpty()) return false;

    SourceUri_ = SourceUri;
    FrameRate_ = FMath::Max(1.0f, FrameRate);

    std::error_code ec;
    const fs::path p(SourceUri.Std());
    if (fs::is_directory(p, ec)) {
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            if (entry.path().extension() == ".ppm") files.push_back(entry.path());
        }
        std::sort(files.begin(), files.end());
        for (const auto& fp : files) {
            FVioVideoFrame frame;
            if (LoadPpmFrame(fp, frame)) {
                FrameSequence_.push_back(std::move(frame));
            }
        }
    } else if (fs::is_regular_file(p, ec)) {
        std::string ext = p.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".ppm") {
            FVioVideoFrame frame;
            if (LoadPpmFrame(p, frame)) {
                FrameSequence_.push_back(std::move(frame));
            }
        } else if (ext == ".mp4" || ext == ".mov" || ext == ".m4v" || ext == ".webm") {
            float decoded_fps = FrameRate_;
            if (ooovio::DecodeVideoFileHardware(p.string(), FrameSequence_, decoded_fps) &&
                !FrameSequence_.empty()) {
                bHardwareDecoded_ = true;
                FrameRate_ = FMath::Max(1.0f, decoded_fps);
            }
        }
    }

    if (!FrameSequence_.empty()) {
        VideoWidth_ = FrameSequence_[0].Width;
        VideoHeight_ = FrameSequence_[0].Height;
        DurationSeconds_ = static_cast<double>(FrameSequence_.size()) / static_cast<double>(FrameRate_);
    } else {
        // Deterministic procedural RGBA8 stream fallback (supports procedural://colorbars, checkerboard, gradient)
        std::string low = SourceUri.ToLower().Std();
        if (low.find("colorbar") != std::string::npos) {
            Pattern_ = EVioProceduralVideoPattern::ColorBars;
        } else if (low.find("checker") != std::string::npos) {
            Pattern_ = EVioProceduralVideoPattern::Checkerboard;
        } else {
            Pattern_ = EVioProceduralVideoPattern::GradientWave;
        }
        VideoWidth_ = FMath::Max(1, Width);
        VideoHeight_ = FMath::Max(1, Height);
        DurationSeconds_ = static_cast<double>(FMath::Max(0.1f, DurationSeconds));
    }

    CurrentTimeSeconds_ = 0.0;
    CurrentFrameIndex_ = 0;
    Rate_ = 1.0f;
    State_ = EVioMediaState::Stopped;
    RenderCurrentFrame();
    PushFrameToTexture();
    return true;
}

bool UVioMediaPlayer::OpenFrameSequence(std::vector<FVioVideoFrame> Frames, float FrameRate) {
    Close();
    if (Frames.empty()) return false;
    for (const auto& fr : Frames) {
        if (fr.Width <= 0 || fr.Height <= 0) return false;
        const size_t expected = static_cast<size_t>(fr.Width) * static_cast<size_t>(fr.Height) * 4u;
        if (fr.RGBA8.size() < expected) return false;
    }

    SourceUri_ = TEXT("memory://frame_sequence");
    FrameSequence_ = std::move(Frames);
    FrameRate_ = FMath::Max(1.0f, FrameRate);
    VideoWidth_ = FrameSequence_[0].Width;
    VideoHeight_ = FrameSequence_[0].Height;
    DurationSeconds_ = static_cast<double>(FrameSequence_.size()) / static_cast<double>(FrameRate_);
    CurrentTimeSeconds_ = 0.0;
    CurrentFrameIndex_ = 0;
    Rate_ = 1.0f;
    State_ = EVioMediaState::Stopped;
    RenderCurrentFrame();
    PushFrameToTexture();
    return true;
}

void UVioMediaPlayer::Close() {
    SourceUri_.Empty();
    FrameSequence_.clear();
    CurrentFrameRGBA8_.clear();
    State_ = EVioMediaState::Closed;
    bHardwareDecoded_ = false;
    CurrentTimeSeconds_ = 0.0;
    DurationSeconds_ = 0.0;
    CurrentFrameIndex_ = 0;
    VideoWidth_ = 0;
    VideoHeight_ = 0;
}

bool UVioMediaPlayer::Play() {
    if (!IsReady()) return false;
    if (Rate_ == 0.0f) Rate_ = 1.0f;
    State_ = EVioMediaState::Playing;
    return true;
}

bool UVioMediaPlayer::Pause() {
    if (!IsReady()) return false;
    State_ = EVioMediaState::Paused;
    return true;
}

bool UVioMediaPlayer::Rewind() {
    return Seek(0.0);
}

bool UVioMediaPlayer::Seek(double TimeSeconds) {
    if (!IsReady()) return false;
    if (DurationSeconds_ <= 0.0) {
        CurrentTimeSeconds_ = 0.0;
    } else if (bLooping_) {
        double m = std::fmod(TimeSeconds, DurationSeconds_);
        if (m < 0.0) m += DurationSeconds_;
        CurrentTimeSeconds_ = m;
    } else {
        CurrentTimeSeconds_ = FMath::Clamp(TimeSeconds, 0.0, DurationSeconds_);
    }

    CurrentFrameIndex_ = static_cast<uint64_t>(std::floor(CurrentTimeSeconds_ * static_cast<double>(FrameRate_)));
    if (!FrameSequence_.empty() && CurrentFrameIndex_ >= FrameSequence_.size()) {
        CurrentFrameIndex_ = FrameSequence_.size() - 1u;
    }
    RenderCurrentFrame();
    PushFrameToTexture();
    return true;
}

bool UVioMediaPlayer::SetRate(float InRate) {
    if (!IsReady()) return false;
    Rate_ = InRate;
    if (Rate_ == 0.0f && State_ == EVioMediaState::Playing) {
        State_ = EVioMediaState::Paused;
    } else if (Rate_ != 0.0f && State_ == EVioMediaState::Paused) {
        State_ = EVioMediaState::Playing;
    }
    return true;
}

void UVioMediaPlayer::SetTargetTexture(UTexture2D* Texture) {
    TargetTexture_ = Texture;
    if (TargetTexture_ && !CurrentFrameRGBA8_.empty()) {
        PushFrameToTexture();
    }
}

bool UVioMediaPlayer::Tick(float DeltaSeconds) {
    if (!IsPlaying() || DeltaSeconds <= 0.0f) return false;

    double next_time = CurrentTimeSeconds_ + static_cast<double>(DeltaSeconds) * static_cast<double>(Rate_);
    if (DurationSeconds_ > 0.0) {
        if (bLooping_) {
            next_time = std::fmod(next_time, DurationSeconds_);
            if (next_time < 0.0) next_time += DurationSeconds_;
        } else {
            if (next_time >= DurationSeconds_) {
                next_time = DurationSeconds_;
                State_ = EVioMediaState::Stopped;
            } else if (next_time < 0.0) {
                next_time = 0.0;
                State_ = EVioMediaState::Stopped;
            }
        }
    }

    CurrentTimeSeconds_ = next_time;
    uint64_t new_frame = static_cast<uint64_t>(std::floor(CurrentTimeSeconds_ * static_cast<double>(FrameRate_)));
    if (!FrameSequence_.empty() && new_frame >= FrameSequence_.size()) {
        new_frame = FrameSequence_.size() - 1u;
    }
    CurrentFrameIndex_ = new_frame;
    RenderCurrentFrame();
    PushFrameToTexture();
    return true;
}

void UVioMediaPlayer::RenderCurrentFrame() {
    if (!FrameSequence_.empty()) {
        const size_t idx = std::min<size_t>(static_cast<size_t>(CurrentFrameIndex_), FrameSequence_.size() - 1u);
        const FVioVideoFrame& src = FrameSequence_[idx];
        VideoWidth_ = src.Width;
        VideoHeight_ = src.Height;
        CurrentFrameRGBA8_ = src.RGBA8;
    } else {
        SynthesizeProceduralFrame(VideoWidth_, VideoHeight_, CurrentFrameIndex_,
                                  CurrentTimeSeconds_, Pattern_, CurrentFrameRGBA8_);
    }
    ++FrameVersion_;
}

void UVioMediaPlayer::PushFrameToTexture() {
    if (!TargetTexture_ || VideoWidth_ <= 0 || VideoHeight_ <= 0 || CurrentFrameRGBA8_.empty()) return;
    TargetTexture_->SizeX = VideoWidth_;
    TargetTexture_->SizeY = VideoHeight_;
    TargetTexture_->RGBA8Pixels = CurrentFrameRGBA8_;
    // Reset cached GPU handle so renderer uploads refreshed pixels on next frame
    TargetTexture_->GpuTextureId = ooovio::Uuid7::Nil();
}

void UVioMediaPlayer::AddReferencedObjects(FReferenceCollector& Collector) {
    UObject::AddReferencedObjects(Collector);
    if (TargetTexture_) Collector.AddReferencedObject(TargetTexture_);
}

void UVioMediaTexture::SetMediaPlayer(UVioMediaPlayer* InPlayer) {
    MediaPlayer = InPlayer;
    if (MediaPlayer) {
        MediaPlayer->SetTargetTexture(this);
        UpdateResourceFromPlayer();
    }
}

bool UVioMediaTexture::UpdateResourceFromPlayer() {
    if (!MediaPlayer || !MediaPlayer->IsReady()) return false;
    const auto& pixels = MediaPlayer->GetCurrentFrameRGBA8();
    if (pixels.empty()) return false;
    SizeX = MediaPlayer->GetVideoWidth();
    SizeY = MediaPlayer->GetVideoHeight();
    RGBA8Pixels = pixels;
    GpuTextureId = ooovio::Uuid7::Nil();
    return true;
}

void UVioMediaTexture::AddReferencedObjects(FReferenceCollector& Collector) {
    UTexture2D::AddReferencedObjects(Collector);
    if (MediaPlayer) Collector.AddReferencedObject(MediaPlayer);
}

#if !defined(__APPLE__) && !defined(_WIN32)
namespace ooovio {

bool DecodeVideoFileHardware(const std::string& /*file_path*/,
                             std::vector<FVioVideoFrame>& /*out_frames*/,
                             float& /*out_fps*/,
                             int /*max_frames*/) {
    return false;
}

bool EncodeTestMp4VideoHardware(const std::string& /*out_mp4_path*/,
                                const std::vector<FVioVideoFrame>& /*frames*/,
                                float /*fps*/) {
    return false;
}

} // namespace ooovio
#endif
