#pragma once

#include "CoreMinimal.h"
#include "Materials/MaterialInterface.h"
#include "ooovio/uuid7.h"

#include <cstdint>
#include <vector>

enum class EVioMediaState : uint8 {
    Closed = 0,
    Stopped = 1,
    Playing = 2,
    Paused = 3
};

enum class EVioProceduralVideoPattern : uint8 {
    ColorBars = 0,
    GradientWave = 1,
    Checkerboard = 2
};

struct FVioVideoFrame {
    int32 Width = 0;
    int32 Height = 0;
    std::vector<uint8_t> RGBA8;
};

class UVioMediaPlayer : public UObject {
    OOOVIO_DECLARE_CLASS(UVioMediaPlayer, UObject, MediaAssets)
public:
    ooovio::Uuid7 PlayerId;

    UVioMediaPlayer() : PlayerId(ooovio::Uuid7::New()) {}

    // Opens a procedural video stream, a PPM/image file, or a directory of numbered frames.
    bool OpenSource(const FString& SourceUri,
                    int32 Width = 256,
                    int32 Height = 256,
                    float FrameRate = 30.0f,
                    float DurationSeconds = 10.0f);

    // Opens an explicit in-memory RGBA8 frame sequence.
    bool OpenFrameSequence(std::vector<FVioVideoFrame> Frames, float FrameRate = 30.0f);

    void Close();

    bool Play();
    bool Pause();
    bool Rewind();
    bool Seek(double TimeSeconds);
    bool SetRate(float InRate);
    float GetRate() const { return Rate_; }

    void SetLooping(bool bInLooping) { bLooping_ = bInLooping; }
    bool IsLooping() const { return bLooping_; }

    bool IsPlaying() const { return State_ == EVioMediaState::Playing && Rate_ != 0.0f; }
    bool IsPaused() const { return State_ == EVioMediaState::Paused; }
    bool IsReady() const { return State_ != EVioMediaState::Closed; }
    EVioMediaState GetState() const { return State_; }

    double GetTimeSeconds() const { return CurrentTimeSeconds_; }
    double GetDurationSeconds() const { return DurationSeconds_; }
    uint64_t GetCurrentFrameIndex() const { return CurrentFrameIndex_; }
    int32 GetVideoWidth() const { return VideoWidth_; }
    int32 GetVideoHeight() const { return VideoHeight_; }
    float GetFrameRate() const { return FrameRate_; }
    const FString& GetSourceUri() const { return SourceUri_; }

    void SetProceduralPattern(EVioProceduralVideoPattern Pattern) { Pattern_ = Pattern; }
    EVioProceduralVideoPattern GetProceduralPattern() const { return Pattern_; }

    void SetTargetTexture(UTexture2D* Texture);
    UTexture2D* GetTargetTexture() const { return TargetTexture_; }

    // Advances playback by DeltaSeconds * Rate and writes RGBA8 pixels into TargetTexture (if bound).
    bool Tick(float DeltaSeconds);

    uint64_t GetFrameVersion() const { return FrameVersion_; }
    const std::vector<uint8_t>& GetCurrentFrameRGBA8() const { return CurrentFrameRGBA8_; }
    bool IsHardwareVideoDecoded() const { return bHardwareDecoded_; }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override;

private:
    void RenderCurrentFrame();
    void PushFrameToTexture();

    FString SourceUri_;
    EVioMediaState State_ = EVioMediaState::Closed;
    EVioProceduralVideoPattern Pattern_ = EVioProceduralVideoPattern::GradientWave;
    bool bLooping_ = false;
    bool bHardwareDecoded_ = false;
    float Rate_ = 1.0f;
    float FrameRate_ = 30.0f;
    double DurationSeconds_ = 0.0;
    double CurrentTimeSeconds_ = 0.0;
    uint64_t CurrentFrameIndex_ = 0;
    uint64_t FrameVersion_ = 0;
    int32 VideoWidth_ = 0;
    int32 VideoHeight_ = 0;

    std::vector<FVioVideoFrame> FrameSequence_;
    std::vector<uint8_t> CurrentFrameRGBA8_;
    UTexture2D* TargetTexture_ = nullptr;
};

class UVioMediaTexture : public UTexture2D {
    OOOVIO_DECLARE_CLASS(UVioMediaTexture, UTexture2D, MediaAssets)
public:
    ooovio::Uuid7 MediaTextureId;
    UVioMediaPlayer* MediaPlayer = nullptr;

    UVioMediaTexture() : MediaTextureId(ooovio::Uuid7::New()) {}

    void SetMediaPlayer(UVioMediaPlayer* InPlayer);
    UVioMediaPlayer* GetMediaPlayer() const { return MediaPlayer; }
    bool UpdateResourceFromPlayer();

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override;
};

namespace ooovio {

// Hardware-accelerated H.264/HEVC video decoding via macOS AVFoundation/VideoToolbox.
bool DecodeVideoFileHardware(const std::string& file_path,
                             std::vector<FVioVideoFrame>& out_frames,
                             float& out_fps,
                             int max_frames = 300);

// Hardware-accelerated H.264 .mp4 video encoder via macOS AVAssetWriter/VideoToolbox (used for round-trip verification).
bool EncodeTestMp4VideoHardware(const std::string& out_mp4_path,
                                const std::vector<FVioVideoFrame>& frames,
                                float fps = 30.0f);

} // namespace ooovio
