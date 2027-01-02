#pragma once

#include "ooo/rhi.h"
#include "ooo/telemetry.h"
#include "ooo/uuid7.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class UWorld;
class AHUD;

namespace ooo {

class Renderer;

enum class EVioCaptureFormat : uint8_t {
    Png       = 0,
    RawRgba8  = 1,
    RawFramed = 2
};

const char* CaptureFormatName(EVioCaptureFormat fmt);
bool ParseCaptureFormat(const std::string& name, EVioCaptureFormat& out_fmt);

// Fast ARM64 NEON SIMD (vld4q_u8/vst4q_u8 with exact scalar tail) & portable BGRA8 -> RGBA8 conversion.
// Safe for both out-of-place and in-place (src == dst) buffers and arbitrary odd widths.
void ConvertBgraToRgbaRow(const uint8_t* src_bgra, uint8_t* dst_rgba, int width);
void ConvertBgraToRgbaRows(const uint8_t* src_bgra, size_t src_row_stride,
                           uint8_t* dst_rgba, size_t dst_row_stride,
                           int width, int height);

// IEEE 802.3 CRC32 (via zlib) over arbitrary byte span.
uint32_t ComputeCrc32(const uint8_t* data, size_t size);

// Fast deterministic cross-platform RFC 2083 lossless RGBA8 PNG encoder via streaming zlib.
// compression_level is clamped to [0, 9] (default 1 = fast lossless).
bool EncodeRGBA8ToPngBytes(const uint8_t* rgba8,
                           int width,
                           int height,
                           std::vector<uint8_t>& out_png,
                           int compression_level = 1);

// Binary file writer creating parent directories as needed and reporting explicit errors.
bool WriteBytesToFile(const std::string& file_path,
                      const uint8_t* data,
                      size_t size,
                      std::string* out_error = nullptr);

bool SaveRGBA8ToPngFile(const std::string& file_path,
                        const uint8_t* rgba8,
                        int width,
                        int height,
                        int compression_level = 1,
                        std::string* out_error = nullptr);

// Self-describing lossless raw stream framing ("OOORAW01" little-endian packed 44-byte header):
//   [0..7]   magic     "OOORAW01" (8B)
//   [8..11]  seq_index uint32
//   [12..15] width     uint32
//   [16..19] height    uint32
//   [20..27] frame_id  uint64
//   [28..35] tick_id   uint64
//   [36..39] crc32     uint32 (IEEE CRC32 of w*h*4 RGBA8 payload)
//   [40..43] reserved  uint32 (0)
static constexpr size_t kRawFramedHeaderBytes = 44u;
static constexpr char kRawFramedMagic[8] = {'O', 'O', 'O', 'R', 'A', 'W', '0', '1'};

struct FVioRawFramedHeader {
    uint32_t seq_index = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint64_t frame_id = 0u;
    uint64_t tick_id = 0u;
    uint32_t crc32 = 0u;
    uint32_t reserved = 0u;
};

void SerializeRawFramedHeader(const FVioRawFramedHeader& hdr, uint8_t out_bytes[kRawFramedHeaderBytes]);
bool DeserializeRawFramedHeader(const uint8_t in_bytes[kRawFramedHeaderBytes], FVioRawFramedHeader& out_hdr);

bool WriteRawFramedSingleFile(const std::string& file_path,
                              const FVioRawFramedHeader& hdr,
                              const uint8_t* rgba8,
                              size_t rgba_bytes,
                              std::string* out_error = nullptr);

struct FVioRawFramedReadFrame {
    FVioRawFramedHeader header{};
    std::vector<uint8_t> rgba8;
};

bool ReadRawFramedStreamFile(const std::string& stream_path,
                             std::vector<FVioRawFramedReadFrame>& out_frames,
                             std::string* out_error = nullptr);

// Per-stage summary timing statistics (avg / p50 / p95 / max).
struct FVioCaptureTimingStats {
    double avg_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double max_ms = 0.0;
    size_t count = 0u;
};

FVioCaptureTimingStats ComputeCaptureTimingStats(const std::vector<double>& samples);

struct FVioCaptureSequenceConfig {
    std::string output_dir;
    std::string stream_path;
    EVioCaptureFormat format = EVioCaptureFormat::Png;
    int compression_level = 1;         // 0..9
    uint32_t max_staging_buffers = 4u; // 1..16
    uint32_t max_encode_queue = 4u;    // 1..32
    uint32_t worker_threads = 2u;      // 1..8
    int default_width = 0;
    int default_height = 0;
    double write_delay_ms = 0.0;       // optional deterministic slow-destination knob
};

struct FVioCaptureFrameRequest {
    std::string output_path;
    int width = 0;
    int height = 0;
};

enum class EVioCaptureFrameStatus : uint8_t {
    Pending   = 0,
    Completed = 1,
    Failed    = 2,
    Cancelled = 3
};

const char* CaptureFrameStatusName(EVioCaptureFrameStatus st);

struct FVioCaptureFrameResult {
    uint32_t seq_index = 0u;
    uint64_t frame_id = 0u;
    uint64_t tick_id = 0u;
    int width = 0;
    int height = 0;
    std::string output_path;
    uint64_t bytes_written = 0u;
    double submit_ms = 0.0;
    double wait_ms = 0.0;
    double readback_ms = 0.0;
    double encode_ms = 0.0;
    double write_ms = 0.0;
    double total_ms = 0.0;
    EVioCaptureFrameStatus status = EVioCaptureFrameStatus::Pending;
    std::string error;
};

struct FVioCaptureFailure {
    uint32_t seq_index = 0u;
    uint64_t frame_id = 0u;
    uint64_t tick_id = 0u;
    std::string output_path;
    std::string error;
};

struct FVioCaptureStepResult {
    bool ok = false;
    std::string error;
    uint32_t seq_index = 0u;
    uint64_t frame_id = 0u;
    uint64_t tick_id = 0u;
    int width = 0;
    int height = 0;
    std::string output_path;
    double submit_ms = 0.0;
    double wait_ms = 0.0;
    uint32_t staging_in_flight = 0u;
    uint32_t encode_queue_depth = 0u;
    bool backpressure_waited = false;
    uint32_t completed_frames = 0u;
    uint32_t failed_frames = 0u;
};

struct FVioCaptureSequenceSummary {
    bool ok = true;
    bool active = false;
    bool finished = false;
    bool cancelled = false;
    Uuid7 sequence_id = Uuid7::Nil();
    EVioCaptureFormat format = EVioCaptureFormat::Png;
    std::string output_dir;
    std::string stream_path;
    int compression_level = 1;
    uint32_t max_staging_buffers = 4u;
    uint32_t max_encode_queue = 4u;
    uint32_t worker_threads = 2u;

    uint32_t submitted_frames = 0u;
    uint32_t completed_frames = 0u;
    uint32_t failed_frames = 0u;
    uint32_t cancelled_frames = 0u;
    uint32_t staging_in_flight = 0u;
    uint32_t encode_queue_depth = 0u;
    uint32_t peak_staging_in_flight = 0u;
    uint32_t peak_encode_queue_depth = 0u;
    uint64_t backpressure_waits = 0u;
    uint64_t total_bytes_written = 0u;

    double wall_elapsed_ms = 0.0;
    double render_fps = 0.0;
    double end_to_end_fps = 0.0;

    FVioCaptureTimingStats submit_ms{};
    FVioCaptureTimingStats wait_ms{};
    FVioCaptureTimingStats readback_ms{};
    FVioCaptureTimingStats encode_ms{};
    FVioCaptureTimingStats write_ms{};
    FVioCaptureTimingStats total_ms{};

    std::vector<uint32_t> missing_frame_indices;
    std::vector<FVioCaptureFailure> failures;
    std::vector<FVioCaptureFrameResult> frames;
};

// Ordered asynchronous capture pipeline with bounded GPU staging ring, bounded CPU encode queue,
// backpressure accounting, clean cancellation, and explicit Finish() drain.
// Render-thread methods (Start/CaptureFrame/PollStatus/Finish/Cancel) must be called from the
// thread owning the Renderer/IRHIDevice; worker threads never touch RHI objects.
class FVioCaptureSequenceManager {
public:
    FVioCaptureSequenceManager() = default;
    ~FVioCaptureSequenceManager();

    FVioCaptureSequenceManager(const FVioCaptureSequenceManager&) = delete;
    FVioCaptureSequenceManager& operator=(const FVioCaptureSequenceManager&) = delete;

    bool IsActive() const { return active_; }
    Uuid7 SequenceId() const { return sequence_id_; }
    const FVioCaptureSequenceConfig& Config() const { return config_; }

    bool Start(IRHIDevice* device,
               const FVioCaptureSequenceConfig& cfg,
               std::string* out_error = nullptr);

    bool CaptureFrame(Renderer* renderer,
                      UWorld* world,
                      AHUD* hud,
                      void* drawable_layer,
                      FrameMetrics& out_metrics,
                      const FVioCaptureFrameRequest& req,
                      FVioCaptureStepResult& out_step);

    bool PollStatus(FVioCaptureSequenceSummary& out_summary);
    bool Finish(FVioCaptureSequenceSummary& out_summary);
    bool Cancel(FVioCaptureSequenceSummary& out_summary);
    void Cancel();

private:
    struct PendingGpuSlot {
        uint64_t handle = 0u;
        uint32_t seq_index = 0u;
        uint64_t frame_id = 0u;
        uint64_t tick_id = 0u;
        int width = 0;
        int height = 0;
        double submit_ms = 0.0;
        std::string output_path;
    };

    struct EncodeJob {
        uint32_t seq_index = 0u;
        uint64_t frame_id = 0u;
        uint64_t tick_id = 0u;
        int width = 0;
        int height = 0;
        double submit_ms = 0.0;
        double wait_ms = 0.0;
        double readback_ms = 0.0;
        std::string output_path;
        std::vector<uint8_t> rgba8;
        bool readback_failed = false;
        std::string readback_error;
    };

    void WorkerLoop();
    void DrainReadyGpuSlotsNonBlocking();
    void ResolveAndEnqueueOldestGpuSlot(bool wait_if_pending,
                                        double& io_wait_ms,
                                        bool& io_backpressure_waited);
    void EnqueueEncodeJobBounded(EncodeJob&& job,
                                 double& io_wait_ms,
                                 bool& io_backpressure_waited);
    bool JoinWorkersAndCloseStream();
    void BuildSummary(FVioCaptureSequenceSummary& out_summary) const;

    IRHIDevice* device_ = nullptr;
    FVioCaptureSequenceConfig config_{};
    Uuid7 sequence_id_ = Uuid7::Nil();
    std::string fallback_temp_dir_;
    bool active_ = false;
    bool finished_ = false;
    bool stream_mode_ = false;
    bool has_first_capture_ = false;
    double first_capture_start_s_ = 0.0;
    double end_time_s_ = 0.0;

    uint32_t next_seq_index_ = 0u;
    uint64_t next_handle_ = 1u;

    // Render-thread owned FIFO of in-flight GPU staging captures
    std::deque<PendingGpuSlot> gpu_in_flight_;
    uint32_t peak_staging_in_flight_ = 0u;

    // Shared mutex-protected encode queue & ordered results
    mutable std::mutex mtx_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_not_full_;
    std::condition_variable cv_stream_order_;
    std::condition_variable cv_cancel_;

    std::deque<EncodeJob> encode_queue_;
    uint32_t encode_in_flight_ = 0u;
    uint32_t peak_encode_queue_depth_ = 0u;
    uint64_t backpressure_waits_ = 0u;
    uint32_t next_stream_write_seq_ = 0u;
    bool finish_requested_ = false;
    bool cancel_requested_ = false;
    bool cancelled_ = false;

    std::ofstream stream_file_;
    std::vector<FVioCaptureFrameResult> frames_;
    std::vector<std::thread> workers_;
};

} // namespace ooo
