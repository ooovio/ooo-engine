#pragma once

#include "ooovio/uuid7.h"
#include <cstdint>
#include <string>
#include <vector>

namespace ooovio {

enum class LogSeverity : uint8_t {
    Verbose = 0,
    Log     = 1,
    Display = 2,
    Warning = 3,
    Error   = 4,
    Fatal   = 5,
};

struct FrameMetrics {
    uint64_t frame_index = 0;
    double delta_seconds = 0.0;
    double cpu_tick_ms = 0.0;
    double render_ms = 0.0;
    double gpu_ms = 0.0;
    uint32_t draw_calls = 0;
    uint32_t draws_culled = 0;
    uint32_t triangles = 0;
    uint32_t raycasts = 0;
    uint32_t overlaps = 0;
    uint32_t skinned_meshes = 0;
    uint32_t skinned_culled = 0;
    double rss_mb = 0.0;
    double gpu_mb = 0.0;
};

double GetProcessRSSMB();
void PurgeAllMallocZones();

struct TraceEvent {
    std::string name;
    std::string cat;
    char ph = 'X'; // 'X' = complete duration span, 'C' = counter sample
    uint64_t ts_us = 0;
    uint64_t dur_us = 0;
    uint32_t tid = 1;
    double counter_val = 0.0;
};

class Telemetry {
public:
    static Telemetry& Get();

    void SetJsonLogEnabled(bool enabled);
    bool IsJsonLogEnabled() const { return json_log_enabled_; }
    void SetJsonLogPath(const std::string& path);
    void SetLogToStderrOnly(bool enabled);

    void EmitLog(const char* category, LogSeverity severity, const std::string& message);
    void EmitEvent(const char* event_type, const std::string& json_payload);
    void RecordFrame(const FrameMetrics& metrics);
    const FrameMetrics& LastFrame() const { return last_frame_; }

    // Perfetto / Chrome Trace Event (chrome://tracing) ring-buffer profiler
    uint64_t TraceNowUs() const;
    void RecordTraceSpan(const char* name, const char* category, uint64_t start_us, uint64_t dur_us, uint32_t tid = 1);
    void RecordTraceCounter(const char* name, double value);
    bool ExportChromeTraceJson(const std::string& path, size_t* out_event_count = nullptr) const;
    size_t TraceEventCount() const;
    void ClearTraceEvents();

    static std::string EscapeJson(const std::string& in);

private:
    Telemetry() = default;
    void WriteJsonLine(const std::string& line);

    bool json_log_enabled_ = false;
    bool log_to_stderr_only_ = false;
    std::string json_log_path_;
    FrameMetrics last_frame_{};
    std::vector<TraceEvent> trace_events_;
    size_t trace_write_idx_ = 0;
    bool trace_wrapped_ = false;
};

class ScopedTrace {
public:
    ScopedTrace(const char* name, const char* category = "engine")
        : name_(name), category_(category), start_us_(Telemetry::Get().TraceNowUs()) {}
    ~ScopedTrace() {
        const uint64_t end_us = Telemetry::Get().TraceNowUs();
        const uint64_t dur = (end_us >= start_us_) ? (end_us - start_us_) : 0ULL;
        Telemetry::Get().RecordTraceSpan(name_, category_, start_us_, dur, 1u);
    }
    ScopedTrace(const ScopedTrace&) = delete;
    ScopedTrace& operator=(const ScopedTrace&) = delete;

private:
    const char* name_;
    const char* category_;
    uint64_t start_us_;
};

#define OOOVIO_TRACE_CONCAT_INNER(a, b) a##b
#define OOOVIO_TRACE_CONCAT(a, b) OOOVIO_TRACE_CONCAT_INNER(a, b)
#define OOOVIO_TRACE_SCOPE(Name, Cat) ::ooovio::ScopedTrace OOOVIO_TRACE_CONCAT(_ooovio_trace_scope_, __LINE__)(Name, Cat)

struct CpuHotspotEntry {
    std::string category;
    Uuid7 object_id;
    std::string name;
    double total_ms = 0.0;
    double max_ms = 0.0;
    uint64_t call_count = 0;
};

void RecordCpuHotspot(const std::string& category, const Uuid7& object_id, const std::string& name, double ms);
std::vector<CpuHotspotEntry> GetCpuHotspots(size_t top_n = 20);
void ClearCpuHotspots();

} // namespace ooovio
