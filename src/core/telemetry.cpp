#include "ooovio/telemetry.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <malloc/malloc.h>
#elif defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#endif

namespace ooovio {

namespace {
std::mutex g_telemetry_mutex;

const char* SeverityName(LogSeverity s) {
    switch (s) {
        case LogSeverity::Verbose: return "Verbose";
        case LogSeverity::Log:     return "Log";
        case LogSeverity::Display: return "Display";
        case LogSeverity::Warning: return "Warning";
        case LogSeverity::Error:   return "Error";
        case LogSeverity::Fatal:   return "Fatal";
    }
    return "Log";
}

uint64_t NowMs() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}
} // namespace

double GetProcessRSSMB() {
#if defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    std::ifstream f("/proc/self/statm");
    long pages = 0, rss = 0;
    if (f >> pages >> rss) return static_cast<double>(rss * 4096L) / (1024.0 * 1024.0);
    return 0.0;
#endif
}

void PurgeAllMallocZones() {
#if defined(__APPLE__)
    vm_address_t* zones = nullptr;
    unsigned int zone_count = 0;
    if (malloc_get_all_zones(mach_task_self(), nullptr, &zones, &zone_count) == KERN_SUCCESS && zones) {
        for (unsigned int i = 0; i < zone_count; ++i) {
            if (auto* z = reinterpret_cast<malloc_zone_t*>(zones[i])) {
                malloc_zone_pressure_relief(z, 0);
            }
        }
    }
    malloc_zone_pressure_relief(nullptr, 0);
#endif
}

Telemetry& Telemetry::Get() {
    static Telemetry instance;
    return instance;
}

void Telemetry::SetJsonLogEnabled(bool enabled) {
    std::lock_guard<std::mutex> lk(g_telemetry_mutex);
    json_log_enabled_ = enabled;
}

void Telemetry::SetJsonLogPath(const std::string& path) {
    std::lock_guard<std::mutex> lk(g_telemetry_mutex);
    json_log_path_ = path;
    json_log_enabled_ = true;
}

void Telemetry::SetLogToStderrOnly(bool enabled) {
    std::lock_guard<std::mutex> lk(g_telemetry_mutex);
    log_to_stderr_only_ = enabled;
}

std::string Telemetry::EscapeJson(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

void Telemetry::WriteJsonLine(const std::string& line) {
    if (!json_log_path_.empty()) {
        std::ofstream f(json_log_path_, std::ios::app);
        if (f) f << line << "\n";
    } else {
        std::fwrite(line.data(), 1, line.size(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    }
}

void Telemetry::EmitLog(const char* category, LogSeverity severity, const std::string& message) {
    std::lock_guard<std::mutex> lk(g_telemetry_mutex);
    const char* cat = category ? category : "LogOoovio";
    const char* sev = SeverityName(severity);
    if (json_log_enabled_) {
        std::ostringstream oss;
        oss << "{\"ts_ms\":" << NowMs()
            << ",\"event\":\"log\""
            << ",\"category\":\"" << EscapeJson(cat) << "\""
            << ",\"severity\":\"" << sev << "\""
            << ",\"message\":\"" << EscapeJson(message) << "\"}";
        WriteJsonLine(oss.str());
    }
    // Always emit UE-compatible log line to stderr/stdout for proof parsers (or strictly stderr in MCP mode)
    FILE* stream = (log_to_stderr_only_ || severity >= LogSeverity::Error) ? stderr : stdout;
    std::fprintf(stream, "%s: %s: %s\n", cat, sev, message.c_str());
    std::fflush(stream);
}

void Telemetry::EmitEvent(const char* event_type, const std::string& json_payload) {
    std::lock_guard<std::mutex> lk(g_telemetry_mutex);
    if (!json_log_enabled_) return;
    std::ostringstream oss;
    oss << "{\"ts_ms\":" << NowMs()
        << ",\"event\":\"" << EscapeJson(event_type ? event_type : "info") << "\""
        << ",\"data\":" << (json_payload.empty() ? "{}" : json_payload) << "}";
    WriteJsonLine(oss.str());
}

void Telemetry::RecordFrame(const FrameMetrics& metrics) {
    std::lock_guard<std::mutex> lk(g_telemetry_mutex);
    last_frame_ = metrics;
    if (json_log_enabled_ && (metrics.frame_index == 0 || (metrics.frame_index % 30) == 0)) {
        std::ostringstream oss;
        oss << "{\"ts_ms\":" << NowMs()
            << ",\"event\":\"frame\""
            << ",\"frame\":" << metrics.frame_index
            << ",\"dt_s\":" << metrics.delta_seconds
            << ",\"cpu_ms\":" << metrics.cpu_tick_ms
            << ",\"render_ms\":" << metrics.render_ms
            << ",\"gpu_ms\":" << metrics.gpu_ms
            << ",\"draws\":" << metrics.draw_calls
            << ",\"draws_culled\":" << metrics.draws_culled
            << ",\"tris\":" << metrics.triangles
            << ",\"raycasts\":" << metrics.raycasts
            << ",\"overlaps\":" << metrics.overlaps
            << ",\"skinned\":" << metrics.skinned_meshes
            << ",\"skinned_culled\":" << metrics.skinned_culled
            << ",\"rss_mb\":" << metrics.rss_mb
            << ",\"gpu_mb\":" << metrics.gpu_mb << "}";
        WriteJsonLine(oss.str());
    }
}

uint64_t Telemetry::TraceNowUs() const {
    using namespace std::chrono;
    static const auto kOrigin = steady_clock::now();
    return static_cast<uint64_t>(duration_cast<microseconds>(steady_clock::now() - kOrigin).count());
}

void Telemetry::RecordTraceSpan(const char* name, const char* category, uint64_t start_us, uint64_t dur_us, uint32_t tid) {
    static constexpr size_t kMaxTraceEvents = 32768u;
    std::lock_guard<std::mutex> lk(g_telemetry_mutex);
    TraceEvent ev;
    ev.name = name ? name : "unnamed";
    ev.cat = category ? category : "engine";
    ev.ph = 'X';
    ev.ts_us = start_us;
    ev.dur_us = dur_us;
    ev.tid = tid;
    if (trace_events_.size() < kMaxTraceEvents) {
        trace_events_.push_back(std::move(ev));
    } else {
        trace_events_[trace_write_idx_] = std::move(ev);
        trace_write_idx_ = (trace_write_idx_ + 1u) % kMaxTraceEvents;
        trace_wrapped_ = true;
    }
}

void Telemetry::RecordTraceCounter(const char* name, double value) {
    static constexpr size_t kMaxTraceEvents = 32768u;
    const uint64_t ts = TraceNowUs();
    std::lock_guard<std::mutex> lk(g_telemetry_mutex);
    TraceEvent ev;
    ev.name = name ? name : "counter";
    ev.cat = "memory";
    ev.ph = 'C';
    ev.ts_us = ts;
    ev.tid = 1u;
    ev.counter_val = value;
    if (trace_events_.size() < kMaxTraceEvents) {
        trace_events_.push_back(std::move(ev));
    } else {
        trace_events_[trace_write_idx_] = std::move(ev);
        trace_write_idx_ = (trace_write_idx_ + 1u) % kMaxTraceEvents;
        trace_wrapped_ = true;
    }
}

size_t Telemetry::TraceEventCount() const {
    std::lock_guard<std::mutex> lk(g_telemetry_mutex);
    return trace_events_.size();
}

void Telemetry::ClearTraceEvents() {
    std::lock_guard<std::mutex> lk(g_telemetry_mutex);
    trace_events_.clear();
    trace_write_idx_ = 0;
    trace_wrapped_ = false;
}

bool Telemetry::ExportChromeTraceJson(const std::string& path, size_t* out_event_count) const {
    std::vector<TraceEvent> ordered;
    {
        std::lock_guard<std::mutex> lk(g_telemetry_mutex);
        ordered.reserve(trace_events_.size());
        if (!trace_wrapped_) {
            ordered = trace_events_;
        } else {
            for (size_t i = trace_write_idx_; i < trace_events_.size(); ++i) ordered.push_back(trace_events_[i]);
            for (size_t i = 0; i < trace_write_idx_; ++i) ordered.push_back(trace_events_[i]);
        }
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;
    f << "{\"displayTimeUnit\":\"ms\",\"traceEvents\":[\n";
    for (size_t i = 0; i < ordered.size(); ++i) {
        const auto& ev = ordered[i];
        if (i > 0) f << ",\n";
        if (ev.ph == 'C') {
            f << "{\"name\":\"" << EscapeJson(ev.name)
              << "\",\"cat\":\"" << EscapeJson(ev.cat)
              << "\",\"ph\":\"C\",\"pid\":1,\"tid\":" << ev.tid
              << ",\"ts\":" << ev.ts_us
              << ",\"args\":{\"value\":" << ev.counter_val << "}}";
        } else {
            f << "{\"name\":\"" << EscapeJson(ev.name)
              << "\",\"cat\":\"" << EscapeJson(ev.cat)
              << "\",\"ph\":\"X\",\"pid\":1,\"tid\":" << ev.tid
              << ",\"ts\":" << ev.ts_us
              << ",\"dur\":" << ev.dur_us << "}";
        }
    }
    f << "\n]}\n";
    if (out_event_count) *out_event_count = ordered.size();
    return static_cast<bool>(f);
}

namespace {
std::mutex& CpuHotspotMutex() { static std::mutex M; return M; }
std::unordered_map<std::string, CpuHotspotEntry>& CpuHotspotMap() {
    static std::unordered_map<std::string, CpuHotspotEntry> S;
    return S;
}
} // namespace

void RecordCpuHotspot(const std::string& category, const Uuid7& object_id, const std::string& name, double ms) {
    if (ms < 0.0) return;
    std::string key = category + ":" + object_id.ToString() + ":" + name;
    std::lock_guard<std::mutex> lk(CpuHotspotMutex());
    auto& e = CpuHotspotMap()[key];
    if (e.call_count == 0) {
        e.category = category;
        e.object_id = object_id;
        e.name = name;
    }
    e.total_ms += ms;
    if (ms > e.max_ms) e.max_ms = ms;
    e.call_count++;
}

std::vector<CpuHotspotEntry> GetCpuHotspots(size_t top_n) {
    std::vector<CpuHotspotEntry> out;
    {
        std::lock_guard<std::mutex> lk(CpuHotspotMutex());
        out.reserve(CpuHotspotMap().size());
        for (const auto& [k, v] : CpuHotspotMap()) {
            (void)k;
            out.push_back(v);
        }
    }
    std::sort(out.begin(), out.end(), [](const CpuHotspotEntry& a, const CpuHotspotEntry& b) {
        return a.total_ms > b.total_ms;
    });
    if (out.size() > top_n) out.resize(top_n);
    return out;
}

void ClearCpuHotspots() {
    std::lock_guard<std::mutex> lk(CpuHotspotMutex());
    CpuHotspotMap().clear();
}

} // namespace ooovio
