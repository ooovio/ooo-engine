#include "ooo/mcp_server.h"
#include "ooo/engine_paths.h"
#include "ooo/vio_streaming.h"
#include "ooo/asset_importer.h"
#include "ooo/vio_usd.h"
#include "ooo/vio_media.h"
#include "ooo/uasset_reader.h"
#include "ooo/uasset_bytecode.h"
#include "ooo/vio_script_vm.h"
#include "ooo/vio_script_arm64_jit.h"
#include "ooo/vio_script_x64_jit.h"
#include "ooo/vio_gpu_scene.h"
#include "ooo/telemetry.h"
#include "ooo/builder.h"
#include "ooo/engine_host.h"
#include "ooo/umap_loader.h"
#include "ooo/audio.h"
#include "ooo/vio_audio_acoustics.h"
#include "ooo/vio_audio_ext.h"
#include <zlib.h>
#include "ooo/vio_particles.h"
#include "ooo/vio_pcg.h"
#include "ooo/vio_ai_ext.h"
#include "ooo/vio_mass_ecs.h"
#include "ooo/vio_sim_ext.h"
#include "ooo/vio_anim_ext.h"
#include "ooo/vio_framework_ext.h"
#include "ooo/vio_net_replay.h"
#include "ooo/vio_sdf_gi.h"
#include "ooo/vio_font.h"
#include "ooo/vio_ui.h"
#include "ooo/vio_texture_stream.h"
#include "ooo/texture_decode.h"
#include "ooo/rhi_cuda.h"
#include "ooo/blueprint_runtime.h"

#include "ue/AI/NavigationSystem.h"
#include "ue/AI/BehaviorTree.h"
#include "ue/EnhancedInput.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Camera/CameraComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SpotLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/LightPostExt.h"
#include "ue/Components/SplineComponent.h"
#include "ue/Components/DecalComponent.h"
#include "ue/Components/LandscapeComponent.h"
#include "ue/Engine/DataTable.h"
#include "ue/Engine/Engine.h"
#include "ue/GameFramework/GameModeBase.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/AbilitySystemComponent.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Materials/MaterialInstanceDynamic.h"
#include "ue/Sound/SoundBase.h"
#include "ue/NiagaraComponent.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Serialization/JsonSerializer.h"
#include "ue/Misc/CommandLine.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Misc/Paths.h"
#include "ue/Modules/ModuleManager.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#include <atomic>
#include <cerrno>
#include <chrono>
#include <mutex>
#include <queue>
#include <thread>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace fs = std::filesystem;

namespace ooo {

namespace {

static std::string EscapeJsonStr(const std::string& s) {
    return Telemetry::EscapeJson(s);
}

static std::string Base64Encode(const std::vector<uint8_t>& data) {
    static const char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2u) / 3u) * 4u);
    size_t i = 0;
    while (i + 2u < data.size()) {
        uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8) |
                     static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTbl[(v >> 18) & 63u]);
        out.push_back(kTbl[(v >> 12) & 63u]);
        out.push_back(kTbl[(v >> 6) & 63u]);
        out.push_back(kTbl[v & 63u]);
        i += 3u;
    }
    if (i < data.size()) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1u < data.size()) v |= static_cast<uint32_t>(data[i + 1u]) << 8;
        out.push_back(kTbl[(v >> 18) & 63u]);
        out.push_back(kTbl[(v >> 12) & 63u]);
        out.push_back((i + 1u < data.size()) ? kTbl[(v >> 6) & 63u] : '=');
        out.push_back('=');
    }
    return out;
}

static bool ReadFileBytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz <= 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

static std::string LowerStr(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static bool GetVec3(const TSharedPtr<FJsonObject>& obj, const char* key, FVector& out, const FVector& def = FVector::ZeroVector) {
    out = def;
    if (!obj.IsValid()) return false;
    const TArray<TSharedPtr<FJsonValue>>* arr = nullptr;
    if (!obj->TryGetArrayField(key, arr) || !arr || arr->Num() < 3) return false;
    out.X = (*arr)[0]->AsNumber();
    out.Y = (*arr)[1]->AsNumber();
    out.Z = (*arr)[2]->AsNumber();
    return true;
}

static bool GetRot(const TSharedPtr<FJsonObject>& obj, const char* key, FRotator& out, const FRotator& def = FRotator::ZeroRotator) {
    out = def;
    if (!obj.IsValid()) return false;
    const TArray<TSharedPtr<FJsonValue>>* arr = nullptr;
    if (!obj->TryGetArrayField(key, arr) || !arr || arr->Num() < 3) return false;
    out.Pitch = (*arr)[0]->AsNumber();
    out.Yaw = (*arr)[1]->AsNumber();
    out.Roll = (*arr)[2]->AsNumber();
    return true;
}

static bool GetColor4(const TSharedPtr<FJsonObject>& obj, const char* key, FLinearColor& out, const FLinearColor& def = FLinearColor::White) {
    out = def;
    if (!obj.IsValid()) return false;
    const TArray<TSharedPtr<FJsonValue>>* arr = nullptr;
    if (!obj->TryGetArrayField(key, arr) || !arr || arr->Num() < 3) return false;
    out.R = static_cast<float>((*arr)[0]->AsNumber());
    out.G = static_cast<float>((*arr)[1]->AsNumber());
    out.B = static_cast<float>((*arr)[2]->AsNumber());
    out.A = (arr->Num() >= 4) ? static_cast<float>((*arr)[3]->AsNumber()) : 1.0f;
    return true;
}

static std::string GetStr(const TSharedPtr<FJsonObject>& obj, const char* key, const std::string& def = "") {
    if (!obj.IsValid()) return def;
    FString v;
    if (obj->TryGetStringField(key, v)) return v.Std();
    return def;
}

static double GetNum(const TSharedPtr<FJsonObject>& obj, const char* key, double def = 0.0) {
    if (!obj.IsValid()) return def;
    double v = def;
    if (obj->TryGetNumberField(key, v)) return v;
    return def;
}

static bool GetBool(const TSharedPtr<FJsonObject>& obj, const char* key, bool def = false) {
    if (!obj.IsValid()) return def;
    bool v = def;
    if (obj->TryGetBoolField(key, v)) return v;
    return def;
}

static TSharedPtr<FJsonValue> FindJsonField(const TSharedPtr<FJsonObject>& obj, const char* key) {
    if (!obj.IsValid()) return nullptr;
    const auto* v = obj->Values.Find(FString(key));
    return (v && *v) ? *v : nullptr;
}

static void AppendCaptureRtMetadataJson(std::ostringstream& ss, const FVioCaptureRtMetadata& rt) {
    ss << "{\"policy\":\"" << EscapeJsonStr(rt.policy) << "\""
       << ",\"requested_tier\":\"" << EscapeJsonStr(rt.requested_tier) << "\""
       << ",\"effective_tier\":\"" << EscapeJsonStr(rt.effective_tier) << "\""
       << ",\"selection_reason\":\"" << EscapeJsonStr(rt.selection_reason) << "\""
       << ",\"acceleration_tier\":\"" << EscapeJsonStr(rt.acceleration_tier) << "\""
       << ",\"resolution_divisor\":" << rt.resolution_divisor
       << ",\"internal_width\":" << rt.internal_width
       << ",\"internal_height\":" << rt.internal_height
       << ",\"capability_fallback\":" << (rt.capability_fallback ? "true" : "false")
       << "}";
}

static bool ParseSingleCaptureRtPinValue(const TSharedPtr<FJsonValue>& val,
                                         const char* field_name,
                                         EVioCaptureRtPinMode& out_mode,
                                         std::string& out_error) {
    if (!val.IsValid()) return true;
    if (val->Type == EJson::String) {
        const std::string s = val->AsString().Std();
        if (!ParseCaptureRtPinModeString(s, out_mode)) {
            out_error = std::string("Invalid ") + field_name + " '" + s +
                        "' (expected \"auto\", \"off\", \"low\", \"medium\", \"high\", or integer -1=auto, 0=off, 1=low, 2=medium, 3=high)";
            return false;
        }
        return true;
    }
    if (val->Type == EJson::Number) {
        const double d = val->AsNumber();
        if (!std::isfinite(d) || std::floor(d) != d || d < -1.0 || d > 3.0) {
            out_error = std::string("Invalid numeric ") + field_name +
                        " (expected integer -1=auto, 0=off, 1=low, 2=medium, 3=high)";
            return false;
        }
        if (!ParseCaptureRtPinModeInt(static_cast<int>(d), out_mode)) {
            out_error = std::string("Invalid numeric ") + field_name +
                        " (expected integer -1=auto, 0=off, 1=low, 2=medium, 3=high)";
            return false;
        }
        return true;
    }
    out_error = std::string("Invalid type for ") + field_name +
                " (expected string \"auto\"|\"off\"|\"low\"|\"medium\"|\"high\" or integer -1|0|1|2|3)";
    return false;
}

static bool ParseCaptureRtPinArgs(const TSharedPtr<FJsonObject>& args,
                                  EVioCaptureRtPinMode& out_mode,
                                  std::string& out_error) {
    out_mode = EVioCaptureRtPinMode::None;
    const auto v_pin = FindJsonField(args, "pin_rt_tier");
    const auto v_alias = FindJsonField(args, "rt_quality");
    EVioCaptureRtPinMode m_pin = EVioCaptureRtPinMode::None;
    EVioCaptureRtPinMode m_alias = EVioCaptureRtPinMode::None;
    if (v_pin.IsValid()) {
        if (!ParseSingleCaptureRtPinValue(v_pin, "pin_rt_tier", m_pin, out_error)) return false;
    }
    if (v_alias.IsValid()) {
        if (!ParseSingleCaptureRtPinValue(v_alias, "rt_quality", m_alias, out_error)) return false;
    }
    if (v_pin.IsValid() && v_alias.IsValid() && m_pin != m_alias) {
        out_error = "Conflicting pin_rt_tier and rt_quality values provided";
        return false;
    }
    out_mode = v_pin.IsValid() ? m_pin : m_alias;
    return true;
}

static bool ParseWarmupFramesArg(const TSharedPtr<FJsonObject>& args,
                                 int& out_warmup,
                                 std::string& out_error) {
    out_warmup = 0;
    const auto v = FindJsonField(args, "warmup_frames");
    if (!v.IsValid()) return true;
    if (v->Type != EJson::Number) {
        out_error = "Invalid warmup_frames (expected integer 0..120)";
        return false;
    }
    const double d = v->AsNumber();
    if (!std::isfinite(d) || std::floor(d) != d || d < 0.0 || d > 120.0) {
        out_error = "Invalid warmup_frames (expected integer in range 0..120)";
        return false;
    }
    out_warmup = static_cast<int>(d);
    return true;
}

static bool ParseCaptureDimensionArg(const TSharedPtr<FJsonObject>& args,
                                     const char* field_name,
                                     int default_val,
                                     int& out_dim,
                                     std::string& out_error) {
    out_dim = default_val;
    const auto v = FindJsonField(args, field_name);
    if (!v.IsValid()) return true;
    if (v->Type != EJson::Number) {
        out_error = std::string("Invalid ") + field_name + " (expected integer in range 0..16384)";
        return false;
    }
    const double d = v->AsNumber();
    if (!std::isfinite(d) || std::floor(d) != d || d < 0.0 || d > 16384.0) {
        out_error = std::string("Invalid ") + field_name + " (expected integer in range 0..16384)";
        return false;
    }
    out_dim = static_cast<int>(d);
    return true;
}

static void AppendNullableDouble(std::ostringstream& ss, bool has_val, double val) {
    if (has_val && std::isfinite(val)) ss << val;
    else ss << "null";
}

static void AppendNullableUint64(std::ostringstream& ss, bool has_val, uint64_t val) {
    if (has_val) ss << val;
    else ss << "null";
}

static void AppendPassEncoderTimingJson(std::ostringstream& ss, const PassEncoderTiming& e) {
    ss << "{\"kind\":\"" << GpuEncoderKindName(e.kind)
       << "\",\"encoder_index\":" << e.encoder_index
       << ",\"coverage\":\"" << GpuPassTimingCoverageName(e.coverage)
       << "\",\"missing_samples\":" << e.missing_samples
       << ",\"vertex_start_ms\":"; AppendNullableDouble(ss, e.has_vertex, e.vertex_start_ms);
    ss << ",\"vertex_end_ms\":"; AppendNullableDouble(ss, e.has_vertex, e.vertex_end_ms);
    ss << ",\"vertex_ms\":"; AppendNullableDouble(ss, e.has_vertex, e.vertex_ms);
    ss << ",\"fragment_start_ms\":"; AppendNullableDouble(ss, e.has_fragment, e.fragment_start_ms);
    ss << ",\"fragment_end_ms\":"; AppendNullableDouble(ss, e.has_fragment, e.fragment_end_ms);
    ss << ",\"fragment_ms\":"; AppendNullableDouble(ss, e.has_fragment, e.fragment_ms);
    ss << ",\"stage_gap_ms\":"; AppendNullableDouble(ss, e.has_stage_gap, e.stage_gap_ms);
    ss << ",\"stage_overlap_ms\":"; AppendNullableDouble(ss, e.has_stage_gap, e.stage_overlap_ms);
    ss << ",\"compute_start_ms\":"; AppendNullableDouble(ss, e.has_compute, e.compute_start_ms);
    ss << ",\"compute_end_ms\":"; AppendNullableDouble(ss, e.has_compute, e.compute_end_ms);
    ss << ",\"compute_ms\":"; AppendNullableDouble(ss, e.has_compute, e.compute_ms);
    ss << ",\"span_start_ms\":"; AppendNullableDouble(ss, e.has_span, e.span_start_ms);
    ss << ",\"span_end_ms\":"; AppendNullableDouble(ss, e.has_span, e.span_end_ms);
    ss << ",\"span_ms\":"; AppendNullableDouble(ss, e.has_span, e.span_ms);
    ss << ",\"active_ms\":"; AppendNullableDouble(ss, e.has_active, e.active_ms);
    ss << "}";
}

static void AppendPassTimingJson(std::ostringstream& ss, const PassTimingEntry& p, bool include_encoders) {
    ss << "{\"name\":\"" << EscapeJsonStr(p.name)
       << "\",\"cpu_ms\":" << p.cpu_ms
       << ",\"gpu_ms\":"; AppendNullableDouble(ss, p.has_measured_gpu, p.gpu_ms);
    ss << ",\"estimated_gpu_ms\":"; AppendNullableDouble(ss, p.has_estimated_gpu, p.estimated_gpu_ms);
    ss << ",\"timing_source\":\"" << GpuPassTimingSourceName(p.source)
       << "\",\"timing_coverage\":\"" << GpuPassTimingCoverageName(p.coverage)
       << "\",\"has_measured_gpu\":" << (p.has_measured_gpu ? "true" : "false")
       << ",\"has_stage_breakdown\":" << (p.has_stage_breakdown ? "true" : "false")
       << ",\"gpu_active_ms\":"; AppendNullableDouble(ss, p.has_measured_gpu, p.gpu_active_ms);
    ss << ",\"gpu_span_ms\":"; AppendNullableDouble(ss, p.has_span, p.gpu_span_ms);
    ss << ",\"span_start_ms\":"; AppendNullableDouble(ss, p.has_span, p.span_start_ms);
    ss << ",\"span_end_ms\":"; AppendNullableDouble(ss, p.has_span, p.span_end_ms);
    ss << ",\"vertex_ms\":"; AppendNullableDouble(ss, p.has_vertex_ms, p.vertex_ms);
    ss << ",\"fragment_ms\":"; AppendNullableDouble(ss, p.has_fragment_ms, p.fragment_ms);
    ss << ",\"compute_ms\":"; AppendNullableDouble(ss, p.has_compute_ms, p.compute_ms);
    ss << ",\"stage_gap_ms\":"; AppendNullableDouble(ss, p.has_stage_gap_ms, p.stage_gap_ms);
    ss << ",\"intra_pass_overlap_ms\":"; AppendNullableDouble(ss, p.has_measured_gpu, p.intra_pass_overlap_ms);
    ss << ",\"overlap_with_other_passes_ms\":"; AppendNullableDouble(ss, p.has_overlap_metrics, p.overlap_with_other_passes_ms);
    ss << ",\"span_overlap_with_other_passes_ms\":"; AppendNullableDouble(ss, p.has_overlap_metrics && p.has_span, p.span_overlap_with_other_passes_ms);
    ss << ",\"encoders_total\":" << p.encoders_total
       << ",\"encoders_sampled\":" << p.encoders_sampled
       << ",\"encoders_complete\":" << p.encoders_complete
       << ",\"render_encoders\":" << p.render_encoders
       << ",\"compute_encoders\":" << p.compute_encoders
       << ",\"missing_sample_count\":" << p.missing_sample_count;
    if (include_encoders) {
        ss << ",\"encoders\":[";
        for (size_t i = 0u; i < p.encoders.size(); ++i) {
            if (i > 0u) ss << ",";
            AppendPassEncoderTimingJson(ss, p.encoders[i]);
        }
        ss << "]";
    }
    ss << "}";
}

static void AppendFrameTimingSummaryJson(std::ostringstream& ss, const GpuFrameTimingSummary& s) {
    ss << "{\"frame_sequence\":" << s.frame_sequence
       << ",\"timing_source\":\"" << GpuPassTimingSourceName(s.source)
       << "\",\"timing_coverage\":\"" << GpuPassTimingCoverageName(s.coverage)
       << "\",\"explicit_profiling_active\":" << (s.explicit_profiling_active ? "true" : "false")
       << ",\"stage_boundary_counters_supported\":" << (s.stage_boundary_counters_supported ? "true" : "false")
       << ",\"stage_boundary_counters_enabled\":" << (s.stage_boundary_counters_enabled ? "true" : "false")
       << ",\"pending_gpu_completion\":" << (s.pending_gpu_completion ? "true" : "false")
       << ",\"command_buffer_gpu_ms\":"; AppendNullableDouble(ss, s.has_command_buffer_gpu_ms, s.command_buffer_gpu_ms);
    ss << ",\"sampled_timeline_span_ms\":"; AppendNullableDouble(ss, s.has_timeline_metrics, s.sampled_timeline_span_ms);
    ss << ",\"sampled_active_union_ms\":"; AppendNullableDouble(ss, s.has_timeline_metrics, s.sampled_active_union_ms);
    ss << ",\"sum_pass_active_ms\":"; AppendNullableDouble(ss, s.has_timeline_metrics, s.sum_pass_active_ms);
    ss << ",\"sum_pass_span_ms\":"; AppendNullableDouble(ss, s.has_timeline_metrics, s.sum_pass_span_ms);
    ss << ",\"total_inter_pass_overlap_ms\":"; AppendNullableDouble(ss, s.has_timeline_metrics, s.total_inter_pass_overlap_ms);
    ss << ",\"total_timeline_gap_ms\":"; AppendNullableDouble(ss, s.has_timeline_metrics, s.total_timeline_gap_ms);
    ss << ",\"encoders_total\":" << s.encoders_total
       << ",\"encoders_sampled\":" << s.encoders_sampled
       << ",\"encoders_complete\":" << s.encoders_complete
       << ",\"missing_sample_count\":" << s.missing_sample_count
       << ",\"clock_calibration\":{\"method\":\"" << EscapeJsonStr(s.clock_calibration.method)
       << "\",\"valid\":" << (s.clock_calibration.valid ? "true" : "false")
       << ",\"ns_per_gpu_tick\":"; AppendNullableDouble(ss, s.clock_calibration.valid, s.clock_calibration.ns_per_gpu_tick);
    ss << ",\"cpu_start_ns\":"; AppendNullableUint64(ss, s.clock_calibration.valid && s.clock_calibration.cpu_end_ns > s.clock_calibration.cpu_start_ns, s.clock_calibration.cpu_start_ns);
    ss << ",\"cpu_end_ns\":"; AppendNullableUint64(ss, s.clock_calibration.valid && s.clock_calibration.cpu_end_ns > s.clock_calibration.cpu_start_ns, s.clock_calibration.cpu_end_ns);
    ss << ",\"gpu_start_ticks\":"; AppendNullableUint64(ss, s.clock_calibration.valid && s.clock_calibration.gpu_end_ticks > s.clock_calibration.gpu_start_ticks, s.clock_calibration.gpu_start_ticks);
    ss << ",\"gpu_end_ticks\":"; AppendNullableUint64(ss, s.clock_calibration.valid && s.clock_calibration.gpu_end_ticks > s.clock_calibration.gpu_start_ticks, s.clock_calibration.gpu_end_ticks);
    ss << "}}";
}

struct ScopedExplicitGpuProfiling {
    IRHIDevice* dev = nullptr;
    bool prev = false;
    bool active = false;
    ScopedExplicitGpuProfiling(IRHIDevice* d, bool enable) : dev(d) {
        if (dev && enable) {
            prev = dev->IsExplicitGpuProfilingEnabled();
            dev->SetExplicitGpuProfiling(true);
            active = true;
        }
    }
    ~ScopedExplicitGpuProfiling() {
        if (dev && active) {
            dev->SetExplicitGpuProfiling(prev);
        }
    }
};

static std::string SerializeJsonValueRaw(const TSharedPtr<FJsonValue>& v) {
    if (!v.IsValid()) return "null";
    switch (v->Type) {
        case EJson::Null: return "null";
        case EJson::Boolean: return v->AsBool() ? "true" : "false";
        case EJson::Number: {
            double d = v->AsNumber();
            if (!std::isfinite(d)) return "0";
            if (std::floor(d) == d && std::fabs(d) < 9e15) {
                return std::to_string(static_cast<int64_t>(d));
            }
            std::ostringstream ss;
            ss.imbue(std::locale::classic());
            ss << std::setprecision(std::numeric_limits<double>::max_digits10) << d;
            return ss.str();
        }
        case EJson::String:
            return "\"" + EscapeJsonStr(v->AsString().Std()) + "\"";
        case EJson::Array: {
            std::ostringstream ss;
            ss << "[";
            const auto& a = v->AsArray();
            for (int32 i = 0; i < a.Num(); ++i) {
                if (i > 0) ss << ",";
                ss << SerializeJsonValueRaw(a[i]);
            }
            ss << "]";
            return ss.str();
        }
        case EJson::Object: {
            std::ostringstream ss;
            ss << "{";
            bool first = true;
            if (v->AsObject().IsValid()) {
                for (const auto& kv : v->AsObject()->Values) {
                    if (!first) ss << ",";
                    first = false;
                    ss << "\"" << EscapeJsonStr(kv.first.Std()) << "\":" << SerializeJsonValueRaw(kv.second);
                }
            }
            ss << "}";
            return ss.str();
        }
        default:
            return "null";
    }
}

static std::string MakeJsonRpcResult(const std::string& id_raw, const std::string& result_json) {
    return "{\"jsonrpc\":\"2.0\",\"id\":" + id_raw + ",\"result\":" + result_json + "}";
}

static std::string MakeJsonRpcError(const std::string& id_raw, int code, const std::string& message) {
    return "{\"jsonrpc\":\"2.0\",\"id\":" + id_raw +
           ",\"error\":{\"code\":" + std::to_string(code) +
           ",\"message\":\"" + EscapeJsonStr(message) + "\"}}";
}

static FKey ParseKeyName(const std::string& raw) {
    std::string k = LowerStr(raw);
    if (k == "a") return EKeys::A;
    if (k == "b") return EKeys::B;
    if (k == "c") return EKeys::C;
    if (k == "d") return EKeys::D;
    if (k == "e") return EKeys::E;
    if (k == "f") return EKeys::F;
    if (k == "g") return EKeys::G;
    if (k == "h") return EKeys::H;
    if (k == "i") return EKeys::I;
    if (k == "j") return EKeys::J;
    if (k == "k") return EKeys::K;
    if (k == "l") return EKeys::L;
    if (k == "m") return EKeys::M;
    if (k == "n") return EKeys::N;
    if (k == "o") return EKeys::O;
    if (k == "p") return EKeys::P;
    if (k == "q") return EKeys::Q;
    if (k == "r") return EKeys::R;
    if (k == "s") return EKeys::S;
    if (k == "t") return EKeys::T;
    if (k == "u") return EKeys::U;
    if (k == "v") return EKeys::V;
    if (k == "w") return EKeys::W;
    if (k == "x") return EKeys::X;
    if (k == "y") return EKeys::Y;
    if (k == "z") return EKeys::Z;
    if (k == "0" || k == "zero") return EKeys::Zero;
    if (k == "1" || k == "one") return EKeys::One;
    if (k == "2" || k == "two") return EKeys::Two;
    if (k == "3" || k == "three") return EKeys::Three;
    if (k == "4" || k == "four") return EKeys::Four;
    if (k == "5" || k == "five") return EKeys::Five;
    if (k == "6" || k == "six") return EKeys::Six;
    if (k == "7" || k == "seven") return EKeys::Seven;
    if (k == "8" || k == "eight") return EKeys::Eight;
    if (k == "9" || k == "nine") return EKeys::Nine;
    if (k == "-" || k == "hyphen" || k == "minus") return EKeys::Hyphen;
    if (k == "=" || k == "equals") return EKeys::Equals;
    if (k == "space" || k == "spacebar") return EKeys::SpaceBar;
    if (k == "shift" || k == "leftshift" || k == "left_shift") return EKeys::LeftShift;
    if (k == "rightshift" || k == "right_shift") return EKeys::RightShift;
    if (k == "tab") return EKeys::Tab;
    if (k == "escape" || k == "esc") return EKeys::Escape;
    if (k == "enter" || k == "return") return EKeys::Enter;
    if (k == "up") return EKeys::Up;
    if (k == "down") return EKeys::Down;
    if (k == "left") return EKeys::Left;
    if (k == "right") return EKeys::Right;
    if (k == "lmb" || k == "leftmouse" || k == "left_mouse" || k == "leftmousebutton") return EKeys::LeftMouseButton;
    if (k == "rmb" || k == "rightmouse" || k == "right_mouse" || k == "rightmousebutton") return EKeys::RightMouseButton;
    return EKeys::Invalid;
}

static const char* BackendTypeName(RHIBackendType t) {
    switch (t) {
        case RHIBackendType::Metal3: return "Metal3";
        case RHIBackendType::DirectX12: return "DirectX12";
        case RHIBackendType::CUDA: return "CUDA";
        case RHIBackendType::Vulkan: return "Vulkan";
    }
    return "Unknown";
}

} // namespace

McpFrameDecoder::McpFrameDecoder(size_t max_message_bytes, size_t max_header_bytes)
    : max_message_bytes_(max_message_bytes), max_header_bytes_(max_header_bytes) {}

void McpFrameDecoder::Clear() {
    buf_.clear();
    discard_until_newline_ = false;
}

void McpFrameDecoder::Feed(const char* data, size_t len) {
    if (!data || len == 0) return;
    buf_.append(data, len);
}

McpFrameDecoder::PollStatus McpFrameDecoder::NextFrame(bool eof, McpDecodedFrame& out_frame, std::string& out_error) {
    out_frame = {};
    out_error.clear();

    if (discard_until_newline_) {
        const size_t nl = buf_.find('\n');
        if (nl == std::string::npos) {
            buf_.clear();
            if (eof) {
                discard_until_newline_ = false;
            }
            return PollStatus::NeedMoreData;
        }
        buf_.erase(0, nl + 1);
        discard_until_newline_ = false;
    }

    size_t pos = 0;
    while (pos < buf_.size() &&
           (buf_[pos] == ' ' || buf_[pos] == '\t' || buf_[pos] == '\r' || buf_[pos] == '\n')) {
        ++pos;
    }
    if (pos > 0) {
        buf_.erase(0, pos);
    }
    if (buf_.empty()) {
        return PollStatus::NeedMoreData;
    }

    // Newline-delimited JSON-RPC 2.0 (standard MCP stdio transport)
    if (buf_[0] == '{' || buf_[0] == '[') {
        const size_t nl = buf_.find('\n');
        if (nl == std::string::npos) {
            if (buf_.size() > max_message_bytes_) {
                buf_.clear();
                discard_until_newline_ = !eof;
                out_error = "Frame exceeds maximum allowed message size";
                return PollStatus::ProtocolError;
            }
            if (!eof) {
                return PollStatus::NeedMoreData;
            }
            std::string payload = std::move(buf_);
            buf_.clear();
            while (!payload.empty() && (payload.back() == '\r' || payload.back() == '\n')) {
                payload.pop_back();
            }
            if (payload.empty()) return PollStatus::NeedMoreData;
            out_frame.payload = std::move(payload);
            out_frame.content_length_framed = false;
            return PollStatus::Frame;
        }
        if (nl > max_message_bytes_) {
            buf_.erase(0, nl + 1);
            out_error = "Frame exceeds maximum allowed message size";
            return PollStatus::ProtocolError;
        }
        std::string payload = buf_.substr(0, nl);
        buf_.erase(0, nl + 1);
        while (!payload.empty() && (payload.back() == '\r' || payload.back() == '\n')) {
            payload.pop_back();
        }
        out_frame.payload = std::move(payload);
        out_frame.content_length_framed = false;
        return PollStatus::Frame;
    }

    // Header-framed (Content-Length: N\r\n\r\n<payload>)
    const size_t hdr_end = buf_.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        if (buf_.size() > max_header_bytes_) {
            const size_t nl = buf_.find('\n');
            if (nl != std::string::npos) {
                buf_.erase(0, nl + 1);
            } else {
                buf_.clear();
                discard_until_newline_ = !eof;
            }
            out_error = "Header block exceeds maximum allowed size";
            return PollStatus::ProtocolError;
        }
        if (eof) {
            buf_.clear();
            out_error = "Truncated MCP header block at EOF";
            return PollStatus::ProtocolError;
        }
        return PollStatus::NeedMoreData;
    }

    if (hdr_end > max_header_bytes_) {
        buf_.erase(0, hdr_end + 4);
        out_error = "Header block exceeds maximum allowed size";
        return PollStatus::ProtocolError;
    }

    bool saw_content_length = false;
    size_t content_len = 0;
    bool header_ok = true;
    std::string header_err;

    size_t line_start = 0;
    while (line_start <= hdr_end) {
        size_t line_end = buf_.find("\r\n", line_start);
        if (line_end == std::string::npos || line_end > hdr_end) {
            line_end = hdr_end;
        }
        std::string line = buf_.substr(line_start, line_end - line_start);
        line_start = (line_end == hdr_end) ? (hdr_end + 1) : (line_end + 2);
        if (line.empty()) continue;

        const size_t colon = line.find(':');
        if (colon == std::string::npos || colon == 0) {
            header_ok = false;
            header_err = "Malformed header line (missing colon)";
            break;
        }
        std::string name = LowerStr(line.substr(0, colon));
        while (!name.empty() && (name.back() == ' ' || name.back() == '\t')) name.pop_back();
        if (name.empty()) {
            header_ok = false;
            header_err = "Malformed header name";
            break;
        }
        if (name == "content-length") {
            std::string val = line.substr(colon + 1);
            size_t vs = 0;
            while (vs < val.size() && (val[vs] == ' ' || val[vs] == '\t')) ++vs;
            size_t ve = val.size();
            while (ve > vs && (val[ve - 1] == ' ' || val[ve - 1] == '\t')) --ve;
            if (vs >= ve) {
                header_ok = false;
                header_err = "Empty Content-Length header";
                break;
            }
            size_t parsed = 0;
            for (size_t k = vs; k < ve; ++k) {
                const unsigned char ch = static_cast<unsigned char>(val[k]);
                if (ch < '0' || ch > '9') {
                    header_ok = false;
                    header_err = "Invalid non-digit Content-Length header";
                    break;
                }
                const size_t digit = static_cast<size_t>(ch - '0');
                if (parsed > (max_message_bytes_ - digit) / 10u) {
                    header_ok = false;
                    header_err = "Content-Length exceeds maximum allowed message size";
                    break;
                }
                parsed = parsed * 10u + digit;
            }
            if (!header_ok) break;
            if (parsed == 0) {
                header_ok = false;
                header_err = "Content-Length must be positive";
                break;
            }
            if (saw_content_length && parsed != content_len) {
                header_ok = false;
                header_err = "Conflicting duplicate Content-Length headers";
                break;
            }
            saw_content_length = true;
            content_len = parsed;
        }
    }

    if (!header_ok || !saw_content_length) {
        buf_.erase(0, hdr_end + 4);
        out_error = header_ok ? "Missing Content-Length header" : header_err;
        return PollStatus::ProtocolError;
    }

    const size_t body_start = hdr_end + 4;
    if (buf_.size() - body_start < content_len) {
        if (eof) {
            buf_.clear();
            out_error = "Truncated MCP message body at EOF";
            return PollStatus::ProtocolError;
        }
        return PollStatus::NeedMoreData;
    }

    out_frame.payload = buf_.substr(body_start, content_len);
    out_frame.content_length_framed = true;
    buf_.erase(0, body_start + content_len);
    return PollStatus::Frame;
}

McpServer::McpServer() : server_id_(Uuid7::New()) {}
McpServer::~McpServer() { Shutdown(); }

bool McpServer::Initialize(const McpServerConfig& config) {
    config_ = config;
    mcp_protocol_initialized_ = false;
    // Keep all engine logs on stderr so stdout is exclusively the MCP JSON-RPC 2.0 stream!
    Telemetry::Get().SetJsonLogEnabled(false);
    Telemetry::Get().SetLogToStderrOnly(true);

    if (!GEngine) {
        GEngine = NewObject<UEngine>();
        GEngine->AddToRoot();
    }
    FPlatformMisc::ResetExitRequest();

    void* native_handle = nullptr;
    int init_w = config_.width;
    int init_h = config_.height;
    if (!config_.headless) {
        std::string title = "ooo-engine";
        if (!config_.uproject_path.empty()) {
            title = fs::path(config_.uproject_path).stem().string();
        }
        window_ = std::make_unique<PlatformWindow>();
        if (!window_->Create(title, config_.width, config_.height, false)) {
            Telemetry::Get().EmitLog("LogOooMcp", LogSeverity::Warning, "Failed to create desktop window; falling back to headless");
            window_.reset();
            config_.headless = true;
        } else {
            native_handle = window_->GetNativeHandle();
            init_w = window_->Width();
            init_h = window_->Height();
            AudioEngine::Get().StartOutputDevice();
        }
    }

    renderer_ = std::make_unique<Renderer>();
    renderer_ready_ = renderer_->Initialize(init_w, init_h, config_.headless, native_handle, config_.rhi_backend);

    if (!config_.uproject_path.empty()) {
        std::string info, err;
        std::error_code sec;
        fs::path uproj_p = fs::absolute(config_.uproject_path, sec).lexically_normal();
        std::string preflight_json;
        if (!sec && fs::is_directory(uproj_p.parent_path() / "Source", sec)) {
            FProjectPreflightReport pf = PreflightProjectCompatibility(uproj_p.string());
            if (pf.ok) {
                preflight_json = FormatProjectPreflightJson(pf);
                if (!pf.project_complete) {
                    Telemetry::Get().EmitLog("LogOooMcp", LogSeverity::Error,
                        "Project preflight blocked startup for " + uproj_p.string() +
                        " (refusing silent fallback to default world): " + preflight_json);
                    if (renderer_) { renderer_->Shutdown(); renderer_.reset(); }
                    if (window_) { window_->Destroy(); window_.reset(); }
                    renderer_ready_ = false;
                    return false;
                }
            }
        }
        if (!LoadProjectIntoSession(config_.uproject_path, config_.project_args, info, err,
                                    config_.map_override, config_.module_dir_override, {}, preflight_json)) {
            Telemetry::Get().EmitLog("LogOooMcp", LogSeverity::Error,
                "Project load failed during MCP initialization (refusing silent fallback to default world): " + err);
            if (renderer_) { renderer_->Shutdown(); renderer_.reset(); }
            if (window_) { window_->Destroy(); window_.reset(); }
            renderer_ready_ = false;
            return false;
        }
    } else {
        world_ = NewObject<UWorld>(nullptr, TEXT("McpWorld"));
        if (!world_) return false;
        SetupDefaultScene();
        project_session_state_ = FProjectSessionState{};
    }

    if (renderer_ && renderer_ready_ && world_) {
        renderer_->AttachWorld(world_);
    }

    active_sequence_ = NewObject<UVioLevelSequence>(world_, TEXT("McpSequence"));
    sequence_player_ = NewObject<UVioSequencePlayer>(world_, TEXT("McpSequencePlayer"));
    sequence_player_->SetWorld(world_);
    sequence_player_->SetSequence(active_sequence_);

    initialized_ = true;
    return true;
}

std::string McpServer::FormatSessionCompletenessFieldsJson() const {
    auto writeArr = [](std::ostringstream& ss, const std::vector<std::string>& v) {
        ss << "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << EscapeJsonStr(v[i]) << "\"";
        }
        ss << "]";
    };
    std::ostringstream ss;
    ss << "\"project_complete\":" << (project_session_state_.project_complete ? "true" : "false")
       << ",\"partial_load\":" << (project_session_state_.partial_load ? "true" : "false")
       << ",\"loaded_modules\":";
    writeArr(ss, project_session_state_.loaded_modules);
    ss << ",\"excluded_modules\":";
    writeArr(ss, project_session_state_.excluded_modules);
    ss << ",\"missing_capabilities\":";
    writeArr(ss, project_session_state_.missing_capabilities);
    return ss.str();
}

std::string McpServer::InjectSessionCompletenessIntoObjectJson(const std::string& obj_json) const {
    if (obj_json.find("\"project_complete\":") != std::string::npos) return obj_json;
    const size_t close_pos = obj_json.rfind('}');
    if (close_pos == std::string::npos) return obj_json;
    size_t prev = close_pos;
    while (prev > 0 && std::isspace(static_cast<unsigned char>(obj_json[prev - 1]))) --prev;
    const bool is_empty_obj = (prev > 0 && obj_json[prev - 1] == '{');
    std::string out;
    out.reserve(obj_json.size() + 192u);
    out.append(obj_json, 0, close_pos);
    if (!is_empty_obj) out.push_back(',');
    out.append(FormatSessionCompletenessFieldsJson());
    out.append(obj_json, close_pos, std::string::npos);
    return out;
}

bool McpServer::LoadProjectIntoSession(const std::string& uproject_path,
                                       const std::vector<std::string>& project_args,
                                       std::string& out_info,
                                       std::string& out_error,
                                       const std::string& map_override,
                                       const std::string& module_dir_override,
                                       const std::vector<std::string>& selected_modules,
                                       const std::string& preflight_json) {
    const int vw = (renderer_ready_ && renderer_ && renderer_->Width() > 0) ? renderer_->Width() : config_.width;
    const int vh = (renderer_ready_ && renderer_ && renderer_->Height() > 0) ? renderer_->Height() : config_.height;

    const std::string& effective_mod_dir = !module_dir_override.empty() ? module_dir_override : config_.module_dir_override;
    ProjectBootstrapResult boot;
    if (!BootstrapProjectWorld(uproject_path, map_override, project_args, vw, vh, boot, effective_mod_dir, selected_modules)) {
        out_error = boot.error;
        return false;
    }

    if (renderer_) renderer_->CancelPendingMeshletJobs();
    snapshots_.clear();
    cloth_sims_.clear();
    actor_custom_shaders_.clear();
    world_ = boot.world;
    if (renderer_ && renderer_ready_ && world_) {
        renderer_->AttachWorld(world_);
    }
    hud_ = boot.hud;
    main_camera_ = boot.main_camera;

    project_session_state_.has_loaded_project = true;
    project_session_state_.uproject_path = uproject_path;
    project_session_state_.project_name = boot.project_name;
    project_session_state_.project_complete = boot.project_complete;
    project_session_state_.partial_load = boot.partial_load;
    project_session_state_.loaded_modules = boot.loaded_modules;
    project_session_state_.excluded_modules = boot.excluded_modules;
    project_session_state_.missing_capabilities = boot.missing_capabilities;

    // Wire Blueprint OpenLevel / OpenLevelBySoftObjectPtr to perform a live project map transition
    const std::string proj_path_copy = uproject_path;
    const std::vector<std::string> pargs_copy = project_args;
    const std::string mod_dir_copy = effective_mod_dir;
    const std::vector<std::string> sel_mods_copy = selected_modules;
    SetOpenLevelHandler([this, proj_path_copy, pargs_copy, mod_dir_copy, sel_mods_copy](UWorld*, const std::string& level_name) -> bool {
        std::string target = level_name;
        if (!target.empty() && target[0] != '/') target = "/Game/" + target;
        std::string info, err;
        return LoadProjectIntoSession(proj_path_copy, pargs_copy, info, err, target, mod_dir_copy, sel_mods_copy);
    });

    std::ostringstream ss;
    ss << "{\"ok\":true,\"project\":\"" << EscapeJsonStr(boot.project_name)
       << "\",\"game_mode\":\"" << EscapeJsonStr(boot.game_mode_path)
       << "\",\"loaded_map\":\"" << EscapeJsonStr(boot.loaded_map_path)
       << "\",\"meshes_bound\":" << boot.map_result.meshes_bound
       << ",\"lights_spawned\":" << boot.map_result.lights_spawned
       << ",\"has_player_start\":" << (boot.map_result.has_player_start ? "true" : "false")
       << ",\"world_id\":\"" << world_->ObjectId.ToString()
       << "\",\"actor_count\":" << world_->Actors.Num()
       << ",\"primitive_count\":" << world_->PrimitiveComponents.Num()
       << "," << FormatSessionCompletenessFieldsJson();
    if (!preflight_json.empty()) {
        ss << ",\"preflight\":" << preflight_json;
    }
    ss << "}";
    out_info = ss.str();
    return true;
}

void McpServer::Shutdown() {
    capture_sequence_.Cancel();
    if (!initialized_) return;
    mcp_protocol_initialized_ = false;
    snapshots_.clear();
    cloth_sims_.clear();
    material_graphs_.clear();
    material_translucent_.clear();
    compiled_material_sources_.clear();
    actor_custom_shaders_.clear();
    meshlet_meshes_.clear();
    imported_meshes_.clear();
    for (auto& [id, w] : ui_widgets_) {
        if (w && IsValid(w)) w->RemoveFromParent();
    }
    ui_widgets_.clear();
    if (!config_.headless) {
        AudioEngine::Get().StopOutputDevice();
    }
    if (renderer_) {
        renderer_->Shutdown();
        renderer_.reset();
    }
    if (window_) {
        window_->Destroy();
        window_.reset();
    }
    if (net_driver_ && IsValid(net_driver_)) {
        net_driver_->CloseUdp();
        net_driver_ = nullptr;
    }
    world_ = nullptr;
    main_camera_ = nullptr;
    hud_ = nullptr;
    active_sequence_ = nullptr;
    sequence_player_ = nullptr;
    project_session_state_ = FProjectSessionState{};
    renderer_ready_ = false;
    initialized_ = false;
}

UStaticMesh* McpServer::CreatePrimitiveMesh(const std::string& shape_in, double size_cm) {
    std::string shape = LowerStr(shape_in);
    float h = static_cast<float>(std::max(1.0, size_cm * 0.5));
    UStaticMesh* sm = NewObject<UStaticMesh>(world_, TEXT("McpPrimitiveMesh"));
    FStaticMeshRenderData* rd = sm->GetRenderData();
    rd->LODResources.SetNum(1);
    auto& lod = rd->LODResources[0];

    auto addQuad = [&](FVector3f a, FVector3f b, FVector3f c, FVector3f d, FVector3f n, FColor col) {
        uint32 base = static_cast<uint32>(lod.Positions.Num());
        lod.Positions.Add(a); lod.Positions.Add(b); lod.Positions.Add(c); lod.Positions.Add(d);
        lod.Normals.Add(n); lod.Normals.Add(n); lod.Normals.Add(n); lod.Normals.Add(n);
        lod.UVs.Add(FVector2f(0.f, 0.f)); lod.UVs.Add(FVector2f(1.f, 0.f));
        lod.UVs.Add(FVector2f(1.f, 1.f)); lod.UVs.Add(FVector2f(0.f, 1.f));
        lod.Indices.Add(base + 0); lod.Indices.Add(base + 1); lod.Indices.Add(base + 2);
        lod.Indices.Add(base + 0); lod.Indices.Add(base + 2); lod.Indices.Add(base + 3);
        (void)col;
    };

    if (shape == "plane" || shape == "floor") {
        addQuad(FVector3f(-h, -h, 0.f), FVector3f(h, -h, 0.f), FVector3f(h, h, 0.f), FVector3f(-h, h, 0.f),
                FVector3f(0.f, 0.f, 1.f), FColor::White);
        rd->Bounds = FBox(FVector(-h, -h, -2.0), FVector(h, h, 2.0));
    } else if (shape == "sphere") {
        const int stacks = 16, slices = 24;
        for (int i = 0; i <= stacks; ++i) {
            float phi = static_cast<float>(PI) * static_cast<float>(i) / static_cast<float>(stacks);
            float z = std::cos(phi) * h;
            float r = std::sin(phi) * h;
            for (int j = 0; j <= slices; ++j) {
                float th = 2.0f * static_cast<float>(PI) * static_cast<float>(j) / static_cast<float>(slices);
                float x = std::cos(th) * r;
                float y = std::sin(th) * r;
                FVector3f p(x, y, z);
                FVector3f n(x / h, y / h, z / h);
                lod.Positions.Add(p);
                lod.Normals.Add(n);
                lod.UVs.Add(FVector2f(static_cast<float>(j) / slices, static_cast<float>(i) / stacks));
            }
        }
        int ring = slices + 1;
        for (int i = 0; i < stacks; ++i) {
            for (int j = 0; j < slices; ++j) {
                uint32 a = static_cast<uint32>(i * ring + j);
                uint32 b = a + 1u;
                uint32 c = static_cast<uint32>((i + 1) * ring + j);
                uint32 d = c + 1u;
                lod.Indices.Add(a); lod.Indices.Add(c); lod.Indices.Add(b);
                lod.Indices.Add(b); lod.Indices.Add(c); lod.Indices.Add(d);
            }
        }
        rd->Bounds = FBox(FVector(-h, -h, -h), FVector(h, h, h));
    } else {
        // Default: solid 6-face box
        addQuad({-h,-h, h},{ h,-h, h},{ h, h, h},{-h, h, h},{ 0, 0, 1}, FColor::White);
        addQuad({-h, h,-h},{ h, h,-h},{ h,-h,-h},{-h,-h,-h},{ 0, 0,-1}, FColor::White);
        addQuad({ h,-h,-h},{ h, h,-h},{ h, h, h},{ h,-h, h},{ 1, 0, 0}, FColor::White);
        addQuad({-h, h,-h},{-h,-h,-h},{-h,-h, h},{-h, h, h},{-1, 0, 0}, FColor::White);
        addQuad({-h, h,-h},{-h, h, h},{ h, h, h},{ h, h,-h},{ 0, 1, 0}, FColor::White);
        addQuad({ h,-h,-h},{ h,-h, h},{-h,-h, h},{-h,-h,-h},{ 0,-1, 0}, FColor::White);
        rd->Bounds = FBox(FVector(-h, -h, -h), FVector(h, h, h));
    }

    lod.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, static_cast<uint32>(lod.Positions.Num()));
    lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
    lod.CachedIndexCount = static_cast<uint32>(lod.Indices.Num());
    return sm;
}

void McpServer::StepWorldTicks(int steps, double dt) {
    if (!world_) return;
    for (int i = 0; i < steps; ++i) {
        world_->Tick(static_cast<float>(dt));
        articulated_physics_.Step(dt, &world_->Collision, 2, 6);
        for (auto& [cid, cloth] : cloth_sims_) {
            cloth.Step(dt, &world_->Collision, 2);
        }
        for (auto& [vid, veh] : vehicle_sims_) {
            veh.Step(dt, 4);
        }
        for (auto& [sbid, sb] : softbody_sims_) {
            sb.Step(dt, 6, 4);
        }
        for (auto& [chid, ch] : featherstone_chains_) {
            ch.Step(dt, 4);
        }
        if (sequence_player_ && sequence_player_->IsPlaying()) {
            sequence_player_->Tick(static_cast<float>(dt));
        }
        if (net_driver_ && IsValid(net_driver_)) {
            net_driver_->TickNetwork(dt);
            std::vector<FVioRpcMessage> incoming_rpcs;
            net_driver_->PollIncoming(incoming_rpcs, world_);
            if (net_driver_->IsMultiClientServer()) {
                net_driver_->SyncWorldReplicatedActors(world_);
            }
        }
        if (world_->FirstPlayerController) {
            world_->FirstPlayerController->EndFrameInput();
        }
    }
}

void McpServer::SetupDefaultScene() {
    if (!world_) return;
    // PlayerController + CameraActor
    APlayerController* pc = world_->SpawnActor<APlayerController>();
    main_camera_ = world_->SpawnActor<ACameraActor>();
    main_camera_->SetActorLocation(FVector(-600.0, 0.0, 220.0));
    main_camera_->SetActorRotation(FRotator(-12.0, 0.0, 0.0));
    if (pc) {
        pc->SetViewTarget(main_camera_);
        world_->FirstPlayerController = pc;
    }

    // Directional Sun Light + SkyLight
    AActor* sun_actor = world_->SpawnActor<AActor>();
    auto* sun = NewObject<UDirectionalLightComponent>(sun_actor, TEXT("SunLight"));
    sun->SetWorldRotation(FRotator(-45.0, -35.0, 0.0));
    sun->Intensity = 3.5f;
    sun->LightColor = FLinearColor(1.0f, 0.96f, 0.88f, 1.0f);
    sun->RegisterComponent();
    sun_actor->RootComponent = sun;

    auto* sky = NewObject<USkyLightComponent>(sun_actor, TEXT("SkyLight"));
    sky->Intensity = 1.4f;
    sky->LightColor = FLinearColor(0.70f, 0.84f, 1.0f, 1.0f);
    sky->RegisterComponent();

    // Ground plane with BVH collision
    AActor* ground = world_->SpawnActor<AActor>();
    auto* gmesh = NewObject<UStaticMeshComponent>(ground, TEXT("GroundPlane"));
    UStaticMesh* plane = CreatePrimitiveMesh("plane", 6000.0);
    auto* gmat = NewObject<UMaterial>(ground, TEXT("GroundMat"));
    gmat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.32f, 0.42f, 0.30f, 1.0f));
    gmat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.82f);
    gmesh->SetStaticMesh(plane);
    gmesh->SetMaterial(0, gmat);
    gmesh->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
    gmesh->RegisterComponent();
    ground->RootComponent = gmesh;
    ground->SetActorLocation(FVector(0.0, 0.0, 0.0));
}

int McpServer::RunStdioLoop(std::istream& in, std::ostream& out) {
    auto writeReply = [&](const std::string& reply, bool use_content_length) {
        if (reply.empty()) return;
        if (use_content_length) {
            out << "Content-Length: " << reply.size() << "\r\n\r\n" << reply;
        } else {
            // MCP stdio newline-delimited JSON-RPC MUST be strictly single-line (no raw \r or \n)
            std::string compact;
            compact.reserve(reply.size());
            bool in_str = false;
            bool esc = false;
            for (char c : reply) {
                if (esc) {
                    compact.push_back(c);
                    esc = false;
                } else if (c == '\\' && in_str) {
                    compact.push_back(c);
                    esc = true;
                } else if (c == '"') {
                    compact.push_back(c);
                    in_str = !in_str;
                } else if (!in_str && (c == '\n' || c == '\r')) {
                    continue;
                } else {
                    compact.push_back(c);
                }
            }
            out << compact << "\n";
        }
        out.flush();
    };

    // Interactive windowed desktop MCP mode: real-time main-thread loop + bounded incremental MCP decoder
    if (!config_.headless && window_ && &in == &std::cin) {
        McpFrameDecoder decoder;
        bool stdin_eof = false;
        double last_time = FPlatformTime::Seconds();

        auto processBufferedMessages = [&]() {
            McpDecodedFrame frame;
            std::string err;
            while (true) {
                const auto st = decoder.NextFrame(stdin_eof, frame, err);
                if (st == McpFrameDecoder::PollStatus::NeedMoreData) break;
                if (st == McpFrameDecoder::PollStatus::ProtocolError) {
                    if (err.rfind("Truncated ", 0) != 0) {
                        writeReply(MakeJsonRpcError("null", -32700, "Parse error: " + err), false);
                    }
                    continue;
                }
                if (!frame.payload.empty()) {
                    writeReply(HandleJsonRpcMessage(frame.payload), frame.content_length_framed);
                }
            }
        };

        while (!FPlatformMisc::IsExitRequested() && !window_->ShouldClose()) {
#ifndef _WIN32
            if (!stdin_eof) {
                struct pollfd pfd{};
                pfd.fd = STDIN_FILENO;
                pfd.events = POLLIN;
                while (poll(&pfd, 1, 0) > 0) {
                    if (pfd.revents & (POLLIN | POLLHUP)) {
                        char chunk[4096];
                        ssize_t nr = ::read(STDIN_FILENO, chunk, sizeof(chunk));
                        if (nr > 0) {
                            decoder.Feed(chunk, static_cast<size_t>(nr));
                        } else {
                            stdin_eof = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
#endif
            processBufferedMessages();

            APlayerController* pc = world_ ? world_->GetFirstPlayerController() : nullptr;
            window_->PumpEvents(pc);

            if (renderer_ready_ && renderer_ && window_->Width() > 0 && window_->Height() > 0 &&
                (window_->Width() != renderer_->Width() || window_->Height() != renderer_->Height())) {
                renderer_->Resize(window_->Width(), window_->Height());
                if (hud_ && hud_->Canvas) {
                    hud_->Canvas->SizeX = window_->Width();
                    hud_->Canvas->SizeY = window_->Height();
                }
            }

            double now = FPlatformTime::Seconds();
            double dt = FMath::Clamp(now - last_time, 1e-4, 0.05);
            last_time = now;

            if (world_) world_->Tick(static_cast<float>(dt));
            if (GEngine) GEngine->TickDebugMessages(static_cast<float>(dt));
            if (renderer_ready_ && renderer_ && world_) {
                renderer_->RenderWorld(world_, hud_, window_->GetNativeHandle(), last_metrics_);
            }
            if (pc) pc->EndFrameInput();
        }
        return FPlatformMisc::GetExitStatus();
    }

    McpFrameDecoder decoder;
    char chunk[4096];
    bool eof = false;
    while (true) {
        if (!eof) {
            if (&in == &std::cin) {
#ifdef _WIN32
                int n = ::_read(::_fileno(stdin), chunk, static_cast<unsigned int>(sizeof(chunk)));
                if (n > 0) {
                    decoder.Feed(chunk, static_cast<size_t>(n));
                } else {
                    eof = true;
                }
#else
                ssize_t n = 0;
                do {
                    n = ::read(STDIN_FILENO, chunk, sizeof(chunk));
                } while (n < 0 && errno == EINTR);
                if (n > 0) {
                    decoder.Feed(chunk, static_cast<size_t>(n));
                } else {
                    eof = true;
                }
#endif
            } else {
                in.read(chunk, sizeof(chunk));
                const std::streamsize n = in.gcount();
                if (n > 0) {
                    decoder.Feed(chunk, static_cast<size_t>(n));
                }
                if (!in.good()) {
                    eof = true;
                }
            }
        }

        bool made_progress = false;
        McpDecodedFrame frame;
        std::string err;
        while (true) {
            const auto st = decoder.NextFrame(eof, frame, err);
            if (st == McpFrameDecoder::PollStatus::NeedMoreData) break;
            made_progress = true;
            if (st == McpFrameDecoder::PollStatus::ProtocolError) {
                if (err.rfind("Truncated ", 0) != 0) {
                    writeReply(MakeJsonRpcError("null", -32700, "Parse error: " + err), false);
                }
                continue;
            }
            if (!frame.payload.empty()) {
                writeReply(HandleJsonRpcMessage(frame.payload), frame.content_length_framed);
            }
        }

        if (eof && !made_progress) break;
    }
    return 0;
}

std::string McpServer::HandleJsonRpcMessage(const std::string& request_json) {
    TSharedPtr<FJsonValue> root_val;
    auto reader = TJsonReaderFactory<>::Create(FString(request_json));
    if (!FJsonSerializer::Deserialize(reader, root_val) || !root_val.IsValid()) {
        return MakeJsonRpcError("null", -32700, "Parse error: invalid JSON");
    }
    if (root_val->Type != EJson::Object || !root_val->ObjectVal.IsValid()) {
        return MakeJsonRpcError("null", -32600, "Invalid Request: expected JSON object");
    }
    TSharedPtr<FJsonObject> req = root_val->AsObject();

    const bool has_id = req->HasField(TEXT("id"));
    std::string id_raw = "null";
    if (has_id) {
        auto id_val = FindJsonField(req, "id");
        if (!id_val.IsValid() ||
            (id_val->Type != EJson::String && id_val->Type != EJson::Number && id_val->Type != EJson::Null)) {
            return MakeJsonRpcError("null", -32600, "Invalid Request: id must be string, number, or null");
        }
        id_raw = SerializeJsonValueRaw(id_val);
    }

    auto ver_val = FindJsonField(req, "jsonrpc");
    if (!ver_val.IsValid() || ver_val->Type != EJson::String || ver_val->AsString().Std() != "2.0") {
        return MakeJsonRpcError(has_id ? id_raw : "null", -32600, "Invalid Request: jsonrpc must be \"2.0\"");
    }

    auto method_val = FindJsonField(req, "method");
    if (!method_val.IsValid() || method_val->Type != EJson::String || method_val->AsString().IsEmpty()) {
        return MakeJsonRpcError(has_id ? id_raw : "null", -32600, "Invalid Request: method must be a non-empty string");
    }
    const std::string method = method_val->AsString().Std();

    // JSON-RPC 2.0 §4.1: Notifications (no id) NEVER receive a response.
    if (!has_id) {
        return "";
    }

    // Validate optional params envelope type up front
    TSharedPtr<FJsonObject> params;
    if (req->HasField(TEXT("params"))) {
        auto pv = FindJsonField(req, "params");
        if (!pv.IsValid() || pv->Type != EJson::Object || !pv->ObjectVal.IsValid()) {
            return MakeJsonRpcError(id_raw, -32602, "Invalid params: expected object");
        }
        params = pv->AsObject();
    }

    if (config_.require_initialize && !mcp_protocol_initialized_ &&
        method != "initialize" && method != "ping") {
        return MakeJsonRpcError(id_raw, -32002, "Server not initialized: call initialize first");
    }

    if (method == "initialize") {
        mcp_protocol_initialized_ = true;
        std::ostringstream ss;
        ss << "{\"protocolVersion\":\"2024-11-05\","
           << "\"capabilities\":{\"tools\":{\"listChanged\":false},\"resources\":{\"subscribe\":false,\"listChanged\":false},\"prompts\":{\"listChanged\":false}},"
           << "\"serverInfo\":{\"name\":\"ooo-engine\",\"version\":\"1.0.0\",\"serverId\":\"" << server_id_.ToString() << "\"}}";
        return MakeJsonRpcResult(id_raw, ss.str());
    }

    if (method == "ping") {
        return MakeJsonRpcResult(id_raw, "{}");
    }

    if (method == "tools/list") {
        return MakeJsonRpcResult(id_raw, BuildToolsListJson());
    }

    if (method == "tools/call") {
        if (!params.IsValid()) {
            return MakeJsonRpcError(id_raw, -32602, "Invalid params: expected object");
        }
        auto name_val = FindJsonField(params, "name");
        if (!name_val.IsValid() || name_val->Type != EJson::String || name_val->AsString().IsEmpty()) {
            return MakeJsonRpcError(id_raw, -32602, "Invalid params: missing tool name in tools/call");
        }
        const std::string tool_name = name_val->AsString().Std();
        TSharedPtr<FJsonObject> args_obj = MakeShared<FJsonObject>();
        if (params->HasField(TEXT("arguments"))) {
            auto av = FindJsonField(params, "arguments");
            if (!av.IsValid() || av->Type != EJson::Object) {
                return MakeJsonRpcError(id_raw, -32602, "Invalid params: arguments must be an object");
            }
            args_obj = av->AsObject();
        }
        bool is_err = false;
        std::string img_b64;
        std::string text = DispatchToolCallObject(tool_name, args_obj, is_err, img_b64);
        if (project_session_state_.has_loaded_project &&
            (!project_session_state_.project_complete || project_session_state_.partial_load) &&
            tool_name != "project_preflight" && tool_name != "project_load") {
            text = InjectSessionCompletenessIntoObjectJson(text);
        }
        std::ostringstream ss;
        ss << "{\"content\":[{\"type\":\"text\",\"text\":\"" << EscapeJsonStr(text) << "\"}";
        if (!img_b64.empty()) {
            ss << ",{\"type\":\"image\",\"data\":\"" << img_b64 << "\",\"mimeType\":\"image/png\"}";
        }
        ss << "],\"isError\":" << (is_err ? "true" : "false") << "}";
        return MakeJsonRpcResult(id_raw, ss.str());
    }

    if (method == "resources/list") {
        return MakeJsonRpcResult(id_raw, BuildResourcesListJson());
    }

    if (method == "resources/read") {
        if (!params.IsValid()) {
            return MakeJsonRpcError(id_raw, -32602, "Invalid params: expected object");
        }
        auto uri_val = FindJsonField(params, "uri");
        if (!uri_val.IsValid() || uri_val->Type != EJson::String || uri_val->AsString().IsEmpty()) {
            return MakeJsonRpcError(id_raw, -32602, "Invalid params: missing uri in resources/read");
        }
        const std::string uri = uri_val->AsString().Std();
        bool ok = false;
        std::string text = ReadResourceUri(uri, ok);
        if (!ok) return MakeJsonRpcError(id_raw, -32002, "Unknown resource URI: " + uri);
        if (project_session_state_.has_loaded_project &&
            (!project_session_state_.project_complete || project_session_state_.partial_load)) {
            text = InjectSessionCompletenessIntoObjectJson(text);
        }
        std::ostringstream ss;
        ss << "{\"contents\":[{\"uri\":\"" << EscapeJsonStr(uri) << "\",\"mimeType\":\"application/json\",\"text\":\""
           << EscapeJsonStr(text) << "\"}]}";
        return MakeJsonRpcResult(id_raw, ss.str());
    }

    if (method == "prompts/list") {
        return MakeJsonRpcResult(id_raw, BuildPromptsListJson());
    }

    if (method == "prompts/get") {
        if (!params.IsValid()) {
            return MakeJsonRpcError(id_raw, -32602, "Invalid params: expected object");
        }
        auto pname_val = FindJsonField(params, "name");
        if (!pname_val.IsValid() || pname_val->Type != EJson::String || pname_val->AsString().IsEmpty()) {
            return MakeJsonRpcError(id_raw, -32602, "Invalid params: missing name in prompts/get");
        }
        const std::string pname = pname_val->AsString().Std();
        std::string desc = "ooo-engine agent workflow";
        std::string prompt_text = "Call world_get_snapshot, spawn or adjust actors by UUIDv7, set camera_set_view, and verify visually via render_frame_and_capture.";
        if (pname == "build_pbr_material_and_verify") {
            desc = "Create and live-compile a custom PBR material graph on Metal/DX12 and verify visually";
            prompt_text = "Call material_create_graph -> material_compile -> actor_set_property(custom_shader_id) -> render_frame_and_capture(return_base64=true).";
        }
        std::ostringstream ss;
        ss << "{\"description\":\"" << EscapeJsonStr(desc) << "\","
           << "\"messages\":[{\"role\":\"user\",\"content\":{\"type\":\"text\",\"text\":\""
           << EscapeJsonStr(prompt_text) << "\"}}]}";
        return MakeJsonRpcResult(id_raw, ss.str());
    }

    return has_id ? MakeJsonRpcError(id_raw, -32601, "Method not found: " + method) : "";
}

std::string McpServer::ReadResourceUri(const std::string& uri, bool& out_ok) {
    out_ok = true;
    if (uri == "ooo://world/snapshot") {
        auto snap = CaptureWorldSnapshot(world_);
        return InjectSessionCompletenessIntoObjectJson(FormatWorldSnapshotJson(snap));
    }
    if (uri == "ooo://metrics/frame") {
        std::ostringstream ss;
        ss << "{\"render_ms\":" << last_metrics_.render_ms
           << ",\"draw_calls\":" << last_metrics_.draw_calls
           << ",\"draws_culled\":" << last_metrics_.draws_culled
           << ",\"triangles\":" << last_metrics_.triangles
           << ",\"rss_mb\":" << last_metrics_.rss_mb
           << ",\"gpu_mb\":" << last_metrics_.gpu_mb
           << ",\"rdg_passes\":[";
        auto passes = renderer_ ? renderer_->LastPassTimings() : std::vector<PassTimingEntry>{};
        for (size_t i = 0; i < passes.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "{\"name\":\"" << EscapeJsonStr(passes[i].name) << "\",\"cpu_ms\":" << passes[i].cpu_ms << "}";
        }
        ss << "]}";
        return ss.str();
    }
    if (uri == "ooo://rhi/info") {
        IRHIDevice* dev = (renderer_ && renderer_->Device()) ? renderer_->Device() : nullptr;
        const GpuRayTracingCapabilities rt_cap = dev ? dev->GetRayTracingCapabilities() : GpuRayTracingCapabilities{};
        const bool has_tlas = dev ? dev->HasRayTracingTLAS() : false;
        std::ostringstream ss;
        ss << "{\"ready\":" << (renderer_ready_ ? "true" : "false")
           << ",\"backend\":\"" << (dev ? BackendTypeName(dev->BackendType()) : "None") << "\""
           << ",\"device\":\"" << (dev ? EscapeJsonStr(dev->DeviceName()) : "None") << "\""
           << ",\"hardware_raytracing\":" << (rt_cap.HasDedicatedAcceleration() ? "true" : "false")
           << ",\"raytracing_api_supported\":" << (rt_cap.api_supported ? "true" : "false")
           << ",\"dedicated_raytracing_hardware\":" << (rt_cap.HasDedicatedAcceleration() ? "true" : "false")
           << ",\"raytracing_acceleration_tier\":\"" << RayTracingAccelerationTierName(rt_cap.acceleration_tier) << "\""
           << ",\"raytracing_api\":\"" << EscapeJsonStr(rt_cap.api_name) << "\""
           << ",\"raytracing_acceleration_reason\":\"" << EscapeJsonStr(rt_cap.acceleration_reason) << "\""
           << ",\"has_rt_tlas\":" << (has_tlas ? "true" : "false")
           << ",\"scene_depth_readback\":" << ((renderer_ && renderer_->SupportsSceneDepthReadback()) ? "true" : "false")
           << ",\"custom_skinned_geometry\":" << ((renderer_ && renderer_->SupportsCustomSkinnedGeometry()) ? "true" : "false")
           << ",\"native_view_extensions\":" << ((renderer_ && renderer_->SupportsNativeViewExtensions()) ? "true" : "false")
           << ",\"registered_view_extensions\":" << (renderer_ ? renderer_->ViewExtensionCount() : 0u)
           << ",\"font_atlas\":\"" << EscapeJsonStr(FVioFontAtlas::GetDefault().LoadedSourceName()) << "\""
           << ",\"width\":" << config_.width << ",\"height\":" << config_.height
           << ",\"features\":[\"3-Cascade CSM\",\"Local Spot Shadows\",\"RectLight\",\"HDR MRT\",\"Deferred Decals\",\"GTAO\",\"VioGI+SDF_SH\",\"Dual-Kawase Bloom\",\"VioTAA\",\"PostProcessVolume\",\"VioMeshlet\",\"SDF Typography\",\"Custom Material PSO\"]}";
        return ss.str();
    }
    if (uri == "ooo://world/datalayers") {
        std::ostringstream ss;
        ss << "{\"data_layers\":[";
        if (world_) {
            auto& dlm = world_->GetDataLayerManager();
            for (size_t i = 0; i < data_layer_ids_.size(); ++i) {
                if (i > 0) ss << ",";
                auto st = dlm.GetDataLayerState(data_layer_ids_[i]);
                const char* sname = (st == EVioDataLayerState::Activated) ? "Activated"
                                  : (st == EVioDataLayerState::Loaded ? "Loaded" : "Unloaded");
                ss << "{\"layer_id\":\"" << data_layer_ids_[i].ToString()
                   << "\",\"state\":\"" << sname
                   << "\",\"actors\":" << dlm.GetLayerActorCount(data_layer_ids_[i]) << "}";
            }
        }
        ss << "]}";
        return ss.str();
    }
    if (uri == "ooo://ai/perception") {
        std::ostringstream ss;
        size_t listeners = world_ ? world_->GetAIPerception().GetListenerCount() : 0;
        size_t sources = world_ ? world_->GetAIPerception().GetStimulusSourceCount() : 0;
        ss << "{\"listeners\":" << listeners << ",\"sources\":" << sources
           << ",\"mass_entities\":" << mass_ecs_.GetEntityCount() << "}";
        return ss.str();
    }
    if (uri == "ooo://audio/submix") {
        std::ostringstream ss;
        ss << "{\"sample_rate\":" << audio_submix_.GetSampleRate()
           << ",\"submix_count\":" << audio_submix_.GetSubmixCount()
           << ",\"master_id\":\"" << audio_submix_.GetMasterId().ToString() << "\""
           << ",\"sfx_id\":\"" << audio_submix_.GetSfxId().ToString() << "\""
           << ",\"reverb_wet\":" << audio_submix_.GetLastBlendedReverbWet()
           << ",\"reverb_rt60\":" << audio_submix_.GetLastBlendedDecayRT60() << "}";
        return ss.str();
    }
    if (uri == "ooo://net/session") {
        std::ostringstream ss;
        ss << "{\"replay_recording\":" << (replay_driver_ && replay_driver_->IsRecording() ? "true" : "false")
           << ",\"replay_playing\":" << (replay_driver_ && replay_driver_->IsPlaying() ? "true" : "false")
           << ",\"replay_frames\":" << (replay_driver_ ? replay_driver_->GetFrameCount() : 0)
           << ",\"replay_duration_s\":" << (replay_driver_ ? replay_driver_->GetDurationSeconds() : 0.0) << "}";
        return ss.str();
    }
    if (uri == "ooo://assets/list") {
        std::ostringstream ss;
        ss << "{\"imported_meshes\":[";
        bool first = true;
        for (const auto& [id, m] : imported_meshes_) {
            if (!first) ss << ",";
            first = false;
            ss << "\"" << id.ToString() << "\"";
        }
        ss << "],\"material_graphs\":[";
        first = true;
        for (const auto& [id, g] : material_graphs_) {
            if (!first) ss << ",";
            first = false;
            ss << "\"" << id.ToString() << "\"";
        }
        ss << "],\"meshlet_meshes\":[";
        first = true;
        for (const auto& [id, mm] : meshlet_meshes_) {
            if (!first) ss << ",";
            first = false;
            ss << "\"" << id.ToString() << "\"";
        }
        ss << "]}";
        return ss.str();
    }
    out_ok = false;
    return {};
}

std::string McpServer::DispatchToolCall(const std::string& tool_name, const std::string& args_json,
                                        bool& out_is_error, std::string& out_image_base64) {
    TSharedPtr<FJsonObject> args;
    auto reader = TJsonReaderFactory<>::Create(FString(args_json));
    if (!FJsonSerializer::Deserialize(reader, args) || !args.IsValid()) {
        args = MakeShared<FJsonObject>();
    }
    std::string text = DispatchToolCallObject(tool_name, args, out_is_error, out_image_base64);
    if (project_session_state_.has_loaded_project &&
        (!project_session_state_.project_complete || project_session_state_.partial_load) &&
        tool_name != "project_preflight" && tool_name != "project_load") {
        text = InjectSessionCompletenessIntoObjectJson(text);
    }
    return text;
}

std::string McpServer::DispatchToolCallObject(const std::string& tool_name,
                                              const TSharedPtr<FJsonObject>& args_obj,
                                              bool& out_is_error,
                                              std::string& out_image_base64) {
    out_is_error = false;
    out_image_base64.clear();

    TSharedPtr<FJsonObject> args = args_obj.IsValid() ? args_obj : MakeShared<FJsonObject>();

    auto fail = [&](const std::string& msg) -> std::string {
        out_is_error = true;
        return "{\"ok\":false,\"error\":\"" + EscapeJsonStr(msg) + "\"}";
    };

    if (!world_) return fail("McpServer world not initialized");

    // 1. world_get_snapshot
    if (tool_name == "world_get_snapshot") {
        AgentWorldSnapshot snap = CaptureWorldSnapshot(world_);
        Uuid7 sid = snap.snapshot_id;
        snapshots_[sid] = snap;
        last_snapshot_id_ = sid;
        return InjectSessionCompletenessIntoObjectJson(FormatWorldSnapshotJson(snap));
    }

    // 2. world_diff
    if (tool_name == "world_diff") {
        Uuid7 from_id = last_snapshot_id_;
        std::string fid_str = GetStr(args, "from_snapshot_id");
        if (!fid_str.empty()) {
            Uuid7 parsed;
            if (!Uuid7::FromString(fid_str, parsed)) return fail("Invalid from_snapshot_id UUIDv7");
            from_id = parsed;
        }
        auto it = snapshots_.find(from_id);
        if (it == snapshots_.end()) return fail("No prior snapshot found; call world_get_snapshot first");
        AgentWorldSnapshot now = CaptureWorldSnapshot(world_);
        AgentWorldDiff diff = DiffWorldSnapshots(it->second, now);
        return diff.to_json();
    }

    // 3. world_tick
    if (tool_name == "world_tick") {
        double dt = std::clamp(GetNum(args, "dt", 1.0 / 60.0), 1e-4, 0.25);
        int steps = std::clamp(static_cast<int>(GetNum(args, "steps", 1.0)), 1, 600);
        StepWorldTicks(steps, dt);
        std::ostringstream ss;
        ss.imbue(std::locale::classic());
        ss << std::setprecision(std::numeric_limits<double>::max_digits10);
        ss << "{\"ok\":true,\"steps\":" << steps << ",\"dt\":" << dt
           << ",\"tick_id\":" << world_->TickCount
           << ",\"world_time\":" << world_->GetTimeSeconds()
           << ",\"rigid_bodies\":" << articulated_physics_.BodyCount()
           << ",\"cloth_sims\":" << cloth_sims_.size() << "}";
        return ss.str();
    }

    // 4. world_reset
    if (tool_name == "world_reset") {
        if (renderer_) renderer_->CancelPendingMeshletJobs();
        snapshots_.clear();
        cloth_sims_.clear();
        vehicle_sims_.clear();
        softbody_sims_.clear();
        featherstone_chains_.clear();
        actor_custom_shaders_.clear();
        articulated_physics_ = VioArticulatedWorld{};
        hud_ = nullptr;
        world_ = NewObject<UWorld>(nullptr, TEXT("McpWorld"));
        SetupDefaultScene();
        project_session_state_ = FProjectSessionState{};
        if (renderer_ && renderer_ready_ && world_) renderer_->AttachWorld(world_);
        if (sequence_player_) sequence_player_->SetWorld(world_);
        return "{\"ok\":true,\"world_id\":\"" + world_->ObjectId.ToString() + "\"}";
    }

    // 5. actor_spawn
    if (tool_name == "actor_spawn") {
        std::string kind = LowerStr(GetStr(args, "kind", "static_mesh"));
        FVector loc, scale;
        FRotator rot;
        GetVec3(args, "location", loc, FVector(0.0, 0.0, 100.0));
        GetRot(args, "rotation", rot, FRotator::ZeroRotator);
        GetVec3(args, "scale", scale, FVector::OneVector);
        FLinearColor col;
        GetColor4(args, "color", col, FLinearColor(0.8f, 0.8f, 0.85f, 1.0f));
        float rough = static_cast<float>(GetNum(args, "roughness", 0.45));
        float metal = static_cast<float>(GetNum(args, "metallic", 0.0));

        AActor* actor = nullptr;
        Uuid7 comp_id;

        if (kind == "camera") {
            auto* ca = world_->SpawnActor<ACameraActor>();
            ca->SetActorLocation(loc);
            ca->SetActorRotation(rot);
            if (ca->GetCameraComponent()) {
                ca->GetCameraComponent()->FieldOfView = static_cast<float>(GetNum(args, "fov", 75.0));
                comp_id = ca->GetCameraComponent()->ObjectId;
            }
            actor = ca;
        } else if (kind == "point_light") {
            actor = world_->SpawnActor<AActor>();
            auto* pl = NewObject<UPointLightComponent>(actor, TEXT("PointLight"));
            pl->Intensity = static_cast<float>(GetNum(args, "intensity", 5000.0));
            pl->AttenuationRadius = static_cast<float>(GetNum(args, "radius", 1000.0));
            pl->LightColor = col;
            pl->RegisterComponent();
            actor->RootComponent = pl;
            actor->SetActorLocation(loc);
            comp_id = pl->ObjectId;
        } else if (kind == "spot_light") {
            actor = world_->SpawnActor<AActor>();
            auto* sl = NewObject<USpotLightComponent>(actor, TEXT("SpotLight"));
            sl->Intensity = static_cast<float>(GetNum(args, "intensity", 8000.0));
            sl->AttenuationRadius = static_cast<float>(GetNum(args, "radius", 1500.0));
            sl->InnerConeAngle = static_cast<float>(GetNum(args, "inner_cone_deg", 22.0));
            sl->OuterConeAngle = static_cast<float>(GetNum(args, "outer_cone_deg", 40.0));
            sl->LightColor = col;
            sl->RegisterComponent();
            actor->RootComponent = sl;
            actor->SetActorLocation(loc);
            actor->SetActorRotation(rot);
            comp_id = sl->ObjectId;
        } else if (kind == "directional_light") {
            actor = world_->SpawnActor<AActor>();
            auto* dl = NewObject<UDirectionalLightComponent>(actor, TEXT("DirectionalLight"));
            dl->Intensity = static_cast<float>(GetNum(args, "intensity", 3.5));
            dl->LightColor = col;
            dl->RegisterComponent();
            actor->RootComponent = dl;
            actor->SetActorRotation(rot);
            comp_id = dl->ObjectId;
        } else if (kind == "decal") {
            actor = world_->SpawnActor<AActor>();
            auto* dc = NewObject<UDecalComponent>(actor, TEXT("Decal"));
            FVector dsz;
            GetVec3(args, "decal_size", dsz, FVector(120.0, 120.0, 120.0));
            dc->SetDecalSize(dsz);
            dc->ColorTint = col;
            dc->Roughness = rough;
            dc->RegisterComponent();
            actor->RootComponent = dc;
            actor->SetActorLocation(loc);
            actor->SetActorRotation(rot);
            comp_id = dc->ObjectId;
        } else if (kind == "landscape") {
            actor = world_->SpawnActor<AActor>();
            auto* lc = NewObject<ULandscapeComponent>(actor, TEXT("Landscape"));
            int nx = std::clamp(static_cast<int>(GetNum(args, "size_x", 33.0)), 5, 129);
            int ny = std::clamp(static_cast<int>(GetNum(args, "size_y", 33.0)), 5, 129);
            double spacing = std::max(10.0, GetNum(args, "grid_spacing_cm", 100.0));
            double amp = GetNum(args, "amplitude_cm", 180.0);
            std::vector<float> hmap(static_cast<size_t>(nx * ny));
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    double fx = static_cast<double>(x) * 0.25;
                    double fy = static_cast<double>(y) * 0.25;
                    hmap[static_cast<size_t>(y * nx + x)] = static_cast<float>(std::sin(fx) * std::cos(fy) * amp);
                }
            }
            lc->CreateFromHeightmap(nx, ny, spacing, 1.0, hmap, 16, true);
            auto* mat = NewObject<UMaterial>(actor, TEXT("LandscapeMat"));
            mat->VectorParameters.Add(FName(TEXT("BaseColor")), col);
            mat->ScalarParameters.Add(FName(TEXT("Roughness")), rough);
            for (int32 s = 0; s < lc->GetNumSections(); ++s) lc->SetMaterial(s, mat);
            lc->RegisterComponent();
            actor->RootComponent = lc;
            actor->SetActorLocation(loc);
            comp_id = lc->ObjectId;
        } else if (kind == "character") {
            auto* ch = world_->SpawnActor<ACharacter>(loc, rot);
            auto* smc = NewObject<UStaticMeshComponent>(ch, TEXT("CharacterVisualMesh"));
            std::string shape = GetStr(args, "shape", "box");
            double size_cm = GetNum(args, "size_cm", 90.0);
            UStaticMesh* mesh = CreatePrimitiveMesh(shape, size_cm);
            auto* mat = NewObject<UMaterial>(ch, TEXT("CharMat"));
            mat->VectorParameters.Add(FName(TEXT("BaseColor")), col);
            mat->ScalarParameters.Add(FName(TEXT("Roughness")), rough);
            mat->ScalarParameters.Add(FName(TEXT("Metalness")), metal);
            smc->SetStaticMesh(mesh);
            smc->SetMaterial(0, mat);
            smc->SetupAttachment(ch->RootComponent);
            smc->RegisterComponent();
            auto* asc = NewObject<UAbilitySystemComponent>(ch, TEXT("AbilitySystem"));
            asc->RegisterComponent();
            ch->SetActorLocation(loc);
            ch->SetActorRotation(rot);
            ch->SetActorScale3D(scale);
            if (GetBool(args, "replicates", true)) ch->bReplicates = true;
            actor = ch;
            comp_id = asc->ObjectId;
        } else {
            // StaticMesh (from mesh_id, mesh_path, or primitive shape box/sphere/plane)
            actor = world_->SpawnActor<AActor>();
            auto* smc = NewObject<UStaticMeshComponent>(actor, TEXT("StaticMesh"));
            UStaticMesh* mesh = nullptr;
            std::string mesh_id_str = GetStr(args, "mesh_id");
            std::string mesh_path = GetStr(args, "mesh_path");
            if (!mesh_id_str.empty()) {
                Uuid7 mid;
                if (Uuid7::FromString(mesh_id_str, mid)) {
                    auto it = imported_meshes_.find(mid);
                    if (it != imported_meshes_.end()) mesh = it->second;
                }
            }
            if (!mesh && !mesh_path.empty()) {
                mesh = LoadObject<UStaticMesh>(world_, *FString(mesh_path));
            }
            if (!mesh) {
                std::string shape = GetStr(args, "shape", "box");
                double size_cm = GetNum(args, "size_cm", 120.0);
                mesh = CreatePrimitiveMesh(shape, size_cm);
            }
            auto* mat = NewObject<UMaterial>(actor, TEXT("ActorMat"));
            mat->VectorParameters.Add(FName(TEXT("BaseColor")), col);
            mat->ScalarParameters.Add(FName(TEXT("Roughness")), rough);
            mat->ScalarParameters.Add(FName(TEXT("Metalness")), metal);
            if (col.A < 0.99f) {
                mat->BlendMode = BLEND_Translucent;
                mat->ScalarParameters.Add(FName(TEXT("Opacity")), col.A);
            }
            smc->SetStaticMesh(mesh);
            smc->SetMaterial(0, mat);
            smc->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
            smc->RegisterComponent();
            actor->RootComponent = smc;
            actor->SetActorLocation(loc);
            actor->SetActorRotation(rot);
            actor->SetActorScale3D(scale);
            if (GetBool(args, "replicates", false)) actor->bReplicates = true;
            comp_id = smc->ObjectId;
        }

        std::ostringstream ss;
        ss << "{\"ok\":true,\"actor_id\":\"" << actor->ObjectId.ToString()
           << "\",\"component_id\":\"" << comp_id.ToString()
           << "\",\"kind\":\"" << EscapeJsonStr(kind) << "\"}";
        return ss.str();
    }

    // 6. actor_get
    if (tool_name == "actor_get") {
        Uuid7 aid;
        if (!Uuid7::FromString(GetStr(args, "actor_id"), aid)) return fail("Invalid actor_id UUIDv7");
        AActor* a = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
        if (!a || a->GetWorld() != world_) return fail("Actor not found");
        FVector l = a->GetActorLocation();
        FRotator r = a->GetActorRotation();
        FVector s = a->GetActorTransform().GetScale3D();
        std::ostringstream ss;
        ss << "{\"ok\":true,\"actor_id\":\"" << a->ObjectId.ToString()
           << "\",\"class\":\"" << EscapeJsonStr(a->GetClass() ? a->GetClass()->ClassName.Std() : "AActor")
           << "\",\"hidden\":" << (a->bHidden ? "true" : "false")
           << ",\"location\":[" << l.X << "," << l.Y << "," << l.Z << "]"
           << ",\"rotation\":[" << r.Pitch << "," << r.Yaw << "," << r.Roll << "]"
           << ",\"scale\":[" << s.X << "," << s.Y << "," << s.Z << "]"
           << ",\"components\":" << a->OwnedComponents.Num() << "}";
        return ss.str();
    }

    // 7. actor_set_transform
    if (tool_name == "actor_set_transform") {
        Uuid7 aid;
        if (!Uuid7::FromString(GetStr(args, "actor_id"), aid)) return fail("Invalid actor_id UUIDv7");
        AActor* a = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
        if (!a || a->GetWorld() != world_) return fail("Actor not found");
        FVector loc, scale;
        FRotator rot;
        if (GetVec3(args, "location", loc)) a->SetActorLocation(loc);
        if (GetRot(args, "rotation", rot)) {
            a->SetActorRotation(rot);
            if (auto* ctrl = Cast<AController>(a)) {
                ctrl->SetControlRotation(rot);
            }
            if (auto* pawn = Cast<APawn>(a); pawn && pawn->Controller) {
                pawn->Controller->SetControlRotation(rot);
            }
        }
        if (GetVec3(args, "scale", scale)) a->SetActorScale3D(scale);
        return "{\"ok\":true,\"actor_id\":\"" + aid.ToString() + "\"}";
    }

    // 8. actor_set_property
    if (tool_name == "actor_set_property") {
        Uuid7 aid;
        if (!Uuid7::FromString(GetStr(args, "actor_id"), aid)) return fail("Invalid actor_id UUIDv7");
        AActor* a = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
        if (!a || a->GetWorld() != world_) return fail("Actor not found");

        if (args->HasField(TEXT("hidden"))) a->SetActorHiddenInGame(GetBool(args, "hidden", false));
        if (auto* smc = Cast<UStaticMeshComponent>(a->RootComponent)) {
            UMaterialInterface* mat = smc->GetMaterial(0);
            if (!mat) {
                mat = NewObject<UMaterial>(a, TEXT("DynMat"));
                smc->SetMaterial(0, mat);
            }
            FLinearColor bc;
            if (GetColor4(args, "base_color", bc)) {
                mat->VectorParameters.Add(FName(TEXT("BaseColor")), bc);
                if (bc.A < 0.99f) {
                    mat->BlendMode = BLEND_Translucent;
                    mat->ScalarParameters.Add(FName(TEXT("Opacity")), bc.A);
                }
            }
            if (args->HasField(TEXT("roughness"))) {
                mat->ScalarParameters.Add(FName(TEXT("Roughness")), static_cast<float>(GetNum(args, "roughness", 0.5)));
            }
            if (args->HasField(TEXT("metallic"))) {
                mat->ScalarParameters.Add(FName(TEXT("Metalness")), static_cast<float>(GetNum(args, "metallic", 0.0)));
            }
            std::string shader_str = GetStr(args, "custom_shader_id");
            if (!shader_str.empty()) {
                Uuid7 sid;
                if (!Uuid7::FromString(shader_str, sid)) return fail("Invalid custom_shader_id UUIDv7");
                mat->CustomShaderId = sid;
                actor_custom_shaders_[aid] = sid;
            }
        }
        if (auto* pl = Cast<UPointLightComponent>(a->RootComponent)) {
            if (args->HasField(TEXT("light_intensity"))) pl->Intensity = static_cast<float>(GetNum(args, "light_intensity", pl->Intensity));
            FLinearColor lc;
            if (GetColor4(args, "light_color", lc)) pl->LightColor = lc;
        }
        if (auto* dl = Cast<UDirectionalLightComponent>(a->RootComponent)) {
            if (args->HasField(TEXT("light_intensity"))) dl->Intensity = static_cast<float>(GetNum(args, "light_intensity", dl->Intensity));
            FLinearColor lc;
            if (GetColor4(args, "light_color", lc)) dl->LightColor = lc;
        }
        if (auto* dc = Cast<UDecalComponent>(a->RootComponent)) {
            FVector dsz;
            if (GetVec3(args, "decal_size", dsz)) dc->SetDecalSize(dsz);
            FLinearColor bc;
            if (GetColor4(args, "base_color", bc)) dc->ColorTint = bc;
        }
        return "{\"ok\":true,\"actor_id\":\"" + aid.ToString() + "\"}";
    }

    // 9. actor_destroy
    if (tool_name == "actor_destroy") {
        Uuid7 aid;
        if (!Uuid7::FromString(GetStr(args, "actor_id"), aid)) return fail("Invalid actor_id UUIDv7");
        bool ok = AgentSceneController::DestroyActorById(world_, aid);
        if (!ok) return fail("Actor not found");
        actor_custom_shaders_.erase(aid);
        return "{\"ok\":true,\"destroyed_actor_id\":\"" + aid.ToString() + "\"}";
    }

    // 10. camera_set_view
    if (tool_name == "camera_set_view") {
        AActor* cam_actor = main_camera_
            ? static_cast<AActor*>(main_camera_)
            : (world_->FirstPlayerController ? world_->FirstPlayerController->GetViewTarget() : nullptr);
        if (!cam_actor) return fail("No active camera");
        FVector loc, look_at;
        FRotator rot;
        if (GetVec3(args, "location", loc)) cam_actor->SetActorLocation(loc);
        if (GetVec3(args, "look_at", look_at)) {
            FVector dir = (look_at - cam_actor->GetActorLocation()).GetSafeNormal();
            double yaw = std::atan2(dir.Y, dir.X) * (180.0 / PI);
            double pitch = std::asin(std::clamp(dir.Z, -1.0, 1.0)) * (180.0 / PI);
            cam_actor->SetActorRotation(FRotator(pitch, yaw, 0.0));
        } else if (GetRot(args, "rotation", rot)) {
            cam_actor->SetActorRotation(rot);
        }
        UCameraComponent* cc = main_camera_ ? main_camera_->GetCameraComponent() : nullptr;
        if (!cc) {
            for (UActorComponent* comp : cam_actor->OwnedComponents) {
                if (auto* c = Cast<UCameraComponent>(comp)) { cc = c; break; }
            }
        }
        if (cc) {
            if (args->HasField(TEXT("fov"))) cc->FieldOfView = static_cast<float>(GetNum(args, "fov", 75.0));
            if (args->HasField(TEXT("exposure"))) {
                cc->PostProcessSettings.bOverride_AutoExposureBias = 1;
                cc->PostProcessSettings.AutoExposureBias = static_cast<float>(GetNum(args, "exposure", 0.0));
            }
            if (args->HasField(TEXT("bloom"))) {
                cc->PostProcessSettings.bOverride_BloomIntensity = 1;
                cc->PostProcessSettings.BloomIntensity = static_cast<float>(GetNum(args, "bloom", 0.5));
            }
            if (args->HasField(TEXT("vignette"))) {
                cc->PostProcessSettings.bOverride_VignetteIntensity = 1;
                cc->PostProcessSettings.VignetteIntensity = static_cast<float>(GetNum(args, "vignette", 0.2));
            }
        }
        FVector cl = cam_actor->GetActorLocation();
        FRotator cr = cam_actor->GetActorRotation();
        const float requested_fov = cc ? cc->FieldOfView : 78.0f;
        const float fov_offset = (world_ && world_->CameraModifiers) ? world_->CameraModifiers->Evaluate().FovOffset : 0.0f;
        const float effective_fov = ClampSafeHorizontalFovDeg(requested_fov + fov_offset);
        std::ostringstream ss;
        ss.imbue(std::locale::classic());
        ss << std::setprecision(std::numeric_limits<double>::max_digits10);
        ss << "{\"ok\":true,\"camera_id\":\"" << cam_actor->ObjectId.ToString()
           << "\",\"location\":[" << cl.X << "," << cl.Y << "," << cl.Z
           << "],\"rotation\":[" << cr.Pitch << "," << cr.Yaw << "," << cr.Roll
           << "],\"requested_fov\":" << requested_fov
           << ",\"effective_fov\":" << effective_fov << "}";
        return ss.str();
    }

    // 11. render_frame_and_capture
    if (tool_name == "render_frame_and_capture") {
        if (!renderer_ || !renderer_ready_) {
            if (renderer_ && !renderer_->LastInitError().empty()) {
                return fail("GPU renderer initialization failed: " + renderer_->LastInitError());
            }
            return fail("GPU renderer not available on this host");
        }
        EVioCaptureFormat fmt = EVioCaptureFormat::Png;
        std::string fmt_str = GetStr(args, "format", "png");
        if (!ParseCaptureFormat(fmt_str, fmt)) {
            return fail("Unsupported capture format '" + fmt_str + "' (expected png, raw_rgba8, or raw_framed)");
        }
        const int comp_level = std::clamp(static_cast<int>(GetNum(args, "compression_level", 1.0)), 0, 9);

        EVioCaptureRtPinMode pin_mode = EVioCaptureRtPinMode::None;
        std::string arg_err;
        if (!ParseCaptureRtPinArgs(args, pin_mode, arg_err)) {
            return fail(arg_err);
        }
        int warmup_frames = 0;
        if (!ParseWarmupFramesArg(args, warmup_frames, arg_err)) {
            return fail(arg_err);
        }

        int w = config_.width;
        int h = config_.height;
        if (!ParseCaptureDimensionArg(args, "width", config_.width, w, arg_err) ||
            !ParseCaptureDimensionArg(args, "height", config_.height, h, arg_err)) {
            return fail(arg_err);
        }

        // Issue #158: Pin RT tier BEFORE warmup and capture, guaranteeing restoration on all exit paths.
        FVioScopedRtPolicyPin rt_pin;
        if (pin_mode != EVioCaptureRtPinMode::None) {
            rt_pin.Apply(pin_mode);
        }

        const int eff_w = (w > 0) ? w : renderer_->Width();
        const int eff_h = (h > 0) ? h : renderer_->Height();
        if (eff_w > 0 && eff_h > 0 && (eff_w != renderer_->Width() || eff_h != renderer_->Height())) {
            renderer_->Resize(eff_w, eff_h);
        }
        std::error_code tmp_ec;
        const char* default_fname = (fmt == EVioCaptureFormat::Png)
            ? "ooo_mcp_frame.png"
            : ((fmt == EVioCaptureFormat::RawFramed) ? "ooo_mcp_frame.oooraw" : "ooo_mcp_frame.rgba");
        std::string out_path = GetStr(args, "output_path", (fs::temp_directory_path(tmp_ec) / default_fname).string());
        bool ret_b64 = GetBool(args, "return_base64", false);

        void* native_layer = window_ ? window_->GetNativeHandle() : nullptr;
        for (int wi = 0; wi < warmup_frames; ++wi) {
            FrameMetrics warmup_metrics{};
            if (!renderer_->RenderWorld(world_, hud_, native_layer, warmup_metrics)) {
                return fail("RenderWorld failed during render_frame_and_capture warmup");
            }
        }

        const double t_total0 = FPlatformTime::Seconds();
        const double t_sub0 = FPlatformTime::Seconds();
        if (!renderer_->RenderWorld(world_, hud_, native_layer, last_metrics_)) {
            return fail("RenderWorld failed");
        }
        const double submit_ms = (FPlatformTime::Seconds() - t_sub0) * 1000.0;
        const uint64_t frame_id = renderer_->CurrentFrameId();
        const uint64_t tick_id = world_ ? world_->TickCount : 0u;
        const FVioCaptureRtMetadata rt_meta = renderer_->LastSubmittedRtMetadata();

        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        double wait_ms = 0.0, readback_ms = 0.0;
        if (!renderer_->ReadbackRGBA8Timed(rgba, rw, rh, wait_ms, readback_ms) || rgba.empty() || rw <= 0 || rh <= 0) {
            return fail("Failed to read back RGBA8 framebuffer");
        }

        double encode_ms = 0.0;
        double write_ms = 0.0;
        uint64_t bytes_written = 0u;
        std::string io_err;
        std::vector<uint8_t> png_bytes;

        if (fmt == EVioCaptureFormat::Png) {
            const double te0 = FPlatformTime::Seconds();
            if (!EncodeRGBA8ToPngBytes(rgba.data(), rw, rh, png_bytes, comp_level)) {
                return fail("Failed to encode PNG");
            }
            encode_ms = (FPlatformTime::Seconds() - te0) * 1000.0;

            const double tw0 = FPlatformTime::Seconds();
            if (!WriteBytesToFile(out_path, png_bytes.data(), png_bytes.size(), &io_err)) {
                return fail("Failed to save PNG to " + out_path + (io_err.empty() ? "" : (": " + io_err)));
            }
            write_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;
            bytes_written = static_cast<uint64_t>(png_bytes.size());
            if (ret_b64) {
                out_image_base64 = Base64Encode(png_bytes);
            }
        } else if (fmt == EVioCaptureFormat::RawFramed) {
            const double te0 = FPlatformTime::Seconds();
            FVioRawFramedHeader hdr{};
            hdr.seq_index = 0u;
            hdr.width = static_cast<uint32_t>(rw);
            hdr.height = static_cast<uint32_t>(rh);
            hdr.frame_id = frame_id;
            hdr.tick_id = tick_id;
            hdr.crc32 = ComputeCrc32(rgba.data(), rgba.size());
            hdr.reserved = 0u;
            encode_ms = (FPlatformTime::Seconds() - te0) * 1000.0;

            const double tw0 = FPlatformTime::Seconds();
            if (!WriteRawFramedSingleFile(out_path, hdr, rgba.data(), rgba.size(), &io_err)) {
                return fail("Failed to save raw_framed to " + out_path + (io_err.empty() ? "" : (": " + io_err)));
            }
            write_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;
            bytes_written = kRawFramedHeaderBytes + static_cast<uint64_t>(rgba.size());
            if (ret_b64 && EncodeRGBA8ToPngBytes(rgba.data(), rw, rh, png_bytes, comp_level)) {
                out_image_base64 = Base64Encode(png_bytes);
            }
        } else {
            const double tw0 = FPlatformTime::Seconds();
            if (!WriteBytesToFile(out_path, rgba.data(), rgba.size(), &io_err)) {
                return fail("Failed to save raw_rgba8 to " + out_path + (io_err.empty() ? "" : (": " + io_err)));
            }
            write_ms = (FPlatformTime::Seconds() - tw0) * 1000.0;
            bytes_written = static_cast<uint64_t>(rgba.size());
            if (ret_b64 && EncodeRGBA8ToPngBytes(rgba.data(), rw, rh, png_bytes, comp_level)) {
                out_image_base64 = Base64Encode(png_bytes);
            }
        }

        rt_pin.Restore();

        const double total_ms = (FPlatformTime::Seconds() - t_total0) * 1000.0;
        const double render_stage_ms = submit_ms + wait_ms;
        const double render_fps = (render_stage_ms > 1e-6) ? (1000.0 / render_stage_ms) : 0.0;
        const double capture_fps = (total_ms > 1e-6) ? (1000.0 / total_ms) : 0.0;

        std::ostringstream ss;
        ss.imbue(std::locale::classic());
        ss << "{\"ok\":true,\"output_path\":\"" << EscapeJsonStr(out_path)
           << "\",\"width\":" << rw << ",\"height\":" << rh
           << ",\"frame_id\":" << frame_id
           << ",\"tick_id\":" << tick_id
           << ",\"warmup_frames\":" << warmup_frames
           << ",\"pinned_rt_tier\":\"" << CaptureRtPinModeName(pin_mode) << "\""
           << ",\"rt_policy_restored\":" << (rt_pin.WasRestored() ? "true" : "false")
           << ",\"ray_tracing\":";
        AppendCaptureRtMetadataJson(ss, rt_meta);
        ss << ",\"format\":\"" << CaptureFormatName(fmt) << "\""
           << ",\"compression_level\":" << comp_level
           << ",\"bytes_written\":" << bytes_written
           << ",\"render_ms\":" << last_metrics_.render_ms
           << ",\"submit_ms\":" << submit_ms
           << ",\"wait_ms\":" << wait_ms
           << ",\"readback_ms\":" << readback_ms
           << ",\"encode_ms\":" << encode_ms
           << ",\"write_ms\":" << write_ms
           << ",\"total_ms\":" << total_ms
           << ",\"render_fps\":" << render_fps
           << ",\"capture_fps\":" << capture_fps
           << ",\"end_to_end_fps\":" << capture_fps
           << ",\"draw_calls\":" << last_metrics_.draw_calls
           << ",\"draws_culled\":" << last_metrics_.draws_culled
           << ",\"triangles\":" << last_metrics_.triangles
           << ",\"rss_mb\":" << last_metrics_.rss_mb
           << ",\"gpu_mb\":" << last_metrics_.gpu_mb
           << ",\"rdg_passes\":[";
        auto passes = renderer_->LastPassTimings();
        for (size_t i = 0; i < passes.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "{\"name\":\"" << EscapeJsonStr(passes[i].name) << "\",\"cpu_ms\":" << passes[i].cpu_ms << "}";
        }
        ss << "]}";
        return ss.str();
    }

    // 12. physics_raycast
    if (tool_name == "physics_raycast") {
        FVector start, end;
        if (!GetVec3(args, "start", start) || !GetVec3(args, "end", end)) {
            return fail("start and end [x,y,z] vectors required");
        }
        return AgentSceneController::RaycastJson(world_, start, end, ECC_Visibility);
    }

    // 13. physics_overlap
    if (tool_name == "physics_overlap") {
        FVector center;
        GetVec3(args, "center", center, FVector::ZeroVector);
        double radius = std::max(1.0, GetNum(args, "radius", 100.0));
        CollisionShapeDesc shape;
        shape.kind = CollisionShapeKind::Sphere;
        shape.extent = FVector(radius, radius, radius);
        std::unordered_set<const void*> empty_set;
        std::vector<BVHOverlap> hits;
        world_->Collision.OverlapMulti(center, FQuat::Identity, shape, (1u << ECC_Visibility), empty_set, empty_set, hits);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"count\":" << hits.size() << ",\"actor_ids\":[";
        for (size_t i = 0; i < hits.size(); ++i) {
            if (i > 0) ss << ",";
            auto* a = static_cast<AActor*>(hits[i].user_actor);
            ss << "\"" << (a ? a->ObjectId.ToString() : hits[i].body_id.ToString()) << "\"";
        }
        ss << "]}";
        return ss.str();
    }

    // 14. physics_add_rigid_body
    if (tool_name == "physics_add_rigid_body") {
        FVioArticulatedBody b;
        std::string shape = LowerStr(GetStr(args, "shape", "box"));
        double radius = GetNum(args, "radius", 50.0);
        FVector he;
        GetVec3(args, "half_extents", he, FVector(50.0, 50.0, 50.0));
        if (shape == "sphere") b.shape = FVioColliderShape::MakeSphere(radius);
        else if (shape == "capsule") b.shape = FVioColliderShape::MakeCapsule(radius, GetNum(args, "half_height", 80.0));
        else b.shape = FVioColliderShape::MakeBox(he);
        GetVec3(args, "position", b.position, FVector(0.0, 0.0, 200.0));
        b.type = GetBool(args, "dynamic", true) ? VioBodyType::Dynamic : VioBodyType::Static;
        b.mass = std::max(0.01, GetNum(args, "mass", 10.0));
        b.inv_mass = (b.type == VioBodyType::Dynamic) ? (1.0 / b.mass) : 0.0;
        b.enable_ccd = GetBool(args, "ccd", false);
        Uuid7 bid = articulated_physics_.AddBody(b);
        return "{\"ok\":true,\"body_id\":\"" + bid.ToString() + "\"}";
    }

    // 15. physics_add_joint
    if (tool_name == "physics_add_joint") {
        Uuid7 ba, bb;
        if (!Uuid7::FromString(GetStr(args, "body_a"), ba) || !Uuid7::FromString(GetStr(args, "body_b"), bb)) {
            return fail("Valid body_a and body_b UUIDv7 required");
        }
        FVioJointDesc jd;
        jd.body_a = ba;
        jd.body_b = bb;
        std::string jtype = LowerStr(GetStr(args, "joint_type", "ball_socket"));
        if (jtype == "hinge") jd.type = EVioJointType::Hinge;
        else if (jtype == "prismatic") jd.type = EVioJointType::Prismatic;
        else if (jtype == "cone_twist") jd.type = EVioJointType::ConeTwist;
        else if (jtype == "fixed") jd.type = EVioJointType::Fixed;
        else if (jtype == "distance") jd.type = EVioJointType::Distance;
        else jd.type = EVioJointType::BallSocket;
        GetVec3(args, "anchor_a", jd.local_anchor_a, FVector::ZeroVector);
        GetVec3(args, "anchor_b", jd.local_anchor_b, FVector::ZeroVector);
        GetVec3(args, "axis_a", jd.local_axis_a, FVector::UpVector);
        GetVec3(args, "axis_b", jd.local_axis_b, FVector::UpVector);
        jd.enable_limits = GetBool(args, "enable_limits", false);
        jd.limit_min = GetNum(args, "limit_min", -1.0);
        jd.limit_max = GetNum(args, "limit_max", 1.0);
        jd.enable_motor = GetBool(args, "enable_motor", false);
        jd.motor_target_vel = GetNum(args, "motor_target_vel", 0.0);
        Uuid7 jid = articulated_physics_.AddJoint(jd);
        return "{\"ok\":true,\"joint_id\":\"" + jid.ToString() + "\"}";
    }

    // 16. physics_apply_impulse
    if (tool_name == "physics_apply_impulse") {
        Uuid7 bid;
        if (!Uuid7::FromString(GetStr(args, "body_id"), bid)) return fail("Invalid body_id UUIDv7");
        auto* b = articulated_physics_.FindBody(bid);
        if (!b) return fail("Rigid body not found");
        FVector imp;
        GetVec3(args, "impulse", imp, FVector(0.0, 0.0, 1000.0));
        articulated_physics_.ApplyImpulse(bid, imp);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"body_id\":\"" << bid.ToString()
           << "\",\"velocity\":[" << b->linear_velocity.X << "," << b->linear_velocity.Y << "," << b->linear_velocity.Z
           << "],\"position\":[" << b->position.X << "," << b->position.Y << "," << b->position.Z << "]}";
        return ss.str();
    }

    // 17. asset_inspect
    if (tool_name == "asset_inspect") {
        std::string path = GetStr(args, "path");
        if (path.empty()) return fail("path is required");
        if (fs::path(path).extension() == ".uproject") {
            return InspectUProjectJson(path);
        }
        ParsedUAsset asset;
        std::string err;
        bool decode = !GetBool(args, "header_only", false);
        if (!LoadUAssetFile(path, asset, decode, &err)) return fail(err);
        return FormatUAssetInspectJson(asset);
    }

    // 18. asset_import
    if (tool_name == "asset_import") {
        std::string path = GetStr(args, "path");
        if (path.empty()) return fail("path is required");
        FImportedSceneResult res;
        if (!ImportMeshFile(path, res)) return fail(res.error);
        bool spawn = GetBool(args, "spawn_into_world", false);
        FVector spawn_loc;
        GetVec3(args, "location", spawn_loc, FVector::ZeroVector);

        std::ostringstream ss;
        ss << "{\"ok\":true,\"import_id\":\"" << res.import_id.ToString()
           << "\",\"static_mesh_ids\":[";
        UMaterialInterface* fallback_mat = nullptr;
        for (UMaterialInterface* cand : res.materials) {
            if (cand) {
                fallback_mat = cand;
                break;
            }
        }
        auto spawnStaticMeshActor = [&](UStaticMesh* sm, const FTransform& world_xf, const std::string& label) -> Uuid7 {
            AActor* a = world_->SpawnActor<AActor>();
            if (!label.empty()) a->NamePrivate = FName(label.c_str());
            auto* smc = NewObject<UStaticMeshComponent>(a, TEXT("ImportedMesh"));
            smc->SetStaticMesh(sm);
            if (fallback_mat) {
                const auto* rd = sm->GetRenderData();
                const bool has_sections = (rd && !rd->LODResources.IsEmpty() && !rd->LODResources[0].Sections.IsEmpty());
                if (has_sections) {
                    for (const auto& sec : rd->LODResources[0].Sections) {
                        const int32 slot = static_cast<int32>(sec.MaterialIndex);
                        if (!smc->GetMaterial(slot)) {
                            smc->SetMaterial(slot, fallback_mat);
                        }
                    }
                } else if (sm->StaticMaterials.IsEmpty()) {
                    smc->SetMaterial(0, fallback_mat);
                } else {
                    for (int32 slot = 0; slot < sm->StaticMaterials.Num(); ++slot) {
                        if (!smc->GetMaterial(slot)) {
                            smc->SetMaterial(slot, fallback_mat);
                        }
                    }
                }
            }
            smc->RegisterComponent();
            a->RootComponent = smc;
            a->SetActorTransform(world_xf);
            return a->ObjectId;
        };

        std::vector<Uuid7> spawned_actors;
        for (size_t i = 0; i < res.static_meshes.size(); ++i) {
            if (i > 0) ss << ",";
            UStaticMesh* sm = res.static_meshes[i];
            imported_meshes_[sm->ObjectId] = sm;
            ss << "\"" << sm->ObjectId.ToString() << "\"";
        }
        if (spawn) {
            if (res.has_scene_nodes) {
                const FTransform root_offset(spawn_loc);
                for (const auto& sn : res.scene_nodes) {
                    if (sn.static_mesh_index >= 0 &&
                        static_cast<size_t>(sn.static_mesh_index) < res.static_meshes.size()) {
                        UStaticMesh* sm = res.static_meshes[static_cast<size_t>(sn.static_mesh_index)];
                        const FTransform final_xf = sn.world_transform * root_offset;
                        spawned_actors.push_back(spawnStaticMeshActor(sm, final_xf, sn.name));
                    }
                }
            } else {
                const FTransform root_offset(spawn_loc);
                for (size_t i = 0; i < res.static_meshes.size(); ++i) {
                    spawned_actors.push_back(spawnStaticMeshActor(res.static_meshes[i], root_offset, ""));
                }
            }
        }
        ss << "],\"skeletal_meshes\":" << res.skeletal_meshes.size()
           << ",\"materials\":" << res.materials.size()
           << ",\"animations\":" << res.animations.size();
        if (res.has_scene_nodes) {
            ss << ",\"active_scene_index\":" << res.active_scene_index
               << ",\"scene_node_count\":" << res.scene_nodes.size();
        }
        ss << ",\"spawned_actor_ids\":[";
        for (size_t i = 0; i < spawned_actors.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << spawned_actors[i].ToString() << "\"";
        }
        ss << "]}";
        return ss.str();
    }

    // 19. asset_cook_pak
    if (tool_name == "asset_cook_pak") {
        std::string src = GetStr(args, "src_dir");
        std::string dst = GetStr(args, "out_pak_path");
        if (src.empty() || dst.empty()) return fail("src_dir and out_pak_path are required");
        FCookPakStats stats;
        std::string err;
        if (!CookDirectoryToPak(src, dst, &stats, &err)) return fail(err);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"cook_id\":\"" << stats.cook_id.ToString()
           << "\",\"files_cooked\":" << stats.files_cooked
           << ",\"compressed_files\":" << stats.compressed_files
           << ",\"total_raw_bytes\":" << stats.total_raw_bytes
           << ",\"output_pak_bytes\":" << stats.output_pak_bytes << "}";
        return ss.str();
    }

    // 20. material_create_graph
    if (tool_name == "material_create_graph") {
        UMaterialGraph g;
        g.name = GetStr(args, "name", "McpMaterial");
        bool is_translucent = GetBool(args, "translucent", false);

        std::unordered_map<std::string, size_t> key_to_idx;
        const TArray<TSharedPtr<FJsonValue>>* nodes_arr = nullptr;
        if (args->TryGetArrayField(TEXT("nodes"), nodes_arr) && nodes_arr) {
            for (const auto& nv : *nodes_arr) {
                if (!nv.IsValid() || nv->Type != EJson::Object) continue;
                auto no = nv->AsObject();
                std::string nkey = GetStr(no, "key");
                std::string ntype = LowerStr(GetStr(no, "type", "constant3"));
                EMaterialExprKind kind = EMaterialExprKind::Constant3;
                if (ntype == "constant") kind = EMaterialExprKind::Constant;
                else if (ntype == "constant3") kind = EMaterialExprKind::Constant3;
                else if (ntype == "texcoord") kind = EMaterialExprKind::TexCoord;
                else if (ntype == "time") kind = EMaterialExprKind::Time;
                else if (ntype == "world_pos") kind = EMaterialExprKind::WorldPosition;
                else if (ntype == "vertex_color") kind = EMaterialExprKind::VertexColor;
                else if (ntype == "add") kind = EMaterialExprKind::Add;
                else if (ntype == "subtract") kind = EMaterialExprKind::Subtract;
                else if (ntype == "multiply") kind = EMaterialExprKind::Multiply;
                else if (ntype == "divide") kind = EMaterialExprKind::Divide;
                else if (ntype == "lerp") kind = EMaterialExprKind::Lerp;
                else if (ntype == "fresnel") kind = EMaterialExprKind::Fresnel;
                else if (ntype == "panner") kind = EMaterialExprKind::Panner;
                else if (ntype == "sin") kind = EMaterialExprKind::Sin;
                else if (ntype == "cos") kind = EMaterialExprKind::Cos;
                else if (ntype == "one_minus") kind = EMaterialExprKind::OneMinus;
                else if (ntype == "saturate") kind = EMaterialExprKind::Saturate;
                else if (ntype == "dot") kind = EMaterialExprKind::Dot;
                else if (ntype == "normalize") kind = EMaterialExprKind::Normalize;

                FMaterialExprNode node;
                node.kind = kind;
                node.param_name = nkey;
                FLinearColor v;
                if (GetColor4(no, "value", v)) {
                    node.vec3_value[0] = v.R; node.vec3_value[1] = v.G; node.vec3_value[2] = v.B;
                    node.scalar_value = v.R;
                } else if (no->HasField(TEXT("scalar"))) {
                    node.scalar_value = static_cast<float>(GetNum(no, "scalar", 0.0));
                }
                size_t idx = g.nodes.size();
                g.AddNode(std::move(node));
                if (!nkey.empty()) key_to_idx[nkey] = idx;
            }
            // Second pass: wire node inputs by key
            for (const auto& nv : *nodes_arr) {
                if (!nv.IsValid() || nv->Type != EJson::Object) continue;
                auto no = nv->AsObject();
                std::string nkey = GetStr(no, "key");
                auto it = key_to_idx.find(nkey);
                if (it == key_to_idx.end()) continue;
                auto& node = g.nodes[it->second];
                auto wire = [&](const char* fld, Uuid7& dst) {
                    std::string k = GetStr(no, fld);
                    if (auto kit = key_to_idx.find(k); kit != key_to_idx.end()) dst = g.nodes[kit->second].node_id;
                };
                wire("input_a", node.input_a);
                wire("input_b", node.input_b);
                wire("input_c", node.input_c);
            }
        } else {
            // Simple shorthand: base_color / roughness / metallic / emissive
            FLinearColor bc, em;
            GetColor4(args, "base_color", bc, FLinearColor(0.8f, 0.3f, 0.2f, 1.0f));
            FMaterialExprNode cn;
            cn.kind = EMaterialExprKind::Constant3;
            cn.vec3_value[0] = bc.R; cn.vec3_value[1] = bc.G; cn.vec3_value[2] = bc.B;
            g.BaseColor = g.AddNode(cn);

            FMaterialExprNode rn;
            rn.kind = EMaterialExprKind::Constant;
            rn.scalar_value = static_cast<float>(GetNum(args, "roughness", 0.35));
            g.Roughness = g.AddNode(rn);

            FMaterialExprNode mn;
            mn.kind = EMaterialExprKind::Constant;
            mn.scalar_value = static_cast<float>(GetNum(args, "metallic", 0.1));
            g.Metallic = g.AddNode(mn);

            if (GetColor4(args, "emissive", em)) {
                FMaterialExprNode en;
                en.kind = EMaterialExprKind::Constant3;
                en.vec3_value[0] = em.R; en.vec3_value[1] = em.G; en.vec3_value[2] = em.B;
                g.Emissive = g.AddNode(en);
            }
        }

        auto wireRoot = [&](const char* fld, Uuid7& dst) {
            std::string k = GetStr(args, fld);
            if (auto kit = key_to_idx.find(k); kit != key_to_idx.end()) dst = g.nodes[kit->second].node_id;
        };
        wireRoot("base_color_key", g.BaseColor);
        wireRoot("roughness_key", g.Roughness);
        wireRoot("metallic_key", g.Metallic);
        wireRoot("emissive_key", g.Emissive);
        wireRoot("opacity_key", g.Opacity);
        wireRoot("normal_key", g.Normal);

        Uuid7 mid = g.graph_id;
        size_t ncnt = g.nodes.size();
        material_graphs_[mid] = std::move(g);
        material_translucent_[mid] = is_translucent;
        std::ostringstream ss;
        ss << "{\"ok\":true,\"material_id\":\"" << mid.ToString() << "\",\"node_count\":" << ncnt << "}";
        return ss.str();
    }

    // 21. material_compile
    if (tool_name == "material_compile") {
        Uuid7 mid;
        if (!Uuid7::FromString(GetStr(args, "material_id"), mid)) return fail("Invalid material_id UUIDv7");
        auto it = material_graphs_.find(mid);
        if (it == material_graphs_.end()) return fail("Material graph not found");
        std::string target = LowerStr(GetStr(args, "target", "metal"));
        bool is_translucent = material_translucent_[mid];

        FCompiledMaterialShader compiled;
        bool gpu_pso_compiled = false;
        const bool is_dx12_dev = (renderer_ && renderer_->Device() && renderer_->Device()->BackendType() == RHIBackendType::DirectX12);
        if (target == "hlsl" || (target == "metal" && is_dx12_dev)) {
            compiled = CompileMaterialGraphFullPbrHlsl(it->second);
            if (compiled.ok && is_dx12_dev) {
                gpu_pso_compiled = renderer_->Device()->CompileCustomMaterialShader(mid, compiled.source, is_translucent);
            }
        } else {
            compiled = CompileMaterialGraphFullPbrMsl(it->second);
            if (compiled.ok && renderer_ && renderer_->Device()) {
                gpu_pso_compiled = renderer_->Device()->CompileCustomMaterialShader(mid, compiled.source, is_translucent);
            }
        }
        if (!compiled.ok) return fail(compiled.error);
        compiled_material_sources_[mid] = compiled.source;

        std::ostringstream ss;
        ss << "{\"ok\":true,\"material_id\":\"" << mid.ToString()
           << "\",\"target\":\"" << EscapeJsonStr(target)
           << "\",\"source_hash\":" << compiled.hash
           << ",\"source_bytes\":" << compiled.source.size()
           << ",\"gpu_pso_compiled\":" << (gpu_pso_compiled ? "true" : "false") << "}";
        return ss.str();
    }

    // 22. meshlet_build
    if (tool_name == "meshlet_build") {
        uint32_t max_lods = static_cast<uint32_t>(std::clamp(static_cast<int>(GetNum(args, "max_lods", 4.0)), 1, 6));
        UStaticMesh* sm = nullptr;
        std::string aid_str = GetStr(args, "actor_id");
        if (!aid_str.empty()) {
            Uuid7 aid;
            if (!Uuid7::FromString(aid_str, aid)) return fail("Invalid actor_id UUIDv7");
            AActor* a = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
            if (!a || a->GetWorld() != world_) return fail("Actor not found");
            if (auto* smc = Cast<UStaticMeshComponent>(a->RootComponent)) sm = smc->GetStaticMesh();
        }
        if (!sm) sm = CreatePrimitiveMesh("sphere", 160.0);
        if (!sm->GetRenderData() || sm->GetRenderData()->LODResources.IsEmpty()) return fail("Mesh has no LOD0 geometry");
        const auto& lod = sm->GetRenderData()->LODResources[0];
        FVioMeshletMesh mm;
        BuildMeshletLodHierarchy(lod.Positions.GetData(),
                                 lod.Normals.IsEmpty() ? nullptr : lod.Normals.GetData(),
                                 lod.UVs.IsEmpty() ? nullptr : lod.UVs.GetData(),
                                 static_cast<uint32_t>(lod.Positions.Num()),
                                 lod.Indices.GetData(),
                                 static_cast<uint32_t>(lod.Indices.Num()),
                                 mm, max_lods);
        Uuid7 mmid = mm.meshlet_mesh_id;
        std::string stats = mm.ToStatsJson();
        meshlet_meshes_[mmid] = std::move(mm);
        return stats;
    }

    // 23. navmesh_build_and_path
    if (tool_name == "navmesh_build_and_path") {
        FVector start, end, bmin, bmax;
        GetVec3(args, "start", start, FVector(-400.0, 0.0, 0.0));
        GetVec3(args, "end", end, FVector(400.0, 0.0, 0.0));
        GetVec3(args, "bounds_min", bmin, FVector(-1500.0, -1500.0, -200.0));
        GetVec3(args, "bounds_max", bmax, FVector(1500.0, 1500.0, 600.0));

        auto* nav = UNavigationSystemV1::GetCurrent(world_);
        if (!nav) return fail("NavigationSystem unavailable");
        FNavMeshConfig cfg;
        cfg.BoundsMin = bmin;
        cfg.BoundsMax = bmax;
        cfg.CellSize = std::max(25.0, GetNum(args, "cell_size", 100.0));
        nav->BuildNavMesh(world_, cfg);

        TArray<FVector> pts;
        bool found = nav->FindPathToLocationSynchronously(world_, start, end, pts);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"navmesh_id\":\"" << nav->NavMeshId.ToString()
           << "\",\"walkable_cells\":" << nav->GetWalkableCellCount()
           << ",\"path_found\":" << (found ? "true" : "false")
           << ",\"waypoints\":[";
        for (int32 i = 0; i < pts.Num(); ++i) {
            if (i > 0) ss << ",";
            ss << "[" << pts[i].X << "," << pts[i].Y << "," << pts[i].Z << "]";
        }
        ss << "]}";
        return ss.str();
    }

    // 24. sequencer_scrub
    if (tool_name == "sequencer_scrub") {
        if (!active_sequence_ || !sequence_player_) return fail("Sequencer unavailable");
        std::string aid_str = GetStr(args, "target_actor_id");
        if (!aid_str.empty()) {
            Uuid7 tid;
            if (!Uuid7::FromString(aid_str, tid)) return fail("Invalid target_actor_id UUIDv7");
            FVector loc;
            FRotator rot;
            if (GetVec3(args, "key_location", loc)) {
                FVioTransformKey k;
                k.time = GetNum(args, "key_time", 0.0);
                k.location = loc;
                GetRot(args, "key_rotation", rot, FRotator::ZeroRotator);
                k.rotation = rot;
                active_sequence_->AddTransformKey(tid, k);
            }
        }
        double scrub_t = GetNum(args, "time", 0.0);
        sequence_player_->SetPlaybackPosition(scrub_t);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"sequence_id\":\"" << active_sequence_->SequenceId.ToString()
           << "\",\"playback_time\":" << sequence_player_->GetPlaybackPosition()
           << ",\"duration\":" << active_sequence_->DurationSeconds << "}";
        return ss.str();
    }

    // 25. vioscript_eval
    if (tool_name == "vioscript_eval") {
        // Evaluates a safe arithmetic/logic expression on VioScriptVM (op: add/sub/mul/div/lt/gt/eq)
        std::string op = LowerStr(GetStr(args, "op", "add"));
        double a = GetNum(args, "a", 0.0);
        double b = GetNum(args, "b", 0.0);
        FVioScriptBytecodeBuilder builder;
        builder.EmitDoubleConst(a).EmitDoubleConst(b);
        if (op == "sub") builder.EmitSub();
        else if (op == "mul") builder.EmitMul();
        else if (op == "div") builder.EmitDiv();
        else if (op == "lt") builder.EmitLess();
        else if (op == "gt") builder.EmitGreater();
        else if (op == "eq") builder.EmitEqual();
        else builder.EmitAdd();
        builder.EmitReturn().EmitEnd();

        UFunction fn;
        fn.Name = FName(TEXT("McpEval"));
        fn.Script = builder.Build();
        FVioScriptValue ret;
        bool ok = VioScriptVM::Get().ExecuteFunction(world_, &fn, &ret);
        if (!ok) return fail(VioScriptVM::Get().GetLastError());

        std::ostringstream ss;
        ss << "{\"ok\":true,\"op\":\"" << EscapeJsonStr(op) << "\",\"result\":";
        if (ret.IsBool()) ss << (ret.AsBool() ? "true" : "false");
        else if (ret.IsNumeric()) ss << ret.AsDouble();
        else ss << "\"" << EscapeJsonStr(ret.AsString().Std()) << "\"";
        ss << "}";
        return ss.str();
    }

    // 26. profiler_get_metrics
    if (tool_name == "profiler_get_metrics") {
        bool ok = false;
        return ReadResourceUri("ooo://metrics/frame", ok);
    }

    // 121. project_preflight (Issue #87: pure static read-only pre-compile compatibility scan)
    if (tool_name == "project_preflight") {
        std::string path = GetStr(args, "uproject_path");
        if (path.empty()) return fail("uproject_path is required");
        std::string engine_root = GetStr(args, "engine_root");
        FProjectPreflightReport pf = PreflightProjectCompatibility(path, engine_root);
        if (!pf.ok) {
            out_is_error = true;
            return FormatProjectPreflightJson(pf);
        }
        return FormatProjectPreflightJson(pf);
    }

    // 27. project_load
    if (tool_name == "project_load") {
        std::string path = GetStr(args, "uproject_path");
        if (path.empty()) return fail("uproject_path is required");
        const bool preflight_only = GetBool(args, "preflight_only", false);
        if (preflight_only) {
            std::string engine_root = GetStr(args, "engine_root");
            FProjectPreflightReport pf = PreflightProjectCompatibility(path, engine_root);
            if (!pf.ok) {
                out_is_error = true;
            }
            return FormatProjectPreflightJson(pf);
        }

        std::string map_path = GetStr(args, "map");
        std::string mod_dir = GetStr(args, "module_dir");
        std::vector<std::string> pargs;
        const TArray<TSharedPtr<FJsonValue>>* arr = nullptr;
        if (args->TryGetArrayField(TEXT("args"), arr) && arr) {
            for (const auto& v : *arr) {
                if (v.IsValid() && v->Type == EJson::String) pargs.push_back(v->AsString().Std());
            }
        }
        std::vector<std::string> selected_mods;
        const TArray<TSharedPtr<FJsonValue>>* sel_arr = nullptr;
        if (args->TryGetArrayField(TEXT("selected_modules"), sel_arr) && sel_arr) {
            for (const auto& v : *sel_arr) {
                if (v.IsValid() && v->Type == EJson::String) {
                    std::string sm = v->AsString().Std();
                    if (!sm.empty()) selected_mods.push_back(std::move(sm));
                }
            }
        }
        bool allow_partial_set = false;
        bool allow_partial_val = false;
        if (args->TryGetBoolField(TEXT("allow_partial_modules"), allow_partial_val)) {
            allow_partial_set = true;
        }

        auto failWithPreflight = [&](const std::string& msg, const FProjectPreflightReport& pf,
                                     const std::string& pf_json, bool compiled_flag) -> std::string {
            out_is_error = true;
            auto writeArr = [](std::ostringstream& s, const std::vector<std::string>& v) {
                s << "[";
                for (size_t i = 0; i < v.size(); ++i) {
                    if (i > 0) s << ",";
                    s << "\"" << EscapeJsonStr(v[i]) << "\"";
                }
                s << "]";
            };
            std::ostringstream ss;
            ss << "{\"ok\":false,\"compiled\":" << (compiled_flag ? "true" : "false")
               << ",\"project_complete\":false,\"partial_load\":false"
               << ",\"error\":\"" << EscapeJsonStr(msg) << "\""
               << ",\"blocked_modules\":";
            writeArr(ss, pf.blocked_modules);
            ss << ",\"buildable_dependency_closure\":";
            writeArr(ss, pf.buildable_dependency_closure);
            ss << ",\"missing_capabilities\":";
            writeArr(ss, pf.missing_capabilities);
            if (!pf_json.empty()) {
                ss << ",\"preflight\":" << pf_json;
            }
            ss << "}";
            return ss.str();
        };

        std::string preflight_json;
        FProjectPreflightReport pf;
        bool ran_preflight = false;
        std::error_code sec;
        fs::path uproj_p = fs::absolute(path, sec).lexically_normal();
        if (!sec && fs::is_regular_file(uproj_p, sec) && fs::is_directory(uproj_p.parent_path() / "Source", sec)) {
            pf = PreflightProjectCompatibility(uproj_p.string());
            if (pf.ok) {
                ran_preflight = true;
                preflight_json = FormatProjectPreflightJson(pf);

                if (selected_mods.empty()) {
                    if (allow_partial_set && allow_partial_val && !pf.project_complete) {
                        return failWithPreflight(
                            "allow_partial_modules=true requires an explicit non-empty selected_modules array from buildable_dependency_closure",
                            pf, preflight_json, false);
                    }
                    if (!pf.project_complete) {
                        // Short-circuit BEFORE compiler dispatch for known unsupported engine capabilities,
                        // missing cross-module dependencies, missing module sources, or any multi-module project.
                        bool has_known_preflight_blocker = (pf.runtime_module_count >= 2);
                        for (const auto& cap : pf.missing_capabilities) {
                            if (cap != "unsupported_header") {
                                has_known_preflight_blocker = true;
                                break;
                            }
                        }
                        if (has_known_preflight_blocker) {
                            std::ostringstream em;
                            em << "Project preflight blocked before compilation (project_complete=false): ";
                            for (size_t i = 0; i < pf.blocked_modules.size(); ++i) {
                                if (i > 0) em << ", ";
                                em << pf.blocked_modules[i];
                            }
                            if (!pf.missing_capabilities.empty()) {
                                em << " [missing capabilities: ";
                                for (size_t i = 0; i < pf.missing_capabilities.size(); ++i) {
                                    if (i > 0) em << ", ";
                                    em << pf.missing_capabilities[i];
                                }
                                em << "]";
                            }
                            return failWithPreflight(em.str(), pf, preflight_json, false);
                        }
                    }
                } else {
                    // Explicit partial-module selection: validate every requested module is in buildable_dependency_closure
                    std::unordered_map<std::string, const FModulePreflightReport*> mod_by_name;
                    for (const auto& m : pf.modules) mod_by_name[m.name] = &m;
                    for (const auto& req : selected_mods) {
                        auto it = mod_by_name.find(req);
                        if (it == mod_by_name.end() || !it->second->is_runtime) {
                            return failWithPreflight(
                                "Selected module '" + req + "' is not a declared runtime module in " + uproj_p.string(),
                                pf, preflight_json, false);
                        }
                        if (!it->second->compatible) {
                            return failWithPreflight(
                                "Selected module '" + req + "' is blocked by preflight (" + it->second->status + ")",
                                pf, preflight_json, false);
                        }
                    }
                    // Expand transitive compatible project dependencies so selected closure is complete
                    std::unordered_set<std::string> closure_set(selected_mods.begin(), selected_mods.end());
                    std::vector<std::string> work = selected_mods;
                    for (size_t wi = 0; wi < work.size(); ++wi) {
                        auto it = mod_by_name.find(work[wi]);
                        if (it == mod_by_name.end()) continue;
                        for (const auto& dep : it->second->project_dependencies) {
                            auto dit = mod_by_name.find(dep);
                            if (dit != mod_by_name.end() && dit->second->is_runtime) {
                                if (!dit->second->compatible) {
                                    return failWithPreflight(
                                        "Selected module closure depends on blocked module '" + dep + "'",
                                        pf, preflight_json, false);
                                }
                                if (closure_set.insert(dep).second) work.push_back(dep);
                            }
                        }
                    }
                    std::vector<std::string> ordered_sel;
                    for (const auto& bm : pf.buildable_dependency_closure) {
                        if (closure_set.count(bm)) ordered_sel.push_back(bm);
                    }
                    selected_mods = std::move(ordered_sel);
                    const bool is_partial =
                        (static_cast<int>(selected_mods.size()) < pf.runtime_module_count) || !pf.project_complete;
                    if (is_partial && allow_partial_set && !allow_partial_val) {
                        return failWithPreflight(
                            "Partial module selection rejected because allow_partial_modules is explicitly false",
                            pf, preflight_json, false);
                    }
                }
            }
        } else if (allow_partial_set && allow_partial_val && selected_mods.empty()) {
            return fail("allow_partial_modules=true requires an explicit non-empty selected_modules array");
        } else if (!selected_mods.empty() && allow_partial_set && !allow_partial_val &&
                   !sec && fs::is_regular_file(uproj_p, sec)) {
            FString uproj_txt;
            TSharedPtr<FJsonObject> uproj_root;
            if (FFileHelper::LoadFileToString(uproj_txt, uproj_p.string().c_str()) &&
                FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(uproj_txt), uproj_root) && uproj_root) {
                const auto& mods = uproj_root->GetArrayField(TEXT("Modules"));
                std::unordered_set<std::string> sel_set(selected_mods.begin(), selected_mods.end());
                int rt_count = 0;
                int matched_rt = 0;
                for (int32 i = 0; i < mods.Num(); ++i) {
                    if (!mods[i] || mods[i]->Type != EJson::Object) continue;
                    auto mo = mods[i]->AsObject();
                    const std::string mn = mo->GetStringField(TEXT("Name")).Std();
                    const std::string mt = mo->GetStringField(TEXT("Type")).Std();
                    const bool is_rt = mt.empty() || mt == "Runtime" || mt == "RuntimeNoCommandlet" ||
                                       mt == "RuntimeAndProgram" || mt == "ClientOnly" ||
                                       mt == "ClientOnlyNoCommandlet" || mt == "ServerOnly";
                    if (!mn.empty() && is_rt) {
                        ++rt_count;
                        if (sel_set.count(mn)) ++matched_rt;
                    }
                }
                if (matched_rt < rt_count) {
                    return fail("Partial module selection rejected because allow_partial_modules is explicitly false");
                }
            }
        }

        std::string info, err;
        if (!LoadProjectIntoSession(path, pargs, info, err, map_path, mod_dir, selected_mods, preflight_json)) {
            if (ran_preflight) {
                return failWithPreflight(err, pf, preflight_json, true);
            }
            return fail(err);
        }
        return info;
    }

    // 28. world_load_level
    if (tool_name == "world_load_level") {
        std::string path = GetStr(args, "path");
        if (path.empty()) return fail("path is required");
        UMapLoadResult lr = LoadLevelIntoWorld(world_, path);
        if (!lr.ok) return fail(lr.error);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"actors_spawned\":" << lr.actors_spawned
           << ",\"components_created\":" << lr.components_created
           << ",\"meshes_bound\":" << lr.meshes_bound
           << ",\"lights_spawned\":" << lr.lights_spawned
           << ",\"external_actors_found\":" << lr.external_actors_found
           << ",\"external_actors_spawned\":" << lr.external_actors_spawned
           << ",\"streamed_cells_registered\":" << lr.streamed_cells_registered
           << ",\"has_player_start\":" << (lr.has_player_start ? "true" : "false") << "}";
        return ss.str();
    }

    // 28b. world_update_streaming
    if (tool_name == "world_update_streaming") {
        if (!world_->WorldStreamer) {
            world_->WorldStreamer = NewObject<UVioWorldStreamer>(world_);
        }
        FVector viewer = FVector::ZeroVector;
        if (world_->FirstPlayerController && world_->FirstPlayerController->GetViewTarget()) {
            viewer = world_->FirstPlayerController->GetViewTarget()->GetActorLocation();
        }
        GetVec3(args, "viewer_location", viewer);
        double load_r = GetNum(args, "load_radius_cm", -1.0);
        double unload_r = GetNum(args, "unload_radius_cm", -1.0);
        if (load_r > 0.0) world_->WorldStreamer->LoadRadiusCm = load_r;
        if (unload_r > 0.0) world_->WorldStreamer->UnloadRadiusCm = unload_r;

        FVioStreamingResult sr = world_->WorldStreamer->UpdateStreaming(viewer);
        if (world_->DataLayerManager) {
            world_->DataLayerManager->UpdateHLOD(viewer);
        }
        int visible_actors = 0, hidden_actors = 0;
        for (AActor* a : world_->Actors) {
            if (!IsValid(a)) continue;
            if (a->IsHidden()) hidden_actors++;
            else visible_actors++;
        }
        std::ostringstream ss;
        ss << "{\"ok\":true"
           << ",\"viewer_location\":[" << viewer.X << "," << viewer.Y << "," << viewer.Z << "]"
           << ",\"loaded_cells\":" << sr.total_loaded
           << ",\"newly_loaded\":" << sr.newly_loaded.size()
           << ",\"newly_unloaded\":" << sr.newly_unloaded.size()
           << ",\"visible_actors\":" << visible_actors
           << ",\"hidden_actors\":" << hidden_actors
           << ",\"streaming_state\":" << world_->WorldStreamer->DumpStreamingJson() << "}";
        return ss.str();
    }

    // 29. input_inject
    if (tool_name == "input_inject") {
        APlayerController* pc = world_->GetFirstPlayerController();
        if (!pc) return fail("No active FirstPlayerController");
        std::string key_down = GetStr(args, "key_down");
        std::string key_up = GetStr(args, "key_up");
        std::string key_tap = GetStr(args, "key_tap");
        if (!key_down.empty()) {
            FKey k = ParseKeyName(key_down);
            if (!k.IsValid()) return fail("Unknown key: " + key_down);
            pc->OnKeyDown(k);
        }
        if (!key_up.empty()) {
            FKey k = ParseKeyName(key_up);
            if (!k.IsValid()) return fail("Unknown key: " + key_up);
            pc->OnKeyUp(k);
        }
        if (!key_tap.empty()) {
            FKey k = ParseKeyName(key_tap);
            if (!k.IsValid()) return fail("Unknown key: " + key_tap);
            pc->OnKeyDown(k);
        }
        const TArray<TSharedPtr<FJsonValue>>* md = nullptr;
        if (args->TryGetArrayField(TEXT("mouse_delta"), md) && md && md->Num() >= 2) {
            pc->MouseDeltaX += static_cast<float>((*md)[0]->AsNumber());
            pc->MouseDeltaY += static_cast<float>((*md)[1]->AsNumber());
        }
        const TArray<TSharedPtr<FJsonValue>>* mp = nullptr;
        if (args->TryGetArrayField(TEXT("mouse_pos"), mp) && mp && mp->Num() >= 2) {
            pc->MouseX = static_cast<float>((*mp)[0]->AsNumber());
            pc->MouseY = static_cast<float>((*mp)[1]->AsNumber());
        }
        int steps = std::clamp(static_cast<int>(GetNum(args, "steps", 1.0)), 0, 120);
        double dt = std::clamp(GetNum(args, "dt", 1.0 / 30.0), 1e-4, 0.1);
        for (int i = 0; i < steps; ++i) {
            world_->Tick(static_cast<float>(dt));
            if (i == 0 && !key_tap.empty()) {
                pc->OnKeyUp(ParseKeyName(key_tap));
            }
            pc->EndFrameInput();
        }
        return "{\"ok\":true,\"steps_ticked\":" + std::to_string(steps) +
               ",\"world_time\":" + std::to_string(world_->GetTimeSeconds()) + "}";
    }

    // 30. console_set_cvar
    if (tool_name == "console_set_cvar") {
        std::string name = GetStr(args, "name");
        if (name.empty()) return fail("cvar name is required");
        IConsoleVariable* cv = IConsoleManager::Get().FindConsoleVariable(name.c_str());
        if (!cv) return fail("Failed to resolve cvar");
        if (args->HasField(TEXT("int_val"))) {
            cv->Set(static_cast<int32>(GetNum(args, "int_val", 0.0)), ECVF_SetByCode);
        } else if (args->HasField(TEXT("float_val"))) {
            cv->Set(static_cast<float>(GetNum(args, "float_val", 0.0)), ECVF_SetByCode);
        } else if (args->HasField(TEXT("str_val"))) {
            cv->Set(GetStr(args, "str_val").c_str(), ECVF_SetByCode);
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"name\":\"" << EscapeJsonStr(name)
           << "\",\"int_val\":" << cv->GetInt()
           << ",\"float_val\":" << cv->GetFloat()
           << ",\"str_val\":\"" << EscapeJsonStr(cv->GetString().Std()) << "\"}";
        return ss.str();
    }

    // 31. audio_play_dsp
    if (tool_name == "audio_play_dsp") {
        std::string wf_str = LowerStr(GetStr(args, "waveform", "sine"));
        AudioOscillatorWaveform wf = AudioOscillatorWaveform::Sine;
        if (wf_str == "square") wf = AudioOscillatorWaveform::Square;
        else if (wf_str == "saw") wf = AudioOscillatorWaveform::Saw;
        else if (wf_str == "triangle") wf = AudioOscillatorWaveform::Triangle;
        float freq = static_cast<float>(std::clamp(GetNum(args, "freq_hz", 440.0), 20.0, 16000.0));
        float cutoff = static_cast<float>(std::clamp(GetNum(args, "cutoff_hz", 2400.0), 40.0, 20000.0));
        float gain = static_cast<float>(std::clamp(GetNum(args, "gain", 0.5), 0.0, 2.0));
        float dur_s = static_cast<float>(std::clamp(GetNum(args, "duration_s", 0.25), 0.02, 5.0));
        FVector loc;
        GetVec3(args, "location", loc, FVector::ZeroVector);

        AudioDSPGraph graph;
        Uuid7 osc = graph.AddOscillator(wf, freq, 0.8f);
        Uuid7 filt = graph.AddBiquad(AudioBiquadMode::LowPass, cutoff, 0.707f);
        Uuid7 gn = graph.AddGain(gain);
        graph.Connect(osc, filt);
        graph.Connect(filt, gn);
        graph.SetOutputNode(gn);

        int frames = static_cast<int>(dur_s * static_cast<float>(AudioEngine::kSampleRate));
        auto* sw = NewObject<USoundWave>(world_, TEXT("McpDspWave"));
        sw->SampleRate = AudioEngine::kSampleRate;
        sw->NumChannels = 1;
        sw->Duration = dur_s;
        sw->PcmData->resize(static_cast<size_t>(frames));
        graph.ProcessMono(sw->PcmData->data(), frames, AudioEngine::kSampleRate);

        double sum_sq = 0.0;
        for (float s : *sw->PcmData) sum_sq += static_cast<double>(s) * static_cast<double>(s);
        double rms = std::sqrt(sum_sq / std::max<size_t>(1, sw->PcmData->size()));

        Uuid7 vid = AudioEngine::Get().PlaySound(sw, loc, 1.0f, 1.0f, 3000.0f, false, true);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"voice_id\":\"" << vid.ToString()
           << "\",\"graph_id\":\"" << graph.GetGraphId().ToString()
           << "\",\"frames\":" << frames << ",\"rms\":" << rms
           << ",\"active_voices\":" << AudioEngine::Get().ActiveVoiceCount() << "}";
        return ss.str();
    }

    // 32. particles_spawn_emitter
    if (tool_name == "particles_spawn_emitter") {
        AActor* a = world_->SpawnActor<AActor>();
        auto* sys = NewObject<UVioParticleSystem>(a, TEXT("McpParticleSys"));
        auto* em = NewObject<UVioParticleEmitter>(sys, TEXT("McpEmitter"));
        em->SpawnRate = static_cast<float>(std::clamp(GetNum(args, "spawn_rate", 40.0), 1.0, 2000.0));
        em->MaxParticles = std::clamp(static_cast<int32>(GetNum(args, "max_particles", 256.0)), 8, 8192);
        em->MinLifetime = static_cast<float>(GetNum(args, "lifetime_min", 0.5));
        em->MaxLifetime = static_cast<float>(GetNum(args, "lifetime_max", 2.0));
        em->CurlTurbulenceStrength = static_cast<float>(GetNum(args, "curl_strength", 40.0));
        GetVec3(args, "gravity", em->Gravity, FVector(0.0, 0.0, -250.0));
        GetColor4(args, "color", em->StartColor, FLinearColor(1.0f, 0.65f, 0.2f, 1.0f));
        em->EndColor = FLinearColor(em->StartColor.R, em->StartColor.G, em->StartColor.B, 0.0f);
        sys->AddEmitter(em);

        auto* pc = NewObject<UVioParticleComponent>(a, TEXT("McpParticles"));
        pc->SetAsset(sys);
        pc->Activate(true);
        pc->RegisterComponent();
        a->RootComponent = pc;
        FVector loc;
        GetVec3(args, "location", loc, FVector(0.0, 0.0, 120.0));
        a->SetActorLocation(loc);
        pc->TickParticles(0.1f);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"actor_id\":\"" << a->ObjectId.ToString()
           << "\",\"emitter_id\":\"" << em->EmitterId.ToString()
           << "\",\"active_particles\":" << pc->GetActiveParticleCount() << "}";
        return ss.str();
    }

    // 33. physics_create_cloth
    if (tool_name == "physics_create_cloth") {
        int nx = std::clamp(static_cast<int>(GetNum(args, "nx", 8.0)), 2, 32);
        int ny = std::clamp(static_cast<int>(GetNum(args, "ny", 8.0)), 2, 32);
        double spacing = std::max(5.0, GetNum(args, "spacing_cm", 20.0));
        FVector origin, wind;
        GetVec3(args, "origin", origin, FVector(0.0, 0.0, 260.0));
        GetVec3(args, "wind", wind, FVector(120.0, 0.0, 0.0));
        FVioClothSim cloth;
        cloth.CreateGrid(nx, ny, spacing, origin, GetBool(args, "pin_top_row", true));
        cloth.SetWind(wind);
        cloth.Step(0.016, &world_->Collision, 2);
        Uuid7 cid = cloth.cloth_id;
        size_t pcnt = cloth.ParticleCount();
        cloth_sims_[cid] = std::move(cloth);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"cloth_id\":\"" << cid.ToString()
           << "\",\"particles\":" << pcnt << ",\"nx\":" << nx << ",\"ny\":" << ny << "}";
        return ss.str();
    }

    // 34. physics_fracture_box
    if (tool_name == "physics_fracture_box") {
        FVector he, origin;
        GetVec3(args, "half_extents", he, FVector(60.0, 60.0, 60.0));
        GetVec3(args, "origin", origin, FVector(0.0, 0.0, 120.0));
        int cells = std::clamp(static_cast<int>(GetNum(args, "num_cells", 8.0)), 2, 32);
        uint32_t seed = static_cast<uint32_t>(GetNum(args, "seed", 1337.0));
        bool spawn = GetBool(args, "spawn_actors", false);

        auto chunks = VioFractureBox(he, cells, seed);
        double total_vol = 0.0;
        std::vector<Uuid7> spawned_ids;
        std::ostringstream ss;
        ss << "{\"ok\":true,\"chunk_count\":" << chunks.size() << ",\"chunk_ids\":[";
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << chunks[i].chunk_id.ToString() << "\"";
            total_vol += chunks[i].volume;
            if (spawn && !chunks[i].vertices.empty() && chunks[i].indices.size() >= 3) {
                AActor* a = world_->SpawnActor<AActor>();
                auto* sm = NewObject<UStaticMesh>(a, TEXT("FractureChunk"));
                auto* rd = sm->GetRenderData();
                rd->LODResources.SetNum(1);
                auto& lod = rd->LODResources[0];
                for (const auto& v : chunks[i].vertices) {
                    lod.Positions.Add(FVector3f(static_cast<float>(v.X), static_cast<float>(v.Y), static_cast<float>(v.Z)));
                    lod.Normals.Add(FVector3f(0, 0, 1));
                    lod.UVs.Add(FVector2f(0, 0));
                    rd->Bounds += v;
                }
                for (uint32_t idx : chunks[i].indices) lod.Indices.Add(idx);
                lod.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, static_cast<uint32>(lod.Positions.Num()));
                lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
                lod.CachedIndexCount = static_cast<uint32>(lod.Indices.Num());
                auto* smc = NewObject<UStaticMeshComponent>(a, TEXT("ChunkMesh"));
                smc->SetStaticMesh(sm);
                smc->RegisterComponent();
                a->RootComponent = smc;
                a->SetActorLocation(origin);
                spawned_ids.push_back(a->ObjectId);
            }
        }
        ss << "],\"total_volume\":" << total_vol << ",\"spawned_actor_ids\":[";
        for (size_t i = 0; i < spawned_ids.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << spawned_ids[i].ToString() << "\"";
        }
        ss << "]}";
        return ss.str();
    }

    // 35. pcg_execute_graph
    if (tool_name == "pcg_execute_graph") {
        FVector bmin, bmax;
        GetVec3(args, "bounds_min", bmin, FVector(-600.0, -600.0, -50.0));
        GetVec3(args, "bounds_max", bmax, FVector( 600.0,  600.0, 500.0));
        double spacing = std::max(40.0, GetNum(args, "grid_spacing_cm", 200.0));
        double min_dist = std::max(0.0, GetNum(args, "self_prune_cm", 120.0));
        float min_density = static_cast<float>(GetNum(args, "min_density", 0.25));
        uint32_t seed = static_cast<uint32_t>(GetNum(args, "seed", 1337.0));
        bool spawn_ism = GetBool(args, "spawn_ism", true);
        std::string shape = GetStr(args, "shape", "box");
        double size_cm = std::max(10.0, GetNum(args, "size_cm", 40.0));

        auto* graph = NewObject<UVioPCGGraph>(world_);
        FVioPCGNode sampler;
        sampler.Type = EVioPCGNodeType::SurfaceSampler;
        sampler.BoundsMin = bmin;
        sampler.BoundsMax = bmax;
        sampler.GridSpacingCm = spacing;
        sampler.JitterRatio = 0.25f;
        sampler.Seed = seed;
        Uuid7 n_samp = graph->AddNode(sampler);

        FVioPCGNode noise;
        noise.Type = EVioPCGNodeType::DensityNoise;
        noise.NoiseScale = 0.004;
        noise.Octaves = 2;
        noise.Seed = seed + 17u;
        Uuid7 n_noise = graph->AddNode(noise);

        FVioPCGNode filter;
        filter.Type = EVioPCGNodeType::DensityFilter;
        filter.MinDensity = min_density;
        filter.MaxDensity = 1.0f;
        Uuid7 n_filt = graph->AddNode(filter);

        FVioPCGNode prune;
        prune.Type = EVioPCGNodeType::SelfPruning;
        prune.MinDistanceCm = min_dist;
        Uuid7 n_prune = graph->AddNode(prune);

        graph->Connect(n_samp, n_noise);
        graph->Connect(n_noise, n_filt);
        graph->Connect(n_filt, n_prune);

        if (spawn_ism) {
            FVioPCGNode spawner;
            spawner.Type = EVioPCGNodeType::StaticMeshSpawner;
            spawner.Mesh = CreatePrimitiveMesh(shape, size_cm);
            Uuid7 n_spawn = graph->AddNode(spawner);
            graph->Connect(n_prune, n_spawn);
        }

        std::vector<FVioPCGPoint> pts;
        std::vector<UInstancedStaticMeshComponent*> isms;
        bool ok = graph->Execute(world_, pts, &isms);
        std::ostringstream ss;
        ss << "{\"ok\":" << (ok ? "true" : "false")
           << ",\"graph_id\":\"" << graph->ObjectId.ToString() << "\""
           << ",\"point_count\":" << pts.size()
           << ",\"spawned_ism_count\":" << isms.size() << "}";
        return ss.str();
    }

    // 36. ai_run_eqs
    if (tool_name == "ai_run_eqs") {
        FEQSQuerySpec spec;
        std::string gen = LowerStr(GetStr(args, "generator", "donut"));
        if (gen == "grid") spec.generator = EEQSGeneratorType::Grid;
        else if (gen == "ring") spec.generator = EEQSGeneratorType::Ring;
        else if (gen == "navmesh") spec.generator = EEQSGeneratorType::NavMeshPoints;
        else spec.generator = EEQSGeneratorType::Donut;

        GetVec3(args, "origin", spec.origin, FVector::ZeroVector);
        GetVec3(args, "target_pos", spec.target_pos, FVector(400.0, 0.0, 50.0));
        spec.radius_cm = std::max(50.0, GetNum(args, "radius_cm", 500.0));
        spec.inner_radius_cm = std::max(10.0, GetNum(args, "inner_radius_cm", 120.0));
        spec.spacing_cm = std::max(25.0, GetNum(args, "spacing_cm", 120.0));

        FEQSTestSpec dist_t;
        dist_t.type = EEQSTestType::Distance;
        dist_t.invert_score = GetBool(args, "prefer_closer", true);
        dist_t.weight = 1.0f;
        spec.tests.push_back(dist_t);

        if (GetBool(args, "test_visibility", true)) {
            FEQSTestSpec vis_t;
            vis_t.type = EEQSTestType::VisibilityTrace;
            vis_t.require_visible = GetBool(args, "require_visible", false);
            vis_t.weight = 1.5f;
            spec.tests.push_back(vis_t);
        }

        std::vector<FEQSCandidate> ranked;
        UNavigationSystemV1* nav = world_->GetSubsystem<UNavigationSystemV1>();
        UVioEQS::RunQuery(world_, nav, spec, ranked);

        std::ostringstream ss;
        ss << "{\"ok\":true,\"query_id\":\"" << spec.query_id.ToString()
           << "\",\"candidate_count\":" << ranked.size() << ",\"top_candidates\":[";
        size_t lim = std::min<size_t>(5, ranked.size());
        for (size_t i = 0; i < lim; ++i) {
            if (i > 0) ss << ",";
            ss << "{\"location\":[" << ranked[i].Location.X << "," << ranked[i].Location.Y << "," << ranked[i].Location.Z
               << "],\"score\":" << ranked[i].Score << "}";
        }
        ss << "]}";
        return ss.str();
    }

    // 37. ai_statetree_create_and_tick
    if (tool_name == "ai_statetree_create_and_tick") {
        auto* st = NewObject<UVioStateTree>(world_);
        Uuid7 root_id = Uuid7::New();
        Uuid7 patrol_id = Uuid7::New();
        Uuid7 alert_id = Uuid7::New();
        Uuid7 evt_tag = Uuid7::New();
        Uuid7 key_ticks = Uuid7::New();

        FVioStateTreeState root;
        root.StateId = root_id;
        root.OnTick = [&](FVioStateTreeContext& ctx) {
            ctx.SetInt(key_ticks, ctx.GetInt(key_ticks, 0) + 1);
            return EVioStateTreeStatus::Running;
        };
        st->AddState(root);

        FVioStateTreeState patrol;
        patrol.StateId = patrol_id;
        patrol.ParentStateId = root_id;
        FVioStateTreeTransition tr;
        tr.TargetStateId = alert_id;
        tr.Trigger = EVioTransitionTrigger::OnEvent;
        tr.EventTagId = evt_tag;
        patrol.Transitions.push_back(tr);
        st->AddState(patrol);

        FVioStateTreeState alert;
        alert.StateId = alert_id;
        alert.ParentStateId = root_id;
        st->AddState(alert);

        FVioStateTreeContext ctx;
        ctx.World = world_;
        st->Start(ctx, patrol_id);
        int ticks = std::clamp(static_cast<int>(GetNum(args, "ticks", 3.0)), 1, 100);
        bool send_evt = GetBool(args, "trigger_alert_event", true);
        for (int i = 0; i < ticks; ++i) {
            if (send_evt && i == ticks / 2) st->SendEvent(ctx, evt_tag);
            st->Tick(ctx, 0.016f);
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"tree_id\":\"" << st->TreeId.ToString()
           << "\",\"active_leaf_state_id\":\"" << st->GetActiveLeafStateId().ToString()
           << "\",\"transitioned_to_alert\":" << (st->GetActiveLeafStateId() == alert_id ? "true" : "false")
           << ",\"root_ticks\":" << ctx.GetInt(key_ticks, 0) << "}";
        return ss.str();
    }

    // 38. ai_perception_update
    if (tool_name == "ai_perception_update") {
        auto& psys = world_->GetAIPerception();
        FVector listener_pos, source_pos;
        GetVec3(args, "listener_pos", listener_pos, FVector(0.0, 0.0, 80.0));
        GetVec3(args, "source_pos", source_pos, FVector(400.0, 0.0, 80.0));
        float loudness = static_cast<float>(GetNum(args, "noise_loudness", 1.0));
        float noise_range = static_cast<float>(GetNum(args, "noise_range_cm", 1200.0));

        AActor* listener_actor = world_->SpawnActor<AActor>();
        auto* lroot = NewObject<USceneComponent>(listener_actor);
        lroot->RegisterComponent();
        listener_actor->SetRootComponent(lroot);
        listener_actor->SetActorLocation(listener_pos);
        auto* perc = NewObject<UVioAIPerceptionComponent>(listener_actor);
        perc->OwnerPrivate = listener_actor;
        perc->RegisterComponent();
        psys.RegisterListener(perc);

        AActor* src_actor = world_->SpawnActor<AActor>();
        auto* sroot = NewObject<USceneComponent>(src_actor);
        sroot->RegisterComponent();
        src_actor->SetRootComponent(sroot);
        src_actor->SetActorLocation(source_pos);
        psys.RegisterStimulusSource(src_actor);

        if (loudness > 0.0f) {
            psys.ReportNoiseEvent(source_pos, loudness, noise_range, src_actor->ObjectId);
        }
        psys.Tick(world_, 0.016f);
        auto seen = perc->GetPerceivedActors(EVioSenseType::Sight);
        auto heard = perc->GetPerceivedActors(EVioSenseType::Hearing);

        std::ostringstream ss;
        ss << "{\"ok\":true,\"listener_actor_id\":\"" << listener_actor->ObjectId.ToString()
           << "\",\"source_actor_id\":\"" << src_actor->ObjectId.ToString()
           << "\",\"sight_count\":" << seen.size()
           << ",\"hearing_count\":" << heard.size() << "}";
        return ss.str();
    }

    // 39. ai_smart_object_manage
    if (tool_name == "ai_smart_object_manage") {
        auto* sos = world_->GetSubsystem<UVioSmartObjectSubsystem>();
        FVector loc;
        GetVec3(args, "location", loc, FVector(100.0, 100.0, 0.0));
        std::string tag_str = GetStr(args, "tag", "Activity.Rest");
        FGameplayTagContainer tags;
        tags.AddTag(FGameplayTag::RequestTag(FString(tag_str)));
        TArray<FTransform> slots;
        slots.Add(FTransform::Identity);
        Uuid7 obj_id = sos->RegisterSmartObject(FTransform(FQuat::Identity, loc, FVector::OneVector), slots, tags);
        std::vector<FVioSmartObjectSlot> found;
        sos->FindSlots(loc, 500.0, tags, true, found);
        bool claimed = false;
        Uuid7 claim_id;
        if (!found.empty() && GetBool(args, "claim_first", true)) {
            auto handle = sos->ClaimSlot(found[0].SlotId, Uuid7::New());
            claimed = handle.IsValid();
            claim_id = handle.HandleId;
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"smart_object_id\":\"" << obj_id.ToString()
           << "\",\"found_slots\":" << found.size()
           << ",\"claimed\":" << (claimed ? "true" : "false")
           << ",\"claim_handle_id\":\"" << claim_id.ToString() << "\"}";
        return ss.str();
    }

    // 40. mass_ecs_spawn_and_tick
    if (tool_name == "mass_ecs_spawn_and_tick") {
        size_t count = static_cast<size_t>(std::clamp(static_cast<int>(GetNum(args, "count", 1000.0)), 1, 50000));
        int steps = std::clamp(static_cast<int>(GetNum(args, "steps", 3.0)), 1, 60);
        float dt = static_cast<float>(std::clamp(GetNum(args, "dt", 0.016), 0.001, 0.1));
        uint32_t mask = FMassArchetypeMask::Transform | FMassArchetypeMask::Velocity | FMassArchetypeMask::Avoidance;

        if (mass_ecs_.GetEntityCount() == 0) {
            mass_ecs_.AddDefaultMovementProcessor();
        }
        std::vector<Uuid7> ids;
        mass_ecs_.SpawnEntities(count, mask, &ids);
        for (size_t i = 0; i < ids.size(); ++i) {
            double ang = static_cast<double>(i) * 0.13;
            double r = 50.0 + static_cast<double>(i % 200) * 15.0;
            mass_ecs_.SetEntityTransform(ids[i], FVector(std::cos(ang) * r, std::sin(ang) * r, 0.0));
            mass_ecs_.SetEntityVelocity(ids[i], FVector(-std::sin(ang) * 120.0, std::cos(ang) * 120.0, 0.0));
        }
        double t0 = FPlatformTime::Seconds();
        for (int s = 0; s < steps; ++s) mass_ecs_.Tick(dt);
        double elapsed_ms = (FPlatformTime::Seconds() - t0) * 1000.0;

        std::ostringstream ss;
        ss << "{\"ok\":true,\"spawned\":" << ids.size()
           << ",\"total_entities\":" << mass_ecs_.GetEntityCount()
           << ",\"steps\":" << steps
           << ",\"total_tick_ms\":" << elapsed_ms << "}";
        return ss.str();
    }

    // 41. spline_create
    if (tool_name == "spline_create") {
        AActor* a = world_->SpawnActor<AActor>();
        auto* sp = NewObject<USplineComponent>(a, TEXT("SplineComp"));
        sp->RegisterComponent();
        a->SetRootComponent(sp);

        TArray<FVector> pts;
        pts.Add(FVector(-300.0, 0.0, 40.0));
        pts.Add(FVector(0.0, 180.0, 90.0));
        pts.Add(FVector(300.0, 0.0, 40.0));
        if (auto pv = FindJsonField(args, "points"); pv.IsValid() && pv->Type == EJson::Array) {
            const auto& arr = pv->AsArray();
            if (arr.Num() >= 2) {
                pts.Empty();
                for (int32 i = 0; i < arr.Num(); ++i) {
                    if (arr[i].IsValid() && arr[i]->Type == EJson::Array) {
                        const auto& v = arr[i]->AsArray();
                        if (v.Num() >= 3) pts.Add(FVector(v[0]->AsNumber(), v[1]->AsNumber(), v[2]->AsNumber()));
                    }
                }
            }
        }
        sp->SetClosedLoop(GetBool(args, "closed_loop", false));
        sp->SetSplinePoints(pts, true);

        bool build_mesh = GetBool(args, "build_spline_mesh", true);
        Uuid7 mesh_comp_id;
        if (build_mesh && pts.Num() >= 2) {
            auto* smc = NewObject<USplineMeshComponent>(a, TEXT("SplineMeshComp"));
            smc->SetupAttachment(sp);
            smc->SetStaticMesh(CreatePrimitiveMesh("box", GetNum(args, "mesh_width_cm", 40.0)));
            FVector s_pos = sp->GetLocationAtDistanceAlongSpline(0.0f, false);
            FVector s_tan = sp->GetTangentAtDistanceAlongSpline(0.0f, false) * static_cast<double>(sp->GetSplineLength());
            FVector e_pos = sp->GetLocationAtDistanceAlongSpline(sp->GetSplineLength(), false);
            FVector e_tan = sp->GetTangentAtDistanceAlongSpline(sp->GetSplineLength(), false) * static_cast<double>(sp->GetSplineLength());
            smc->SetStartAndEnd(s_pos, s_tan, e_pos, e_tan);
            smc->RebuildSplineMesh(true);
            smc->RegisterComponent();
            mesh_comp_id = smc->ObjectId;
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"actor_id\":\"" << a->ObjectId.ToString()
           << "\",\"spline_id\":\"" << sp->SplineId.ToString()
           << "\",\"spline_length_cm\":" << sp->GetSplineLength()
           << ",\"point_count\":" << sp->GetNumberOfSplinePoints()
           << ",\"spline_mesh_component_id\":\"" << mesh_comp_id.ToString() << "\"}";
        return ss.str();
    }

    // 42. postprocess_configure
    if (tool_name == "postprocess_configure") {
        auto* ppv = world_->SpawnActor<APostProcessVolume>();
        ppv->bUnbound = GetBool(args, "unbound", true);
        ppv->Priority = static_cast<float>(GetNum(args, "priority", 1.0));
        ppv->Settings.DepthOfFieldFocalDistance = static_cast<float>(GetNum(args, "dof_focal_distance_cm", 0.0));
        ppv->Settings.DepthOfFieldFocalRegion = static_cast<float>(GetNum(args, "dof_focal_region_cm", 300.0));
        ppv->Settings.DepthOfFieldStrength = static_cast<float>(GetNum(args, "dof_strength", 0.0));
        ppv->Settings.MotionBlurAmount = static_cast<float>(GetNum(args, "motion_blur", 0.0));
        ppv->Settings.ChromaticAberrationIntensity = static_cast<float>(GetNum(args, "chromatic_aberration", 0.0));
        ppv->Settings.ColorSaturation = static_cast<float>(GetNum(args, "saturation", 1.0));
        ppv->Settings.ColorContrast = static_cast<float>(GetNum(args, "contrast", 1.0));
        ppv->Settings.FilmGrainIntensity = static_cast<float>(GetNum(args, "film_grain", 0.0));
        ppv->Settings.SubsurfaceScatteringStrength = static_cast<float>(GetNum(args, "sss_strength", 0.0));

        Uuid7 fog_id;
        if (GetBool(args, "spawn_height_fog", false)) {
            AActor* fa = world_->SpawnActor<AActor>();
            auto* fog = NewObject<UExponentialHeightFogComponent>(fa, TEXT("HeightFog"));
            fog->SetFogDensity(static_cast<float>(GetNum(args, "fog_density", 0.02)));
            fog->SetFogHeightFalloff(static_cast<float>(GetNum(args, "fog_height_falloff", 0.2)));
            fog->SetFogMaxOpacity(static_cast<float>(GetNum(args, "fog_max_opacity", 0.35)));
            fog->RegisterComponent();
            fa->SetRootComponent(fog);
            fog_id = fa->ObjectId;
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"volume_actor_id\":\"" << ppv->ObjectId.ToString()
           << "\",\"fog_actor_id\":\"" << fog_id.ToString() << "\"}";
        return ss.str();
    }

    // 43. light_spawn_rect
    if (tool_name == "light_spawn_rect") {
        FVector loc, rot_v;
        GetVec3(args, "location", loc, FVector(0.0, -250.0, 220.0));
        GetVec3(args, "rotation", rot_v, FVector(-20.0, 90.0, 0.0));
        FLinearColor col;
        GetColor4(args, "color", col, FLinearColor(1.0f, 0.92f, 0.80f, 1.0f));
        AActor* a = world_->SpawnActor<AActor>();
        auto* rl = NewObject<URectLightComponent>(a, TEXT("RectLight"));
        rl->SetIntensity(static_cast<float>(GetNum(args, "intensity", 8000.0)));
        rl->SetLightColor(col);
        rl->SetSourceWidth(static_cast<float>(GetNum(args, "width_cm", 180.0)));
        rl->SetSourceHeight(static_cast<float>(GetNum(args, "height_cm", 90.0)));
        rl->SetAttenuationRadius(static_cast<float>(GetNum(args, "radius_cm", 2000.0)));
        rl->RegisterComponent();
        a->SetRootComponent(rl);
        a->SetActorLocationAndRotation(loc, FRotator(rot_v.X, rot_v.Y, rot_v.Z));

        std::ostringstream ss;
        ss << "{\"ok\":true,\"actor_id\":\"" << a->ObjectId.ToString() << "\"}";
        return ss.str();
    }

    // 44. camera_shake
    if (tool_name == "camera_shake") {
        auto* shake = NewObject<UCameraShakeBase>(world_);
        shake->Duration = static_cast<float>(GetNum(args, "duration_s", 0.8));
        shake->Scale = static_cast<float>(GetNum(args, "scale", 1.0));
        shake->LocOsc[2] = {static_cast<float>(GetNum(args, "amplitude_cm", 12.0)), 14.0f, 0.0f};
        shake->RotOsc[0] = {static_cast<float>(GetNum(args, "rot_amplitude_deg", 1.5)), 11.0f, 0.3f};
        auto& mods = world_->GetCameraModifiers();
        Uuid7 sid = mods.StartCameraShake(shake, shake->Scale);
        float trauma = static_cast<float>(GetNum(args, "trauma", 0.0));
        if (trauma > 0.0f) mods.AddTrauma(trauma);
        mods.Tick(0.05f);
        auto res = mods.Evaluate();
        float requested_fov = 78.0f;
        if (AActor* cam_actor = main_camera_
                ? static_cast<AActor*>(main_camera_)
                : (world_->FirstPlayerController ? world_->FirstPlayerController->GetViewTarget() : nullptr)) {
            if (auto* ca = Cast<ACameraActor>(cam_actor); ca && ca->GetCameraComponent()) {
                requested_fov = ca->GetCameraComponent()->FieldOfView;
            }
        }
        const float effective_fov = ClampSafeHorizontalFovDeg(requested_fov + res.FovOffset);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"shake_id\":\"" << sid.ToString()
           << "\",\"offset\":[" << res.LocationOffset.X << "," << res.LocationOffset.Y << "," << res.LocationOffset.Z
           << "],\"requested_fov\":" << requested_fov
           << ",\"effective_fov\":" << effective_fov << "}";
        return ss.str();
    }

    // 45. anim_motion_match_and_ragdoll
    if (tool_name == "anim_motion_match_and_ragdoll") {
        // Build a lightweight 3-bone reference skeleton + 2 walk/run clips and run Motion Matching
        FReferenceSkeleton ref;
        ref.RefBoneInfo.Add({FName(TEXT("Root")), INDEX_NONE});
        ref.RefBonePose.Add(FTransform::Identity);
        ref.RefBoneInfo.Add({FName(TEXT("FootL")), 0});
        ref.RefBonePose.Add(FTransform(FQuat::Identity, FVector(0, -15, -80), FVector::OneVector));
        ref.RefBoneInfo.Add({FName(TEXT("FootR")), 0});
        ref.RefBonePose.Add(FTransform(FQuat::Identity, FVector(0,  15, -80), FVector::OneVector));

        auto makeClip = [&](double speed_cm_s) -> UAnimSequence* {
            auto* seq = NewObject<UAnimSequence>(world_);
            seq->SequenceLength = 1.0f;
            FRawAnimSequenceTrack rt;
            rt.BoneName = FName(TEXT("Root"));
            for (int k = 0; k <= 10; ++k) {
                double t = static_cast<double>(k) * 0.1;
                rt.PosKeys.Add(FVector(speed_cm_s * t, 0.0, 0.0));
                rt.RotKeys.Add(FQuat::Identity);
            }
            seq->BoneTracks.Add(std::move(rt));
            return seq;
        };
        UAnimSequence* walk_seq = makeClip(150.0);
        UAnimSequence* run_seq = makeClip(450.0);
        auto* mm = NewObject<UVioMotionMatcher>(world_);
        Uuid7 walk_id = Uuid7::New();
        Uuid7 run_id = Uuid7::New();
        mm->AddClip(walk_id, walk_seq, ref, 1, 2, 0, 20.0f);
        mm->AddClip(run_id, run_seq, ref, 1, 2, 0, 20.0f);
        mm->BuildDatabase();

        double desired_speed = GetNum(args, "desired_speed_cm_s", 420.0);
        FVioMotionFeature q{};
        q.HipVel = FVector(desired_speed, 0.0, 0.0);
        q.TrajectoryPos[0] = FVector2D(desired_speed * 0.2, 0.0);
        q.TrajectoryPos[1] = FVector2D(desired_speed * 0.4, 0.0);
        q.TrajectoryPos[2] = FVector2D(desired_speed * 0.6, 0.0);
        auto match = mm->SearchBestPose(q, Uuid7::Nil(), 0.0f);

        std::ostringstream ss;
        ss << "{\"ok\":" << (match.Valid ? "true" : "false")
           << ",\"matched_clip_id\":\"" << match.ClipId.ToString()
           << "\",\"matched_run\":" << (match.ClipId == run_id ? "true" : "false")
           << ",\"matched_time\":" << match.Time
           << ",\"cost\":" << match.Cost
           << ",\"db_frames\":" << mm->GetFrameCount() << "}";
        return ss.str();
    }

    // 46. physics_destructible_damage
    if (tool_name == "physics_destructible_damage") {
        FVector origin, he;
        GetVec3(args, "origin", origin, FVector(0.0, 0.0, 120.0));
        GetVec3(args, "half_extents", he, FVector(60.0, 60.0, 60.0));
        int cells = std::clamp(static_cast<int>(GetNum(args, "num_cells", 8.0)), 2, 24);
        float damage = static_cast<float>(GetNum(args, "damage", 120.0));
        float impulse = static_cast<float>(GetNum(args, "impulse", 600.0));

        AActor* a = world_->SpawnActor<AActor>();
        auto* dc = NewObject<UVioDestructibleComponent>(a, TEXT("DestructibleBox"));
        dc->DamageThreshold = static_cast<float>(GetNum(args, "threshold", 50.0));
        dc->BuildFracturedBox(he, cells, static_cast<uint32_t>(GetNum(args, "seed", 42.0)));
        dc->RegisterComponent();
        a->SetRootComponent(dc);
        a->SetActorLocation(origin);
        if (damage > 0.0f) {
            dc->ApplyRadialDamage(origin, static_cast<float>(he.Size() * 2.5), damage, impulse, world_);
            world_->Tick(0.016f);
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"actor_id\":\"" << a->ObjectId.ToString()
           << "\",\"total_chunks\":" << dc->GetTotalChunkCount()
           << ",\"detached_chunks\":" << dc->GetDetachedChunkCount() << "}";
        return ss.str();
    }

    // 47. physics_water_buoyancy
    if (tool_name == "physics_water_buoyancy") {
        FVector origin;
        GetVec3(args, "origin", origin, FVector(0.0, 0.0, 0.0));
        int nx = std::clamp(static_cast<int>(GetNum(args, "nx", 16.0)), 4, 64);
        int ny = std::clamp(static_cast<int>(GetNum(args, "ny", 16.0)), 4, 64);
        float cell = static_cast<float>(std::max(20.0, GetNum(args, "cell_size_cm", 80.0)));

        AActor* wa = world_->SpawnActor<AActor>();
        auto* water = NewObject<UVioWaterBodyComponent>(wa, TEXT("WaterBody"));
        water->InitWaterSurface(nx, ny, cell);
        water->RegisterComponent();
        wa->SetRootComponent(water);
        wa->SetActorLocation(origin);
        water->AddSplashImpulse(origin, 150.0f, static_cast<float>(GetNum(args, "splash_cm", 25.0)));

        AActor* boat = world_->SpawnActor<AActor>();
        auto* bm = NewObject<UStaticMeshComponent>(boat, TEXT("BuoyantHull"));
        bm->SetStaticMesh(CreatePrimitiveMesh("box", 70.0));
        bm->RegisterComponent();
        boat->SetRootComponent(bm);
        boat->SetActorLocation(origin + FVector(0.0, 0.0, -30.0));
        auto* buoy = NewObject<UVioBuoyancyComponent>(boat, TEXT("Buoyancy"));
        buoy->OwnerPrivate = boat;
        buoy->AddPontoon(FVector(-30, -20, 0), 40.f, 1.5f);
        buoy->AddPontoon(FVector( 30, -20, 0), 40.f, 1.5f);
        buoy->AddPontoon(FVector(-30,  20, 0), 40.f, 1.5f);
        buoy->AddPontoon(FVector( 30,  20, 0), 40.f, 1.5f);
        buoy->RegisterComponent();

        for (int i = 0; i < 15; ++i) world_->Tick(0.016f);
        double h = 0.0;
        FVector wn;
        water->SampleWaterHeightAndNormal(origin, h, wn);

        std::ostringstream ss;
        ss << "{\"ok\":true,\"water_actor_id\":\"" << wa->ObjectId.ToString()
           << "\",\"boat_actor_id\":\"" << boat->ObjectId.ToString()
           << "\",\"water_height_z\":" << h
           << ",\"boat_z\":" << boat->GetActorLocation().Z << "}";
        return ss.str();
    }

    // 48. audio_configure_scene
    if (tool_name == "audio_configure_scene") {
        FVector vol_loc, listener_pos, source_pos;
        GetVec3(args, "reverb_location", vol_loc, FVector::ZeroVector);
        GetVec3(args, "listener_pos", listener_pos, FVector(0.0, 0.0, 100.0));
        GetVec3(args, "source_pos", source_pos, FVector(300.0, 0.0, 100.0));

        auto* av = world_->SpawnActor<AAudioVolume>();
        av->SetActorLocation(vol_loc);
        av->ReverbWetSend = static_cast<float>(GetNum(args, "reverb_wet", 0.55));
        av->DecayRT60 = static_cast<float>(GetNum(args, "reverb_rt60", 2.2));
        av->RoomSize = static_cast<float>(GetNum(args, "room_size", 0.7));

        float occ = 0.0f, cutoff = 20000.0f, gain_s = 1.0f;
        FVioAudioSpatialProcessor::EvaluateOcclusion(world_, listener_pos, source_pos, 0.0f, 1.0f, occ, cutoff, gain_s);
        FVector svel;
        GetVec3(args, "source_vel", svel, FVector(-1500.0, 0.0, 0.0));
        float doppler = FVioAudioSpatialProcessor::ComputeDopplerPitch(listener_pos, FVector::ZeroVector, source_pos, svel);

        FVioPolySynth synth;
        FVioSynthPatch patch;
        patch.Waveform = EVioSynthWaveform::Saw;
        patch.FmIndex = 1.5f;
        synth.NoteOn(static_cast<float>(GetNum(args, "freq_hz", 220.0)), 0.8f, patch);
        std::vector<float> sfx_buf(512 * 2, 0.0f);
        synth.RenderStereo(sfx_buf.data(), 512, 48000);

        std::unordered_map<Uuid7, std::vector<float>> buses;
        buses[audio_submix_.GetSfxId()] = std::move(sfx_buf);
        std::vector<const AAudioVolume*> vols{av};
        std::vector<float> master_out;
        audio_submix_.ProcessGraph(buses, 512, listener_pos, vols, master_out);
        double energy = 0.0;
        for (float s : master_out) energy += static_cast<double>(s * s);
        double rms = std::sqrt(energy / std::max<size_t>(1, master_out.size()));

        std::ostringstream ss;
        ss << "{\"ok\":true,\"audio_volume_id\":\"" << av->ObjectId.ToString()
           << "\",\"occlusion\":" << occ
           << ",\"lowpass_cutoff_hz\":" << cutoff
           << ",\"doppler_pitch\":" << doppler
           << ",\"mixed_rms\":" << rms << "}";
        return ss.str();
    }

    // 49. net_replay_control
    if (tool_name == "net_replay_control") {
        if (!replay_driver_) {
            replay_driver_ = NewObject<UVioReplayDriver>(world_);
            world_->ActiveReplayDriver = replay_driver_;
        }
        std::string action = LowerStr(GetStr(args, "action", "record_and_seek"));
        if (action == "start_record") {
            replay_driver_->StartRecording(world_, static_cast<float>(GetNum(args, "keyframe_interval_s", 1.0)));
        } else if (action == "stop_record") {
            replay_driver_->StopRecording();
        } else if (action == "seek") {
            replay_driver_->SeekToTime(world_, GetNum(args, "time_s", 0.0));
        } else if (action == "save") {
            std::error_code tmp_ec;
            std::string path = GetStr(args, "path", (fs::temp_directory_path(tmp_ec) / "ooo_mcp.vioreplay").string());
            if (!replay_driver_->SaveToFile(path)) return fail("Failed to save replay: " + path);
        } else if (action == "load") {
            std::error_code tmp_ec;
            std::string path = GetStr(args, "path", (fs::temp_directory_path(tmp_ec) / "ooo_mcp.vioreplay").string());
            if (!replay_driver_->LoadFromFile(path)) return fail("Failed to load replay: " + path);
        } else {
            replay_driver_->StartRecording(world_, 0.5f);
            replay_driver_->RecordFrame(world_, 0.1f);
            replay_driver_->RecordFrame(world_, 0.1f);
            replay_driver_->StopRecording();
            replay_driver_->StartPlayback(world_);
            replay_driver_->SeekToTime(world_, 0.05);
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"replay_driver_id\":\"" << replay_driver_->DriverId.ToString()
           << "\",\"frames\":" << replay_driver_->GetFrameCount()
           << ",\"keyframes\":" << replay_driver_->GetKeyframeCount()
           << ",\"duration_s\":" << replay_driver_->GetDurationSeconds()
           << ",\"playback_time_s\":" << replay_driver_->GetPlaybackTimeSeconds() << "}";
        return ss.str();
    }

    // 50. world_data_layer_set
    if (tool_name == "world_data_layer_set") {
        auto& dlm = world_->GetDataLayerManager();
        Uuid7 layer_id;
        std::string lid_s = GetStr(args, "layer_id");
        if (!lid_s.empty() && Uuid7::FromString(lid_s, layer_id) && dlm.HasDataLayer(layer_id)) {
            // reuse existing layer
        } else {
            layer_id = dlm.CreateDataLayer(FString(GetStr(args, "label", "DynamicLayer")));
            data_layer_ids_.push_back(layer_id);
        }
        std::string aid_s = GetStr(args, "actor_id");
        Uuid7 aid;
        if (!aid_s.empty() && Uuid7::FromString(aid_s, aid)) {
            if (auto* a = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid))) {
                dlm.AddActorToLayer(layer_id, a);
            }
        }
        std::string st_s = LowerStr(GetStr(args, "state", "activated"));
        EVioDataLayerState st = EVioDataLayerState::Activated;
        if (st_s == "unloaded") st = EVioDataLayerState::Unloaded;
        else if (st_s == "loaded") st = EVioDataLayerState::Loaded;
        dlm.SetDataLayerState(layer_id, st);

        std::ostringstream ss;
        ss << "{\"ok\":true,\"layer_id\":\"" << layer_id.ToString()
           << "\",\"state\":\"" << st_s
           << "\",\"actor_count\":" << dlm.GetLayerActorCount(layer_id) << "}";
        return ss.str();
    }

    // 51. savegame_slot
    if (tool_name == "savegame_slot") {
        std::error_code tmp_ec;
        std::string dir = GetStr(args, "directory", (fs::temp_directory_path(tmp_ec) / "ooo_mcp_saves").string());
        std::string slot = GetStr(args, "slot", "slot0");
        std::string action = LowerStr(GetStr(args, "action", "save"));

        if (action == "save") {
            auto* sg = NewObject<UVioSaveGame>(world_);
            sg->SaveSlotName = FString(slot);
            sg->StringData.Add(FName(TEXT("Key")), FString(GetStr(args, "value", "SavedByMCP")));
            sg->NumberData.Add(FName(TEXT("Score")), GetNum(args, "score", 100.0));
            if (!UVioSaveGameSystem::SaveGameToSlot(sg, dir, slot)) {
                return fail("SaveGameToSlot failed");
            }
            return "{\"ok\":true,\"action\":\"save\",\"slot\":\"" + EscapeJsonStr(slot) + "\"}";
        }
        if (action == "load") {
            UVioSaveGame* loaded = UVioSaveGameSystem::LoadGameFromSlot(dir, slot);
            if (!loaded) return fail("LoadGameFromSlot failed or integrity check failed");
            FString val = loaded->StringData.Contains(FName(TEXT("Key"))) ? loaded->StringData[FName(TEXT("Key"))] : FString();
            double sc = loaded->NumberData.Contains(FName(TEXT("Score"))) ? loaded->NumberData[FName(TEXT("Score"))] : 0.0;
            std::ostringstream ss;
            ss << "{\"ok\":true,\"action\":\"load\",\"slot\":\"" << EscapeJsonStr(slot)
               << "\",\"value\":\"" << EscapeJsonStr(val.Std()) << "\",\"score\":" << sc << "}";
            return ss.str();
        }
        auto slots = UVioSaveGameSystem::ListSaveSlots(dir);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"slots\":[";
        for (size_t i = 0; i < slots.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << EscapeJsonStr(slots[i]) << "\"";
        }
        ss << "]}";
        return ss.str();
    }

    // 52. localization_set
    if (tool_name == "localization_set") {
        if (!localization_) localization_ = NewObject<UVioLocalizationManager>(world_);
        std::string culture = GetStr(args, "culture", "en");
        std::string text_en = GetStr(args, "en_text", "Hello {0}");
        std::string text_es = GetStr(args, "es_text", "Hola {0}");
        std::string arg0 = GetStr(args, "arg0", "ooo");

        Uuid7 table_id = localization_->RegisterStringTable(TEXT("en"));
        Uuid7 key_id = Uuid7::New();
        localization_->AddEntry(table_id, TEXT("en"), key_id, FString(text_en));
        localization_->AddEntry(table_id, TEXT("es"), key_id, FString(text_es));
        localization_->SetActiveCulture(FString(culture));
        FVioText vt{table_id, key_id, FString(text_en)};
        FString resolved = localization_->Resolve(vt);
        FString formatted = UVioLocalizationManager::Format(resolved, {FString(arg0)});

        std::ostringstream ss;
        ss << "{\"ok\":true,\"table_id\":\"" << table_id.ToString()
           << "\",\"key_id\":\"" << key_id.ToString()
           << "\",\"culture\":\"" << EscapeJsonStr(localization_->GetActiveCulture().Std())
           << "\",\"formatted\":\"" << EscapeJsonStr(formatted.Std()) << "\"}";
        return ss.str();
    }

    // 53. ui_create_widget
    if (tool_name == "ui_create_widget") {
        std::string title = GetStr(args, "title", "OOO ENGINE");
        std::string markup = GetStr(args, "rich_text", "Status: <color=#44FF88>ONLINE</> SDF");
        float slider_val = static_cast<float>(GetNum(args, "slider_value", 0.65));
        bool checked = GetBool(args, "checked", true);
        std::string button_name = GetStr(args, "button_name", "");
        std::string button_label = GetStr(args, "button_label", "Start");

        auto* uw = NewObject<UUserWidget>(world_);
        auto canvas = std::make_shared<FVioCanvasPanel>();
        auto card = std::make_shared<FVioNineSliceBox>();
        auto vbox = std::make_shared<FVioVerticalBox>();
        vbox->AddSlot(std::make_shared<FVioTextBlock>(FString(title), 1.35f, FLinearColor(1.0f, 0.96f, 0.80f, 1.0f)), FMargin(4.0f));
        vbox->AddSlot(std::make_shared<FVioRichTextBlock>(FString(markup), 1.05f), FMargin(4.0f));
        auto sl = std::make_shared<FVioSlider>();
        sl->SetValue(slider_val, false);
        vbox->AddSlot(sl, FMargin(4.0f));
        auto cb = std::make_shared<FVioCheckBox>();
        cb->Label = TEXT("SDF Active");
        cb->SetChecked(checked, false);
        vbox->AddSlot(cb, FMargin(4.0f));
        if (!button_name.empty()) {
            auto btn = std::make_shared<FVioButton>();
            btn->SetContent(std::make_shared<FVioTextBlock>(FString(button_label), 1.0f, FLinearColor::White));
            btn->OnClicked.BindLambda([button_name]() {
                Telemetry::Get().EmitLog("LogVioUI", LogSeverity::Display, "UI_BUTTON_CLICKED name=" + button_name);
            });
            uw->RegisterNamedWidget(button_name, btn);
            vbox->AddSlot(btn, FMargin(4.0f));
        }
        card->SetContent(vbox);
        canvas->AddSlot(card, FVioAnchors(0.0, 0.0, 0.0, 0.0), FMargin(20.0f, 20.0f, 340.0f, button_name.empty() ? 150.0f : 196.0f));
        uw->RootWidget = canvas;
        uw->AddToViewport(10);
        ui_widgets_[uw->ObjectId] = uw;

        std::ostringstream ss;
        ss << "{\"ok\":true,\"widget_id\":\"" << uw->ObjectId.ToString()
           << "\",\"button_name\":\"" << EscapeJsonStr(button_name)
           << "\",\"font_source\":\"" << EscapeJsonStr(FVioFontAtlas::GetDefault().LoadedSourceName()) << "\"}";
        return ss.str();
    }

    // 53b. ui_click_widget
    if (tool_name == "ui_click_widget") {
        std::string widget_name = GetStr(args, "widget_name", "");
        float x = static_cast<float>(GetNum(args, "x", -1.0));
        float y = static_cast<float>(GetNum(args, "y", -1.0));
        int vw = renderer_ ? renderer_->Width() : 1280;
        int vh = renderer_ ? renderer_->Height() : 720;
        std::string clicked_name;
        bool clicked = ClickUIViewportWidget(widget_name, x, y, vw, vh, &clicked_name);
        std::ostringstream ss;
        ss << "{\"ok\":" << (clicked ? "true" : "false")
           << ",\"clicked\":" << (clicked ? "true" : "false")
           << ",\"widget_name\":\"" << EscapeJsonStr(clicked_name) << "\"}";
        return ss.str();
    }

    // 53b2. ui_list_viewport_widgets
    if (tool_name == "ui_list_viewport_widgets") {
        auto list = GetUIViewportWidgetsSummary();
        std::ostringstream ss;
        ss << "{\"ok\":true,\"count\":" << list.size() << ",\"widgets\":[";
        for (size_t i = 0; i < list.size(); ++i) {
            if (i > 0) ss << ",";
            const auto& w = list[i];
            ss << "{\"widget_id\":\"" << w.widget_id.ToString()
               << "\",\"class\":\"" << EscapeJsonStr(w.class_name)
               << "\",\"z_order\":" << w.z_order
               << ",\"named_widgets\":" << w.named_widget_count
               << ",\"progress_bars\":{";
            for (size_t j = 0; j < w.progress_bars.size(); ++j) {
                if (j > 0) ss << ",";
                ss << "\"" << EscapeJsonStr(w.progress_bars[j].first) << "\":" << w.progress_bars[j].second;
            }
            ss << "},\"text_blocks\":{";
            for (size_t j = 0; j < w.text_blocks.size(); ++j) {
                if (j > 0) ss << ",";
                ss << "\"" << EscapeJsonStr(w.text_blocks[j].first) << "\":\"" << EscapeJsonStr(w.text_blocks[j].second) << "\"";
            }
            ss << "}}";
        }
        ss << "]}";
        return ss.str();
    }

    // 53c. net_start_listen_server
    if (tool_name == "net_start_listen_server") {
        const uint16_t port = static_cast<uint16_t>(std::max(0, static_cast<int>(GetNum(args, "port", 0.0))));
        const std::string key_hex = GetStr(args, "encryption_key_hex", "");
        const bool allow_dev = GetBool(args, "allow_unapproved_dev_transport", false);
        if (!allow_dev && !VioNetCrypto::IsProductionTransportApproved()) {
            return "{\"ok\":false,\"error\":\"Production transport is not externally approved (Issue #1). Pass allow_unapproved_dev_transport=true only for isolated local development/testing.\"}";
        }
        uint8_t key[32]{};
        bool valid_key = (key_hex.size() == 64u);
        uint8_t non_zero = 0;
        if (valid_key) {
            for (size_t i = 0; i < 32u; ++i) {
                auto hexNib = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
                    return -1;
                };
                const int hi = hexNib(key_hex[i * 2]), lo = hexNib(key_hex[i * 2 + 1]);
                if (hi < 0 || lo < 0) { valid_key = false; break; }
                key[i] = static_cast<uint8_t>((hi << 4) | lo);
                non_zero |= key[i];
            }
            if (non_zero == 0) valid_key = false;
        }
        if (!valid_key) {
            VioNetCrypto::WipeMemory(key, sizeof(key));
            return "{\"ok\":false,\"error\":\"Valid non-zero 64-hex-char encryption_key_hex is required; plaintext UDP fallback is disabled.\"}";
        }
        if (net_driver_ && IsValid(net_driver_)) net_driver_->CloseUdp();
        net_driver_ = NewObject<UVioNetDriver>(world_, TEXT("McpListenServerDriver"));
        net_driver_->SetRequireProductionApprovedTransport(!allow_dev);
        net_driver_->SetAllowInsecurePlaintextForDevelopment(false);
        const bool encrypted = net_driver_->SetEncryptionKey(key);
        VioNetCrypto::WipeMemory(key, sizeof(key));
        const bool ok = encrypted && net_driver_->EnableMultiClientServer(port);
        if (!ok) {
            net_driver_->CloseUdp();
            net_driver_ = nullptr;
            return "{\"ok\":false,\"error\":\"Failed to start encrypted UDP listen server.\"}";
        }
        {
            FVioNetImpairmentConfig imp{};
            imp.base_latency_ms = static_cast<float>(GetNum(args, "base_latency_ms", 0.0));
            imp.jitter_ms = static_cast<float>(GetNum(args, "jitter_ms", 0.0));
            imp.packet_loss_rate = static_cast<float>(GetNum(args, "packet_loss_rate", 0.0));
            imp.reorder_rate = static_cast<float>(GetNum(args, "reorder_rate", 0.0));
            if (imp.base_latency_ms > 0.f || imp.jitter_ms > 0.f || imp.packet_loss_rate > 0.f || imp.reorder_rate > 0.f) {
                net_driver_->SetImpairmentConfig(imp);
            }
        }
        std::ostringstream ss;
        ss << "{\"ok\":true"
           << ",\"driver_id\":\"" << net_driver_->DriverId.ToString()
           << "\",\"bound_port\":" << net_driver_->GetBoundUdpPort()
           << ",\"encrypted\":true}";
        return ss.str();
    }

    // 53d. net_connect_client
    if (tool_name == "net_connect_client") {
        const std::string host = GetStr(args, "host", "127.0.0.1");
        const uint16_t port = static_cast<uint16_t>(std::max(0, static_cast<int>(GetNum(args, "port", 0.0))));
        const uint16_t local_port = static_cast<uint16_t>(std::max(0, static_cast<int>(GetNum(args, "local_port", 0.0))));
        const std::string key_hex = GetStr(args, "encryption_key_hex", "");
        const bool allow_dev = GetBool(args, "allow_unapproved_dev_transport", false);
        if (!allow_dev && !VioNetCrypto::IsProductionTransportApproved()) {
            return "{\"ok\":false,\"error\":\"Production transport is not externally approved (Issue #1). Pass allow_unapproved_dev_transport=true only for isolated local development/testing.\"}";
        }
        if (host.empty() || port == 0u) {
            return "{\"ok\":false,\"error\":\"Valid non-empty host and non-zero port are required.\"}";
        }
        uint8_t key[32]{};
        bool valid_key = (key_hex.size() == 64u);
        uint8_t non_zero = 0;
        if (valid_key) {
            for (size_t i = 0; i < 32u; ++i) {
                auto hexNib = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
                    return -1;
                };
                const int hi = hexNib(key_hex[i * 2]), lo = hexNib(key_hex[i * 2 + 1]);
                if (hi < 0 || lo < 0) { valid_key = false; break; }
                key[i] = static_cast<uint8_t>((hi << 4) | lo);
                non_zero |= key[i];
            }
            if (non_zero == 0) valid_key = false;
        }
        if (!valid_key) {
            VioNetCrypto::WipeMemory(key, sizeof(key));
            return "{\"ok\":false,\"error\":\"Valid non-zero 64-hex-char encryption_key_hex is required; plaintext UDP fallback is disabled.\"}";
        }
        if (net_driver_ && IsValid(net_driver_)) net_driver_->CloseUdp();
        net_driver_ = NewObject<UVioNetDriver>(world_, TEXT("McpClientNetDriver"));
        net_driver_->SetRequireProductionApprovedTransport(!allow_dev);
        net_driver_->SetAllowInsecurePlaintextForDevelopment(false);
        const bool encrypted = net_driver_->SetEncryptionKey(key);
        VioNetCrypto::WipeMemory(key, sizeof(key));
        const bool ok = encrypted && net_driver_->BindUdp(local_port) && net_driver_->SetRemoteUdp(host, port);
        if (!ok) {
            net_driver_->CloseUdp();
            net_driver_ = nullptr;
            return "{\"ok\":false,\"error\":\"Failed to bind/connect encrypted UDP client.\"}";
        }
        {
            FVioNetImpairmentConfig imp{};
            imp.base_latency_ms = static_cast<float>(GetNum(args, "base_latency_ms", 0.0));
            imp.jitter_ms = static_cast<float>(GetNum(args, "jitter_ms", 0.0));
            imp.packet_loss_rate = static_cast<float>(GetNum(args, "packet_loss_rate", 0.0));
            imp.reorder_rate = static_cast<float>(GetNum(args, "reorder_rate", 0.0));
            if (imp.base_latency_ms > 0.f || imp.jitter_ms > 0.f || imp.packet_loss_rate > 0.f || imp.reorder_rate > 0.f) {
                net_driver_->SetImpairmentConfig(imp);
            }
        }
        // Send lightweight hello RPC so listen server auto-registers this UDP client immediately
        const std::string hello = "hello";
        std::vector<uint8_t> payload(hello.begin(), hello.end());
        net_driver_->SendRpc(net_driver_->DriverId, "__vio_hello", payload, true);
        std::ostringstream ss;
        ss << "{\"ok\":true"
           << ",\"driver_id\":\"" << net_driver_->DriverId.ToString()
           << "\",\"bound_port\":" << net_driver_->GetBoundUdpPort()
           << ",\"remote_host\":\"" << EscapeJsonStr(host)
           << "\",\"remote_port\":" << port
           << ",\"encrypted\":true}";
        return ss.str();
    }

    // 53e. net_send_rpc
    if (tool_name == "net_send_rpc") {
        if (!net_driver_ || !IsValid(net_driver_)) {
            out_is_error = true;
            return "{\"ok\":false,\"error\":\"No active net driver. Call net_start_listen_server or net_connect_client first.\"}";
        }
        const std::string target_str = GetStr(args, "target_actor_id", "");
        const std::string fn_name = GetStr(args, "function_name", "NetPing");
        const std::string payload_str = GetStr(args, "payload", "");
        const std::string client_str = GetStr(args, "client_id", "");
        const bool reliable = GetBool(args, "reliable", true);
        Uuid7 target_id = net_driver_->DriverId;
        Uuid7 parsed_tid;
        if (!target_str.empty() && Uuid7::FromString(target_str, parsed_tid)) target_id = parsed_tid;
        std::vector<uint8_t> payload(payload_str.begin(), payload_str.end());
        Uuid7 rpc_id = Uuid7::Nil();
        if (net_driver_->IsMultiClientServer()) {
            Uuid7 cid;
            if (!client_str.empty() && Uuid7::FromString(client_str, cid)) {
                rpc_id = net_driver_->SendRpcToClient(cid, target_id, fn_name, payload, reliable);
            } else {
                for (const Uuid7& c : net_driver_->GetConnectedClientIds()) {
                    rpc_id = net_driver_->SendRpcToClient(c, target_id, fn_name, payload, reliable);
                }
            }
        } else {
            rpc_id = net_driver_->SendRpc(target_id, fn_name, payload, reliable);
        }
        std::ostringstream ss;
        ss << "{\"ok\":" << (rpc_id.IsValid() ? "true" : "false")
           << ",\"rpc_id\":\"" << rpc_id.ToString() << "\"}";
        return ss.str();
    }

    // 53f. net_poll_sync
    if (tool_name == "net_poll_sync") {
        if (!net_driver_ || !IsValid(net_driver_)) {
            out_is_error = true;
            return "{\"ok\":false,\"error\":\"No active net driver.\"}";
        }
        const float dt = static_cast<float>(GetNum(args, "dt_seconds", 0.016));
        const std::string rep_actor_str = GetStr(args, "replicate_actor_id", "");
        const std::string spawn_actor_str = GetStr(args, "spawn_actor_id", "");
        const std::string destroy_actor_str = GetStr(args, "destroy_actor_id", "");
        const bool auto_sync_world = GetBool(args, "auto_sync_world", false);
        const bool broadcast_all = GetBool(args, "broadcast_all_actors", false);

        // Optional remote-to-local UUIDv7 actor alias registration (maps server actor UUIDv7 -> local client actor UUIDv7)
        const std::string map_rem_str = GetStr(args, "map_remote_actor_id", "");
        const std::string map_loc_str = GetStr(args, "map_local_actor_id", "");
        if (!map_rem_str.empty() && !map_loc_str.empty()) {
            Uuid7 rid, lid;
            if (Uuid7::FromString(map_rem_str, rid) && Uuid7::FromString(map_loc_str, lid)) {
                net_driver_->MapRemoteActorToLocal(rid, lid);
            }
        }
        if (auto am_val = FindJsonField(args, "actor_mappings"); am_val.IsValid() && am_val->Type == EJson::Array) {
            for (const auto& entry : am_val->AsArray()) {
                if (!entry.IsValid() || entry->Type != EJson::Object) continue;
                auto eobj = entry->AsObject();
                Uuid7 rid, lid;
                if (Uuid7::FromString(GetStr(eobj, "remote_id"), rid) &&
                    Uuid7::FromString(GetStr(eobj, "local_id"), lid)) {
                    net_driver_->MapRemoteActorToLocal(rid, lid);
                }
            }
        }

        // Optional authoritative movement + GAS combat actor binding (shared UUIDv7 across processes)
        const std::string bind_auth_str = GetStr(args, "bind_auth_actor_id", "");
        if (!bind_auth_str.empty()) {
            Uuid7 local_id;
            if (Uuid7::FromString(bind_auth_str, local_id)) {
                Uuid7 rep_id = local_id;
                const std::string rep_id_str = GetStr(args, "auth_rep_id", "");
                if (!rep_id_str.empty()) Uuid7::FromString(rep_id_str, rep_id);
                if (auto* ch = Cast<ACharacter>(ObjectRegistry::Get().FindObjectById(local_id))) {
                    const float init_hp = static_cast<float>(GetNum(args, "initial_health", 100.0));
                    auth_move_session_.BindCharacter(rep_id, ch);
                    auto* asc = ch->FindComponentByClass<UAbilitySystemComponent>();
                    if (!asc) {
                        asc = NewObject<UAbilitySystemComponent>(ch, TEXT("AuthASC"));
                        asc->RegisterComponent();
                    }
                    auth_combat_session_.RegisterCombatant(rep_id, ch, asc, init_hp, init_hp);
                    if (rep_id != local_id) {
                        net_driver_->MapRemoteActorToLocal(rep_id, local_id);
                    }
                }
            }
        }

        // Optional client-side predicted movement -> reliable UDP __vio_auth_move RPC
        const std::string move_actor_str = GetStr(args, "auth_move_actor_id", "");
        if (!move_actor_str.empty()) {
            Uuid7 rep_id;
            if (Uuid7::FromString(move_actor_str, rep_id)) {
                FVector move_in(0.0, 0.0, 0.0);
                GetVec3(args, "auth_move_input", move_in, FVector::ZeroVector);
                const bool jump = GetBool(args, "auth_jump", false);
                std::vector<uint8_t> move_rpc;
                if (auth_move_session_.ClientPredictAndBuildMoveRpc(rep_id, move_in, jump, dt, move_rpc)) {
                    net_driver_->SendRpc(rep_id, "__vio_auth_move", move_rpc, true);
                }
            }
        }

        // Optional client-side GAS ability fire -> reliable UDP __vio_auth_fire RPC
        const std::string fire_att_str = GetStr(args, "auth_fire_attacker_id", "");
        if (!fire_att_str.empty()) {
            Uuid7 att_id;
            if (Uuid7::FromString(fire_att_str, att_id)) {
                FVector origin(0.0, 0.0, 0.0), dir(1.0, 0.0, 0.0);
                GetVec3(args, "auth_fire_origin", origin, FVector::ZeroVector);
                GetVec3(args, "auth_fire_dir", dir, FVector(1.0, 0.0, 0.0));
                const float dmg = static_cast<float>(GetNum(args, "auth_fire_damage", 25.0));
                std::vector<uint8_t> fire_rpc;
                if (auth_combat_session_.ClientBuildFireAbilityRpc(att_id, Uuid7::New(), origin, dir, dmg, auth_shot_seq_++, fire_rpc)) {
                    net_driver_->SendRpc(att_id, "__vio_auth_fire", fire_rpc, true);
                }
            }
        }

        net_driver_->TickNetwork(dt);
        std::vector<FVioRpcMessage> rpcs;
        net_driver_->PollIncoming(rpcs, world_);

        // Process authoritative movement & GAS combat RPCs on server/client
        const double wtime = world_ ? static_cast<double>(world_->GetTimeSeconds()) : 0.0;
        for (const auto& rpc : rpcs) {
            if (net_driver_->IsMultiClientServer() && rpc.function_name == "__vio_auth_move") {
                std::vector<uint8_t> adj_rpc;
                if (auth_move_session_.ServerProcessMoveRpc(rpc.payload, wtime, adj_rpc)) {
                    for (const Uuid7& cid : net_driver_->GetConnectedClientIds()) {
                        net_driver_->SendRpcToClient(cid, rpc.target_object_id, "__vio_auth_adjust", adj_rpc, true);
                    }
                }
            } else if (!net_driver_->IsMultiClientServer() && rpc.function_name == "__vio_auth_adjust") {
                auth_move_session_.ClientApplyAdjustRpc(rpc.payload);
            } else if (net_driver_->IsMultiClientServer() && rpc.function_name == "__vio_auth_fire") {
                std::vector<uint8_t> gas_rpc;
                if (auth_combat_session_.ServerValidateAndApplyHit(rpc.payload, gas_rpc)) {
                    for (const Uuid7& cid : net_driver_->GetConnectedClientIds()) {
                        net_driver_->SendRpcToClient(cid, rpc.target_object_id, "__vio_auth_gas", gas_rpc, true);
                    }
                }
            } else if (!net_driver_->IsMultiClientServer() && rpc.function_name == "__vio_auth_gas") {
                auth_combat_session_.ClientApplyGasStateRpc(rpc.payload);
            }
        }

        int replicated_sent = 0;
        if (!spawn_actor_str.empty()) {
            Uuid7 aid;
            if (Uuid7::FromString(spawn_actor_str, aid)) {
                if (auto* a = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid))) {
                    bool sent = net_driver_->IsMultiClientServer()
                        ? net_driver_->BroadcastActorSpawn(a)
                        : net_driver_->SendActorSpawn(a);
                    if (sent) ++replicated_sent;
                }
            }
        }
        if (!destroy_actor_str.empty()) {
            Uuid7 aid;
            if (Uuid7::FromString(destroy_actor_str, aid)) {
                bool sent = net_driver_->IsMultiClientServer()
                    ? net_driver_->BroadcastActorDestroy(aid)
                    : net_driver_->SendActorDestroy(aid);
                if (sent) ++replicated_sent;
            }
        }
        if (auto_sync_world && world_) {
            replicated_sent += static_cast<int>(net_driver_->SyncWorldReplicatedActors(world_));
        } else if (!rep_actor_str.empty()) {
            Uuid7 aid;
            if (Uuid7::FromString(rep_actor_str, aid)) {
                if (auto* a = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid))) {
                    bool sent = net_driver_->IsMultiClientServer()
                        ? net_driver_->BroadcastActorDelta(a)
                        : net_driver_->SendActorDelta(a);
                    if (sent) ++replicated_sent;
                }
            }
        } else if (broadcast_all && world_) {
            for (AActor* a : world_->Actors) {
                if (!a || a->IsGarbage() || a->bHidden) continue;
                bool sent = net_driver_->IsMultiClientServer()
                    ? net_driver_->BroadcastActorDelta(a)
                    : net_driver_->SendActorDelta(a);
                if (sent) ++replicated_sent;
            }
        }

        const auto clients = net_driver_->GetConnectedClientIds();
        std::ostringstream ss;
        ss << "{\"ok\":true,\"connected_clients\":[";
        for (size_t i = 0; i < clients.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << clients[i].ToString() << "\"";
        }
        ss << "],\"replicated_sent\":" << replicated_sent
           << ",\"dynamic_spawned\":" << net_driver_->GetDynamicSpawnedActorCount()
           << ",\"dynamic_destroyed\":" << net_driver_->GetDynamicDestroyedActorCount()
           << ",\"tx_packets\":" << net_driver_->GetTxPacketCount()
           << ",\"rx_packets\":" << net_driver_->GetRxPacketCount()
           << ",\"world_actor_count\":" << (world_ ? world_->Actors.Num() : 0);
        const std::string q_auth_str = GetStr(args, "query_auth_actor_id", "");
        if (!q_auth_str.empty()) {
            Uuid7 qid;
            if (Uuid7::FromString(q_auth_str, qid)) {
                FVector qpos = FVector::ZeroVector, qvel = FVector::ZeroVector;
                bool qgnd = true;
                auth_move_session_.GetCharacterState(qid, qpos, qvel, qgnd);
                ss << ",\"auth_pos\":[" << qpos.X << "," << qpos.Y << "," << qpos.Z << "]"
                   << ",\"auth_health\":" << auth_combat_session_.GetCombatantHealth(qid)
                   << ",\"auth_recon_err_cm\":" << auth_move_session_.GetLastReconciliationErrorCm(qid)
                   << ",\"confirmed_hits\":" << auth_combat_session_.GetConfirmedHitCount();
            }
        }
        ss << ",\"received_rpcs\":[";
        for (size_t i = 0; i < rpcs.size(); ++i) {
            if (i > 0) ss << ",";
            std::string pl = (rpcs[i].function_name.rfind("__vio_auth_", 0) == 0)
                ? std::string("<binary>")
                : std::string(rpcs[i].payload.begin(), rpcs[i].payload.end());
            ss << "{\"rpc_id\":\"" << rpcs[i].rpc_id.ToString()
               << "\",\"target_id\":\"" << rpcs[i].target_object_id.ToString()
               << "\",\"function_name\":\"" << EscapeJsonStr(rpcs[i].function_name)
               << "\",\"payload\":\"" << EscapeJsonStr(pl)
               << "\",\"reliable\":" << (rpcs[i].reliable ? "true" : "false") << "}";
        }
        ss << "]}";
        return ss.str();
    }

    // 54. profiler_memory_breakdown
    if (tool_name == "profiler_memory_breakdown") {
        std::ostringstream ss;
        ss << "{\"ok\":true,\"rss_mb\":" << GetProcessRSSMB();
        if (renderer_ && renderer_->Device()) {
            auto* dev = renderer_->Device();
            auto entries = dev->GetGpuMemoryBreakdown();
            std::unordered_map<std::string, uint64_t> by_cat;
            uint64_t total_gpu = 0;
            for (const auto& e : entries) {
                by_cat[e.category] += e.bytes;
                total_gpu += e.bytes;
            }
            const auto ts = renderer_->TextureStreamingPool().GetStats();
            ss << ",\"gpu_mb\":" << (static_cast<double>(dev->AllocatedGpuBytes()) / (1024.0 * 1024.0))
               << ",\"breakdown_total_mb\":" << (static_cast<double>(total_gpu) / (1024.0 * 1024.0))
               << ",\"entry_count\":" << entries.size()
               << ",\"by_category_mb\":{";
            bool first = true;
            for (const auto& [cat, bytes] : by_cat) {
                if (!first) ss << ",";
                first = false;
                ss << "\"" << EscapeJsonStr(cat) << "\":" << (static_cast<double>(bytes) / (1024.0 * 1024.0));
            }
            ss << "},\"texture_streaming\":{\"budget_mb\":" << (static_cast<double>(ts.budget_bytes) / (1024.0 * 1024.0))
               << ",\"resident_mb\":" << (static_cast<double>(ts.resident_bytes) / (1024.0 * 1024.0))
               << ",\"resident_count\":" << ts.resident_count
               << ",\"compressed_count\":" << ts.compressed_count
               << ",\"eviction_count\":" << ts.eviction_count
               << ",\"trimmed_texture_count\":" << ts.trimmed_texture_count
               << ",\"mip_trim_count\":" << ts.mip_trim_count
               << ",\"mip_promote_count\":" << ts.mip_promote_count
               << ",\"saved_vram_mb\":" << (static_cast<double>(ts.saved_vram_bytes) / (1024.0 * 1024.0)) << "}";
            // Include top 32 largest per-UUIDv7 entries
            std::sort(entries.begin(), entries.end(), [](const GpuMemoryEntry& a, const GpuMemoryEntry& b) {
                return a.bytes > b.bytes;
            });
            ss << ",\"top_allocations\":[";
            size_t lim = std::min<size_t>(entries.size(), 32u);
            for (size_t i = 0; i < lim; ++i) {
                if (i > 0) ss << ",";
                ss << "{\"id\":\"" << entries[i].id.ToString()
                   << "\",\"category\":\"" << EscapeJsonStr(entries[i].category)
                   << "\",\"bytes\":" << entries[i].bytes << "}";
            }
            ss << "]";
        } else {
            ss << ",\"gpu_mb\":0,\"entry_count\":0,\"by_category_mb\":{},\"top_allocations\":[]";
        }
        ss << "}";
        return ss.str();
    }

    // 55. render_visual_diff
    if (tool_name == "render_visual_diff") {
        std::string path_a = GetStr(args, "image_a");
        std::string path_b = GetStr(args, "image_b");
        if (path_a.empty() || path_b.empty()) return fail("image_a and image_b PNG paths are required");
        auto loadPng = [](const std::string& p, std::vector<uint8_t>& rgba, int& w, int& h) -> bool {
            std::ifstream f(p, std::ios::binary | std::ios::ate);
            if (!f) return false;
            auto sz = f.tellg();
            if (sz <= 8) return false;
            std::vector<uint8_t> raw(static_cast<size_t>(sz));
            f.seekg(0, std::ios::beg);
            if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) return false;
            return DecodePngToRGBA8(raw.data(), raw.size(), w, h, rgba);
        };
        std::vector<uint8_t> rgba_a, rgba_b;
        int wa = 0, ha = 0, wb = 0, hb = 0;
        if (!loadPng(path_a, rgba_a, wa, ha)) return fail("Failed to decode PNG image_a: " + path_a);
        if (!loadPng(path_b, rgba_b, wb, hb)) return fail("Failed to decode PNG image_b: " + path_b);
        if (wa != wb || ha != hb) return fail("Image dimensions mismatch (" + std::to_string(wa) + "x" + std::to_string(ha) + " vs " + std::to_string(wb) + "x" + std::to_string(hb) + ")");
        FVioVisualDiffMetrics diff = ComputeImageVisualDiff(rgba_a.data(), rgba_b.data(), wa, ha);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"width\":" << diff.width
           << ",\"height\":" << diff.height
           << ",\"ssim\":" << diff.ssim
           << ",\"psnr_db\":" << diff.psnr_db
           << ",\"mae\":" << diff.mae
           << ",\"max_delta\":" << diff.max_delta << "}";
        return ss.str();
    }

    // 56. hot_reload_poll
    if (tool_name == "hot_reload_poll") {
        std::string watch_path = GetStr(args, "watch_path");
        if (!watch_path.empty()) {
            std::error_code ec;
            if (fs::is_directory(watch_path, ec)) hot_reloader_.WatchDirectory(watch_path, true);
            else if (fs::is_regular_file(watch_path, ec)) hot_reloader_.WatchFile(watch_path);
        }
        IRHIDevice* dev = (renderer_ && renderer_->Device()) ? renderer_->Device() : nullptr;
        FVioHotReloadPollResult pr = hot_reloader_.Poll(dev);
        if (GetBool(args, "force_reload_shaders", false) && dev) {
            pr.shaders_reloaded = dev->ReloadShaders();
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"reloader_id\":\"" << hot_reloader_.ReloaderId().ToString()
           << "\",\"watched_files\":" << pr.watched_file_count
           << ",\"shaders_reloaded\":" << (pr.shaders_reloaded ? "true" : "false")
           << ",\"changed_count\":" << pr.events.size()
           << ",\"events\":[";
        for (size_t i = 0; i < pr.events.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "{\"event_id\":\"" << pr.events[i].event_id.ToString()
               << "\",\"path\":\"" << EscapeJsonStr(pr.events[i].path)
               << "\",\"blake3\":\"" << pr.events[i].blake3_hex
               << "\",\"created\":" << (pr.events[i].created ? "true" : "false")
               << ",\"deleted\":" << (pr.events[i].deleted ? "true" : "false") << "}";
        }
        ss << "]}";
        return ss.str();
    }

    // 57. project_package
    if (tool_name == "project_package") {
        std::string uproj = GetStr(args, "uproject_path");
        std::string out_dir = GetStr(args, "output_dir");
        if (uproj.empty() || out_dir.empty()) return fail("uproject_path and output_dir are required");
        FPackageOptions popts;
        popts.uproject_path = uproj;
        popts.output_dir = out_dir;
        popts.module_dir_override = GetStr(args, "module_dir");
        popts.build_iostore = GetBool(args, "build_iostore", true);
        popts.compress_iostore = GetBool(args, "compress_iostore", true);
        popts.create_app_bundle = GetBool(args, "create_app_bundle", false);
        if (args->HasField(TEXT("max_content_files"))) {
            const double v = GetNum(args, "max_content_files", 0.0);
            popts.max_content_files = (v > 0.0) ? static_cast<size_t>(v) : 0u;
        }
        if (args->HasField(TEXT("max_content_file_bytes"))) {
            const double v = GetNum(args, "max_content_file_bytes", 0.0);
            popts.max_content_file_bytes = (v > 0.0) ? static_cast<uint64_t>(v) : 0u;
        }
        FPackageResult pres = PackageProject(popts);
        if (!pres.ok) return fail(pres.error);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"package_id\":\"" << pres.package_id.ToString()
           << "\",\"output_dir\":\"" << EscapeJsonStr(pres.output_dir)
           << "\",\"manifest_path\":\"" << EscapeJsonStr(pres.manifest_path)
           << "\",\"launcher_path\":\"" << EscapeJsonStr(pres.launcher_path)
           << "\",\"packaged_files\":" << pres.packaged_files
           << ",\"iostore_entries\":" << pres.iostore_entries
           << ",\"total_output_bytes\":" << pres.total_output_bytes
           << ",\"elapsed_seconds\":" << pres.elapsed_seconds << "}";
        return ss.str();
    }

    // 58. introspect_runtime
    if (tool_name == "introspect_runtime") {
        const FWorldLightInventory light_inv = Renderer::InspectWorldLights(world_);
        uint32_t bp_runtimes = 0;
        if (world_) {
            for (AActor* a : world_->Actors) {
                if (!a) continue;
                for (UActorComponent* c : a->OwnedComponents) {
                    if (Cast<UVioBlueprintRuntimeComponent>(c)) bp_runtimes++;
                }
            }
        }
        IRHIDevice* dev = (renderer_ && renderer_->Device()) ? renderer_->Device() : nullptr;
        std::ostringstream ss;
        ss << "{\"ok\":true"
           << ",\"actors\":" << (world_ ? world_->Actors.Num() : 0)
           << ",\"scene_components\":" << (world_ ? world_->SceneComponents.Num() : 0)
           << ",\"primitive_components\":" << (world_ ? world_->PrimitiveComponents.Num() : 0)
           << ",\"lights\":{\"directional\":" << light_inv.world.directional
           << ",\"point\":" << light_inv.world.point
           << ",\"spot\":" << light_inv.world.spot
           << ",\"rect\":" << light_inv.world.rect
           << ",\"sky\":" << light_inv.world.sky
           << ",\"total\":" << light_inv.world.Total() << "}"
           << ",\"active_render_lights\":{\"directional\":" << light_inv.active_render.directional
           << ",\"point\":" << light_inv.active_render.point
           << ",\"spot\":" << light_inv.active_render.spot
           << ",\"rect\":" << light_inv.active_render.rect
           << ",\"sky\":" << light_inv.active_render.sky
           << ",\"total\":" << light_inv.active_render.Total()
           << ",\"clustered_lights_mode\":" << light_inv.clustered_lights_mode
           << ",\"clustered_lights_active\":" << (light_inv.clustered_lights_active ? "true" : "false") << "}"
           << ",\"blueprint_runtimes\":" << bp_runtimes
           << ",\"vioscript_natives\":" << VioScriptVM::Get().RegisteredNativeCount()
           << ",\"pending_async_shaders\":" << (renderer_ ? renderer_->PendingAsyncShaderCount() : 0u)
           << ",\"rss_mb\":" << GetProcessRSSMB()
           << ",\"project_loaded\":" << (project_session_state_.has_loaded_project ? "true" : "false")
           << "," << FormatSessionCompletenessFieldsJson()
           << ",\"rhi\":{";
        if (dev) {
            const GpuRayTracingCapabilities rt_cap = dev->GetRayTracingCapabilities();
            const GpuRtStats rt_st = renderer_ ? renderer_->GetLastRtStats() : GpuRtStats{};
            const bool has_tlas = dev->HasRayTracingTLAS();
            ss << "\"device_name\":\"" << EscapeJsonStr(dev->DeviceName()) << "\""
               << ",\"hardware_raytracing\":" << (rt_cap.HasDedicatedAcceleration() ? "true" : "false")
               << ",\"raytracing_api_supported\":" << (rt_cap.api_supported ? "true" : "false")
               << ",\"dedicated_raytracing_hardware\":" << (rt_cap.HasDedicatedAcceleration() ? "true" : "false")
               << ",\"raytracing_acceleration_tier\":\"" << RayTracingAccelerationTierName(rt_cap.acceleration_tier) << "\""
               << ",\"raytracing_api\":\"" << EscapeJsonStr(rt_cap.api_name) << "\""
               << ",\"raytracing_acceleration_reason\":\"" << EscapeJsonStr(rt_cap.acceleration_reason) << "\""
               << ",\"has_rt_tlas\":" << (has_tlas ? "true" : "false")
               << ",\"ray_tracing\":{\"api_supported\":" << (rt_cap.api_supported ? "true" : "false")
               << ",\"dedicated_hardware\":" << (rt_cap.HasDedicatedAcceleration() ? "true" : "false")
               << ",\"acceleration_tier\":\"" << RayTracingAccelerationTierName(rt_cap.acceleration_tier) << "\""
               << ",\"api\":\"" << EscapeJsonStr(rt_cap.api_name) << "\""
               << ",\"acceleration_reason\":\"" << EscapeJsonStr(rt_cap.acceleration_reason) << "\""
               << ",\"has_tlas\":" << (has_tlas ? "true" : "false")
               << ",\"pass_enabled\":" << (rt_st.pass_enabled ? "true" : "false")
               << ",\"quality_tier\":\"" << RayTracingQualityTierName(rt_st.quality_tier) << "\""
               << ",\"quality_reason\":\"" << EscapeJsonStr(rt_st.selection_reason) << "\""
               << ",\"resolution_divisor\":" << rt_st.resolution_divisor
               << ",\"internal_width\":" << rt_st.internal_width
               << ",\"internal_height\":" << rt_st.internal_height
               << ",\"display_width\":" << rt_st.display_width
               << ",\"display_height\":" << rt_st.display_height
               << ",\"max_rays_per_internal_sample\":" << rt_st.max_rays_per_internal_sample
               << ",\"max_rays_per_pixel\":" << rt_st.max_rays_per_pixel
               << ",\"max_rays_per_display_pixel_avg\":" << rt_st.max_rays_per_display_pixel_avg
               << ",\"sky_visibility_rays_per_sample\":" << rt_st.sky_visibility_rays_per_sample
               << ",\"short_ao_rays_per_sample\":" << rt_st.short_ao_rays_per_sample
               << ",\"shadow_rays_per_pixel\":" << rt_st.shadow_rays_per_pixel
               << ",\"reflection_rays_per_pixel\":" << rt_st.reflection_rays_per_pixel
               << ",\"max_reflection_bounces\":" << rt_st.max_reflection_bounces
               << ",\"gi_candidates_per_pixel\":" << rt_st.gi_candidates_per_pixel
               << ",\"secondary_visibility_rays_per_sample\":" << rt_st.secondary_visibility_rays_per_sample
               << ",\"max_bounces\":" << rt_st.max_bounces
               << ",\"multibounce_enabled\":" << (rt_st.multibounce_enabled ? "true" : "false")
               << ",\"restir_enabled\":" << (rt_st.restir_enabled ? "true" : "false")
               << ",\"denoise_enabled\":" << (rt_st.denoise_enabled ? "true" : "false")
               << ",\"measured_gpu_ms\":" << rt_st.measured_gpu_ms
               << ",\"quality_transition_count\":" << rt_st.quality_transition_count
               << ",\"auto_transition_count\":" << rt_st.auto_transition_count
               << ",\"grid_resize_count\":" << rt_st.grid_resize_count
               << ",\"last_transition_reason\":\"" << EscapeJsonStr(rt_st.last_transition_reason) << "\""
               << ",\"rejected_higher_tier_cost_ms\":" << rt_st.rejected_higher_tier_cost_ms
               << ",\"blas_built_total\":" << rt_st.blas_built_total
               << ",\"blas_built_this_frame\":" << rt_st.blas_built_this_frame
               << ",\"tlas_instances\":" << rt_st.tlas_instances << "}"
               << ",\"mesh_shaders\":" << (dev->SupportsMeshShaders() ? "true" : "false")
               << ",\"indirect_draw\":" << (dev->SupportsIndirectDraw() ? "true" : "false")
               << ",\"async_compute\":" << (dev->SupportsAsyncCompute() ? "true" : "false")
               << ",\"temporal_upscaler\":" << (dev->SupportsTemporalUpscaler() ? "true" : "false")
               << ",\"scene_depth_readback\":" << ((renderer_ && renderer_->SupportsSceneDepthReadback()) ? "true" : "false")
               << ",\"custom_skinned_geometry\":" << ((renderer_ && renderer_->SupportsCustomSkinnedGeometry()) ? "true" : "false")
               << ",\"native_view_extensions\":" << ((renderer_ && renderer_->SupportsNativeViewExtensions()) ? "true" : "false")
               << ",\"registered_view_extensions\":" << (renderer_ ? renderer_->ViewExtensionCount() : 0u)
               << ",\"render_scale\":" << dev->GetRenderScale()
               << ",\"shader_cache_hit\":" << (dev->WasLastShaderCacheHit() ? "true" : "false")
               << ",\"last_gpu_ms\":" << dev->LastFrameGpuMs()
               << ",\"gpu_mb\":" << (static_cast<double>(dev->AllocatedGpuBytes()) / (1024.0 * 1024.0));
            const auto ts = renderer_->TextureStreamingPool().GetStats();
            const auto ind = dev->LastGpuDrivenStats();
            const auto vb = dev->LastVisBufStats();
            ss << ",\"texture_streaming\":{\"budget_mb\":" << (static_cast<double>(ts.budget_bytes) / (1024.0 * 1024.0))
               << ",\"resident_mb\":" << (static_cast<double>(ts.resident_bytes) / (1024.0 * 1024.0))
               << ",\"resident_count\":" << ts.resident_count
               << ",\"trimmed_texture_count\":" << ts.trimmed_texture_count
               << ",\"mip_trim_count\":" << ts.mip_trim_count
               << ",\"mip_promote_count\":" << ts.mip_promote_count
               << ",\"saved_vram_mb\":" << (static_cast<double>(ts.saved_vram_bytes) / (1024.0 * 1024.0)) << "}"
               << ",\"async_compute_active\":" << (ind.async_compute_active ? "true" : "false")
               << ",\"async_compute_dispatches\":" << ind.async_compute_dispatches
               << ",\"visbuf\":{\"binned_tile_count\":" << vb.binned_tile_count
               << ",\"empty_tile_count\":" << vb.empty_tile_count
               << ",\"bindless_texture_count\":" << vb.bindless_texture_count
               << ",\"culled_cluster_count\":" << vb.culled_cluster_count
               << ",\"lod_selected_cluster_count\":" << vb.lod_selected_cluster_count
               << ",\"pool_compactions\":" << vb.pool_compactions << "}";
        } else {
            ss << "\"device_name\":\"None\"";
            if (renderer_ && !renderer_->LastInitError().empty()) {
                ss << ",\"init_error\":\"" << EscapeJsonStr(renderer_->LastInitError()) << "\"";
            }
        }
        ss << "}}";
        return ss.str();
    }

    // 59. render_hardware_benchmark
    if (tool_name == "render_hardware_benchmark") {
        if (!renderer_ready_ || !renderer_ || !world_) {
            if (renderer_ && !renderer_->LastInitError().empty()) {
                return fail("GPU renderer initialization failed: " + renderer_->LastInitError());
            }
            return fail("Renderer not initialized");
        }
        int frames = std::clamp(static_cast<int>(GetNum(args, "frames", 30)), 1, 300);
        int warmup = std::clamp(static_cast<int>(GetNum(args, "warmup_frames", 2)), 0, 20);
        const bool explicit_prof = GetBool(args, "explicit_profiling", false);
        const bool include_encoders = GetBool(args, "include_encoders", true);
        void* layer = window_ ? window_->GetNativeHandle() : nullptr;

        ScopedExplicitGpuProfiling prof_guard(renderer_->Device(), explicit_prof);

        for (int i = 0; i < warmup; ++i) {
            FrameMetrics fm{};
            renderer_->RenderWorld(world_, hud_, layer, fm);
        }

        std::vector<double> cpu_ms_list;
        std::vector<double> gpu_ms_list;
        cpu_ms_list.reserve(static_cast<size_t>(frames));
        gpu_ms_list.reserve(static_cast<size_t>(frames));
        const uint64_t seq_start = (renderer_->Device() ? renderer_->Device()->SubmittedFrameSequence() : 0u) + 1u;
        FrameMetrics last{};
        for (int i = 0; i < frames; ++i) {
            FrameMetrics fm{};
            if (!renderer_->RenderWorld(world_, hud_, layer, fm)) {
                return fail("RenderWorld failed during hardware benchmark");
            }
            cpu_ms_list.push_back(fm.render_ms);
            gpu_ms_list.push_back(fm.gpu_ms);
            last = fm;
        }
        const uint64_t seq_end = renderer_->Device() ? renderer_->Device()->SubmittedFrameSequence() : 0u;
        if (renderer_->Device() && seq_end >= seq_start) {
            std::vector<double> hw_gpu_ms;
            if (renderer_->Device()->CollectCompletedGpuFrameTimes(seq_start, seq_end, hw_gpu_ms) &&
                !hw_gpu_ms.empty()) {
                gpu_ms_list = std::move(hw_gpu_ms);
            }
        }
        last_metrics_ = last;

        auto statsOf = [](std::vector<double>& v, double& out_avg, double& out_min,
                          double& out_p95, double& out_p99, double& out_max) {
            if (v.empty()) { out_avg = out_min = out_p95 = out_p99 = out_max = 0.0; return; }
            std::sort(v.begin(), v.end());
            double sum = 0.0;
            for (double x : v) sum += x;
            out_avg = sum / static_cast<double>(v.size());
            out_min = v.front();
            out_max = v.back();
            const size_t n = v.size();
            const size_t p95_i = std::min(n - 1u, static_cast<size_t>(std::max<double>(1.0, std::ceil(0.95 * static_cast<double>(n))) - 1.0));
            const size_t p99_i = std::min(n - 1u, static_cast<size_t>(std::max<double>(1.0, std::ceil(0.99 * static_cast<double>(n))) - 1.0));
            out_p95 = v[p95_i];
            out_p99 = v[p99_i];
        };
        double avg_cpu = 0, min_cpu = 0, p95_cpu = 0, p99_cpu = 0, max_cpu = 0;
        double avg_gpu = 0, min_gpu = 0, p95_gpu = 0, p99_gpu = 0, max_gpu = 0;
        statsOf(cpu_ms_list, avg_cpu, min_cpu, p95_cpu, p99_cpu, max_cpu);
        statsOf(gpu_ms_list, avg_gpu, min_gpu, p95_gpu, p99_gpu, max_gpu);
        double fps = (avg_cpu > 1e-4) ? (1000.0 / avg_cpu) : 0.0;

        const GpuFrameTimingSummary timing_sum = renderer_->Device() ? renderer_->Device()->LastFrameTimingSummary() : GpuFrameTimingSummary{};
        auto passes = renderer_->Device() ? renderer_->Device()->LastPassTimings() : std::vector<PassTimingEntry>{};
        std::ostringstream ss;
        ss << "{\"ok\":true,\"frames\":" << frames
           << ",\"avg_cpu_ms\":" << avg_cpu
           << ",\"min_cpu_ms\":" << min_cpu
           << ",\"p95_cpu_ms\":" << p95_cpu
           << ",\"p99_cpu_ms\":" << p99_cpu
           << ",\"max_cpu_ms\":" << max_cpu
           << ",\"worst_cpu_ms\":" << max_cpu
           << ",\"avg_gpu_ms\":" << avg_gpu
           << ",\"min_gpu_ms\":" << min_gpu
           << ",\"p95_gpu_ms\":" << p95_gpu
           << ",\"p99_gpu_ms\":" << p99_gpu
           << ",\"max_gpu_ms\":" << max_gpu
           << ",\"worst_gpu_ms\":" << max_gpu
           << ",\"cpu_submission_ms\":{\"avg\":" << avg_cpu
           << ",\"min\":" << min_cpu
           << ",\"p95\":" << p95_cpu
           << ",\"p99\":" << p99_cpu
           << ",\"max\":" << max_cpu << "}"
           << ",\"gpu_completion_ms\":{\"avg\":" << avg_gpu
           << ",\"min\":" << min_gpu
           << ",\"p95\":" << p95_gpu
           << ",\"p99\":" << p99_gpu
           << ",\"max\":" << max_gpu << "}"
           << ",\"async_meshlet_pending\":" << renderer_->PendingAsyncMeshletCount()
           << ",\"async_meshlet_published\":" << renderer_->PublishedAsyncMeshletCount()
           << ",\"fps\":" << fps
           << ",\"draw_calls\":" << last.draw_calls
           << ",\"draws_culled\":" << last.draws_culled
           << ",\"triangles\":" << last.triangles
           << ",\"rss_mb\":" << last.rss_mb
           << ",\"gpu_mb\":" << last.gpu_mb
           << ",\"timing_source\":\"" << GpuPassTimingSourceName(timing_sum.source)
           << "\",\"timing_coverage\":\"" << GpuPassTimingCoverageName(timing_sum.coverage)
           << "\",\"explicit_profiling_active\":" << (timing_sum.explicit_profiling_active ? "true" : "false")
           << ",\"timing_summary\":";
        AppendFrameTimingSummaryJson(ss, timing_sum);
        ss << ",\"passes\":[";
        for (size_t i = 0; i < passes.size(); ++i) {
            if (i > 0) ss << ",";
            AppendPassTimingJson(ss, passes[i], include_encoders);
        }
        ss << "]}";
        return ss.str();
    }

    // 76. hot_reload_module
    if (tool_name == "hot_reload_module") {
        std::string lib_path = GetStr(args, "module_lib_path");
        if (lib_path.empty()) return fail("module_lib_path is required");
        bool migrate = GetBool(args, "migrate_actors", true);
        HotReloadResult hr = ReloadGameModule(world_, lib_path, migrate);
        if (!hr.ok) return fail(hr.error);
        std::ostringstream ss;
        ss << "{\"ok\":true"
           << ",\"loaded_copy_path\":\"" << EscapeJsonStr(hr.loaded_copy_path) << "\""
           << ",\"classes_refreshed\":" << hr.classes_refreshed
           << ",\"actors_migrated\":" << hr.actors_migrated << "}";
        return ss.str();
    }

    // 77. profiler_export_trace
    if (tool_name == "profiler_export_trace") {
        std::string path = GetStr(args, "path");
        if (path.empty()) { std::error_code tmp_ec; path = (fs::temp_directory_path(tmp_ec) / "ooo_trace.json").string(); }
        size_t ev_count = 0;
        if (!Telemetry::Get().ExportChromeTraceJson(path, &ev_count)) {
            return fail("Failed to write Perfetto/Chrome trace JSON to: " + path);
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"path\":\"" << EscapeJsonStr(path) << "\",\"event_count\":" << ev_count << "}";
        return ss.str();
    }

    // 78. profiler_pass_breakdown
    if (tool_name == "profiler_pass_breakdown") {
        const bool explicit_prof = GetBool(args, "explicit_profiling", false);
        const bool render_fresh = GetBool(args, "render_fresh_frame", false) || explicit_prof;
        const bool include_encoders = GetBool(args, "include_encoders", explicit_prof);
        if (render_fresh && renderer_ready_ && renderer_ && world_) {
            ScopedExplicitGpuProfiling prof_guard(renderer_->Device(), explicit_prof);
            FrameMetrics fm{};
            renderer_->RenderWorld(world_, hud_, window_ ? window_->GetNativeHandle() : nullptr, fm);
            if (renderer_->Device()) renderer_->Device()->WaitForGpuPassTimings();
            last_metrics_ = fm;
        }
        auto passes = (renderer_ && renderer_->Device()) ? renderer_->Device()->LastPassTimings() : std::vector<PassTimingEntry>{};
        const GpuFrameTimingSummary timing_sum = (renderer_ && renderer_->Device()) ? renderer_->Device()->LastFrameTimingSummary() : GpuFrameTimingSummary{};
        const auto anim_hist = GetSkinnedAnimThrottleHistogram();
        const GpuIndirectStats gpu_ind = (renderer_ && renderer_->Device()) ? renderer_->Device()->LastGpuDrivenStats() : GpuIndirectStats{};
        const GpuRvtStats rvt_st = renderer_ ? renderer_->GetLastRvtStats() : GpuRvtStats{};
        const GpuRtStats rt_st = renderer_ ? renderer_->GetLastRtStats() : GpuRtStats{};
        const size_t phys_rigid = world_ ? world_->PhysicsSim.BodyCount() : 0u;
        const size_t phys_art_bodies = world_ ? world_->GetArticulatedPhysics().BodyCount() : 0u;
        const size_t phys_art_joints = world_ ? world_->GetArticulatedPhysics().JointCount() : 0u;
        const bool net_active = (net_driver_ != nullptr && IsValid(net_driver_));

        std::ostringstream ss;
        ss << "{\"ok\":true"
           << ",\"frame_ms\":" << last_metrics_.render_ms
           << ",\"gpu_ms\":" << last_metrics_.gpu_ms
           << ",\"draw_calls\":" << last_metrics_.draw_calls
           << ",\"draws_culled\":" << last_metrics_.draws_culled
           << ",\"triangles\":" << last_metrics_.triangles
           << ",\"rss_mb\":" << GetProcessRSSMB()
           << ",\"gpu_mb\":" << ((renderer_ && renderer_->Device()) ? (static_cast<double>(renderer_->Device()->AllocatedGpuBytes()) / (1024.0 * 1024.0)) : 0.0)
           << ",\"gpu_driven\":{\"direct_submitted\":" << gpu_ind.direct_submitted
           << ",\"indirect_submitted\":" << gpu_ind.indirect_submitted
           << ",\"indirect_visible\":" << gpu_ind.indirect_visible
           << ",\"indirect_culled\":" << gpu_ind.indirect_culled
           << ",\"indirect_buckets\":" << gpu_ind.indirect_buckets
           << ",\"persistent_scene_slots\":" << gpu_ind.persistent_scene_slots
           << ",\"vsm_draws_submitted\":" << gpu_ind.vsm_draws_submitted
           << ",\"vsm_draws_culled\":" << gpu_ind.vsm_draws_culled
           << ",\"two_phase_retested\":" << gpu_ind.two_phase_retested
           << ",\"two_phase_rescued\":" << gpu_ind.two_phase_rescued
           << ",\"meshlet_draws_submitted\":" << gpu_ind.meshlet_draws_submitted
           << ",\"meshlet_custom_pso_draws\":" << gpu_ind.meshlet_custom_pso_draws
           << ",\"meshlet_groups_tested\":" << gpu_ind.meshlet_groups_tested
           << ",\"meshlet_indirect_dispatches\":" << gpu_ind.meshlet_indirect_dispatches
           << ",\"async_compute_active\":" << (gpu_ind.async_compute_active ? "true" : "false")
           << ",\"async_compute_dispatches\":" << gpu_ind.async_compute_dispatches << "}"
           << ",\"ray_tracing\":{\"api_supported\":" << (rt_st.capabilities.api_supported ? "true" : "false")
           << ",\"dedicated_hardware\":" << (rt_st.capabilities.HasDedicatedAcceleration() ? "true" : "false")
           << ",\"acceleration_tier\":\"" << RayTracingAccelerationTierName(rt_st.capabilities.acceleration_tier) << "\""
           << ",\"api\":\"" << EscapeJsonStr(rt_st.capabilities.api_name) << "\""
           << ",\"acceleration_reason\":\"" << EscapeJsonStr(rt_st.capabilities.acceleration_reason) << "\""
           << ",\"has_tlas\":" << (rt_st.has_tlas ? "true" : "false")
           << ",\"pass_enabled\":" << (rt_st.pass_enabled ? "true" : "false")
           << ",\"quality_tier\":\"" << RayTracingQualityTierName(rt_st.quality_tier) << "\""
           << ",\"quality_reason\":\"" << EscapeJsonStr(rt_st.selection_reason) << "\""
           << ",\"resolution_divisor\":" << rt_st.resolution_divisor
           << ",\"internal_width\":" << rt_st.internal_width
           << ",\"internal_height\":" << rt_st.internal_height
           << ",\"display_width\":" << rt_st.display_width
           << ",\"display_height\":" << rt_st.display_height
           << ",\"max_rays_per_internal_sample\":" << rt_st.max_rays_per_internal_sample
           << ",\"max_rays_per_pixel\":" << rt_st.max_rays_per_pixel
           << ",\"max_rays_per_display_pixel_avg\":" << rt_st.max_rays_per_display_pixel_avg
           << ",\"sky_visibility_rays_per_sample\":" << rt_st.sky_visibility_rays_per_sample
           << ",\"short_ao_rays_per_sample\":" << rt_st.short_ao_rays_per_sample
           << ",\"shadow_rays_per_pixel\":" << rt_st.shadow_rays_per_pixel
           << ",\"reflection_rays_per_pixel\":" << rt_st.reflection_rays_per_pixel
           << ",\"max_reflection_bounces\":" << rt_st.max_reflection_bounces
           << ",\"gi_candidates_per_pixel\":" << rt_st.gi_candidates_per_pixel
           << ",\"secondary_visibility_rays_per_sample\":" << rt_st.secondary_visibility_rays_per_sample
           << ",\"max_bounces\":" << rt_st.max_bounces
           << ",\"multibounce_enabled\":" << (rt_st.multibounce_enabled ? "true" : "false")
           << ",\"restir_enabled\":" << (rt_st.restir_enabled ? "true" : "false")
           << ",\"denoise_enabled\":" << (rt_st.denoise_enabled ? "true" : "false")
           << ",\"quality_transition_count\":" << rt_st.quality_transition_count
           << ",\"auto_transition_count\":" << rt_st.auto_transition_count
           << ",\"grid_resize_count\":" << rt_st.grid_resize_count
           << ",\"last_transition_reason\":\"" << EscapeJsonStr(rt_st.last_transition_reason) << "\""
           << ",\"rejected_higher_tier_cost_ms\":" << rt_st.rejected_higher_tier_cost_ms
           << ",\"blas_built_total\":" << rt_st.blas_built_total
           << ",\"blas_built_this_frame\":" << rt_st.blas_built_this_frame
           << ",\"tlas_instances\":" << rt_st.tlas_instances
           << ",\"rt_active\":" << (rt_st.rt_active ? "true" : "false") << "}"
           << ",\"rvt\":{\"gpu_feedback_entries\":" << rvt_st.gpu_feedback_entries
           << ",\"tiles_requested\":" << rvt_st.tiles_requested
           << ",\"tiles_baked\":" << rvt_st.tiles_baked
           << ",\"tiles_resident\":" << rvt_st.tiles_resident
           << ",\"tiles_evicted\":" << rvt_st.tiles_evicted << "}"
           << ",\"timing_source\":\"" << GpuPassTimingSourceName(timing_sum.source)
           << "\",\"timing_coverage\":\"" << GpuPassTimingCoverageName(timing_sum.coverage)
           << "\",\"explicit_profiling_active\":" << (timing_sum.explicit_profiling_active ? "true" : "false")
           << ",\"timing_summary\":";
        AppendFrameTimingSummaryJson(ss, timing_sum);
        ss << ",\"passes\":[";
        for (size_t i = 0; i < passes.size(); ++i) {
            if (i > 0) ss << ",";
            AppendPassTimingJson(ss, passes[i], include_encoders);
        }
        ss << "],\"audio\":{\"active_voices\":" << AudioEngine::Get().ActiveVoiceCount()
           << ",\"realtime_running\":" << (AudioEngine::Get().IsOutputDeviceRunning() ? "true" : "false") << "}"
           << ",\"physics\":{\"rigid_bodies\":" << phys_rigid
           << ",\"articulated_bodies\":" << phys_art_bodies
           << ",\"articulated_joints\":" << phys_art_joints << "}"
           << ",\"anim_throttle\":{\"full_1x\":" << anim_hist.full_1x
           << ",\"half_2x\":" << anim_hist.half_2x
           << ",\"quarter_4x\":" << anim_hist.quarter_4x
           << ",\"culled_0x\":" << anim_hist.culled_0x << "}"
           << ",\"net\":{\"active\":" << (net_active ? "true" : "false")
           << ",\"bound_port\":" << (net_active ? net_driver_->GetBoundUdpPort() : 0)
           << ",\"connected_clients\":" << (net_active ? net_driver_->GetConnectedClientCount() : 0u)
           << ",\"tx_packets\":" << (net_active ? net_driver_->GetTxPacketCount() : 0u)
           << ",\"rx_packets\":" << (net_active ? net_driver_->GetRxPacketCount() : 0u) << "}}";
        return ss.str();
    }

    // 79. playtest_run
    if (tool_name == "playtest_run") {
        auto steps_val = FindJsonField(args, "steps");
        if (!steps_val.IsValid() || steps_val->Type != EJson::Array) {
            return fail("steps array is required");
        }
        const auto& steps = steps_val->AsArray();
        int assertions_passed = 0;
        int assertions_failed = 0;
        int steps_run = 0;
        std::ostringstream res_arr;
        res_arr << "[";

        for (int32 si = 0; si < steps.Num(); ++si) {
            if (!steps[si].IsValid() || steps[si]->Type != EJson::Object) continue;
            auto sobj = steps[si]->AsObject();
            const std::string op = GetStr(sobj, "op");
            const double t0 = FPlatformTime::Seconds();
            bool step_ok = true;
            std::string detail;
            if (op == "world_tick" || op == "input_key" || op == "mouse_move" ||
                op == "actor_spawn" || op == "console_command" || op == "camera_set_view") {
                bool sub_err = false;
                std::string dummy_img;
                const std::string mapped_tool = (op == "input_key" || op == "mouse_move")
                    ? "input_send" : op;
                detail = DispatchToolCallObject(mapped_tool, sobj, sub_err, dummy_img);
                step_ok = !sub_err;
            } else if (op == "capture") {
                bool sub_err = false;
                std::string dummy_img;
                detail = DispatchToolCallObject("render_frame_and_capture", sobj, sub_err, dummy_img);
                step_ok = !sub_err;
            } else if (op == "assert_actor") {
                Uuid7 aid;
                AActor* found = nullptr;
                const std::string id_str = GetStr(sobj, "actor_id");
                if (Uuid7::FromString(id_str, aid)) {
                    found = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
                }
                const bool expect_exists = GetBool(sobj, "exists", true);
                step_ok = (expect_exists == (found != nullptr && !found->IsGarbage() && !found->IsActorBeingDestroyed()));
                if (step_ok && found) {
                    FVector near_pt;
                    if (GetVec3(sobj, "near", near_pt)) {
                        const double max_d = GetNum(sobj, "max_dist_cm", 200.0);
                        const double dist = FVector::Distance(found->GetActorLocation(), near_pt);
                        step_ok = (dist <= max_d);
                        detail = "dist_cm=" + std::to_string(dist);
                    }
                }
                if (step_ok) ++assertions_passed; else ++assertions_failed;
            } else if (op == "assert_visual_diff") {
                const std::string pa = GetStr(sobj, "image_a");
                const std::string pb = GetStr(sobj, "image_b");
                const double min_ssim = GetNum(sobj, "min_ssim", 0.0);
                const double max_ssim = GetNum(sobj, "max_ssim", 1.01);
                std::vector<uint8_t> raw_a, raw_b, rgba_a, rgba_b;
                int wa = 0, ha = 0, wb = 0, hb = 0;
                if (ReadFileBytes(pa, raw_a) && ReadFileBytes(pb, raw_b) &&
                    DecodePngToRGBA8(raw_a.data(), raw_a.size(), wa, ha, rgba_a) &&
                    DecodePngToRGBA8(raw_b.data(), raw_b.size(), wb, hb, rgba_b) &&
                    wa == wb && ha == hb) {
                    auto diff = ComputeImageVisualDiff(rgba_a.data(), rgba_b.data(), wa, ha);
                    step_ok = (diff.ssim >= min_ssim && diff.ssim <= max_ssim);
                    detail = "ssim=" + std::to_string(diff.ssim);
                } else {
                    step_ok = false;
                    detail = "failed_to_load_pngs";
                }
                if (step_ok) ++assertions_passed; else ++assertions_failed;
            } else if (op == "assert_perf") {
                const double max_ms = GetNum(sobj, "max_frame_ms", 50.0);
                if (renderer_ready_ && renderer_ && world_) {
                    FrameMetrics fm{};
                    renderer_->RenderWorld(world_, hud_, window_ ? window_->GetNativeHandle() : nullptr, fm);
                    last_metrics_ = fm;
                }
                step_ok = (last_metrics_.render_ms <= max_ms);
                detail = "frame_ms=" + std::to_string(last_metrics_.render_ms);
                if (step_ok) ++assertions_passed; else ++assertions_failed;
            } else {
                step_ok = false;
                detail = "unknown_op:" + op;
            }

            const double ms = (FPlatformTime::Seconds() - t0) * 1000.0;
            if (steps_run > 0) res_arr << ",";
            res_arr << "{\"index\":" << si
                    << ",\"op\":\"" << EscapeJsonStr(op)
                    << "\",\"ok\":" << (step_ok ? "true" : "false")
                    << ",\"ms\":" << ms
                    << ",\"detail\":\"" << EscapeJsonStr(detail) << "\"}";
            ++steps_run;
        }
        res_arr << "]";

        std::ostringstream ss;
        ss << "{\"ok\":" << (assertions_failed == 0 ? "true" : "false")
           << ",\"steps_run\":" << steps_run
           << ",\"assertions_passed\":" << assertions_passed
           << ",\"assertions_failed\":" << assertions_failed
           << ",\"results\":" << res_arr.str() << "}";
        return ss.str();
    }

    // 80. project_rebuild_and_hot_reload
    if (tool_name == "project_rebuild_and_hot_reload") {
        std::string uproj = GetStr(args, "uproject_path");
        if (uproj.empty()) uproj = config_.uproject_path;
        if (uproj.empty()) return fail("uproject_path is required (or load a project first)");
        const bool migrate = GetBool(args, "migrate_actors", true);

        const double t0 = FPlatformTime::Seconds();
        std::string build_err;
        bool rebuilt = false;
        std::vector<FBuildUnitFailure> build_failures;
        std::string mod_dir = ResolveOrBuildProjectModules(uproj, "", &build_err, &rebuilt, &build_failures);
        const double build_s = FPlatformTime::Seconds() - t0;
        if (mod_dir.empty()) {
            out_is_error = true;
            std::ostringstream ef;
            ef << "{\"ok\":false,\"error\":\""
               << EscapeJsonStr(build_err.empty() ? "Out-of-tree project build failed" : build_err) << "\"";
            if (!build_failures.empty()) {
                ef << ",\"failures\":[";
                for (size_t fi = 0; fi < build_failures.size(); ++fi) {
                    if (fi > 0) ef << ",";
                    const auto& f = build_failures[fi];
                    const char* st = (f.status_kind == EBuildProcessStatusKind::Exited) ? "exited"
                        : (f.status_kind == EBuildProcessStatusKind::Signaled ? "signaled" : "launch_failed");
                    ef << "{\"source\":\"" << EscapeJsonStr(f.source_path)
                       << "\",\"phase\":\"" << EscapeJsonStr(f.phase)
                       << "\",\"status\":\"" << st
                       << "\",\"exit_code\":" << f.exit_code
                       << ",\"signal\":" << f.signal_number
                       << ",\"diagnostic\":\"" << EscapeJsonStr(f.diagnostic) << "\"}";
                }
                ef << "]";
            }
            ef << "}";
            return ef.str();
        }

        // Deterministically resolve runtime modules listed in .uproject (instead of arbitrary directory order)
#if defined(__APPLE__)
        const std::string shlib_prefix = "lib";
        const std::string shlib_ext = ".dylib";
#elif defined(_WIN32)
        const std::string shlib_prefix = "";
        const std::string shlib_ext = ".dll";
#else
        const std::string shlib_prefix = "lib";
        const std::string shlib_ext = ".so";
#endif
        std::vector<std::string> lib_paths;
        {
            FString uproj_json;
            TSharedPtr<FJsonObject> uproj_root;
            if (FFileHelper::LoadFileToString(uproj_json, uproj.c_str()) &&
                FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(uproj_json), uproj_root) && uproj_root) {
                const auto& mods = uproj_root->GetArrayField(TEXT("Modules"));
                std::error_code ec;
                for (int32 mi = 0; mi < mods.Num(); ++mi) {
                    if (!mods[mi] || mods[mi]->Type != EJson::Object) continue;
                    auto mo = mods[mi]->AsObject();
                    const std::string mname = mo->GetStringField(TEXT("Name")).Std();
                    const std::string mtype = mo->GetStringField(TEXT("Type")).Std();
                    if (mname.empty()) continue;
                    if (!mtype.empty() && mtype != "Runtime" && mtype != "RuntimeNoCommandlet" &&
                        mtype != "RuntimeAndProgram" && mtype != "ClientOnly" && mtype != "ClientOnlyNoCommandlet" &&
                        mtype != "ServerOnly") {
                        continue;
                    }
                    fs::path lp = fs::path(mod_dir) / (shlib_prefix + mname + shlib_ext);
                    if (fs::is_regular_file(lp, ec)) lib_paths.push_back(lp.string());
                }
            }
        }
        if (lib_paths.empty()) {
            std::error_code ec;
            for (const auto& de : fs::directory_iterator(mod_dir, ec)) {
                if (!de.is_regular_file()) continue;
                const std::string ext = de.path().extension().string();
                if (ext == ".dylib" || ext == ".so" || ext == ".dll") {
                    lib_paths.push_back(de.path().string());
                    break;
                }
            }
        }
        if (lib_paths.empty()) return fail("No compiled module library found in " + mod_dir);

        int total_classes = 0;
        int total_migrated = 0;
        std::string last_loaded_copy;
        std::vector<std::string> reloaded_modules;
        for (const auto& lp : lib_paths) {
            HotReloadResult hr = ReloadGameModule(world_, lp, migrate);
            if (!hr.ok) return fail(hr.error);
            total_classes += hr.classes_refreshed;
            total_migrated += hr.actors_migrated;
            last_loaded_copy = hr.loaded_copy_path;
            reloaded_modules.push_back(hr.loaded_copy_path);
        }

        std::ostringstream ss;
        ss << "{\"ok\":true"
           << ",\"rebuilt\":" << (rebuilt ? "true" : "false")
           << ",\"build_s\":" << build_s
           << ",\"module_dir\":\"" << EscapeJsonStr(mod_dir) << "\""
           << ",\"reloaded_module\":\"" << EscapeJsonStr(last_loaded_copy) << "\""
           << ",\"reloaded_modules\":[";
        for (size_t ri = 0; ri < reloaded_modules.size(); ++ri) {
            if (ri > 0) ss << ",";
            ss << "\"" << EscapeJsonStr(reloaded_modules[ri]) << "\"";
        }
        ss << "],\"classes_refreshed\":" << total_classes
           << ",\"migrated_actors\":" << total_migrated << "}";
        return ss.str();
    }

    // 81. material_live_update_and_diff
    if (tool_name == "material_live_update_and_diff") {
        if (!renderer_ready_ || !renderer_ || !world_) return fail("Renderer not initialized");
        Uuid7 aid;
        if (!Uuid7::FromString(GetStr(args, "actor_id"), aid)) return fail("Valid actor_id (UUIDv7) is required");
        auto* actor = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
        if (!actor || actor->IsGarbage()) return fail("Actor not found");
        const int32 mat_slot = static_cast<int32>(GetNum(args, "material_slot", 0));

        UPrimitiveComponent* target_prim = nullptr;
        for (UActorComponent* c : actor->OwnedComponents) {
            if (auto* p = Cast<UPrimitiveComponent>(c)) {
                if (p->GetMaterial(mat_slot) != nullptr) { target_prim = p; break; }
            }
        }
        if (!target_prim) return fail("Actor has no primitive component with a material at slot " + std::to_string(mat_slot));
        UMaterialInterface* mat = target_prim->GetMaterial(mat_slot);
        if (!mat) return fail("Material is null");

        std::error_code tmp_ec;
        const std::string before_path = GetStr(args, "before_path", (fs::temp_directory_path(tmp_ec) / "ooo_mat_before.png").string());
        const std::string after_path = GetStr(args, "after_path", (fs::temp_directory_path(tmp_ec) / "ooo_mat_after.png").string());
        void* layer = window_ ? window_->GetNativeHandle() : nullptr;

        FrameMetrics fm{};
        if (!renderer_->RenderWorld(world_, hud_, layer, fm) || !renderer_->SaveScreenshotPNG(before_path)) {
            return fail("Failed to capture before frame");
        }
        std::vector<uint8_t> rgba_before;
        int wb = 0, hb = 0;
        if (!renderer_->ReadbackRGBA8(rgba_before, wb, hb)) return fail("Failed readback before");

        if (auto sv = FindJsonField(args, "scalars"); sv.IsValid() && sv->Type == EJson::Object) {
            for (const auto& kv : sv->AsObject()->Values) {
                if (kv.Value.IsValid()) mat->ScalarParameters.Add(FName(kv.Key.Std().c_str()), static_cast<float>(kv.Value->AsNumber()));
            }
        }
        if (auto vv = FindJsonField(args, "vectors"); vv.IsValid() && vv->Type == EJson::Object) {
            for (const auto& kv : vv->AsObject()->Values) {
                if (kv.Value.IsValid() && kv.Value->Type == EJson::Array) {
                    const auto& a = kv.Value->AsArray();
                    if (a.Num() >= 3) {
                        FLinearColor c(static_cast<float>(a[0]->AsNumber()),
                                       static_cast<float>(a[1]->AsNumber()),
                                       static_cast<float>(a[2]->AsNumber()),
                                       a.Num() >= 4 ? static_cast<float>(a[3]->AsNumber()) : 1.0f);
                        mat->VectorParameters.Add(FName(kv.Key.Std().c_str()), c);
                    }
                }
            }
        }
        bool sw_changed = false;
        if (auto swv = FindJsonField(args, "static_switches"); swv.IsValid() && swv->Type == EJson::Object) {
            for (const auto& kv : swv->AsObject()->Values) {
                if (kv.Value.IsValid()) {
                    mat->StaticSwitchParameters.Add(FName(kv.Key.Std().c_str()), kv.Value->AsBool());
                    sw_changed = true;
                }
            }
        }

        bool recompiled = false;
        double compile_ms = 0.0;
        if (sw_changed) {
            mat->CustomShaderId = Uuid7::Nil();
            const double tc0 = FPlatformTime::Seconds();
            recompiled = renderer_->CompileMaterialGraph(mat);
            compile_ms = (FPlatformTime::Seconds() - tc0) * 1000.0;
        }

        if (!renderer_->RenderWorld(world_, hud_, layer, fm) || !renderer_->SaveScreenshotPNG(after_path)) {
            return fail("Failed to capture after frame");
        }
        last_metrics_ = fm;
        std::vector<uint8_t> rgba_after;
        int wa = 0, ha = 0;
        if (!renderer_->ReadbackRGBA8(rgba_after, wa, ha) || wa != wb || ha != hb) {
            return fail("Failed readback after");
        }

        FVioVisualDiffMetrics diff = ComputeImageVisualDiff(rgba_before.data(), rgba_after.data(), wa, ha);
        std::ostringstream ss;
        ss << "{\"ok\":true"
           << ",\"recompiled_pso\":" << (recompiled ? "true" : "false")
           << ",\"compile_ms\":" << compile_ms
           << ",\"before_path\":\"" << EscapeJsonStr(before_path) << "\""
           << ",\"after_path\":\"" << EscapeJsonStr(after_path) << "\""
           << ",\"ssim\":" << diff.ssim
           << ",\"psnr_db\":" << diff.psnr_db
           << ",\"mae\":" << diff.mae
           << ",\"max_delta\":" << diff.max_delta << "}";
        return ss.str();
    }

    // 73. project_hot_reload (Snapshot UProperty state by UUIDv7 -> Rebuild/Reload -> Restore)
    if (tool_name == "project_hot_reload") {
        std::string target = GetStr(args, "uproject_path", GetStr(args, "module_lib_path", config_.uproject_path));
        FVioModuleHotReloadReport rep = module_hot_reloader_.ReloadProjectModule(target, world_);
        if (!rep.ok) return fail(rep.error.empty() ? "Module hot-reload failed" : rep.error);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"reloaded\":true,\"version\":" << rep.version
           << ",\"classes_refreshed\":" << rep.classes_refreshed
           << ",\"restored_actors\":" << rep.restored_actors
           << ",\"dylib_path\":\"" << EscapeJsonStr(rep.dylib_path) << "\"}";
        return ss.str();
    }

    // 74. replay_record
    if (tool_name == "replay_record") {
        if (!replay_driver_) {
            replay_driver_ = NewObject<UVioReplayDriver>(world_);
            world_->ActiveReplayDriver = replay_driver_;
        }
        const std::string action = GetStr(args, "action", "start");
        const float kf = static_cast<float>(GetNum(args, "keyframe_interval_s", 1.0));
        const float dt = static_cast<float>(GetNum(args, "dt", 0.033));
        const std::string path = GetStr(args, "path", "");
        if (action == "start") {
            replay_driver_->StartRecording(world_, kf);
            replay_driver_->RecordFrame(world_, 0.0f);
        } else if (action == "step") {
            if (!replay_driver_->IsRecording()) replay_driver_->StartRecording(world_, kf);
            replay_driver_->RecordFrame(world_, dt);
        } else if (action == "stop") {
            replay_driver_->StopRecording();
        } else if (action == "save") {
            if (replay_driver_->IsRecording()) replay_driver_->StopRecording();
            if (path.empty() || !replay_driver_->SaveToFile(path)) {
                return fail("Failed to save replay to: " + path);
            }
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"recording\":" << (replay_driver_->IsRecording() ? "true" : "false")
           << ",\"frames\":" << replay_driver_->GetFrameCount()
           << ",\"keyframes\":" << replay_driver_->GetKeyframeCount()
           << ",\"duration_s\":" << replay_driver_->GetDurationSeconds() << "}";
        return ss.str();
    }

    // 75. replay_play
    if (tool_name == "replay_play") {
        if (!replay_driver_) {
            replay_driver_ = NewObject<UVioReplayDriver>(world_);
            world_->ActiveReplayDriver = replay_driver_;
        }
        const std::string path = GetStr(args, "path", "");
        if (!path.empty()) {
            if (!replay_driver_->LoadFromFile(path)) return fail("Failed to load replay: " + path);
        }
        if (!replay_driver_->IsPlaying()) replay_driver_->StartPlayback(world_);
        const double seek_t = GetNum(args, "seek_time_s", -1.0);
        if (seek_t >= 0.0) replay_driver_->SeekToTime(world_, seek_t);
        const float step_dt = static_cast<float>(GetNum(args, "step_dt", 0.0));
        if (step_dt > 0.0f) replay_driver_->TickPlayback(world_, step_dt);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"playing\":" << (replay_driver_->IsPlaying() ? "true" : "false")
           << ",\"frames\":" << replay_driver_->GetFrameCount()
           << ",\"duration_s\":" << replay_driver_->GetDurationSeconds()
           << ",\"playback_time_s\":" << replay_driver_->GetPlaybackTimeSeconds() << "}";
        return ss.str();
    }

    // 76. replay_assert_visual
    if (tool_name == "replay_assert_visual") {
        if (!renderer_ready_ || !renderer_) return fail("Renderer not initialized");
        const std::string ref_path = GetStr(args, "reference_png_path", "");
        if (ref_path.empty()) return fail("reference_png_path is required");
        const double min_ssim = GetNum(args, "min_ssim", 0.95);
        const double max_frame_ms = GetNum(args, "max_frame_ms", 0.0);
        const double max_rss_mb = GetNum(args, "max_rss_mb", 0.0);

        std::ifstream rf(ref_path, std::ios::binary);
        if (!rf) return fail("Cannot open reference PNG: " + ref_path);
        std::vector<uint8_t> ref_bytes((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
        std::vector<uint8_t> ref_rgba;
        int rw = 0, rh = 0;
        if (!DecodePngToRGBA8(ref_bytes.data(), ref_bytes.size(), rw, rh, ref_rgba)) {
            return fail("Failed to decode reference PNG: " + ref_path);
        }

        void* layer = window_ ? window_->GetNativeHandle() : nullptr;
        FrameMetrics fm{};
        if (!renderer_->RenderWorld(world_, hud_, layer, fm)) return fail("Failed to render frame for visual assertion");
        last_metrics_ = fm;

        std::vector<uint8_t> actual_rgba;
        int aw = 0, ah = 0;
        if (!renderer_->ReadbackRGBA8(actual_rgba, aw, ah) || aw != rw || ah != rh) {
            return fail("Rendered dimensions do not match reference PNG");
        }

        auto res = EvaluateReplayVisualAssertion(actual_rgba.data(), ref_rgba.data(), aw, ah,
                                                 min_ssim, max_frame_ms, fm.render_ms, max_rss_mb, GetProcessRSSMB());
        std::ostringstream ss;
        ss << "{\"ok\":true,\"passed\":" << (res.passed ? "true" : "false")
           << ",\"ssim\":" << res.ssim
           << ",\"psnr_db\":" << res.psnr_db
           << ",\"mae\":" << res.mae
           << ",\"frame_ms\":" << res.frame_ms
           << ",\"rss_mb\":" << res.rss_mb
           << ",\"summary\":\"" << EscapeJsonStr(res.summary) << "\"}";
        return ss.str();
    }

    // 77. profile_gpu_passes
    if (tool_name == "profile_gpu_passes") {
        if (!renderer_ready_ || !renderer_ || !renderer_->Device()) return fail("Renderer not initialized");
        const bool explicit_prof = GetBool(args, "explicit_profiling", false);
        const bool render_fresh = GetBool(args, "render_fresh_frame", false) || explicit_prof;
        const bool include_encoders = GetBool(args, "include_encoders", true);
        if (render_fresh) {
            ScopedExplicitGpuProfiling prof_guard(renderer_->Device(), explicit_prof);
            void* layer = window_ ? window_->GetNativeHandle() : nullptr;
            FrameMetrics fm{};
            renderer_->RenderWorld(world_, hud_, layer, fm);
            renderer_->Device()->WaitForGpuPassTimings();
            last_metrics_ = fm;
        }
        auto timings = renderer_->Device()->LastPassTimings();
        const GpuFrameTimingSummary timing_sum = renderer_->Device()->LastFrameTimingSummary();
        std::ostringstream ss;
        ss << "{\"ok\":true,\"last_frame_gpu_ms\":" << renderer_->Device()->LastFrameGpuMs()
           << ",\"render_ms\":" << last_metrics_.render_ms
           << ",\"timing_source\":\"" << GpuPassTimingSourceName(timing_sum.source)
           << "\",\"timing_coverage\":\"" << GpuPassTimingCoverageName(timing_sum.coverage)
           << "\",\"explicit_profiling_active\":" << (timing_sum.explicit_profiling_active ? "true" : "false")
           << ",\"timing_summary\":";
        AppendFrameTimingSummaryJson(ss, timing_sum);
        ss << ",\"passes\":[";
        for (size_t i = 0; i < timings.size(); ++i) {
            if (i > 0) ss << ",";
            AppendPassTimingJson(ss, timings[i], include_encoders);
        }
        ss << "]}";
        return ss.str();
    }

    // 78. profile_memory_breakdown
    if (tool_name == "profile_memory_breakdown") {
        std::unordered_map<std::string, uint64_t> by_cat;
        uint64_t total_gpu = 0;
        if (renderer_ready_ && renderer_ && renderer_->Device()) {
            for (const auto& e : renderer_->Device()->GetGpuMemoryBreakdown()) {
                by_cat[e.category] += e.bytes;
                total_gpu += e.bytes;
            }
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"process_rss_mb\":" << GetProcessRSSMB()
           << ",\"total_gpu_bytes\":" << total_gpu
           << ",\"total_gpu_mb\":" << (static_cast<double>(total_gpu) / (1024.0 * 1024.0))
           << ",\"categories\":{";
        size_t idx = 0;
        for (const auto& [cat, bytes] : by_cat) {
            if (idx++ > 0) ss << ",";
            ss << "\"" << EscapeJsonStr(cat) << "\":" << bytes;
        }
        ss << "}}";
        return ss.str();
    }

    // 79. audio_capture_wav (Track 4 — agent-verifiable audio capture + WAV export + metrics)
    if (tool_name == "audio_capture_wav") {
        const int duration_ms = std::clamp(static_cast<int>(GetNum(args, "duration_ms", 250.0)), 50, 4000);
        std::string out_path = GetStr(args, "out_path", "");
        if (out_path.empty()) { std::error_code tmp_ec; out_path = (fs::temp_directory_path(tmp_ec) / ("ooo_audio_" + Uuid7::New().ToString() + ".wav")).string(); }
        AudioCaptureMetrics m{};
        bool ok = AudioEngine::Get().CaptureAndAnalyze(duration_ms, out_path, m);
        std::ostringstream ss;
        ss << "{\"ok\":" << (ok ? "true" : "false")
           << ",\"wav_path\":\"" << EscapeJsonStr(out_path) << "\""
           << ",\"sample_rate\":" << m.sample_rate
           << ",\"channels\":" << m.channels
           << ",\"frame_count\":" << m.frame_count
           << ",\"rms_l\":" << m.rms_l
           << ",\"rms_r\":" << m.rms_r
           << ",\"peak_l\":" << m.peak_l
           << ",\"peak_r\":" << m.peak_r
           << ",\"dominant_freq_hz\":" << m.dominant_freq_hz
           << ",\"active_voices\":" << m.active_voices
           << ",\"recent_events\":[";
        for (size_t i = 0; i < m.recent_events.size(); ++i) {
            if (i > 0) ss << ",";
            const auto& ev = m.recent_events[i];
            ss << "{\"voice_id\":\"" << ev.voice_id.ToString()
               << "\",\"sound_name\":\"" << EscapeJsonStr(ev.sound_name)
               << "\",\"volume\":" << ev.volume
               << ",\"spatialized\":" << (ev.spatialized ? "true" : "false")
               << ",\"location\":[" << ev.location.X << "," << ev.location.Y << "," << ev.location.Z << "]}";
        }
        ss << "]}";
        return ss.str();
    }

    // Helper for Track 5 persistent Content/<rel>.vio*.json paths
    auto resolveAuthorDiskPath = [](const std::string& asset_path, const char* suffix) -> std::string {
        if (asset_path.empty()) return {};
        std::string rel = asset_path;
        if (rel.rfind("/Game/", 0) == 0) rel = rel.substr(6);
        else if (rel[0] == '/') return rel + ((rel.size() >= std::strlen(suffix) && rel.compare(rel.size() - std::strlen(suffix), std::strlen(suffix), suffix) == 0) ? "" : suffix);
        std::string base = (FPaths::ProjectContentDir() / FString(rel)).Std();
        if (base.size() < std::strlen(suffix) || base.compare(base.size() - std::strlen(suffix), std::strlen(suffix), suffix) != 0) {
            base += suffix;
        }
        return base;
    };

    // 80. asset_create_material (Track 5 — persistent .viomat.json)
    if (tool_name == "asset_create_material") {
        std::string asset_path = GetStr(args, "asset_path", "");
        if (asset_path.empty()) return fail("asset_path is required");
        FLinearColor bc, em;
        GetColor4(args, "base_color", bc, FLinearColor(0.8f, 0.8f, 0.8f, 1.0f));
        GetColor4(args, "emissive", em, FLinearColor(0.0f, 0.0f, 0.0f, 1.0f));
        double rough = GetNum(args, "roughness", 0.5);
        double metal = GetNum(args, "metallic", 0.0);

        std::string disk_path = resolveAuthorDiskPath(asset_path, ".viomat.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        Uuid7 mat_id = Uuid7::New();
        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write material file: " + disk_path);
            f << "{\"asset_id\":\"" << mat_id.ToString() << "\""
              << ",\"type\":\"VioMaterial\""
              << ",\"asset_path\":\"" << EscapeJsonStr(asset_path) << "\""
              << ",\"base_color\":[" << bc.R << "," << bc.G << "," << bc.B << "," << bc.A << "]"
              << ",\"roughness\":" << rough
              << ",\"metallic\":" << metal
              << ",\"emissive\":[" << em.R << "," << em.G << "," << em.B << "]}\n";
        }
        auto* loaded = LoadObject<UMaterialInterface>(nullptr, asset_path.c_str());
        std::ostringstream ss;
        ss << "{\"ok\":true,\"material_id\":\"" << (loaded ? loaded->ObjectId.ToString() : mat_id.ToString())
           << "\",\"asset_path\":\"" << EscapeJsonStr(asset_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path) << "\"}";
        return ss.str();
    }

    // 81. asset_create_datatable (Track 5 — persistent .viodt.json)
    if (tool_name == "asset_create_datatable") {
        std::string asset_path = GetStr(args, "asset_path", "");
        if (asset_path.empty()) return fail("asset_path is required");
        std::string row_struct = GetStr(args, "row_struct", "VioTableRow");
        auto rows_val = FindJsonField(args, "rows");
        std::string disk_path = resolveAuthorDiskPath(asset_path, ".viodt.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        Uuid7 dt_id = Uuid7::New();
        size_t row_count = 0;
        auto serializeJsonVal = [](auto&& self, const TSharedPtr<FJsonValue>& v, std::ostream& os) -> void {
            if (!v || v->Type == EJson::Null || v->Type == EJson::None) {
                os << "null";
            } else if (v->Type == EJson::Boolean) {
                os << (v->AsBool() ? "true" : "false");
            } else if (v->Type == EJson::Number) {
                os << v->AsNumber();
            } else if (v->Type == EJson::String) {
                os << "\"" << EscapeJsonStr(v->AsString().Std()) << "\"";
            } else if (v->Type == EJson::Array) {
                os << "[";
                const auto& a = v->AsArray();
                for (int32 i = 0; i < a.Num(); ++i) {
                    if (i > 0) os << ",";
                    self(self, a[i], os);
                }
                os << "]";
            } else if (v->Type == EJson::Object && v->AsObject()) {
                os << "{";
                bool first = true;
                for (const auto& kv : v->AsObject()->Values) {
                    if (!first) os << ",";
                    first = false;
                    os << "\"" << EscapeJsonStr(kv.first.Std()) << "\":";
                    self(self, kv.second, os);
                }
                os << "}";
            } else {
                os << "null";
            }
        };
        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write datatable file: " + disk_path);
            f << "{\"asset_id\":\"" << dt_id.ToString() << "\""
              << ",\"type\":\"VioDataTable\""
              << ",\"asset_path\":\"" << EscapeJsonStr(asset_path) << "\""
              << ",\"row_struct\":\"" << EscapeJsonStr(row_struct) << "\""
              << ",\"rows\":[";
            if (rows_val.IsValid() && rows_val->Type == EJson::Array) {
                const auto& rarr = rows_val->AsArray();
                for (size_t i = 0; i < static_cast<size_t>(rarr.Num()); ++i) {
                    if (!rarr[static_cast<int32>(i)] || rarr[static_cast<int32>(i)]->Type != EJson::Object) continue;
                    if (row_count++ > 0) f << ",";
                    serializeJsonVal(serializeJsonVal, rarr[static_cast<int32>(i)], f);
                }
            }
            f << "]}\n";
        }
        auto* loaded = LoadObject<UDataTable>(nullptr, asset_path.c_str());
        std::ostringstream ss;
        ss << "{\"ok\":true,\"datatable_id\":\"" << (loaded ? loaded->ObjectId.ToString() : dt_id.ToString())
           << "\",\"asset_path\":\"" << EscapeJsonStr(asset_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"row_count\":" << row_count << "}";
        return ss.str();
    }

    // 82. asset_create_widget (Track 5 — persistent .vioui.json)
    if (tool_name == "asset_create_widget") {
        std::string asset_path = GetStr(args, "asset_path", "");
        if (asset_path.empty()) return fail("asset_path is required");
        std::string root_layout = GetStr(args, "root_layout", "CanvasPanel");
        bool add_vp = GetBool(args, "add_to_viewport", false);
        auto ch_val = FindJsonField(args, "children");
        std::string disk_path = resolveAuthorDiskPath(asset_path, ".vioui.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        Uuid7 wid = Uuid7::New();
        size_t child_count = 0;
        auto serializeJsonVal = [](auto&& self, const TSharedPtr<FJsonValue>& v, std::ostream& os) -> void {
            if (!v || v->Type == EJson::Null || v->Type == EJson::None) {
                os << "null";
            } else if (v->Type == EJson::Boolean) {
                os << (v->AsBool() ? "true" : "false");
            } else if (v->Type == EJson::Number) {
                os << v->AsNumber();
            } else if (v->Type == EJson::String) {
                os << "\"" << EscapeJsonStr(v->AsString().Std()) << "\"";
            } else if (v->Type == EJson::Array) {
                os << "[";
                const auto& a = v->AsArray();
                for (int32 i = 0; i < a.Num(); ++i) {
                    if (i > 0) os << ",";
                    self(self, a[i], os);
                }
                os << "]";
            } else if (v->Type == EJson::Object && v->AsObject()) {
                os << "{";
                bool first = true;
                for (const auto& kv : v->AsObject()->Values) {
                    if (!first) os << ",";
                    first = false;
                    os << "\"" << EscapeJsonStr(kv.first.Std()) << "\":";
                    self(self, kv.second, os);
                }
                os << "}";
            } else {
                os << "null";
            }
        };
        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write widget file: " + disk_path);
            f << "{\"asset_id\":\"" << wid.ToString() << "\""
              << ",\"type\":\"VioWidgetBlueprint\""
              << ",\"asset_path\":\"" << EscapeJsonStr(asset_path) << "\""
              << ",\"root_layout\":\"" << EscapeJsonStr(root_layout) << "\""
              << ",\"children\":[";
            if (ch_val.IsValid() && ch_val->Type == EJson::Array) {
                const auto& carr = ch_val->AsArray();
                for (size_t i = 0; i < static_cast<size_t>(carr.Num()); ++i) {
                    if (!carr[static_cast<int32>(i)] || carr[static_cast<int32>(i)]->Type != EJson::Object) continue;
                    if (child_count++ > 0) f << ",";
                    serializeJsonVal(serializeJsonVal, carr[static_cast<int32>(i)], f);
                }
            }
            f << "]}\n";
        }
        auto* loaded = LoadObject<UUserWidget>(nullptr, asset_path.c_str());
        if (loaded && add_vp) loaded->AddToViewport(10);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"widget_id\":\"" << (loaded ? loaded->ObjectId.ToString() : wid.ToString())
           << "\",\"asset_path\":\"" << EscapeJsonStr(asset_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"child_count\":" << child_count << "}";
        return ss.str();
    }

    // 83. asset_save_map (Track 5 — persistent .viomap.json)
    if (tool_name == "asset_save_map") {
        std::string map_path = GetStr(args, "map_path", "");
        if (map_path.empty()) return fail("map_path is required");
        if (!world_) return fail("No active world");
        std::string disk_path = resolveAuthorDiskPath(map_path, ".viomap.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        std::ofstream f(disk_path, std::ios::trunc);
        if (!f) return fail("Failed to write map file: " + disk_path);
        f << "{\"map_id\":\"" << Uuid7::New().ToString() << "\""
          << ",\"map_path\":\"" << EscapeJsonStr(map_path) << "\""
          << ",\"actors\":[";
        size_t written = 0;
        for (AActor* a : world_->Actors) {
            if (!IsValid(a) || a->IsActorBeingDestroyed()) continue;
            std::string type = "Actor";
            std::string mesh_path;
            double light_inten = 0.0, light_rad = 0.0;
            if (Cast<ACameraActor>(a)) {
                type = "CameraActor";
            } else if (auto* smc = a->FindComponentByClass<UStaticMeshComponent>()) {
                type = "StaticMeshActor";
                if (smc->GetStaticMesh() && !smc->GetStaticMesh()->SourceDiskPath.empty()) {
                    mesh_path = smc->GetStaticMesh()->SourceDiskPath;
                }
            } else if (auto* dl = a->FindComponentByClass<UDirectionalLightComponent>()) {
                type = "DirectionalLight"; light_inten = dl->Intensity;
            } else if (auto* pl = a->FindComponentByClass<UPointLightComponent>()) {
                type = "PointLight"; light_inten = pl->Intensity; light_rad = pl->AttenuationRadius;
            } else if (auto* sl = a->FindComponentByClass<USkyLightComponent>()) {
                type = "SkyLight"; light_inten = sl->Intensity;
            }
            const FVector loc = a->GetActorLocation();
            const FRotator rot = a->GetActorRotation();
            const FVector scl = a->GetActorScale3D();
            if (written++ > 0) f << ",";
            f << "{\"actor_id\":\"" << a->ObjectId.ToString() << "\""
              << ",\"name\":\"" << EscapeJsonStr(a->GetName().Std()) << "\""
              << ",\"type\":\"" << type << "\""
              << ",\"location\":[" << loc.X << "," << loc.Y << "," << loc.Z << "]"
              << ",\"rotation\":[" << rot.Pitch << "," << rot.Yaw << "," << rot.Roll << "]"
              << ",\"scale\":[" << scl.X << "," << scl.Y << "," << scl.Z << "]";
            if (!mesh_path.empty()) f << ",\"mesh\":\"" << EscapeJsonStr(mesh_path) << "\"";
            if (light_inten > 0.0) f << ",\"intensity\":" << light_inten;
            if (light_rad > 0.0) f << ",\"radius\":" << light_rad;
            f << "}";
        }
        f << "]}\n";
        std::ostringstream ss;
        ss << "{\"ok\":true,\"map_path\":\"" << EscapeJsonStr(map_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"actor_count\":" << written << "}";
        return ss.str();
    }

    // 84. debug_inspect_object (Track 5 — UUIDv7 object/property/component/AnimGraph/Foot-IK inspector)
    if (tool_name == "debug_inspect_object") {
        std::string oid_str = GetStr(args, "object_id", "");
        Uuid7 oid;
        if (!Uuid7::FromString(oid_str, oid) || !oid.IsValid()) return fail("Valid UUIDv7 object_id is required");
        UObject* obj = ObjectRegistry::Get().FindObjectById(oid);
        if (!IsValid(obj)) return fail("Object not found for UUIDv7: " + oid_str);

        std::ostringstream ss;
        ss << "{\"ok\":true,\"object_id\":\"" << obj->ObjectId.ToString() << "\""
           << ",\"name\":\"" << EscapeJsonStr(obj->GetName().Std()) << "\""
           << ",\"class\":\"" << EscapeJsonStr(obj->GetClass() ? obj->GetClass()->ClassName.Std() : "UObject") << "\"";

        // C++ reflected FProperties
        ss << ",\"reflected_properties\":{";
        size_t rcnt = 0;
        for (const UClass* c = obj->GetClass(); c != nullptr; c = c->SuperClass) {
            for (const FProperty& prop : c->Properties) {
                FVioScriptValue pv;
                if (!VioScriptVM::ReadProperty(obj, &prop, pv)) continue;
                if (rcnt++ > 0) ss << ",";
                ss << "\"" << EscapeJsonStr(prop.Name.ToString().Std()) << "\":";
                if (pv.IsBool()) ss << (pv.AsBool() ? "true" : "false");
                else if (pv.IsInt()) ss << pv.AsInt();
                else if (pv.IsDouble()) ss << pv.AsDouble();
                else if (pv.IsVector()) {
                    FVector v = pv.AsVector();
                    ss << "[" << v.X << "," << v.Y << "," << v.Z << "]";
                } else {
                    ss << "\"" << EscapeJsonStr(pv.AsString().Std()) << "\"";
                }
            }
        }
        ss << "}";

        // Dynamic Blueprint / VM properties
        auto dprops = VioScriptVM::Get().GetAllDynamicProperties(oid);
        if (auto* act = Cast<AActor>(obj)) {
            if (auto* rt = FindBlueprintRuntimeForActor(act->ObjectId)) {
                for (const auto& [k, v] : rt->ScriptVariables) dprops[k] = v;
            }
        }
        ss << ",\"dynamic_properties\":{";
        size_t dcnt = 0;
        for (const auto& [k, v] : dprops) {
            if (dcnt++ > 0) ss << ",";
            ss << "\"" << EscapeJsonStr(k) << "\":";
            if (v.IsBool()) ss << (v.AsBool() ? "true" : "false");
            else if (v.IsInt()) ss << v.AsInt();
            else if (v.IsDouble()) ss << v.AsDouble();
            else if (v.IsVector()) {
                FVector vv = v.AsVector();
                ss << "[" << vv.X << "," << vv.Y << "," << vv.Z << "]";
            } else {
                ss << "\"" << EscapeJsonStr(v.AsString().Std()) << "\"";
            }
        }
        ss << "}";

        if (auto* act = Cast<AActor>(obj)) {
            const FVector loc = act->GetActorLocation();
            const FRotator rot = act->GetActorRotation();
            ss << ",\"location\":[" << loc.X << "," << loc.Y << "," << loc.Z << "]"
               << ",\"rotation\":[" << rot.Pitch << "," << rot.Yaw << "," << rot.Roll << "]"
               << ",\"components\":[";
            for (int32 i = 0; i < act->OwnedComponents.Num(); ++i) {
                UActorComponent* comp = act->OwnedComponents[i];
                if (!comp) continue;
                if (i > 0) ss << ",";
                ss << "{\"component_id\":\"" << comp->ObjectId.ToString()
                   << "\",\"name\":\"" << EscapeJsonStr(comp->GetName().Std())
                   << "\",\"class\":\"" << EscapeJsonStr(comp->GetClass()->ClassName.Std()) << "\"}";
            }
            ss << "]";
            if (auto* rt = FindBlueprintRuntimeForActor(act->ObjectId); rt && rt->BlueprintAsset) {
                ss << ",\"blueprint_functions\":[";
                size_t fi = 0;
                for (const auto& [fn, prog] : rt->BlueprintAsset->functions) {
                    if (fi++ > 0) ss << ",";
                    ss << "\"" << EscapeJsonStr(fn) << "\"";
                }
                ss << "]";
            }
        }
        if (auto* skc = Cast<USkeletalMeshComponent>(obj)) {
            const auto ag = GetAnimGraphParameters(skc->ObjectId);
            const auto fik = GetLastFootIKTelemetry(skc->ObjectId);
            const auto abp = GetNativeAnimBPTelemetry(skc->ObjectId);
            ss << ",\"anim_graph\":{\"ground_speed\":" << ag.ground_speed
               << ",\"should_move\":" << (ag.should_move ? "true" : "false")
               << ",\"is_falling\":" << (ag.is_falling ? "true" : "false")
               << ",\"aim_yaw_deg\":" << ag.aim_yaw_deg
               << ",\"aim_pitch_deg\":" << ag.aim_pitch_deg << "}"
               << ",\"anim_bp\":{\"bound\":" << (abp.bound ? "true" : "false")
               << ",\"asset_path\":\"" << EscapeJsonStr(abp.anim_bp_path) << "\""
               << ",\"active_state\":\"" << EscapeJsonStr(abp.active_state) << "\""
               << ",\"prev_state\":\"" << EscapeJsonStr(abp.prev_state) << "\""
               << ",\"blend_alpha\":" << abp.blend_alpha
               << ",\"state_time\":" << abp.state_time
               << ",\"transition_count\":" << abp.transition_count
               << ",\"state_count\":" << abp.state_count
               << ",\"slot_count\":" << abp.slot_count
               << ",\"kismet_evaluated\":" << (abp.kismet_evaluated ? "true" : "false")
               << ",\"slots\":[";
            for (size_t si = 0; si < abp.slot_names.size(); ++si) {
                if (si > 0) ss << ",";
                ss << "\"" << EscapeJsonStr(abp.slot_names[si]) << "\"";
            }
            ss << "]}"
               << ",\"foot_ik\":{\"applied\":" << (fik.applied ? "true" : "false")
               << ",\"pelvis_offset_z\":" << fik.pelvis_offset_z
               << ",\"left_foot_offset_z\":" << fik.left_foot_offset_z
               << ",\"right_foot_offset_z\":" << fik.right_foot_offset_z
               << ",\"left_hit\":" << (fik.left_hit ? "true" : "false")
               << ",\"right_hit\":" << (fik.right_hit ? "true" : "false") << "}";
        }
        ss << "}";
        return ss.str();
    }

    // 85. debug_set_property (Track 5 — UUIDv7 live reflected/dynamic property mutation)
    if (tool_name == "debug_set_property") {
        std::string oid_str = GetStr(args, "object_id", "");
        std::string prop_name = GetStr(args, "property_name", "");
        Uuid7 oid;
        if (!Uuid7::FromString(oid_str, oid) || !oid.IsValid()) return fail("Valid UUIDv7 object_id is required");
        if (prop_name.empty()) return fail("property_name is required");
        UObject* obj = ObjectRegistry::Get().FindObjectById(oid);
        if (!IsValid(obj)) return fail("Object not found for UUIDv7: " + oid_str);

        auto val_json = FindJsonField(args, "value");
        if (!val_json.IsValid()) return fail("value is required");
        FVioScriptValue new_val = FVioScriptValue::Void();
        if (val_json->Type == EJson::Boolean) new_val = FVioScriptValue::MakeBool(val_json->AsBool());
        else if (val_json->Type == EJson::Number) new_val = FVioScriptValue::MakeDouble(val_json->AsNumber());
        else if (val_json->Type == EJson::String) new_val = FVioScriptValue::MakeString(val_json->AsString());
        else if (val_json->Type == EJson::Array && val_json->AsArray().Num() >= 3) {
            const auto& arr = val_json->AsArray();
            new_val = FVioScriptValue::MakeVector(FVector(arr[0]->AsNumber(), arr[1]->AsNumber(), arr[2]->AsNumber()));
        }

        FVioScriptValue old_val = FVioScriptValue::Void();
        bool wrote_reflected = false;
        if (UClass* cls = obj->GetClass()) {
            if (const FProperty* prop = cls->FindPropertyByName(FName(prop_name.c_str()))) {
                VioScriptVM::ReadProperty(obj, prop, old_val);
                wrote_reflected = VioScriptVM::WriteProperty(obj, prop, new_val);
            }
        }
        if (!wrote_reflected) {
            VioScriptVM::Get().GetDynamicProperty(oid, prop_name, old_val);
            VioScriptVM::Get().SetDynamicProperty(oid, prop_name, new_val);
            if (auto* act = Cast<AActor>(obj)) {
                if (auto* rt = FindBlueprintRuntimeForActor(act->ObjectId)) {
                    rt->ScriptVariables[prop_name] = new_val;
                }
            }
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"object_id\":\"" << oid.ToString()
           << "\",\"property_name\":\"" << EscapeJsonStr(prop_name)
           << "\",\"reflected\":" << (wrote_reflected ? "true" : "false")
           << ",\"old_value\":\"" << EscapeJsonStr(old_val.AsString().Std())
           << "\",\"new_value\":\"" << EscapeJsonStr(new_val.AsString().Std()) << "\"}";
        return ss.str();
    }

    // 86. profiler_cpu_hotspots (Track 5 — per-subsystem & per-actor CPU hotspots)
    if (tool_name == "profiler_cpu_hotspots") {
        const size_t top_n = static_cast<size_t>(std::clamp(static_cast<int>(GetNum(args, "top_n", 20.0)), 1, 200));
        const bool reset = GetBool(args, "reset", false);
        auto entries = GetCpuHotspots(top_n);
        if (reset) ClearCpuHotspots();
        std::ostringstream ss;
        ss << "{\"ok\":true,\"count\":" << entries.size() << ",\"hotspots\":[";
        for (size_t i = 0; i < entries.size(); ++i) {
            if (i > 0) ss << ",";
            const auto& e = entries[i];
            const double avg = e.call_count > 0 ? (e.total_ms / static_cast<double>(e.call_count)) : 0.0;
            ss << "{\"category\":\"" << EscapeJsonStr(e.category)
               << "\",\"object_id\":\"" << e.object_id.ToString()
               << "\",\"name\":\"" << EscapeJsonStr(e.name)
               << "\",\"total_ms\":" << e.total_ms
               << ",\"avg_ms\":" << avg
               << ",\"max_ms\":" << e.max_ms
               << ",\"call_count\":" << e.call_count << "}";
        }
        ss << "]}";
        return ss.str();
    }

    // 87. blueprint_trace_execution (Track 5 — UUIDv7 Kismet step-by-step trace)
    if (tool_name == "blueprint_trace_execution") {
        std::string aid_str = GetStr(args, "actor_id", "");
        std::string fn_name = GetStr(args, "function_name", "");
        const uint32_t max_steps = static_cast<uint32_t>(std::clamp(static_cast<int>(GetNum(args, "max_steps", 128.0)), 1, 2048));
        Uuid7 aid;
        if (!Uuid7::FromString(aid_str, aid) || !aid.IsValid()) return fail("Valid UUIDv7 actor_id is required");
        if (fn_name.empty()) return fail("function_name is required");
        UObject* obj = ObjectRegistry::Get().FindObjectById(aid);
        if (!IsValid(obj)) return fail("Object not found for UUIDv7: " + aid_str);

        std::vector<FVioVmTraceEntry> trace;
        FVioScriptValue ret = FVioScriptValue::Void();
        bool ok = false;
        if (auto* act = Cast<AActor>(obj)) {
            if (auto* rt = FindBlueprintRuntimeForActor(act->ObjectId)) {
                ok = rt->CallFunction(fn_name, &ret, {}, &trace, max_steps);
            }
        } else if (auto* uw = Cast<UUserWidget>(obj); uw && uw->BlueprintAsset) {
            auto fit = uw->BlueprintAsset->functions.find(fn_name);
            if (fit != uw->BlueprintAsset->functions.end()) {
                auto& vm = VioScriptVM::Get();
                vm.SetTolerantUnknownCalls(true);
                vm.SetTraceSink(&trace, max_steps);
                ok = fit->second.ExecuteOnVM(uw, &ret);
                vm.SetTraceSink(nullptr);
                vm.SetTolerantUnknownCalls(false);
            }
        }
        std::ostringstream ss;
        ss << "{\"ok\":" << (ok ? "true" : "false")
           << ",\"actor_id\":\"" << aid.ToString()
           << "\",\"function_name\":\"" << EscapeJsonStr(fn_name)
           << "\",\"return_value\":\"" << EscapeJsonStr(ret.AsString().Std())
           << "\",\"error\":\"" << EscapeJsonStr(VioScriptVM::Get().GetLastError())
           << "\",\"step_count\":" << trace.size()
           << ",\"steps\":[";
        for (size_t i = 0; i < trace.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "{\"step\":" << trace[i].step
               << ",\"pc\":" << trace[i].pc
               << ",\"opcode\":\"" << EscapeJsonStr(trace[i].opcode)
               << "\",\"detail\":\"" << EscapeJsonStr(trace[i].detail)
               << "\",\"stack_depth\":" << trace[i].stack_depth << "}";
        }
        ss << "]}";
        return ss.str();
    }

    // 88. blueprint_create (Track E — persistent .viobp.json authoring with properties & event actions)
    if (tool_name == "blueprint_create") {
        std::string asset_path = GetStr(args, "asset_path", "");
        if (asset_path.empty()) return fail("asset_path is required");
        std::string parent_cls = GetStr(args, "parent_class", "AActor");
        std::string disk_path = resolveAuthorDiskPath(asset_path, ".viobp.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        Uuid7 bp_id = Uuid7::New();

        auto serializeJsonValE = [](auto&& self, const TSharedPtr<FJsonValue>& v, std::ostream& os) -> void {
            if (!v.IsValid()) { os << "null"; return; }
            switch (v->Type) {
                case EJson::Boolean: os << (v->AsBool() ? "true" : "false"); break;
                case EJson::Number:  os << v->AsNumber(); break;
                case EJson::String:  os << "\"" << EscapeJsonStr(v->AsString().Std()) << "\""; break;
                case EJson::Array: {
                    os << "[";
                    const auto& arr = v->AsArray();
                    for (int32 i = 0; i < arr.Num(); ++i) {
                        if (i > 0) os << ",";
                        self(self, arr[i], os);
                    }
                    os << "]";
                    break;
                }
                case EJson::Object: {
                    os << "{";
                    size_t k = 0;
                    for (const auto& kv : v->AsObject()->Values) {
                        if (k++ > 0) os << ",";
                        os << "\"" << EscapeJsonStr(kv.first.Std()) << "\":";
                        self(self, kv.second, os);
                    }
                    os << "}";
                    break;
                }
                default: os << "null"; break;
            }
        };

        size_t prop_count = 0, event_count = 0;
        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write blueprint file: " + disk_path);
            f << "{\"asset_id\":\"" << bp_id.ToString() << "\""
              << ",\"type\":\"VioBlueprint\""
              << ",\"asset_path\":\"" << EscapeJsonStr(asset_path) << "\""
              << ",\"parent_class\":\"" << EscapeJsonStr(parent_cls) << "\""
              << ",\"properties\":";
            const TSharedPtr<FJsonObject>* props_obj = nullptr;
            if (args->TryGetObjectField(TEXT("properties"), props_obj) && props_obj && props_obj->IsValid()) {
                prop_count = static_cast<size_t>((*props_obj)->Values.Num());
                if (auto* pit = args->Values.Find(TEXT("properties")); pit && *pit) serializeJsonValE(serializeJsonValE, *pit, f);
                else f << "{}";
            } else {
                f << "{}";
            }
            f << ",\"events\":";
            const TArray<TSharedPtr<FJsonValue>>* ev_arr = nullptr;
            if (args->TryGetArrayField(TEXT("events"), ev_arr) && ev_arr) {
                event_count = static_cast<size_t>(ev_arr->Num());
                if (auto* eit = args->Values.Find(TEXT("events")); eit && *eit) serializeJsonValE(serializeJsonValE, *eit, f);
                else f << "[]";
            } else {
                f << "[]";
            }
            f << "}\n";
        }
        auto compiled = LoadBlueprintAssetRuntime(disk_path);
        auto* reg_obj = LoadObject<UObject>(nullptr, asset_path.c_str());
        std::ostringstream ss;
        ss << "{\"ok\":true,\"blueprint_id\":\"" << (compiled ? compiled->blueprint_id.ToString() : bp_id.ToString())
           << "\",\"asset_object_id\":\"" << (reg_obj ? reg_obj->ObjectId.ToString() : Uuid7::Nil().ToString())
           << "\",\"asset_path\":\"" << EscapeJsonStr(asset_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"property_count\":" << prop_count
           << ",\"event_count\":" << event_count << "}";
        return ss.str();
    }

    // 89. blueprint_attach_and_run (Track E — attach authored .viobp.json or .uasset BP to actor UUIDv7 & invoke event)
    if (tool_name == "blueprint_attach_and_run") {
        std::string aid_str = GetStr(args, "actor_id", "");
        std::string asset_path = GetStr(args, "asset_path", "");
        std::string event_name = GetStr(args, "event_name", "BeginPlay");
        Uuid7 aid;
        if (!Uuid7::FromString(aid_str, aid) || !aid.IsValid()) return fail("Valid UUIDv7 actor_id is required");
        if (asset_path.empty()) return fail("asset_path is required");
        AActor* actor = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
        if (!IsValid(actor)) return fail("Actor not found for UUIDv7: " + aid_str);

        std::string disk_path = resolveAuthorDiskPath(asset_path, ".viobp.json");
        std::error_code ec;
        if (!fs::is_regular_file(disk_path, ec)) {
            disk_path = ResolveContentPackagePathToDisk(asset_path, ".uasset");
        }
        if (disk_path.empty() || !fs::is_regular_file(disk_path, ec)) {
            return fail("Blueprint file not found on disk for: " + asset_path);
        }
        auto* rt = AttachBlueprintRuntimeToActor(actor, disk_path);
        if (!rt) return fail("Failed to attach Blueprint runtime to actor: " + aid_str);
        FVioScriptValue ret = FVioScriptValue::Void();
        bool executed = rt->CallFunction(event_name, &ret);

        const FVector loc = actor->GetActorLocation();
        auto dprops = VioScriptVM::Get().GetAllDynamicProperties(actor->ObjectId);
        for (const auto& [k, v] : rt->ScriptVariables) dprops[k] = v;
        std::ostringstream ss;
        ss << "{\"ok\":true,\"actor_id\":\"" << actor->ObjectId.ToString()
           << "\",\"runtime_id\":\"" << rt->ObjectId.ToString()
           << "\",\"event_name\":\"" << EscapeJsonStr(event_name)
           << "\",\"executed\":" << (executed ? "true" : "false")
           << ",\"location\":[" << loc.X << "," << loc.Y << "," << loc.Z << "]"
           << ",\"dynamic_properties\":{";
        size_t dc = 0;
        for (const auto& [k, v] : dprops) {
            if (dc++ > 0) ss << ",";
            ss << "\"" << EscapeJsonStr(k) << "\":";
            if (v.IsBool()) ss << (v.AsBool() ? "true" : "false");
            else if (v.IsInt()) ss << v.AsInt();
            else if (v.IsDouble()) ss << v.AsDouble();
            else ss << "\"" << EscapeJsonStr(v.AsString().Std()) << "\"";
        }
        ss << "}}";
        return ss.str();
    }

    // 90. asset_create_particle_system (Track E — persistent .vioniagara.json GPU VFX authoring)
    if (tool_name == "asset_create_particle_system") {
        std::string asset_path = GetStr(args, "asset_path", "");
        if (asset_path.empty()) return fail("asset_path is required");
        const double spawn_rate = GetNum(args, "spawn_rate", 80.0);
        const int burst_count = static_cast<int>(GetNum(args, "burst_count", 24.0));
        const double min_life = GetNum(args, "min_lifetime", 0.6);
        const double max_life = GetNum(args, "max_lifetime", 1.8);
        const double start_sz = GetNum(args, "start_size", 18.0);
        const double end_sz = GetNum(args, "end_size", 4.0);
        const double curl_str = GetNum(args, "curl_strength", 45.0);
        FLinearColor sc, ec_col;
        GetColor4(args, "start_color", sc, FLinearColor(1.0f, 0.72f, 0.22f, 1.0f));
        GetColor4(args, "end_color", ec_col, FLinearColor(0.95f, 0.15f, 0.04f, 0.0f));
        FVector grav(0.0, 0.0, -240.0);
        GetVec3(args, "gravity", grav);

        std::string disk_path = resolveAuthorDiskPath(asset_path, ".vioniagara.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        Uuid7 sys_id = Uuid7::New();
        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write particle system file: " + disk_path);
            f << "{\"asset_id\":\"" << sys_id.ToString() << "\""
              << ",\"type\":\"VioParticleSystem\""
              << ",\"asset_path\":\"" << EscapeJsonStr(asset_path) << "\""
              << ",\"emitters\":[{\"spawn_rate\":" << spawn_rate
              << ",\"burst_count\":" << burst_count
              << ",\"min_lifetime\":" << min_life
              << ",\"max_lifetime\":" << max_life
              << ",\"start_size\":" << start_sz
              << ",\"end_size\":" << end_sz
              << ",\"curl_strength\":" << curl_str
              << ",\"start_color\":[" << sc.R << "," << sc.G << "," << sc.B << "," << sc.A << "]"
              << ",\"end_color\":[" << ec_col.R << "," << ec_col.G << "," << ec_col.B << "," << ec_col.A << "]"
              << ",\"gravity\":[" << grav.X << "," << grav.Y << "," << grav.Z << "]}]}\n";
        }
        auto* loaded = LoadObject<UNiagaraSystem>(nullptr, asset_path.c_str());
        Uuid7 spawned_actor_id;
        const TArray<TSharedPtr<FJsonValue>>* loc_arr = nullptr;
        if (loaded && world_ && args->TryGetArrayField(TEXT("spawn_actor_location"), loc_arr) && loc_arr && loc_arr->Num() >= 3) {
            FVector spawn_loc((*loc_arr)[0]->AsNumber(), (*loc_arr)[1]->AsNumber(), (*loc_arr)[2]->AsNumber());
            AActor* fx_act = world_->SpawnActor<AActor>(FTransform(spawn_loc));
            if (fx_act) {
                auto* nc = NewObject<UNiagaraComponent>(fx_act, TEXT("NiagaraComponent"));
                nc->SetAsset(loaded);
                fx_act->SetRootComponent(nc);
                nc->SetWorldLocation(fx_act->GetActorLocation());
                nc->RegisterComponent();
                nc->Activate(true);
                spawned_actor_id = fx_act->ObjectId;
            }
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"system_id\":\"" << (loaded ? loaded->ObjectId.ToString() : sys_id.ToString())
           << "\",\"asset_path\":\"" << EscapeJsonStr(asset_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"emitter_count\":" << (loaded ? loaded->GetNumEmitters() : 0);
        if (spawned_actor_id.IsValid()) ss << ",\"actor_id\":\"" << spawned_actor_id.ToString() << "\"";
        ss << "}";
        return ss.str();
    }

    // 91. asset_create_metasound (Track E — persistent .viomsound.json DSP synth authoring)
    if (tool_name == "asset_create_metasound") {
        std::string asset_path = GetStr(args, "asset_path", "");
        if (asset_path.empty()) return fail("asset_path is required");
        const double dur_s = std::clamp(GetNum(args, "duration_s", 0.35), 0.05, 5.0);
        const double freq = GetNum(args, "osc_freq_hz", 440.0);
        const double amp = GetNum(args, "osc_amp", 0.65);
        const double waveform = GetNum(args, "waveform", 0.0);
        const double atk = GetNum(args, "attack_s", 0.01);
        const double dec = GetNum(args, "decay_s", 0.08);
        const double sus = GetNum(args, "sustain", 0.65);
        const double rel = GetNum(args, "release_s", 0.10);
        const double cutoff = GetNum(args, "filter_cutoff_hz", 4200.0);
        const double gain = GetNum(args, "gain", 0.85);

        std::string disk_path = resolveAuthorDiskPath(asset_path, ".viomsound.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        Uuid7 ms_id = Uuid7::New();
        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write MetaSound file: " + disk_path);
            f << "{\"asset_id\":\"" << ms_id.ToString() << "\""
              << ",\"type\":\"VioMetaSound\""
              << ",\"asset_path\":\"" << EscapeJsonStr(asset_path) << "\""
              << ",\"duration_s\":" << dur_s
              << ",\"osc_freq_hz\":" << freq
              << ",\"osc_amp\":" << amp
              << ",\"waveform\":" << waveform
              << ",\"attack_s\":" << atk
              << ",\"decay_s\":" << dec
              << ",\"sustain\":" << sus
              << ",\"release_s\":" << rel
              << ",\"filter_cutoff_hz\":" << cutoff
              << ",\"gain\":" << gain << "}\n";
        }
        auto* sw = LoadObject<USoundWave>(nullptr, asset_path.c_str());
        float peak = 0.0f;
        if (sw) {
            for (float s : sw->GetSamples()) peak = std::max(peak, std::fabs(s));
        }
        Uuid7 voice_id;
        const TArray<TSharedPtr<FJsonValue>>* loc_arr = nullptr;
        if (sw && args->TryGetArrayField(TEXT("play_at_location"), loc_arr) && loc_arr && loc_arr->Num() >= 3) {
            FVector ploc((*loc_arr)[0]->AsNumber(), (*loc_arr)[1]->AsNumber(), (*loc_arr)[2]->AsNumber());
            voice_id = AudioEngine::Get().PlayPCM3D(sw->GetSamples(), sw->SampleRate, 1, ploc, 1.0f, 1.0f, 2500.0f, false);
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"sound_id\":\"" << (sw ? sw->ObjectId.ToString() : ms_id.ToString())
           << "\",\"asset_path\":\"" << EscapeJsonStr(asset_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"sample_rate\":" << (sw ? sw->SampleRate : AudioEngine::kSampleRate)
           << ",\"num_frames\":" << (sw ? sw->GetNumFrames() : 0)
           << ",\"peak_amplitude\":" << peak;
        if (voice_id.IsValid()) ss << ",\"voice_id\":\"" << voice_id.ToString() << "\"";
        ss << "}";
        return ss.str();
    }

    // 92. playtest_assert_av (Track E — unified Audio + Visual + Actor automated playtest assertion)
    if (tool_name == "playtest_assert_av") {
        if (!world_ || !renderer_) return fail("No active world/renderer");
        const std::string cap_path = GetStr(args, "capture_path", "");
        const std::string ref_path = GetStr(args, "reference_png_path", "");
        const bool has_min_ssim = args->HasField(TEXT("min_ssim"));
        const double min_ssim = GetNum(args, "min_ssim", 0.80);
        const double min_luma_std = GetNum(args, "min_luma_stddev", 1.0);
        const bool require_non_blank = GetBool(args, "require_non_blank", true);
        const int audio_ms = std::clamp(static_cast<int>(GetNum(args, "audio_duration_ms", 120.0)), 50, 2000);
        const bool has_min_rms = args->HasField(TEXT("min_audio_rms"));
        const double min_rms = GetNum(args, "min_audio_rms", 0.001);
        const bool require_audio_ev = GetBool(args, "require_audio_event", false);

        FrameMetrics fm{};
        renderer_->RenderWorld(world_, nullptr, nullptr, fm);
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        if (!renderer_->Device() || !renderer_->Device()->ReadbackColorRGBA8(rgba, rw, rh) || rgba.empty()) {
            return fail("Failed to read back rendered frame");
        }
        if (!cap_path.empty()) renderer_->Device()->SaveLastFramePNG(cap_path);

        const size_t npix = static_cast<size_t>(rw) * static_cast<size_t>(rh);
        double mean_l = 0.0, var_l = 0.0;
        for (size_t i = 0; i < npix; ++i) {
            mean_l += 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
        }
        mean_l /= static_cast<double>(std::max<size_t>(npix, 1u));
        for (size_t i = 0; i < npix; ++i) {
            double l = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
            double d = l - mean_l;
            var_l += d * d;
        }
        const double std_l = std::sqrt(var_l / static_cast<double>(std::max<size_t>(npix, 1u)));
        const bool non_blank = (mean_l > 2.0 && std_l >= min_luma_std);

        std::vector<std::string> failures;
        if (require_non_blank && !non_blank) {
            failures.push_back("Frame appears blank or flat (mean_luma=" + std::to_string(mean_l) +
                               ", stddev=" + std::to_string(std_l) + ")");
        }

        bool has_ssim = false;
        double ssim_val = 1.0;
        if (!ref_path.empty()) {
            std::ifstream rf(ref_path, std::ios::binary | std::ios::ate);
            if (rf) {
                auto sz = rf.tellg();
                std::vector<uint8_t> raw(static_cast<size_t>(std::max<std::streampos>(0, sz)));
                rf.seekg(0, std::ios::beg);
                int ref_w = 0, ref_h = 0;
                std::vector<uint8_t> ref_rgba;
                if (!raw.empty() && rf.read(reinterpret_cast<char*>(raw.data()), sz) &&
                    DecodePngToRGBA8(raw.data(), raw.size(), ref_w, ref_h, ref_rgba) &&
                    ref_w == rw && ref_h == rh) {
                    auto diff = ComputeImageVisualDiff(rgba.data(), ref_rgba.data(), rw, rh);
                    has_ssim = true;
                    ssim_val = diff.ssim;
                    if (has_min_ssim && ssim_val < min_ssim) {
                        failures.push_back("SSIM " + std::to_string(ssim_val) + " < min_ssim " + std::to_string(min_ssim));
                    }
                } else {
                    failures.push_back("Failed to load/match reference PNG: " + ref_path);
                }
            } else {
                failures.push_back("Reference PNG not found: " + ref_path);
            }
        }

        std::error_code tmp_ec;
        const std::string tmp_wav = (fs::temp_directory_path(tmp_ec) / ("ooo_av_assert_" + Uuid7::New().ToString() + ".wav")).string();
        AudioCaptureMetrics am{};
        AudioEngine::Get().CaptureAndAnalyze(audio_ms, tmp_wav, am);
        std::error_code rm_ec;
        fs::remove(tmp_wav, rm_ec);
        const double rms = 0.5 * (static_cast<double>(am.rms_l) + static_cast<double>(am.rms_r));
        const double peak = std::max(static_cast<double>(am.peak_l), static_cast<double>(am.peak_r));
        if (has_min_rms && rms < min_rms) {
            failures.push_back("Audio RMS " + std::to_string(rms) + " < min_audio_rms " + std::to_string(min_rms));
        }
        if (require_audio_ev && am.recent_events.empty() && am.active_voices == 0u) {
            failures.push_back("No active or recent audio events recorded");
        }

        const TArray<TSharedPtr<FJsonValue>>* achecks = nullptr;
        size_t actor_checks_passed = 0, actor_checks_total = 0;
        if (args->TryGetArrayField(TEXT("actor_assertions"), achecks) && achecks) {
            for (const auto& av : *achecks) {
                if (!av || av->Type != EJson::Object) continue;
                actor_checks_total++;
                auto ao = av->AsObject();
                Uuid7 aid;
                std::string aid_s = ao->GetStringField(TEXT("actor_id")).Std();
                if (!Uuid7::FromString(aid_s, aid) || !aid.IsValid()) {
                    failures.push_back("Invalid actor_id in actor_assertions");
                    continue;
                }
                AActor* act = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
                if (!IsValid(act)) {
                    failures.push_back("Actor not found: " + aid_s);
                    continue;
                }
                bool ok_one = true;
                double bound_v = 0.0;
                if (ao->TryGetNumberField(TEXT("min_z"), bound_v) && act->GetActorLocation().Z < bound_v) {
                    failures.push_back("Actor " + aid_s + " Z below min_z");
                    ok_one = false;
                }
                if (ao->TryGetNumberField(TEXT("max_z"), bound_v) && act->GetActorLocation().Z > bound_v) {
                    failures.push_back("Actor " + aid_s + " Z above max_z");
                    ok_one = false;
                }
                FString prop_nm;
                if (ao->TryGetStringField(TEXT("property_name"), prop_nm) && !prop_nm.IsEmpty()) {
                    FVioScriptValue pv;
                    bool found_p = VioScriptVM::Get().GetDynamicProperty(aid, prop_nm.Std(), pv);
                    if (!found_p) {
                        if (auto* rt = FindBlueprintRuntimeForActor(aid)) {
                            auto sit = rt->ScriptVariables.find(prop_nm.Std());
                            if (sit != rt->ScriptVariables.end()) { pv = sit->second; found_p = true; }
                        }
                    }
                    if (!found_p) {
                        failures.push_back("Actor " + aid_s + " missing dynamic property " + prop_nm.Std());
                        ok_one = false;
                    } else if (auto* evp = ao->Values.Find(TEXT("expected_value")); evp && *evp) {
                        const auto& ev = *evp;
                        if (ev && ev->Type == EJson::Number && std::fabs(pv.AsDouble() - ev->AsNumber()) > 1e-3) {
                            failures.push_back("Actor " + aid_s + " property " + prop_nm.Std() + " mismatch");
                            ok_one = false;
                        } else if (ev && ev->Type == EJson::String && pv.AsString().Std() != ev->AsString().Std()) {
                            failures.push_back("Actor " + aid_s + " property " + prop_nm.Std() + " mismatch");
                            ok_one = false;
                        }
                    }
                }
                if (ok_one) actor_checks_passed++;
            }
        }

        const bool passed = failures.empty();
        std::ostringstream ss;
        ss << "{\"ok\":true,\"passed\":" << (passed ? "true" : "false")
           << ",\"visual\":{\"width\":" << rw << ",\"height\":" << rh
           << ",\"mean_luma\":" << mean_l << ",\"stddev_luma\":" << std_l
           << ",\"non_blank\":" << (non_blank ? "true" : "false");
        if (has_ssim) ss << ",\"ssim\":" << ssim_val;
        ss << "},\"audio\":{\"rms\":" << rms << ",\"peak\":" << peak
           << ",\"active_voices\":" << am.active_voices
           << ",\"recent_events\":" << am.recent_events.size() << "}"
           << ",\"actor_checks\":{\"passed\":" << actor_checks_passed << ",\"total\":" << actor_checks_total << "}"
           << ",\"failures\":[";
        for (size_t i = 0; i < failures.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << EscapeJsonStr(failures[i]) << "\"";
        }
        ss << "]}";
        return ss.str();
    }

    // 93. material_graph_edit (Wave 2 Track 6 — full graph authoring, MSL + Vulkan 1.3 GLSL/SPIR-V compile, .viomat.json persistence & UUIDv7 apply)
    if (tool_name == "material_graph_edit") {
        std::string asset_path = GetStr(args, "asset_path", "");
        if (asset_path.empty()) return fail("asset_path is required");

        UMaterialGraph g;
        g.name = GetStr(args, "name", fs::path(asset_path).filename().string());
        if (g.name.empty()) g.name = "McpEditedMaterial";
        const bool is_translucent = GetBool(args, "translucent", false);
        const bool compile_vulkan = GetBool(args, "compile_vulkan", true);
        const std::string shading_model = LowerStr(GetStr(args, "shading_model", "default_lit"));
        if (shading_model == "unlit") g.shading_model = EMaterialShadingModel::Unlit;
        else if (shading_model == "subsurface" || shading_model == "sss") g.shading_model = EMaterialShadingModel::Subsurface;
        else if (shading_model == "clearcoat" || shading_model == "clear_coat") g.shading_model = EMaterialShadingModel::ClearCoat;
        else if (shading_model == "anisotropic") g.shading_model = EMaterialShadingModel::Anisotropic;
        else g.shading_model = EMaterialShadingModel::DefaultLit;

        FLinearColor fallback_bc(0.8f, 0.8f, 0.8f, 1.0f);
        FLinearColor fallback_em(0.0f, 0.0f, 0.0f, 1.0f);
        GetColor4(args, "base_color", fallback_bc, fallback_bc);
        GetColor4(args, "emissive", fallback_em, fallback_em);
        double fallback_rough = GetNum(args, "roughness", 0.4);
        double fallback_metal = GetNum(args, "metallic", 0.0);

        std::unordered_map<std::string, size_t> key_to_idx;
        const TArray<TSharedPtr<FJsonValue>>* nodes_arr = nullptr;
        if (args->TryGetArrayField(TEXT("nodes"), nodes_arr) && nodes_arr && !nodes_arr->IsEmpty()) {
            for (const auto& nv : *nodes_arr) {
                if (!nv.IsValid() || nv->Type != EJson::Object) continue;
                auto no = nv->AsObject();
                std::string nkey = GetStr(no, "id", "");
                if (nkey.empty()) nkey = GetStr(no, "key", "");
                std::string ntype = LowerStr(GetStr(no, "kind", ""));
                if (ntype.empty()) ntype = LowerStr(GetStr(no, "type", "constant3"));

                EMaterialExprKind kind = EMaterialExprKind::Constant3;
                if (ntype == "constant") kind = EMaterialExprKind::Constant;
                else if (ntype == "constant3") kind = EMaterialExprKind::Constant3;
                else if (ntype == "scalar_param" || ntype == "scalarparameter") kind = EMaterialExprKind::ScalarParam;
                else if (ntype == "vector_param" || ntype == "vectorparameter") kind = EMaterialExprKind::VectorParam;
                else if (ntype == "texcoord") kind = EMaterialExprKind::TexCoord;
                else if (ntype == "texture_sample" || ntype == "texturesample") kind = EMaterialExprKind::TextureSample;
                else if (ntype == "time") kind = EMaterialExprKind::Time;
                else if (ntype == "world_pos" || ntype == "worldposition") kind = EMaterialExprKind::WorldPosition;
                else if (ntype == "world_normal" || ntype == "worldnormal" || ntype == "pixel_normal_ws") kind = EMaterialExprKind::PixelNormalWS;
                else if (ntype == "camera_pos" || ntype == "cameraposition" || ntype == "camera_vector") kind = EMaterialExprKind::CameraPosition;
                else if (ntype == "vertex_color" || ntype == "vertexcolor") kind = EMaterialExprKind::VertexColor;
                else if (ntype == "add") kind = EMaterialExprKind::Add;
                else if (ntype == "subtract") kind = EMaterialExprKind::Subtract;
                else if (ntype == "multiply") kind = EMaterialExprKind::Multiply;
                else if (ntype == "divide") kind = EMaterialExprKind::Divide;
                else if (ntype == "lerp") kind = EMaterialExprKind::Lerp;
                else if (ntype == "clamp") kind = EMaterialExprKind::Clamp;
                else if (ntype == "fresnel") kind = EMaterialExprKind::Fresnel;
                else if (ntype == "panner") kind = EMaterialExprKind::Panner;
                else if (ntype == "sin") kind = EMaterialExprKind::Sin;
                else if (ntype == "cos") kind = EMaterialExprKind::Cos;
                else if (ntype == "power" || ntype == "pow") kind = EMaterialExprKind::Power;
                else if (ntype == "one_minus" || ntype == "oneminus") kind = EMaterialExprKind::OneMinus;
                else if (ntype == "saturate") kind = EMaterialExprKind::Saturate;
                else if (ntype == "dot") kind = EMaterialExprKind::Dot;
                else if (ntype == "normalize") kind = EMaterialExprKind::Normalize;
                else if (ntype == "noise") kind = EMaterialExprKind::Noise;

                FMaterialExprNode node;
                node.kind = kind;
                node.param_name = GetStr(no, "param_name", nkey);
                FLinearColor v;
                if (GetColor4(no, "vec3", v) || GetColor4(no, "value", v)) {
                    node.vec3_value[0] = v.R; node.vec3_value[1] = v.G; node.vec3_value[2] = v.B;
                    node.scalar_value = v.R;
                } else if (no->HasField(TEXT("scalar"))) {
                    node.scalar_value = static_cast<float>(GetNum(no, "scalar", 0.0));
                }
                Uuid7 parsed_nid;
                if (!nkey.empty() && Uuid7::FromString(nkey, parsed_nid)) {
                    node.node_id = parsed_nid;
                }
                size_t idx = g.nodes.size();
                g.AddNode(std::move(node));
                if (!nkey.empty()) key_to_idx[nkey] = idx;
            }
            for (const auto& nv : *nodes_arr) {
                if (!nv.IsValid() || nv->Type != EJson::Object) continue;
                auto no = nv->AsObject();
                std::string nkey = GetStr(no, "id", "");
                if (nkey.empty()) nkey = GetStr(no, "key", "");
                auto it = key_to_idx.find(nkey);
                if (it == key_to_idx.end()) continue;
                auto& node = g.nodes[it->second];
                auto wire = [&](const char* fld, Uuid7& dst) {
                    std::string k = GetStr(no, fld);
                    if (auto kit = key_to_idx.find(k); kit != key_to_idx.end()) dst = g.nodes[kit->second].node_id;
                };
                wire("input_a", node.input_a);
                wire("input_b", node.input_b);
                wire("input_c", node.input_c);
            }
        } else {
            FMaterialExprNode cn;
            cn.kind = EMaterialExprKind::Constant3;
            cn.vec3_value[0] = fallback_bc.R; cn.vec3_value[1] = fallback_bc.G; cn.vec3_value[2] = fallback_bc.B;
            g.BaseColor = g.AddNode(cn);

            FMaterialExprNode rn;
            rn.kind = EMaterialExprKind::Constant;
            rn.scalar_value = static_cast<float>(fallback_rough);
            g.Roughness = g.AddNode(rn);

            FMaterialExprNode mn;
            mn.kind = EMaterialExprKind::Constant;
            mn.scalar_value = static_cast<float>(fallback_metal);
            g.Metallic = g.AddNode(mn);

            if (fallback_em.R > 0.f || fallback_em.G > 0.f || fallback_em.B > 0.f) {
                FMaterialExprNode en;
                en.kind = EMaterialExprKind::Constant3;
                en.vec3_value[0] = fallback_em.R; en.vec3_value[1] = fallback_em.G; en.vec3_value[2] = fallback_em.B;
                g.Emissive = g.AddNode(en);
            }
        }

        const TSharedPtr<FJsonObject>* outputs_obj = nullptr;
        auto wireOutput = [&](const char* out_key, const char* flat_key, Uuid7& dst) {
            std::string k;
            if (outputs_obj && *outputs_obj) k = GetStr(*outputs_obj, out_key);
            if (k.empty()) k = GetStr(args, flat_key);
            if (!k.empty()) {
                if (auto kit = key_to_idx.find(k); kit != key_to_idx.end()) dst = g.nodes[kit->second].node_id;
            }
        };
        args->TryGetObjectField(TEXT("outputs"), outputs_obj);
        wireOutput("base_color", "base_color_key", g.BaseColor);
        wireOutput("roughness", "roughness_key", g.Roughness);
        wireOutput("metallic", "metallic_key", g.Metallic);
        wireOutput("emissive", "emissive_key", g.Emissive);
        wireOutput("normal", "normal_key", g.Normal);
        wireOutput("opacity", "opacity_key", g.Opacity);
        wireOutput("wpo", "wpo_key", g.WorldPositionOffset);

        FCompiledMaterialShader msl_res = CompileMaterialGraphFullPbrMsl(g);
        if (!msl_res.ok) return fail("MSL compile failed: " + msl_res.error);

        FCompiledMaterialShader glsl_res;
        bool vulkan_glsl_ok = false;
        bool vulkan_spirv_ok = false;
        if (compile_vulkan) {
            glsl_res = CompileMaterialGraphFullPbrGlsl(g);
            vulkan_glsl_ok = glsl_res.ok;
            if (vulkan_glsl_ok) {
                std::string validator;
                std::error_code ec_v;
#ifdef _WIN32
                if (const char* sdk = std::getenv("VULKAN_SDK"); sdk && sdk[0]) {
                    fs::path p = fs::path(sdk) / "Bin" / "glslangValidator.exe";
                    if (fs::is_regular_file(p, ec_v)) validator = p.string();
                }
                if (validator.empty()) {
                    const std::string bundled = ResolveEngineFilePath("third_party/vulkan/bin/glslangValidator.exe");
                    if (fs::is_regular_file(bundled, ec_v)) {
                        validator = bundled;
                    } else if (fs::is_regular_file("third_party/vulkan/bin/glslangValidator.exe", ec_v)) {
                        validator = "third_party/vulkan/bin/glslangValidator.exe";
                    } else if (fs::is_regular_file("./third_party/vulkan/bin/glslangValidator.exe", ec_v)) {
                        validator = "./third_party/vulkan/bin/glslangValidator.exe";
                    }
                }
#else
                const std::string bundled = ResolveEngineFilePath("third_party/vulkan/bin/glslangValidator");
                if (fs::is_regular_file(bundled, ec_v)) {
                    validator = bundled;
                } else if (fs::is_regular_file("third_party/vulkan/bin/glslangValidator", ec_v)) {
                    validator = "third_party/vulkan/bin/glslangValidator";
                } else if (fs::is_regular_file("./third_party/vulkan/bin/glslangValidator", ec_v)) {
                    validator = "./third_party/vulkan/bin/glslangValidator";
                }
#endif
                if (!validator.empty()) {
                    std::error_code tmp_ec;
                    const std::string tmp_base = (fs::temp_directory_path(tmp_ec) / ("ooo_mat_" + g.graph_id.ToString())).string();
                    const std::string tmp_glsl = tmp_base + ".frag";
                    const std::string tmp_spv = tmp_base + ".spv";
                    {
                        std::ofstream gf(tmp_glsl, std::ios::trunc);
                        gf << glsl_res.source;
                    }
#ifdef _WIN32
                    std::string cmd = "\"\"" + validator + "\" -V --target-env vulkan1.3 -S frag \"" + tmp_glsl + "\" -o \"" + tmp_spv + "\" >NUL 2>&1\"";
#else
                    std::string cmd = validator + " -V --target-env vulkan1.3 -S frag \"" + tmp_glsl + "\" -o \"" + tmp_spv + "\" >/dev/null 2>&1";
#endif
                    vulkan_spirv_ok = (std::system(cmd.c_str()) == 0) && fs::is_regular_file(tmp_spv, ec_v);
                    fs::remove(tmp_glsl, ec_v);
                    fs::remove(tmp_spv, ec_v);
                }
            }
        }

        Uuid7 mid = g.graph_id;
        bool gpu_pso_compiled = false;
        if (renderer_ && renderer_->Device()) {
            if (renderer_->Device()->BackendType() == RHIBackendType::DirectX12) {
                FCompiledMaterialShader hlsl_res = CompileMaterialGraphFullPbrHlsl(g);
                if (hlsl_res.ok) {
                    gpu_pso_compiled = renderer_->Device()->CompileCustomMaterialShader(mid, hlsl_res.source, is_translucent);
                }
            } else {
                const std::string& device_src = (renderer_->Device()->BackendType() == RHIBackendType::Vulkan && vulkan_glsl_ok)
                    ? glsl_res.source : msl_res.source;
                gpu_pso_compiled = renderer_->Device()->CompileCustomMaterialShader(mid, device_src, is_translucent);
            }
        }

        std::string disk_path = resolveAuthorDiskPath(asset_path, ".viomat.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write material file: " + disk_path);
            f << "{\"asset_id\":\"" << mid.ToString() << "\""
              << ",\"type\":\"VioMaterialGraph\""
              << ",\"name\":\"" << EscapeJsonStr(g.name) << "\""
              << ",\"asset_path\":\"" << EscapeJsonStr(asset_path) << "\""
              << ",\"shading_model\":\"" << EscapeJsonStr(shading_model) << "\""
              << ",\"translucent\":" << (is_translucent ? "true" : "false")
              << ",\"base_color\":[" << fallback_bc.R << "," << fallback_bc.G << "," << fallback_bc.B << "," << fallback_bc.A << "]"
              << ",\"roughness\":" << fallback_rough
              << ",\"metallic\":" << fallback_metal
              << ",\"emissive\":[" << fallback_em.R << "," << fallback_em.G << "," << fallback_em.B << "]"
              << ",\"msl_hash\":" << msl_res.hash
              << ",\"glsl_hash\":" << glsl_res.hash
              << ",\"node_count\":" << g.nodes.size()
              << ",\"nodes\":[";
            for (size_t ni = 0; ni < g.nodes.size(); ++ni) {
                const auto& nd = g.nodes[ni];
                if (ni > 0) f << ",";
                f << "{\"id\":\"" << nd.node_id.ToString()
                  << "\",\"kind\":" << static_cast<int>(nd.kind)
                  << ",\"param_name\":\"" << EscapeJsonStr(nd.param_name) << "\""
                  << ",\"scalar\":" << nd.scalar_value
                  << ",\"vec3\":[" << nd.vec3_value[0] << "," << nd.vec3_value[1] << "," << nd.vec3_value[2] << "]}";
            }
            f << "]}\n";
        }

        auto* loaded_mat = LoadObject<UMaterialInterface>(nullptr, asset_path.c_str());
        if (loaded_mat) {
            loaded_mat->CustomShaderId = mid;
        }

        bool applied_to_actor = false;
        std::string apply_id_str = GetStr(args, "apply_actor_id", "");
        if (!apply_id_str.empty()) {
            Uuid7 aid;
            if (!Uuid7::FromString(apply_id_str, aid)) return fail("Invalid apply_actor_id UUIDv7");
            AActor* act = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
            if (!act || act->GetWorld() != world_) return fail("Actor not found: " + apply_id_str);
            if (auto* prim = Cast<UPrimitiveComponent>(act->RootComponent)) {
                UMaterialInstanceDynamic* mid_mat = Cast<UMaterialInstanceDynamic>(prim->GetMaterial(0));
                if (!mid_mat) {
                    mid_mat = Cast<UMaterialInstanceDynamic>(loaded_mat);
                    if (!mid_mat) mid_mat = NewObject<UMaterialInstanceDynamic>(act, FName(g.name.c_str()));
                    prim->SetMaterial(0, mid_mat);
                }
                mid_mat->CustomShaderId = mid;
                actor_custom_shaders_[aid] = mid;
                applied_to_actor = true;
            }
        }

        const size_t node_count = g.nodes.size();
        material_graphs_[mid] = std::move(g);
        material_translucent_[mid] = is_translucent;
        compiled_material_sources_[mid] = msl_res.source;

        std::ostringstream ss;
        ss << "{\"ok\":true,\"material_id\":\"" << mid.ToString()
           << "\",\"asset_path\":\"" << EscapeJsonStr(asset_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"node_count\":" << node_count
           << ",\"msl_compiled\":true,\"msl_bytes\":" << msl_res.source.size()
           << ",\"vulkan_glsl_compiled\":" << (vulkan_glsl_ok ? "true" : "false")
           << ",\"vulkan_glsl_bytes\":" << glsl_res.source.size()
           << ",\"vulkan_spirv_validated\":" << (vulkan_spirv_ok ? "true" : "false")
           << ",\"gpu_pso_compiled\":" << (gpu_pso_compiled ? "true" : "false")
           << ",\"applied_to_actor\":" << (applied_to_actor ? "true" : "false") << "}";
        return ss.str();
    }

    // 94. anim_bp_create (Wave 2 Track 6 — persistent .vioanimbp.json state machine + AssetRegistry + UUIDv7 skeletal bind)
    if (tool_name == "anim_bp_create") {
        std::string asset_path = GetStr(args, "asset_path", "");
        std::string entry_state = GetStr(args, "entry_state", "");
        if (asset_path.empty()) return fail("asset_path is required");
        auto states_val = FindJsonField(args, "states");
        if (!states_val.IsValid() || states_val->Type != EJson::Array || states_val->AsArray().IsEmpty()) {
            return fail("states array is required");
        }
        std::string name = GetStr(args, "name", fs::path(asset_path).filename().string());
        std::string disk_path = resolveAuthorDiskPath(asset_path, ".vioanimbp.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);

        Uuid7 abp_id = Uuid7::New();
        size_t state_count = 0;
        size_t trans_count = 0;
        const auto& sarr = states_val->AsArray();
        if (entry_state.empty() && sarr[0] && sarr[0]->Type == EJson::Object) {
            entry_state = GetStr(sarr[0]->AsObject(), "name", "Idle");
        }

        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write AnimBP file: " + disk_path);
            f << "{\"asset_id\":\"" << abp_id.ToString() << "\""
              << ",\"type\":\"VioAnimBlueprint\""
              << ",\"name\":\"" << EscapeJsonStr(name) << "\""
              << ",\"asset_path\":\"" << EscapeJsonStr(asset_path) << "\""
              << ",\"entry_state\":\"" << EscapeJsonStr(entry_state) << "\""
              << ",\"states\":[";
            for (int32 si = 0; si < sarr.Num(); ++si) {
                if (!sarr[si] || sarr[si]->Type != EJson::Object) continue;
                auto so = sarr[si]->AsObject();
                std::string sname = GetStr(so, "name", "");
                if (sname.empty()) continue;
                std::string seq_p = GetStr(so, "sequence_path", "");
                if (seq_p.empty()) seq_p = GetStr(so, "clip_path", "");
                std::string bs_p = GetStr(so, "blendspace_path", "");
                bool loop = GetBool(so, "loop", true);
                double rate = GetNum(so, "play_rate", 1.0);
                if (state_count++ > 0) f << ",";
                f << "{\"state_id\":\"" << Uuid7::New().ToString() << "\""
                  << ",\"name\":\"" << EscapeJsonStr(sname) << "\""
                  << ",\"sequence_path\":\"" << EscapeJsonStr(seq_p) << "\""
                  << ",\"blendspace_path\":\"" << EscapeJsonStr(bs_p) << "\""
                  << ",\"loop\":" << (loop ? "true" : "false")
                  << ",\"play_rate\":" << rate << "}";
            }
            f << "],\"transitions\":[";
            auto trans_val = FindJsonField(args, "transitions");
            if (trans_val.IsValid() && trans_val->Type == EJson::Array) {
                const auto& tarr = trans_val->AsArray();
                for (int32 ti = 0; ti < tarr.Num(); ++ti) {
                    if (!tarr[ti] || tarr[ti]->Type != EJson::Object) continue;
                    auto to = tarr[ti]->AsObject();
                    std::string from_s = GetStr(to, "from", "");
                    std::string to_s = GetStr(to, "to", "");
                    if (from_s.empty() || to_s.empty()) continue;
                    std::string param = GetStr(to, "param", GetStr(to, "condition_var", "GroundSpeed"));
                    std::string op = GetStr(to, "op", ">");
                    double thresh = GetNum(to, "threshold", 15.0);
                    double xf = GetNum(to, "blend_time", GetNum(to, "crossfade", 0.15));
                    if (trans_count++ > 0) f << ",";
                    f << "{\"transition_id\":\"" << Uuid7::New().ToString() << "\""
                      << ",\"from\":\"" << EscapeJsonStr(from_s) << "\""
                      << ",\"to\":\"" << EscapeJsonStr(to_s) << "\""
                      << ",\"param\":\"" << EscapeJsonStr(param) << "\""
                      << ",\"op\":\"" << EscapeJsonStr(op) << "\""
                      << ",\"threshold\":" << thresh
                      << ",\"crossfade\":" << xf << "}";
                }
            }
            f << "]}\n";
        }

        auto* loaded_sm = LoadObject<UAnimStateMachine>(nullptr, asset_path.c_str());
        bool bound_to_actor = false;
        std::string apply_id_str = GetStr(args, "apply_actor_id", "");
        if (!apply_id_str.empty()) {
            Uuid7 aid;
            if (!Uuid7::FromString(apply_id_str, aid)) return fail("Invalid apply_actor_id UUIDv7");
            AActor* act = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
            if (!act || act->GetWorld() != world_) return fail("Actor not found: " + apply_id_str);
            USkeletalMeshComponent* skc = Cast<USkeletalMeshComponent>(act->RootComponent);
            if (!skc) {
                for (UActorComponent* c : act->OwnedComponents) {
                    if (auto* s = Cast<USkeletalMeshComponent>(c)) { skc = s; break; }
                }
            }
            if (skc) {
                bound_to_actor = BindNativeAnimBlueprintToComponent(skc, disk_path);
            }
        }

        std::ostringstream ss;
        ss << "{\"ok\":true,\"anim_bp_id\":\"" << (loaded_sm ? loaded_sm->ObjectId.ToString() : abp_id.ToString())
           << "\",\"asset_path\":\"" << EscapeJsonStr(asset_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"entry_state\":\"" << EscapeJsonStr(entry_state)
           << "\",\"state_count\":" << state_count
           << ",\"transition_count\":" << trans_count
           << ",\"loaded_in_registry\":" << (loaded_sm ? "true" : "false")
           << ",\"bound_to_actor\":" << (bound_to_actor ? "true" : "false") << "}";
        return ss.str();
    }

    // 95. behavior_tree_create (Wave 3 Track 5 — persistent .viobt.json Behavior Tree authoring)
    if (tool_name == "behavior_tree_create") {
        std::string asset_path = GetStr(args, "asset_path", "");
        std::string root_type = GetStr(args, "root_type", "Sequence");
        if (asset_path.empty()) return fail("asset_path is required");
        auto nodes_val = FindJsonField(args, "nodes");
        if (!nodes_val.IsValid() || nodes_val->Type != EJson::Array) {
            return fail("nodes array is required");
        }

        std::string disk_path = resolveAuthorDiskPath(asset_path, ".viobt.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        const Uuid7 bt_file_id = Uuid7::New();
        size_t node_count = 0;
        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write .viobt.json: " + disk_path);
            f << "{\"behavior_tree_id\":\"" << bt_file_id.ToString() << "\""
              << ",\"asset_path\":\"" << EscapeJsonStr(asset_path) << "\""
              << ",\"root_type\":\"" << EscapeJsonStr(root_type) << "\""
              << ",\"nodes\":[";
            const auto& narr = nodes_val->AsArray();
            for (int32 ni = 0; ni < narr.Num(); ++ni) {
                if (!narr[ni] || narr[ni]->Type != EJson::Object) continue;
                auto no = narr[ni]->AsObject();
                std::string ntype = GetStr(no, "type", "SetBlackboard");
                std::string nname = GetStr(no, "name", "Task");
                std::string nkey = GetStr(no, "key", "");
                if (node_count++ > 0) f << ",";
                f << "{\"node_id\":\"" << Uuid7::New().ToString() << "\""
                  << ",\"type\":\"" << EscapeJsonStr(ntype) << "\""
                  << ",\"name\":\"" << EscapeJsonStr(nname) << "\"";
                if (!nkey.empty()) f << ",\"key\":\"" << EscapeJsonStr(nkey) << "\"";
                auto vval = FindJsonField(no, "value");
                if (vval.IsValid()) {
                    if (vval->Type == EJson::Boolean) f << ",\"value\":" << (vval->AsBool() ? "true" : "false");
                    else if (vval->Type == EJson::Number) f << ",\"value\":" << vval->AsNumber();
                    else if (vval->Type == EJson::String) f << ",\"value\":\"" << EscapeJsonStr(vval->AsString().Std()) << "\"";
                }
                FVector loc_v;
                if (GetVec3(no, "location", loc_v, FVector::ZeroVector) || GetVec3(no, "target", loc_v, FVector::ZeroVector)) {
                    f << ",\"location\":[" << loc_v.X << "," << loc_v.Y << "," << loc_v.Z << "]";
                }
                f << "}";
            }
            f << "]}\n";
        }

        auto* loaded_bt = LoadObject<UBehaviorTree>(nullptr, asset_path.c_str());
        bool applied_to_actor = false;
        Uuid7 ai_controller_id;
        std::string apply_id_str = GetStr(args, "apply_actor_id", "");
        if (!apply_id_str.empty() && loaded_bt && world_) {
            Uuid7 aid;
            if (!Uuid7::FromString(apply_id_str, aid)) return fail("Invalid apply_actor_id UUIDv7");
            AActor* act = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
            if (!act || act->GetWorld() != world_) return fail("Actor not found: " + apply_id_str);
            auto* aic = world_->SpawnActor<AAIController>();
            if (auto* pawn = Cast<APawn>(act)) aic->Possess(pawn);
            auto bb_val = FindJsonField(args, "blackboard_keys");
            if (bb_val.IsValid() && bb_val->Type == EJson::Object && aic->Blackboard) {
                for (const auto& [bk, bv] : bb_val->AsObject()->Values) {
                    if (!bv) continue;
                    if (bv->Type == EJson::Boolean) aic->Blackboard->SetValueAsBool(FName(*bk), bv->AsBool());
                    else if (bv->Type == EJson::Number) aic->Blackboard->SetValueAsFloat(FName(*bk), static_cast<float>(bv->AsNumber()));
                    else if (bv->Type == EJson::String) aic->Blackboard->SetValueAsString(FName(*bk), bv->AsString());
                }
            }
            applied_to_actor = aic->RunBehaviorTree(loaded_bt);
            ai_controller_id = aic->ObjectId;
        }

        std::ostringstream ss;
        ss << "{\"ok\":true,\"behavior_tree_id\":\"" << (loaded_bt ? loaded_bt->ObjectId.ToString() : bt_file_id.ToString())
           << "\",\"asset_path\":\"" << EscapeJsonStr(asset_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"root_type\":\"" << EscapeJsonStr(root_type)
           << "\",\"node_count\":" << node_count
           << ",\"loaded_in_registry\":" << (loaded_bt ? "true" : "false")
           << ",\"applied_to_actor\":" << (applied_to_actor ? "true" : "false");
        if (ai_controller_id.IsValid()) ss << ",\"ai_controller_id\":\"" << ai_controller_id.ToString() << "\"";
        ss << "}";
        return ss.str();
    }

    // 96. input_mapping_create (Wave 3 Track 5 — persistent .vioinput.json Enhanced Input Mapping Context)
    if (tool_name == "input_mapping_create") {
        std::string asset_path = GetStr(args, "asset_path", "");
        if (asset_path.empty()) return fail("asset_path is required");
        auto maps_val = FindJsonField(args, "mappings");
        if (!maps_val.IsValid() || maps_val->Type != EJson::Array) {
            return fail("mappings array is required");
        }
        const int priority = static_cast<int>(GetNum(args, "priority", 0.0));
        const bool apply_to_player = GetBool(args, "apply_to_player", false);

        std::string disk_path = resolveAuthorDiskPath(asset_path, ".vioinput.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        const Uuid7 imc_file_id = Uuid7::New();
        size_t map_count = 0;
        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write .vioinput.json: " + disk_path);
            f << "{\"mapping_context_id\":\"" << imc_file_id.ToString() << "\""
              << ",\"asset_path\":\"" << EscapeJsonStr(asset_path) << "\""
              << ",\"priority\":" << priority
              << ",\"mappings\":[";
            const auto& marr = maps_val->AsArray();
            for (int32 mi = 0; mi < marr.Num(); ++mi) {
                if (!marr[mi] || marr[mi]->Type != EJson::Object) continue;
                auto mo = marr[mi]->AsObject();
                std::string aname = GetStr(mo, "action_name", "");
                std::string kname = GetStr(mo, "key", "");
                std::string vtype = GetStr(mo, "value_type", "Boolean");
                if (aname.empty() || kname.empty()) continue;
                if (map_count++ > 0) f << ",";
                f << "{\"action_id\":\"" << Uuid7::New().ToString() << "\""
                  << ",\"action_name\":\"" << EscapeJsonStr(aname) << "\""
                  << ",\"key\":\"" << EscapeJsonStr(kname) << "\""
                  << ",\"value_type\":\"" << EscapeJsonStr(vtype) << "\"}";
            }
            f << "]}\n";
        }

        auto* loaded_imc = LoadObject<UInputMappingContext>(nullptr, asset_path.c_str());
        bool applied_to_player = false;
        if (apply_to_player && loaded_imc && world_) {
            if (auto* eis = world_->GetSubsystem<UEnhancedInputLocalPlayerSubsystem>()) {
                eis->AddMappingContext(loaded_imc, priority);
                applied_to_player = true;
            }
        }

        std::ostringstream ss;
        ss << "{\"ok\":true,\"mapping_context_id\":\"" << (loaded_imc ? loaded_imc->ObjectId.ToString() : imc_file_id.ToString())
           << "\",\"asset_path\":\"" << EscapeJsonStr(asset_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"mapping_count\":" << map_count
           << ",\"loaded_in_registry\":" << (loaded_imc ? "true" : "false")
           << ",\"applied_to_player\":" << (applied_to_player ? "true" : "false") << "}";
        return ss.str();
    }

    // 97. anim_montage_create (Wave 3 Track 5 — persistent .viomontage.json AnimMontage authoring)
    if (tool_name == "anim_montage_create") {
        std::string asset_path = GetStr(args, "asset_path", "");
        if (asset_path.empty()) return fail("asset_path is required");
        std::string seq_path = GetStr(args, "sequence_path", "");
        std::string slot_name = GetStr(args, "slot_name", "DefaultSlot");
        double blend_in = GetNum(args, "blend_in", 0.2);
        double blend_out = GetNum(args, "blend_out", 0.2);
        double length = GetNum(args, "length", 1.2);

        std::string disk_path = resolveAuthorDiskPath(asset_path, ".viomontage.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        const Uuid7 mon_file_id = Uuid7::New();
        size_t sec_count = 0, not_count = 0;
        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write .viomontage.json: " + disk_path);
            f << "{\"montage_id\":\"" << mon_file_id.ToString() << "\""
              << ",\"asset_path\":\"" << EscapeJsonStr(asset_path) << "\""
              << ",\"sequence_path\":\"" << EscapeJsonStr(seq_path) << "\""
              << ",\"slot_name\":\"" << EscapeJsonStr(slot_name) << "\""
              << ",\"blend_in\":" << blend_in
              << ",\"blend_out\":" << blend_out
              << ",\"length\":" << length
              << ",\"sections\":[";
            auto sec_val = FindJsonField(args, "sections");
            if (sec_val.IsValid() && sec_val->Type == EJson::Array) {
                const auto& sarr = sec_val->AsArray();
                for (int32 si = 0; si < sarr.Num(); ++si) {
                    if (!sarr[si] || sarr[si]->Type != EJson::Object) continue;
                    auto so = sarr[si]->AsObject();
                    std::string sname = GetStr(so, "name", "Default");
                    double st = GetNum(so, "start_time", 0.0);
                    double et = GetNum(so, "end_time", length);
                    bool loop = GetBool(so, "loop", false);
                    if (sec_count++ > 0) f << ",";
                    f << "{\"section_id\":\"" << Uuid7::New().ToString() << "\""
                      << ",\"name\":\"" << EscapeJsonStr(sname) << "\""
                      << ",\"start_time\":" << st
                      << ",\"end_time\":" << et
                      << ",\"loop\":" << (loop ? "true" : "false") << "}";
                }
            }
            f << "],\"notifies\":[";
            auto not_val = FindJsonField(args, "notifies");
            if (not_val.IsValid() && not_val->Type == EJson::Array) {
                const auto& narr = not_val->AsArray();
                for (int32 ni = 0; ni < narr.Num(); ++ni) {
                    if (!narr[ni] || narr[ni]->Type != EJson::Object) continue;
                    auto no = narr[ni]->AsObject();
                    std::string nname = GetStr(no, "name", "Notify");
                    double ttime = GetNum(no, "trigger_time", 0.5);
                    if (not_count++ > 0) f << ",";
                    f << "{\"notify_id\":\"" << Uuid7::New().ToString() << "\""
                      << ",\"name\":\"" << EscapeJsonStr(nname) << "\""
                      << ",\"trigger_time\":" << ttime << "}";
                }
            }
            f << "]}\n";
        }

        auto* loaded_mon = LoadObject<UAnimMontage>(nullptr, asset_path.c_str());
        bool applied_to_actor = false;
        std::string apply_id_str = GetStr(args, "apply_actor_id", "");
        if (!apply_id_str.empty() && loaded_mon && world_) {
            Uuid7 aid;
            if (!Uuid7::FromString(apply_id_str, aid)) return fail("Invalid apply_actor_id UUIDv7");
            AActor* act = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
            if (!act || act->GetWorld() != world_) return fail("Actor not found: " + apply_id_str);
            FMontagePlayState mstate = PlayMontage(loaded_mon, 1.0f);
            AdvanceMontage(mstate, 0.05f, nullptr);
            applied_to_actor = mstate.bPlaying;
        }

        std::ostringstream ss;
        ss << "{\"ok\":true,\"montage_id\":\"" << (loaded_mon ? loaded_mon->ObjectId.ToString() : mon_file_id.ToString())
           << "\",\"asset_path\":\"" << EscapeJsonStr(asset_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"section_count\":" << (loaded_mon ? static_cast<size_t>(loaded_mon->Sections.Num()) : sec_count)
           << ",\"notify_count\":" << (loaded_mon ? static_cast<size_t>(loaded_mon->Notifies.Num()) : not_count)
           << ",\"play_length\":" << (loaded_mon ? loaded_mon->GetPlayLength() : static_cast<float>(length))
           << ",\"loaded_in_registry\":" << (loaded_mon ? "true" : "false")
           << ",\"applied_to_actor\":" << (applied_to_actor ? "true" : "false") << "}";
        return ss.str();
    }

    // 98. level_author (Wave 3 Track 5 — one-shot scene/level composition + reloadable .viomap.json persistence)
    if (tool_name == "level_author") {
        std::string map_path = GetStr(args, "map_path", "");
        if (map_path.empty()) return fail("map_path is required");
        if (!world_) return fail("No active world");
        const bool clear_world = GetBool(args, "clear_world", true);
        if (clear_world) {
            TArray<AActor*> existing = world_->Actors;
            for (AActor* a : existing) {
                if (IsValid(a)) a->Destroy();
            }
        }

        std::vector<Uuid7> spawned_ids;
        std::string disk_path = resolveAuthorDiskPath(map_path, ".viomap.json");
        std::error_code ec;
        fs::create_directories(fs::path(disk_path).parent_path(), ec);
        const Uuid7 map_id = Uuid7::New();

        std::ostringstream map_json;
        map_json << "{\"map_id\":\"" << map_id.ToString() << "\""
                 << ",\"map_path\":\"" << EscapeJsonStr(map_path) << "\""
                 << ",\"actors\":[";
        size_t written = 0;

        // Sun DirectionalLight
        {
            double sun_pitch = GetNum(args, "sun_pitch", -42.0);
            double sun_yaw = GetNum(args, "sun_yaw", -35.0);
            double sun_inten = GetNum(args, "sun_intensity", 3.6);
            auto* sun = world_->SpawnActor<AActor>();
            sun->NamePrivate = FName(TEXT("SunLight"));
            auto* dl = NewObject<UDirectionalLightComponent>(sun, TEXT("DirectionalLight"));
            dl->Intensity = static_cast<float>(sun_inten);
            dl->RegisterComponent();
            sun->RootComponent = dl;
            sun->SetActorRotation(FRotator(sun_pitch, sun_yaw, 0.0));
            spawned_ids.push_back(sun->ObjectId);
            if (written++ > 0) map_json << ",";
            map_json << "{\"actor_id\":\"" << sun->ObjectId.ToString() << "\",\"name\":\"SunLight\",\"type\":\"DirectionalLight\""
                     << ",\"location\":[0,0,500],\"rotation\":[" << sun_pitch << "," << sun_yaw << ",0],\"scale\":[1,1,1]"
                     << ",\"intensity\":" << sun_inten << "}";
        }
        // SkyLight
        {
            double sky_inten = GetNum(args, "sky_intensity", 1.15);
            auto* sky = world_->SpawnActor<AActor>();
            sky->NamePrivate = FName(TEXT("SkyLight"));
            auto* sl = NewObject<USkyLightComponent>(sky, TEXT("SkyLight"));
            sl->Intensity = static_cast<float>(sky_inten);
            sl->RegisterComponent();
            sky->RootComponent = sl;
            spawned_ids.push_back(sky->ObjectId);
            if (written++ > 0) map_json << ",";
            map_json << "{\"actor_id\":\"" << sky->ObjectId.ToString() << "\",\"name\":\"SkyLight\",\"type\":\"SkyLight\""
                     << ",\"location\":[0,0,600],\"rotation\":[0,0,0],\"scale\":[1,1,1],\"intensity\":" << sky_inten << "}";
        }
        // Camera
        {
            FVector cloc(-420.0, 0.0, 220.0);
            FRotator crot(-16.0, 0.0, 0.0);
            auto cam_val = FindJsonField(args, "camera");
            if (cam_val.IsValid() && cam_val->Type == EJson::Object) {
                GetVec3(cam_val->AsObject(), "location", cloc, cloc);
                GetRot(cam_val->AsObject(), "rotation", crot, crot);
            }
            auto* cam = world_->SpawnActor<ACameraActor>();
            cam->NamePrivate = FName(TEXT("MainCamera"));
            cam->SetActorLocationAndRotation(cloc, crot);
            spawned_ids.push_back(cam->ObjectId);
            if (written++ > 0) map_json << ",";
            map_json << "{\"actor_id\":\"" << cam->ObjectId.ToString() << "\",\"name\":\"MainCamera\",\"type\":\"CameraActor\""
                     << ",\"location\":[" << cloc.X << "," << cloc.Y << "," << cloc.Z << "]"
                     << ",\"rotation\":[" << crot.Pitch << "," << crot.Yaw << "," << crot.Roll << "],\"scale\":[1,1,1]}";
        }

        // Authored actors array
        auto actors_val = FindJsonField(args, "actors");
        if (actors_val.IsValid() && actors_val->Type == EJson::Array) {
            const auto& aarr = actors_val->AsArray();
            for (int32 ai = 0; ai < aarr.Num(); ++ai) {
                if (!aarr[ai] || aarr[ai]->Type != EJson::Object) continue;
                auto ao = aarr[ai]->AsObject();
                std::string aname = GetStr(ao, "name", "LevelActor_" + std::to_string(ai));
                std::string kind = LowerStr(GetStr(ao, "kind", GetStr(ao, "type", "static_mesh")));
                FVector loc, scl;
                FRotator rot;
                GetVec3(ao, "location", loc, FVector(0.0, 0.0, 0.0));
                GetRot(ao, "rotation", rot, FRotator::ZeroRotator);
                GetVec3(ao, "scale", scl, FVector::OneVector);
                FLinearColor col;
                GetColor4(ao, "color", col, FLinearColor(0.75f, 0.78f, 0.82f, 1.0f));
                double rough = GetNum(ao, "roughness", 0.45);
                double metal = GetNum(ao, "metallic", 0.0);
                std::string shape = GetStr(ao, "shape", "box");
                double size_cm = GetNum(ao, "size_cm", 120.0);
                std::string mesh_path = GetStr(ao, "mesh", GetStr(ao, "mesh_path", ""));
                std::string mat_path = GetStr(ao, "material", "");
                std::string bp_path = GetStr(ao, "blueprint", "");
                std::string bt_path = GetStr(ao, "behavior_tree", "");

                AActor* act = world_->SpawnActor<AActor>();
                act->NamePrivate = FName(aname.c_str());
                std::string json_type = "StaticMeshActor";
                if (kind == "point_light" || kind == "pointlight") {
                    json_type = "PointLight";
                    auto* pl = NewObject<UPointLightComponent>(act, TEXT("PointLight"));
                    pl->Intensity = static_cast<float>(GetNum(ao, "intensity", 5000.0));
                    pl->AttenuationRadius = static_cast<float>(GetNum(ao, "radius", 1000.0));
                    pl->LightColor = col;
                    pl->RegisterComponent();
                    act->RootComponent = pl;
                    act->SetActorLocation(loc);
                } else {
                    auto* smc = NewObject<UStaticMeshComponent>(act, TEXT("StaticMesh"));
                    UStaticMesh* mesh = mesh_path.empty() ? nullptr : LoadObject<UStaticMesh>(world_, mesh_path.c_str());
                    if (!mesh) mesh = CreatePrimitiveMesh(shape, size_cm);
                    UMaterialInterface* mat = mat_path.empty() ? nullptr : LoadObject<UMaterialInterface>(world_, mat_path.c_str());
                    if (!mat) {
                        auto* pm = NewObject<UMaterial>(act, TEXT("LevelActorMat"));
                        pm->VectorParameters.Add(FName(TEXT("BaseColor")), col);
                        pm->ScalarParameters.Add(FName(TEXT("Roughness")), static_cast<float>(rough));
                        pm->ScalarParameters.Add(FName(TEXT("Metalness")), static_cast<float>(metal));
                        mat = pm;
                    }
                    smc->SetStaticMesh(mesh);
                    smc->SetMaterial(0, mat);
                    smc->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
                    smc->RegisterComponent();
                    act->RootComponent = smc;
                    act->SetActorLocation(loc);
                    act->SetActorRotation(rot);
                    act->SetActorScale3D(scl);
                }
                if (!bp_path.empty()) AttachBlueprintRuntimeToActor(act, bp_path);
                if (!bt_path.empty()) {
                    if (auto* bt = LoadObject<UBehaviorTree>(nullptr, bt_path.c_str())) {
                        auto* aic = world_->SpawnActor<AAIController>();
                        aic->Possess(Cast<APawn>(act));
                        aic->RunBehaviorTree(bt);
                    }
                }
                spawned_ids.push_back(act->ObjectId);
                if (written++ > 0) map_json << ",";
                map_json << "{\"actor_id\":\"" << act->ObjectId.ToString() << "\""
                         << ",\"name\":\"" << EscapeJsonStr(aname) << "\""
                         << ",\"type\":\"" << json_type << "\""
                         << ",\"location\":[" << loc.X << "," << loc.Y << "," << loc.Z << "]"
                         << ",\"rotation\":[" << rot.Pitch << "," << rot.Yaw << "," << rot.Roll << "]"
                         << ",\"scale\":[" << scl.X << "," << scl.Y << "," << scl.Z << "]";
                if (json_type == "StaticMeshActor") {
                    map_json << ",\"shape\":\"" << EscapeJsonStr(shape) << "\",\"size_cm\":" << size_cm
                             << ",\"color\":[" << col.R << "," << col.G << "," << col.B << "," << col.A << "]"
                             << ",\"roughness\":" << rough << ",\"metallic\":" << metal;
                    if (!mesh_path.empty()) map_json << ",\"mesh\":\"" << EscapeJsonStr(mesh_path) << "\"";
                    if (!mat_path.empty()) map_json << ",\"material\":\"" << EscapeJsonStr(mat_path) << "\"";
                } else {
                    map_json << ",\"intensity\":" << GetNum(ao, "intensity", 5000.0)
                             << ",\"radius\":" << GetNum(ao, "radius", 1000.0);
                }
                if (!bp_path.empty()) map_json << ",\"blueprint\":\"" << EscapeJsonStr(bp_path) << "\"";
                if (!bt_path.empty()) map_json << ",\"behavior_tree\":\"" << EscapeJsonStr(bt_path) << "\"";
                map_json << "}";
            }
        }
        map_json << "]}\n";
        {
            std::ofstream f(disk_path, std::ios::trunc);
            if (!f) return fail("Failed to write .viomap.json: " + disk_path);
            f << map_json.str();
        }

        bool navmesh_built = false;
        if (GetBool(args, "build_navmesh", false)) {
            if (auto* nav = UNavigationSystemV1::GetCurrent(world_)) {
                FNavMeshConfig ncfg{};
                nav->BuildNavMesh(world_, ncfg);
                navmesh_built = true;
            }
        }

        std::ostringstream ss;
        ss << "{\"ok\":true,\"map_id\":\"" << map_id.ToString()
           << "\",\"map_path\":\"" << EscapeJsonStr(map_path)
           << "\",\"disk_path\":\"" << EscapeJsonStr(disk_path)
           << "\",\"actor_count\":" << spawned_ids.size()
           << ",\"actor_ids\":[";
        for (size_t i = 0; i < spawned_ids.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << spawned_ids[i].ToString() << "\"";
        }
        ss << "],\"navmesh_built\":" << (navmesh_built ? "true" : "false") << "}";
        return ss.str();
    }

    // 99. render_pick_actor_at_pixel (Wave 5 Track 5 — R32Uint semantic pixel-to-Actor UUIDv7 grounding)
    if (tool_name == "render_pick_actor_at_pixel") {
        if (!renderer_ || !renderer_->Device() || !world_) return fail("Renderer not initialized");
        int px = static_cast<int>(GetNum(args, "x", 0.0));
        int py = static_cast<int>(GetNum(args, "y", 0.0));
        if (GetBool(args, "render_first", true)) {
            FrameMetrics fm{};
            renderer_->RenderWorld(world_, hud_, nullptr, fm);
            last_metrics_ = fm;
        }
        std::vector<uint32_t> ids;
        int w = 0, h = 0;
        if (!renderer_->Device()->ReadbackActorPickIds(ids, w, h) || w <= 0 || h <= 0) {
            return fail("Actor pick buffer readback unavailable");
        }
        px = std::clamp(px, 0, w - 1);
        py = std::clamp(py, 0, h - 1);
        const uint32_t pick_id = ids[static_cast<size_t>(py) * static_cast<size_t>(w) + static_cast<size_t>(px)];
        const Uuid7 aid = renderer_->LookupActorIdByPickId(pick_id);
        AActor* act = aid.IsValid() ? Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid)) : nullptr;
        std::ostringstream ss;
        ss << "{\"ok\":true,\"x\":" << px << ",\"y\":" << py
           << ",\"width\":" << w << ",\"height\":" << h
           << ",\"pick_id\":" << pick_id
           << ",\"hit\":" << (aid.IsValid() ? "true" : "false")
           << ",\"actor_id\":\"" << (aid.IsValid() ? aid.ToString() : "") << "\"";
        if (act) {
            FVector loc = act->GetActorLocation();
            ss << ",\"class_name\":\"" << EscapeJsonStr(act->GetClass() ? act->GetClass()->GetName().Std() : "AActor")
               << "\",\"name\":\"" << EscapeJsonStr(act->GetName().Std())
               << "\",\"location\":[" << loc.X << "," << loc.Y << "," << loc.Z << "]";
        }
        ss << "}";
        return ss.str();
    }

    // 100. render_get_visible_actors_2d_bboxes (Wave 5 Track 5 — exact screen-space 2D bounding boxes by UUIDv7)
    if (tool_name == "render_get_visible_actors_2d_bboxes") {
        if (!renderer_ || !renderer_->Device() || !world_) return fail("Renderer not initialized");
        if (GetBool(args, "render_first", true)) {
            FrameMetrics fm{};
            renderer_->RenderWorld(world_, hud_, nullptr, fm);
            last_metrics_ = fm;
        }
        std::vector<uint32_t> ids;
        int w = 0, h = 0;
        if (!renderer_->Device()->ReadbackActorPickIds(ids, w, h) || w <= 0 || h <= 0) {
            return fail("Actor pick buffer readback unavailable");
        }
        struct BBoxAcc { int x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1; uint64_t pixels = 0; };
        std::unordered_map<uint32_t, BBoxAcc> accs;
        for (int y = 0; y < h; ++y) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);
            for (int x = 0; x < w; ++x) {
                uint32_t pid = ids[row + static_cast<size_t>(x)];
                if (pid == 0u) continue;
                auto& b = accs[pid];
                if (x < b.x0) b.x0 = x;
                if (x > b.x1) b.x1 = x;
                if (y < b.y0) b.y0 = y;
                if (y > b.y1) b.y1 = y;
                b.pixels++;
            }
        }
        const double total_px = static_cast<double>(w) * static_cast<double>(h);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"width\":" << w << ",\"height\":" << h
           << ",\"visible_count\":" << accs.size() << ",\"actors\":[";
        bool first = true;
        for (const auto& [pid, b] : accs) {
            const Uuid7 aid = renderer_->LookupActorIdByPickId(pid);
            AActor* act = aid.IsValid() ? Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid)) : nullptr;
            if (!first) ss << ",";
            first = false;
            ss << "{\"pick_id\":" << pid
               << ",\"actor_id\":\"" << (aid.IsValid() ? aid.ToString() : "") << "\""
               << ",\"name\":\"" << EscapeJsonStr(act ? act->GetName().Std() : "") << "\""
               << ",\"bbox\":[" << b.x0 << "," << b.y0 << "," << b.x1 << "," << b.y1 << "]"
               << ",\"pixel_count\":" << b.pixels
               << ",\"coverage_pct\":" << (static_cast<double>(b.pixels) * 100.0 / std::max(1.0, total_px)) << "}";
        }
        ss << "]}";
        return ss.str();
    }

    // 101. render_capture_segmentation_mask (Wave 5 Track 5 — false-color semantic UUIDv7 mask PNG + 2D bboxes)
    if (tool_name == "render_capture_segmentation_mask") {
        if (!renderer_ || !renderer_->Device() || !world_) return fail("Renderer not initialized");
        std::string out_path = GetStr(args, "output_path", "");
        if (out_path.empty()) return fail("output_path is required");
        bool draw_bboxes = GetBool(args, "draw_bboxes", true);
        if (GetBool(args, "render_first", true)) {
            FrameMetrics fm{};
            renderer_->RenderWorld(world_, hud_, nullptr, fm);
            last_metrics_ = fm;
        }
        std::vector<uint32_t> ids;
        int w = 0, h = 0;
        if (!renderer_->Device()->ReadbackActorPickIds(ids, w, h) || w <= 0 || h <= 0) {
            return fail("Actor pick buffer readback unavailable");
        }
        struct BBoxAcc { int x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1; uint64_t pixels = 0; };
        std::unordered_map<uint32_t, BBoxAcc> accs;
        std::vector<uint8_t> rgba(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 0u);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t pi = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                const uint32_t pid = ids[pi];
                if (pid == 0u) {
                    rgba[pi * 4 + 0] = 18u; rgba[pi * 4 + 1] = 22u; rgba[pi * 4 + 2] = 32u; rgba[pi * 4 + 3] = 255u;
                } else {
                    auto& b = accs[pid];
                    if (x < b.x0) b.x0 = x;
                    if (x > b.x1) b.x1 = x;
                    if (y < b.y0) b.y0 = y;
                    if (y > b.y1) b.y1 = y;
                    b.pixels++;
                    uint32_t h1 = pid * 2654435761u;
                    uint32_t h2 = (pid ^ 0x9e3779b9u) * 2246822519u;
                    uint32_t h3 = (pid + 17u) * 3266489917u;
                    rgba[pi * 4 + 0] = static_cast<uint8_t>(65u + ((h1 >> 24) % 185u));
                    rgba[pi * 4 + 1] = static_cast<uint8_t>(65u + ((h2 >> 24) % 185u));
                    rgba[pi * 4 + 2] = static_cast<uint8_t>(65u + ((h3 >> 24) % 185u));
                    rgba[pi * 4 + 3] = 255u;
                }
            }
        }
        if (draw_bboxes) {
            auto putPx = [&](int px, int py) {
                if (px < 0 || py < 0 || px >= w || py >= h) return;
                size_t pi = (static_cast<size_t>(py) * static_cast<size_t>(w) + static_cast<size_t>(px)) * 4u;
                rgba[pi + 0] = 255u; rgba[pi + 1] = 255u; rgba[pi + 2] = 255u; rgba[pi + 3] = 255u;
            };
            for (const auto& [pid, b] : accs) {
                if (b.pixels < 16u || b.x1 <= b.x0 || b.y1 <= b.y0) continue;
                for (int x = b.x0; x <= b.x1; ++x) { putPx(x, b.y0); putPx(x, b.y0 + 1); putPx(x, b.y1); putPx(x, b.y1 - 1); }
                for (int y = b.y0; y <= b.y1; ++y) { putPx(b.x0, y); putPx(b.x0 + 1, y); putPx(b.x1, y); putPx(b.x1 - 1, y); }
            }
        }
        // Write valid PNG via zlib
        std::error_code ec;
        fs::path p(out_path);
        if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
        std::vector<uint8_t> raw;
        raw.reserve(static_cast<size_t>(h) * (1u + static_cast<size_t>(w) * 4u));
        for (int y = 0; y < h; ++y) {
            raw.push_back(0u);
            const uint8_t* rptr = rgba.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
            raw.insert(raw.end(), rptr, rptr + static_cast<size_t>(w) * 4u);
        }
        uLongf zlen = ::compressBound(static_cast<uLong>(raw.size()));
        std::vector<uint8_t> zbuf(zlen);
        if (::compress2(zbuf.data(), &zlen, raw.data(), static_cast<uLong>(raw.size()), 6) != Z_OK) {
            return fail("PNG compression failed");
        }
        zbuf.resize(zlen);
        std::ofstream pf(out_path, std::ios::binary | std::ios::trunc);
        if (!pf) return fail("Failed to open segmentation output_path: " + out_path);
        auto writeBE32 = [&](uint32_t v) {
            uint8_t b[4] = {static_cast<uint8_t>(v >> 24), static_cast<uint8_t>(v >> 16),
                            static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v)};
            pf.write(reinterpret_cast<const char*>(b), 4);
        };
        auto writeChunk = [&](const char tag[4], const uint8_t* data, uint32_t len) {
            writeBE32(len);
            pf.write(tag, 4);
            if (len > 0 && data) pf.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
            uLong crc = ::crc32(0u, reinterpret_cast<const Bytef*>(tag), 4u);
            if (len > 0 && data) crc = ::crc32(crc, data, len);
            writeBE32(static_cast<uint32_t>(crc));
        };
        const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
        pf.write(reinterpret_cast<const char*>(sig), 8);
        uint8_t ihdr[13]{};
        ihdr[0] = static_cast<uint8_t>(w >> 24); ihdr[1] = static_cast<uint8_t>(w >> 16);
        ihdr[2] = static_cast<uint8_t>(w >> 8);  ihdr[3] = static_cast<uint8_t>(w);
        ihdr[4] = static_cast<uint8_t>(h >> 24); ihdr[5] = static_cast<uint8_t>(h >> 16);
        ihdr[6] = static_cast<uint8_t>(h >> 8);  ihdr[7] = static_cast<uint8_t>(h);
        ihdr[8] = 8u; ihdr[9] = 6u;
        writeChunk("IHDR", ihdr, 13u);
        writeChunk("IDAT", zbuf.data(), static_cast<uint32_t>(zbuf.size()));
        writeChunk("IEND", nullptr, 0u);
        pf.close();

        std::ostringstream ss;
        ss << "{\"ok\":true,\"output_path\":\"" << EscapeJsonStr(out_path)
           << "\",\"width\":" << w << ",\"height\":" << h
           << ",\"visible_actors\":" << accs.size() << "}";
        return ss.str();
    }

    // 102. world_checkpoint (Wave 5 Track 5 — deterministic full world state checkpoint)
    if (tool_name == "world_checkpoint") {
        if (!world_) return fail("No active world");
        uint64_t seed = static_cast<uint64_t>(std::max(0, static_cast<int>(GetNum(args, "rng_seed", 0.0))));
        Uuid7 cid = checkpoint_mgr_.CaptureCheckpoint(world_, &articulated_physics_, seed);
        if (!cid.IsValid()) return fail("Failed to capture checkpoint");
        const auto* cp = checkpoint_mgr_.FindCheckpoint(cid);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"checkpoint_id\":\"" << cid.ToString()
           << "\",\"world_time\":" << (cp ? cp->world_time_seconds : 0.0)
           << ",\"actor_count\":" << (cp ? cp->actors.size() : 0u)
           << ",\"physics_body_count\":" << (cp ? cp->physics_bodies.size() : 0u) << "}";
        return ss.str();
    }

    // 103. world_restore (Wave 5 Track 5 — deterministic time-travel rollback to checkpoint_id)
    if (tool_name == "world_restore") {
        if (!world_) return fail("No active world");
        Uuid7 cid;
        if (!Uuid7::FromString(GetStr(args, "checkpoint_id", ""), cid)) return fail("Valid checkpoint_id UUIDv7 required");
        if (!checkpoint_mgr_.RestoreCheckpoint(cid, world_, &articulated_physics_)) {
            return fail("Checkpoint not found: " + cid.ToString());
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"checkpoint_id\":\"" << cid.ToString()
           << "\",\"restored_time\":" << world_->TimeSeconds << "}";
        return ss.str();
    }

    // 104. world_fork (Wave 5 Track 5 — clone checkpoint into isolated independent UWorld*)
    if (tool_name == "world_fork") {
        Uuid7 cid;
        if (!Uuid7::FromString(GetStr(args, "checkpoint_id", ""), cid)) {
            if (!world_) return fail("Valid checkpoint_id or active world required");
            cid = checkpoint_mgr_.CaptureCheckpoint(world_, &articulated_physics_, 0);
        }
        UWorld* fw = checkpoint_mgr_.ForkWorldFromCheckpoint(cid);
        if (!fw) return fail("Failed to fork world from checkpoint");
        forked_worlds_[fw->ObjectId] = fw;
        std::ostringstream ss;
        ss << "{\"ok\":true,\"checkpoint_id\":\"" << cid.ToString()
           << "\",\"forked_world_id\":\"" << fw->ObjectId.ToString()
           << "\",\"actor_count\":" << fw->Actors.Num() << "}";
        return ss.str();
    }

    // 105. world_batch_simulate (Wave 5 Track 5 — parallel N-world rollout across all CPU cores)
    if (tool_name == "world_batch_simulate") {
        if (!world_) return fail("No active world");
        Uuid7 cid;
        if (!Uuid7::FromString(GetStr(args, "checkpoint_id", ""), cid) || !checkpoint_mgr_.FindCheckpoint(cid)) {
            cid = checkpoint_mgr_.CaptureCheckpoint(world_, &articulated_physics_, 0);
        }
        const auto* cp = checkpoint_mgr_.FindCheckpoint(cid);
        if (!cp) return fail("Failed to prepare base checkpoint");
        FVioBatchRolloutConfig bcfg;
        bcfg.world_count = std::clamp(static_cast<int>(GetNum(args, "world_count", 16.0)), 1, 64);
        bcfg.steps_per_world = std::clamp(static_cast<int>(GetNum(args, "steps_per_world", 30.0)), 1, 1000);
        bcfg.delta_seconds = static_cast<float>(GetNum(args, "delta_seconds", 0.016667));
        bcfg.base_seed = static_cast<uint64_t>(std::max(0, static_cast<int>(GetNum(args, "base_seed", 1337.0))));
        FVioBatchSimResult bres = FVioWorldBatchPool::RunParallelBatch(*cp, bcfg);
        std::ostringstream ss;
        ss << "{\"ok\":" << (bres.ok ? "true" : "false")
           << ",\"batch_id\":\"" << bres.batch_id.ToString()
           << "\",\"world_count\":" << bres.world_count
           << ",\"steps_per_world\":" << bres.steps_per_world
           << ",\"total_world_steps\":" << bres.total_world_steps
           << ",\"wall_time_ms\":" << bres.wall_time_ms
           << ",\"world_steps_per_sec\":" << bres.world_steps_per_sec << "}";
        return ss.str();
    }

    // 106. audio_trace_acoustics (Wave 5 Track 4 — BVH acoustic ray-tracing + HRTF + FFT convolution RIR)
    if (tool_name == "audio_trace_acoustics") {
        if (!world_) return fail("No active world");
        FVector src, lis, fwd, rgt;
        GetVec3(args, "source_location", src, FVector(300.0, 0.0, 120.0));
        GetVec3(args, "listener_location", lis, FVector::ZeroVector);
        GetVec3(args, "listener_forward", fwd, FVector::ForwardVector);
        GetVec3(args, "listener_right", rgt, FVector::RightVector);
        int rays = std::clamp(static_cast<int>(GetNum(args, "ray_count", 64.0)), 8, 256);
        int bounces = std::clamp(static_cast<int>(GetNum(args, "max_bounces", 4.0)), 1, 8);
        float absorption = static_cast<float>(GetNum(args, "wall_absorption", 0.25));
        bool apply_to_engine = GetBool(args, "apply_to_audio_engine", true);

        FVioAcousticTraceResult tr = FVioAcousticTracer::TraceSourceToListener(
            world_->Collision, src, lis, fwd, rgt, rays, bounces, absorption, AudioEngine::kSampleRate);
        if (apply_to_engine) {
            AudioEngine::Get().SetHrtfEnabled(true);
            AudioEngine::Get().SetAcousticRir(tr.rir_l, tr.rir_r, static_cast<float>(GetNum(args, "wet_mix", 0.35)));
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"trace_id\":\"" << tr.trace_id.ToString()
           << "\",\"direct_occlusion\":" << tr.direct_occlusion
           << ",\"obstruction_lpf_hz\":" << tr.obstruction_lpf_hz
           << ",\"estimated_rt60_s\":" << tr.estimated_rt60_s
           << ",\"mean_free_path_m\":" << tr.mean_free_path_m
           << ",\"ray_hit_ratio\":" << tr.ray_hit_ratio
           << ",\"early_reflection_count\":" << tr.early_reflections.size()
           << ",\"rir_samples\":" << tr.rir_l.size() << "}";
        return ss.str();
    }

    // 107. world_export_usd (Wave 5 Track 6 + Wave 6 Track 7 — OpenUSD ASCII .usda & Binary Crate .usdc exporter)
    if (tool_name == "world_export_usd") {
        if (!world_) return fail("No active world");
        std::string out_path = GetStr(args, "output_path", "");
        if (out_path.empty()) return fail("output_path is required");
        std::string lower_path = out_path;
        for (char& ch : lower_path) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        const bool is_crate = (lower_path.size() >= 5u && lower_path.substr(lower_path.size() - 5u) == ".usdc");
        std::string err;
        FUsdExportResult res{};
        bool ok = false;
        if (is_crate) {
            ok = ExportWorldToUsdCrate(world_, out_path, &res);
            err = res.error;
        } else {
            ok = ExportWorldToUsdAscii(world_, out_path, &err);
        }
        if (!ok) {
            return fail(err.empty() ? "Failed to export USD file" : err);
        }
        std::error_code ec;
        const uint64_t bytes = fs::exists(out_path, ec) ? fs::file_size(out_path, ec) : 0u;
        std::ostringstream ss;
        ss << "{\"ok\":true,\"format\":\"" << (is_crate ? "usdc" : "usda")
           << "\",\"output_path\":\"" << EscapeJsonStr(out_path)
           << "\",\"bytes\":" << bytes << "}";
        return ss.str();
    }

    // 108. playtest_record_video (Wave 6 Track 8 — tick, render, and hardware H.264 encode live .mp4 playtest video)
    if (tool_name == "playtest_record_video") {
        if (!renderer_ || !world_) return fail("Renderer or world not initialized");
        std::string out_path = GetStr(args, "output_path", "");
        if (out_path.empty()) return fail("output_path is required");
        const int steps = std::clamp(static_cast<int>(GetNum(args, "steps", 24.0)), 1, 300);
        const float fps = static_cast<float>(std::clamp(GetNum(args, "fps", 30.0), 1.0, 120.0));
        const double dt = std::clamp(GetNum(args, "dt", 1.0 / static_cast<double>(fps)), 1e-4, 0.25);

        std::vector<FVioVideoFrame> frames;
        frames.reserve(static_cast<size_t>(steps));
        int fw = 0, fh = 0;
        for (int i = 0; i < steps; ++i) {
            world_->Tick(static_cast<float>(dt));
            articulated_physics_.Step(dt, &world_->Collision, 2, 6);
            for (auto& [cid, cloth] : cloth_sims_) cloth.Step(dt, &world_->Collision, 2);
            for (auto& [vid, veh] : vehicle_sims_) veh.Step(dt, 4);
            for (auto& [sbid, sb] : softbody_sims_) sb.Step(dt, 6, 4);
            for (auto& [chid, ch] : featherstone_chains_) ch.Step(dt, 4);
            if (sequence_player_ && sequence_player_->IsPlaying()) {
                sequence_player_->Tick(static_cast<float>(dt));
            }
            FrameMetrics fm{};
            if (!renderer_->RenderWorld(world_, hud_, nullptr, fm)) {
                return fail("RenderWorld failed while recording video");
            }
            last_metrics_ = fm;
            FVioVideoFrame vf{};
            if (!renderer_->ReadbackRGBA8(vf.RGBA8, vf.Width, vf.Height) || vf.Width <= 0 || vf.Height <= 0) {
                return fail("ReadbackRGBA8 failed while recording video");
            }
            fw = vf.Width;
            fh = vf.Height;
            frames.push_back(std::move(vf));
        }
        if (!EncodeTestMp4VideoHardware(out_path, frames, fps)) {
            return fail("Hardware H.264 MP4 encoding failed");
        }
        std::error_code ec;
        const uint64_t bytes = fs::exists(out_path, ec) ? fs::file_size(out_path, ec) : 0u;
        std::ostringstream ss;
        ss << "{\"ok\":true,\"output_path\":\"" << EscapeJsonStr(out_path)
           << "\",\"frames\":" << frames.size()
           << ",\"width\":" << fw << ",\"height\":" << fh
           << ",\"fps\":" << fps << ",\"bytes\":" << bytes << "}";
        return ss.str();
    }

    // 109. playtest_assert_semantic_iou (Wave 6 Track 8 — GPU R32Uint pick buffer bounding-box IoU assertion by UUIDv7)
    if (tool_name == "playtest_assert_semantic_iou") {
        if (!renderer_ || !renderer_->Device() || !world_) return fail("Renderer not initialized");
        Uuid7 target_id;
        if (!Uuid7::FromString(GetStr(args, "actor_id", ""), target_id)) {
            return fail("Valid actor_id (UUIDv7) is required");
        }
        const bool normalized = GetBool(args, "normalized", false);
        const double min_iou = std::clamp(GetNum(args, "min_iou", 0.25), 0.0, 1.0);
        if (GetBool(args, "render_first", true)) {
            FrameMetrics fm{};
            renderer_->RenderWorld(world_, hud_, nullptr, fm);
            last_metrics_ = fm;
        }
        std::vector<uint32_t> ids;
        int w = 0, h = 0;
        if (!renderer_->Device()->ReadbackActorPickIds(ids, w, h) || w <= 0 || h <= 0) {
            return fail("Actor pick buffer readback unavailable");
        }
        double ex0 = 0.0, ey0 = 0.0, ex1 = static_cast<double>(w - 1), ey1 = static_cast<double>(h - 1);
        const TArray<TSharedPtr<FJsonValue>>* eb_arr = nullptr;
        if (args.IsValid() && args->TryGetArrayField(TEXT("expected_bbox"), eb_arr) && eb_arr && eb_arr->Num() >= 4) {
            auto jnum = [](const TSharedPtr<FJsonValue>& v) -> double {
                return (v && v->Type == EJson::Number) ? v->AsNumber() : 0.0;
            };
            ex0 = jnum((*eb_arr)[0]);
            ey0 = jnum((*eb_arr)[1]);
            ex1 = jnum((*eb_arr)[2]);
            ey1 = jnum((*eb_arr)[3]);
            if (normalized) {
                ex0 *= static_cast<double>(w);
                ey0 *= static_cast<double>(h);
                ex1 *= static_cast<double>(w);
                ey1 *= static_cast<double>(h);
            }
        }
        int ax0 = w, ay0 = h, ax1 = -1, ay1 = -1;
        uint64_t pixel_count = 0;
        for (int y = 0; y < h; ++y) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);
            for (int x = 0; x < w; ++x) {
                const uint32_t pid = ids[row + static_cast<size_t>(x)];
                if (pid == 0u) continue;
                if (renderer_->LookupActorIdByPickId(pid) == target_id) {
                    if (x < ax0) ax0 = x;
                    if (x > ax1) ax1 = x;
                    if (y < ay0) ay0 = y;
                    if (y > ay1) ay1 = y;
                    ++pixel_count;
                }
            }
        }
        double iou = 0.0;
        if (pixel_count > 0 && ax1 >= ax0 && ay1 >= ay0 && ex1 >= ex0 && ey1 >= ey0) {
            const double ix0 = std::max(static_cast<double>(ax0), ex0);
            const double iy0 = std::max(static_cast<double>(ay0), ey0);
            const double ix1 = std::min(static_cast<double>(ax1 + 1), ex1 + 1.0);
            const double iy1 = std::min(static_cast<double>(ay1 + 1), ey1 + 1.0);
            const double inter = std::max(0.0, ix1 - ix0) * std::max(0.0, iy1 - iy0);
            const double area_a = static_cast<double>(ax1 - ax0 + 1) * static_cast<double>(ay1 - ay0 + 1);
            const double area_e = (ex1 - ex0 + 1.0) * (ey1 - ey0 + 1.0);
            const double uni = area_a + area_e - inter;
            if (uni > 1e-6) iou = inter / uni;
        }
        const bool passed = (pixel_count > 0 && iou >= min_iou);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"passed\":" << (passed ? "true" : "false")
           << ",\"actor_id\":\"" << target_id.ToString()
           << "\",\"iou\":" << iou
           << ",\"min_iou\":" << min_iou
           << ",\"pixel_count\":" << pixel_count
           << ",\"width\":" << w << ",\"height\":" << h
           << ",\"actual_bbox\":[" << (pixel_count ? ax0 : -1) << "," << (pixel_count ? ay0 : -1)
           << "," << (pixel_count ? ax1 : -1) << "," << (pixel_count ? ay1 : -1) << "]"
           << ",\"expected_bbox\":[" << ex0 << "," << ey0 << "," << ex1 << "," << ey1 << "]}";
        return ss.str();
    }

    // 110. physics_create_vehicle_or_softbody (Wave 6 Track 6 & 8 — live Pacejka vehicle, XPBD FEM softbody, or Featherstone chain)
    if (tool_name == "physics_create_vehicle_or_softbody") {
        std::string kind = GetStr(args, "kind", "vehicle");
        FVector origin;
        GetVec3(args, "origin", origin, FVector(0.0, 0.0, 100.0));
        const int steps = std::clamp(static_cast<int>(GetNum(args, "steps", 30.0)), 0, 600);
        const double dt = std::clamp(GetNum(args, "dt", 1.0 / 60.0), 1e-4, 0.1);

        if (kind == "softbody") {
            FVector he;
            GetVec3(args, "half_extents", he, FVector(45.0, 45.0, 45.0));
            const int nx = std::clamp(static_cast<int>(GetNum(args, "nx", 2.0)), 1, 8);
            const int ny = std::clamp(static_cast<int>(GetNum(args, "ny", 2.0)), 1, 8);
            const int nz = std::clamp(static_cast<int>(GetNum(args, "nz", 2.0)), 1, 8);
            const double mass = std::max(0.5, GetNum(args, "mass", 12.0));
            const double ym = std::max(1e3, GetNum(args, "youngs_modulus", 2.5e5));
            const double pr = std::clamp(GetNum(args, "poisson_ratio", 0.38), 0.05, 0.48);
            FVioTetSoftBody sb;
            sb.CreateBoxLattice(origin, he, nx, ny, nz, mass, ym, pr);
            sb.SetFloor(GetNum(args, "floor_z", 0.0), 0.5, 0.25, true);
            for (int i = 0; i < steps; ++i) sb.Step(dt, 6, 4);
            const Uuid7 id = sb.body_id;
            const double rest_v = sb.RestVolume();
            const double cur_v = sb.ComputeTotalVolume();
            const FVector com = sb.ComputeCenterOfMass();
            const size_t vc = sb.VertexCount();
            const size_t tc = sb.TetCount();
            softbody_sims_[id] = std::move(sb);
            std::ostringstream ss;
            ss << "{\"ok\":true,\"kind\":\"softbody\",\"sim_id\":\"" << id.ToString()
               << "\",\"vertex_count\":" << vc << ",\"tet_count\":" << tc
               << ",\"rest_volume\":" << rest_v << ",\"current_volume\":" << cur_v
               << ",\"center_of_mass\":[" << com.X << "," << com.Y << "," << com.Z << "]}";
            return ss.str();
        }

        if (kind == "featherstone") {
            const int link_count = std::clamp(static_cast<int>(GetNum(args, "link_count", 3.0)), 1, 16);
            const double link_len = std::max(5.0, GetNum(args, "link_length_cm", 60.0));
            const double base_mass = std::max(0.1, GetNum(args, "base_mass", 10.0));
            const double tip_mass = std::max(0.1, GetNum(args, "tip_mass", 1.0));
            const double init_q = GetNum(args, "initial_angle", 0.45);
            FVioFeatherstoneChain ch;
            ch.root_transform = FTransform(FQuat::Identity, origin, FVector::OneVector);
            for (int i = 0; i < link_count; ++i) {
                FVioArticulatedLink lk;
                lk.parent_index = i - 1;
                const double t = (link_count > 1) ? static_cast<double>(i) / static_cast<double>(link_count - 1) : 0.0;
                lk.mass = base_mass * (1.0 - t) + tip_mass * t;
                const double I = (1.0 / 12.0) * lk.mass * link_len * link_len;
                lk.inertia_diag = FVector(I, I, I * 0.25);
                lk.parent_to_joint = (i == 0) ? FVector::ZeroVector : FVector(0.0, 0.0, -link_len);
                lk.joint_to_com = FVector(0.0, 0.0, -0.5 * link_len);
                lk.joint_axis = FVector(0.0, 1.0, 0.0);
                lk.q = (i == 0) ? init_q : 0.1 * i;
                lk.damping = 0.02;
                ch.AddLink(lk);
            }
            for (int i = 0; i < steps; ++i) ch.Step(dt, 4);
            const Uuid7 id = ch.chain_id;
            const double drift = ch.ComputeJointDriftCm();
            const double energy = ch.ComputeTotalEnergy();
            const size_t lc = ch.LinkCount();
            featherstone_chains_[id] = std::move(ch);
            std::ostringstream ss;
            ss << "{\"ok\":true,\"kind\":\"featherstone\",\"sim_id\":\"" << id.ToString()
               << "\",\"link_count\":" << lc << ",\"joint_drift_cm\":" << drift
               << ",\"total_energy\":" << energy << "}";
            return ss.str();
        }

        // Default: 4-wheel Pacejka Magic Formula Vehicle
        FVioVehicleSim veh;
        veh.pos = origin;
        const double floor_z = GetNum(args, "floor_z", 0.0);
        veh.SetHeightFunction([floor_z](double, double) { return floor_z; });
        veh.SetControls(GetNum(args, "throttle", 0.75), GetNum(args, "brake", 0.0),
                        GetNum(args, "steer", 0.0), GetBool(args, "handbrake", false));
        for (int i = 0; i < steps; ++i) veh.Step(dt, 4);
        const Uuid7 id = veh.vehicle_id;
        const double speed_kmh = veh.SpeedKmh();
        const double fwd_kmh = veh.ForwardSpeedKmh();
        const double rpm = veh.EngineRpm();
        const int gear = veh.CurrentGear();
        int grounded = 0;
        for (const auto& w : veh.WheelStates()) if (w.grounded) ++grounded;
        const FVector p = veh.pos;
        vehicle_sims_[id] = std::move(veh);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"kind\":\"vehicle\",\"sim_id\":\"" << id.ToString()
           << "\",\"speed_kmh\":" << speed_kmh << ",\"forward_speed_kmh\":" << fwd_kmh
           << ",\"engine_rpm\":" << rpm << ",\"gear\":" << gear
           << ",\"grounded_wheels\":" << grounded
           << ",\"location\":[" << p.X << "," << p.Y << "," << p.Z << "]}";
        return ss.str();
    }

    // 111. render_capture_gbuffer_views (Wave 7 Track 8 — 2x2 Color / Normals / Depth / Velocity contact sheet)
    if (tool_name == "render_capture_gbuffer_views") {
        if (!renderer_ || !renderer_->Device() || !world_) return fail("Renderer not initialized");
        if (GetBool(args, "render_first", true)) {
            FrameMetrics fm{};
            renderer_->RenderWorld(world_, hud_, nullptr, fm);
            last_metrics_ = fm;
        }
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        if (!renderer_->Device()->ReadbackGBufferContactSheetRGBA8(rgba, w, h) || w <= 0 || h <= 0) {
            return fail("G-Buffer contact sheet readback unavailable");
        }
        const std::string out_path = GetStr(args, "output_path", "");
        const bool include_b64 = GetBool(args, "include_base64", false);
        std::vector<uint8_t> png_bytes;
        if (!out_path.empty() || include_b64) {
            std::vector<uint8_t> raw;
            raw.reserve(static_cast<size_t>(h) * (1u + static_cast<size_t>(w) * 4u));
            for (int y = 0; y < h; ++y) {
                raw.push_back(0u);
                const uint8_t* row = rgba.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
                raw.insert(raw.end(), row, row + static_cast<size_t>(w) * 4u);
            }
            uLongf zlen = ::compressBound(static_cast<uLong>(raw.size()));
            std::vector<uint8_t> zbuf(zlen);
            if (::compress2(zbuf.data(), &zlen, raw.data(), static_cast<uLong>(raw.size()), 6) != Z_OK) {
                return fail("PNG compression failed");
            }
            zbuf.resize(zlen);
            auto appendBE32 = [&](uint32_t v) {
                png_bytes.push_back(static_cast<uint8_t>(v >> 24));
                png_bytes.push_back(static_cast<uint8_t>(v >> 16));
                png_bytes.push_back(static_cast<uint8_t>(v >> 8));
                png_bytes.push_back(static_cast<uint8_t>(v));
            };
            auto appendChunk = [&](const char tag[4], const uint8_t* data, uint32_t len) {
                appendBE32(len);
                png_bytes.insert(png_bytes.end(), tag, tag + 4);
                if (len > 0 && data) png_bytes.insert(png_bytes.end(), data, data + len);
                uLong crc = ::crc32(0u, reinterpret_cast<const Bytef*>(tag), 4u);
                if (len > 0 && data) crc = ::crc32(crc, data, len);
                appendBE32(static_cast<uint32_t>(crc));
            };
            const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
            png_bytes.insert(png_bytes.end(), sig, sig + 8);
            uint8_t ihdr[13]{};
            ihdr[0] = static_cast<uint8_t>(w >> 24); ihdr[1] = static_cast<uint8_t>(w >> 16);
            ihdr[2] = static_cast<uint8_t>(w >> 8);  ihdr[3] = static_cast<uint8_t>(w);
            ihdr[4] = static_cast<uint8_t>(h >> 24); ihdr[5] = static_cast<uint8_t>(h >> 16);
            ihdr[6] = static_cast<uint8_t>(h >> 8);  ihdr[7] = static_cast<uint8_t>(h);
            ihdr[8] = 8u; ihdr[9] = 6u;
            appendChunk("IHDR", ihdr, 13u);
            appendChunk("IDAT", zbuf.data(), static_cast<uint32_t>(zbuf.size()));
            appendChunk("IEND", nullptr, 0u);
            if (!out_path.empty()) {
                std::error_code ec;
                fs::path op(out_path);
                if (op.has_parent_path()) fs::create_directories(op.parent_path(), ec);
                std::ofstream pf(out_path, std::ios::binary | std::ios::trunc);
                if (!pf) return fail("Failed to open output_path: " + out_path);
                pf.write(reinterpret_cast<const char*>(png_bytes.data()), static_cast<std::streamsize>(png_bytes.size()));
                pf.close();
            }
            if (include_b64) {
                out_image_base64 = Base64Encode(png_bytes);
            }
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"width\":" << w << ",\"height\":" << h
           << ",\"output_path\":\"" << EscapeJsonStr(out_path)
           << "\",\"quadrants\":[\"color\",\"normals\",\"depth\",\"velocity\"]}";
        return ss.str();
    }

    // 112. gi_inspect_radiance_cache (Wave 7 Track 2 & 8 — Sparse 3D Brick SDF & World-Space Radiance Cache)
    if (tool_name == "gi_inspect_radiance_cache") {
        const float voxel_sz = static_cast<float>(std::clamp(GetNum(args, "voxel_size_cm", 25.0), 5.0, 200.0));
        const float cell_sz = static_cast<float>(std::clamp(GetNum(args, "cell_size_cm", 60.0), 15.0, 400.0));
        const bool upload_gpu = GetBool(args, "upload_to_gpu", true);
        std::vector<SdfPrimitiveInput> prims;
        std::vector<FVioRadianceSurfaceSample> samples;
        if (world_) {
            for (AActor* a : world_->Actors) {
                if (!a || a->IsGarbage() || !a->RootComponent) continue;
                auto* smc = Cast<UStaticMeshComponent>(a->RootComponent);
                if (!smc) continue;
                SdfPrimitiveInput p;
                p.type = ESdfPrimitiveType::Box;
                p.center = a->GetActorLocation();
                FVector sc = a->GetActorScale3D();
                p.half_extents = FVector(std::max(25.0, std::fabs(sc.X) * 60.0),
                                         std::max(25.0, std::fabs(sc.Y) * 60.0),
                                         std::max(15.0, std::fabs(sc.Z) * 60.0));
                p.albedo = FLinearColor(0.65f, 0.58f, 0.48f, 1.0f);
                prims.push_back(p);
                samples.push_back({p.center + FVector(0.0, 0.0, p.half_extents.Z + 8.0), FVector::UpVector, p.albedo});
                if (prims.size() >= 32u) break;
            }
        }
        if (prims.empty()) {
            SdfPrimitiveInput floor_p;
            floor_p.type = ESdfPrimitiveType::Box;
            floor_p.center = FVector(0.0, 0.0, -10.0);
            floor_p.half_extents = FVector(400.0, 400.0, 10.0);
            floor_p.albedo = FLinearColor(0.7f, 0.65f, 0.55f, 1.0f);
            prims.push_back(floor_p);
            SdfPrimitiveInput wall_p;
            wall_p.type = ESdfPrimitiveType::Box;
            wall_p.center = FVector(0.0, 0.0, 120.0);
            wall_p.half_extents = FVector(15.0, 200.0, 120.0);
            wall_p.albedo = FLinearColor(0.8f, 0.35f, 0.2f, 1.0f);
            prims.push_back(wall_p);
            samples.push_back({FVector(-120.0, 0.0, 12.0), FVector::UpVector, FLinearColor(0.8f, 0.4f, 0.2f, 1.0f)});
            samples.push_back({FVector(120.0, 0.0, 12.0), FVector::UpVector, FLinearColor(0.2f, 0.3f, 0.6f, 1.0f)});
        }
        sparse_sdf_grid_.BuildFromScene(prims, voxel_sz, voxel_sz * 6.0f);
        radiance_cache_ = FVioRadianceCache(cell_sz);
        radiance_cache_.TraceAndPopulateProbes(sparse_sdf_grid_, samples,
                                               FVector(-0.5, -0.3, 0.8).GetSafeNormal(),
                                               FLinearColor(2.4f, 2.2f, 1.9f, 1.0f),
                                               FLinearColor(0.35f, 0.52f, 0.85f, 1.0f), 1u, 12, 2000.0f, 1.0f);
        bool gpu_uploaded = false;
        if (upload_gpu && renderer_ && renderer_->Device()) {
            gpu_uploaded = renderer_->Device()->UploadSparseSdfAndRadianceCache(sparse_sdf_grid_, radiance_cache_);
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"grid_id\":\"" << sparse_sdf_grid_.GridId().ToString()
           << "\",\"cache_id\":\"" << radiance_cache_.CacheId().ToString()
           << "\",\"active_bricks\":" << sparse_sdf_grid_.ActiveBrickCount()
           << ",\"memory_bytes\":" << sparse_sdf_grid_.MemoryBytes()
           << ",\"dense_equivalent_bytes\":" << sparse_sdf_grid_.DenseEquivalentBytes()
           << ",\"compression_ratio\":" << sparse_sdf_grid_.CompressionRatio()
           << ",\"probe_count\":" << radiance_cache_.ProbeCount()
           << ",\"gpu_uploaded\":" << (gpu_uploaded ? "true" : "false") << "}";
        return ss.str();
    }

    // 113. anim_configure_locomotion_warping (Wave 7 Track 7 & 8 — Orientation/Stride Warping + Foot Lock + FBIK)
    if (tool_name == "anim_configure_locomotion_warping") {
        const float angle_deg = static_cast<float>(GetNum(args, "locomotion_angle_deg", 35.0));
        const float actual_spd = static_cast<float>(GetNum(args, "actual_speed_cm_s", 420.0));
        const float anim_spd = static_cast<float>(std::max(10.0, GetNum(args, "anim_speed_cm_s", 300.0)));
        const bool en_foot_lock = GetBool(args, "enable_foot_lock", true);
        const bool en_fbik = GetBool(args, "enable_fbik", true);

        FReferenceSkeleton skel;
        auto addBone = [&](const char* nm, int32 parent, const FVector& pos) -> int32 {
            int32 idx = skel.RefBoneInfo.Num();
            skel.RefBoneInfo.Add(FMeshBoneInfo(FName(nm), parent));
            skel.RefBonePose.Add(FTransform(FQuat::Identity, pos, FVector::OneVector));
            return idx;
        };
        const int32 pelvis  = addBone("pelvis",  -1, FVector(0, 0, 95));
        const int32 spine01 = addBone("spine_01", pelvis,  FVector(0, 0, 18));
        const int32 spine02 = addBone("spine_02", spine01, FVector(0, 0, 20));
        const int32 chest   = addBone("chest",    spine02, FVector(0, 0, 20));
        const int32 l_thigh = addBone("l_thigh",  pelvis,  FVector(0, -10, -5));
        const int32 l_calf  = addBone("l_calf",   l_thigh, FVector(5, 0, -45));
        const int32 l_foot  = addBone("l_foot",   l_calf,  FVector(25, 0, -45));
        const int32 r_thigh = addBone("r_thigh",  pelvis,  FVector(0, 10, -5));
        const int32 r_calf  = addBone("r_calf",   r_thigh, FVector(-5, 0, -45));
        const int32 r_foot  = addBone("r_foot",   r_calf,  FVector(-25, 0, -45));
        const int32 l_arm   = addBone("l_arm",    chest,   FVector(0, -22, 0));
        const int32 l_hand  = addBone("l_hand",   l_arm,   FVector(35, -10, -15));

        TArray<FTransform> local_pose = skel.RefBonePose;
        FVioOrientationWarpingNode ow;
        ow.pelvis_bone = pelvis;
        ow.spine_bones = {spine01, spine02, chest};
        ow.locomotion_angle_deg = angle_deg;
        ow.Evaluate(skel, local_pose);

        TArray<FTransform> cs_pose;
        cs_pose.SetNum(local_pose.Num());
        for (int32 i = 0; i < local_pose.Num(); ++i) {
            int32 p = skel.GetParentIndex(i);
            cs_pose[i] = (p >= 0) ? (local_pose[i] * cs_pose[p]) : local_pose[i];
        }

        FVioStrideWarpingNode sw;
        sw.pelvis_bone = pelvis;
        sw.left_thigh = l_thigh; sw.left_calf = l_calf; sw.left_foot = l_foot;
        sw.right_thigh = r_thigh; sw.right_calf = r_calf; sw.right_foot = r_foot;
        sw.actual_speed_cm_s = actual_spd;
        sw.anim_speed_cm_s = anim_spd;
        sw.Evaluate(skel, cs_pose);

        double max_slide = 0.0;
        if (en_foot_lock) {
            FVioPredictiveFootLockSolver fl;
            fl.Evaluate(nullptr, FTransform::Identity, skel, cs_pose, pelvis,
                        l_thigh, l_calf, l_foot, r_thigh, r_calf, r_foot, 1.0f / 60.0f);
            fl.Evaluate(nullptr, FTransform::Identity, skel, cs_pose, pelvis,
                        l_thigh, l_calf, l_foot, r_thigh, r_calf, r_foot, 1.0f / 60.0f);
            max_slide = fl.max_slide_error_cm;
        }

        FVioFbikResult fbik_res{};
        bool fbik_ok = true;
        if (en_fbik) {
            FVioFullBodyIKSolver fbik;
            std::vector<FVioFbikEffector> effs;
            FVioFbikEffector e1; e1.bone_index = l_hand; e1.target_cs = cs_pose[l_hand].GetTranslation() + FVector(12.0, 0.0, 6.0);
            FVioFbikEffector e2; e2.bone_index = l_foot; e2.target_cs = cs_pose[l_foot].GetTranslation();
            effs.push_back(e1); effs.push_back(e2);
            fbik_res = fbik.Solve(skel, cs_pose, effs, pelvis, 18, 0.15, 0.25);
            fbik_ok = (fbik_res.max_position_error_cm < 1.0);
        }

        std::ostringstream ss;
        ss << "{\"ok\":true,\"applied_orientation_warp_deg\":" << ow.last_applied_warp_deg
           << ",\"stride_scale\":" << sw.last_stride_scale
           << ",\"foot_lock_max_slide_cm\":" << max_slide
           << ",\"fbik_max_error_cm\":" << fbik_res.max_position_error_cm
           << ",\"fbik_converged\":" << (fbik_ok ? "true" : "false") << "}";
        return ss.str();
    }

    // 114. net_run_lag_compensated_test (Wave 7 Track 8 — Spatial Interest Grid + Quantized Delta + Rewind Hitscan)
    if (tool_name == "net_run_lag_compensated_test") {
        const double speed = std::clamp(GetNum(args, "target_speed_cm_s", 600.0), 50.0, 5000.0);
        const double rtt_s = std::clamp(GetNum(args, "rtt_ms", 150.0), 0.0, 450.0) * 0.001;
        const double interp_s = std::clamp(GetNum(args, "interp_ms", 50.0), 0.0, 200.0) * 0.001;
        const int actor_cnt = std::clamp(static_cast<int>(GetNum(args, "actor_count", 200.0)), 10, 2000);

        // 1. Server rewind lag-compensated hitscan
        lag_comp_hitscan_ = FVioLagCompensatedHitscan(0.6);
        const Uuid7 attacker_id = Uuid7::New();
        const Uuid7 target_id = Uuid7::New();
        for (int i = 0; i <= 25; ++i) {
            const double t = 0.5 + i * 0.02; // 0.50 .. 1.00s
            FVioHitboxSnapshot snap{};
            snap.timestamp_s = t;
            const double y = speed * t;
            snap.capsule_base = FVector(1000.0, y, 0.0);
            snap.capsule_top  = FVector(1000.0, y, 180.0);
            snap.radius_cm = 35.0;
            snap.head_center = FVector(1000.0, y, 165.0);
            snap.head_radius_cm = 18.0;
            lag_comp_hitscan_.RecordSnapshot(target_id, snap);
        }
        const double server_t = 1.0;
        const double expected_rewind_t = std::max(0.5, server_t - (rtt_s + interp_s));
        const FVector ray_origin(0.0, speed * expected_rewind_t, 165.0);
        const FVector ray_dir(1.0, 0.0, 0.0);
        auto unrewound = lag_comp_hitscan_.EvaluateRewoundHitscan(attacker_id, ray_origin, ray_dir, 5000.0, server_t, 0.0, 0.0);
        auto rewound   = lag_comp_hitscan_.EvaluateRewoundHitscan(attacker_id, ray_origin, ray_dir, 5000.0, server_t, rtt_s, interp_s);

        // 2. Spatial Interest Grid bandwidth savings
        spatial_interest_grid_ = FVioSpatialInterestGrid(1000.0);
        const Uuid7 client_id = Uuid7::New();
        for (int i = 0; i < actor_cnt; ++i) {
            const double x = ((i * 733) % 20000) - 10000.0;
            const double y = ((i * 1291) % 20000) - 10000.0;
            spatial_interest_grid_.UpdateActor(Uuid7::New(), FVector(x, y, 0.0), FVector(100.0, 0.0, 0.0), false, 1.0f);
        }
        auto iq = spatial_interest_grid_.QueryRelevantActors(client_id, FVector::ZeroVector, 2000.0, 64u);

        // 3. Bit-packed quantized transform + velocity delta
        FTransform base_xf(FQuat::Identity, FVector(100.0, 200.0, 50.0), FVector::OneVector);
        FTransform cur_xf(FRotator(0.0, 12.5, 0.0).Quaternion(), FVector(114.25, 203.5, 50.0), FVector::OneVector);
        FNetBitWriter writer;
        auto qstats = FVioQuantizedTransformDelta::Encode(base_xf, cur_xf, FVector(320.0, 45.0, 0.0), writer);

        std::ostringstream ss;
        ss << "{\"ok\":true,\"unrewound_hit\":" << (unrewound.hit ? "true" : "false")
           << ",\"rewound_hit\":" << (rewound.hit ? "true" : "false")
           << ",\"rewound_headshot\":" << (rewound.headshot ? "true" : "false")
           << ",\"rewind_time_s\":" << rewound.rewind_time_s
           << ",\"hit_distance_cm\":" << rewound.hit_distance_cm
           << ",\"bandwidth_savings_pct\":" << iq.bandwidth_savings_pct
           << ",\"relevant_actors\":" << iq.relevant_actors.size()
           << ",\"total_actors\":" << iq.total_actors
           << ",\"delta_compression_ratio\":" << qstats.compression_ratio
           << ",\"delta_encoded_bits\":" << qstats.encoded_bits << "}";
        return ss.str();
    }

    // 115. scene_analyze_composition_and_lighting (Wave 8 Track 8 — AI-Agent Native Scene Intelligence)
    if (tool_name == "scene_analyze_composition_and_lighting") {
        if (!world_ || !renderer_ || !renderer_ready_) return fail("Renderer or world not initialized");
        const bool render_first = GetBool(args, "render_first", true);
        if (render_first) {
            FrameMetrics fm{};
            renderer_->RenderWorld(world_, hud_, nullptr, fm);
            last_metrics_ = fm;
        }
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        if (!renderer_->ReadbackRGBA8(rgba, rw, rh) || rw <= 0 || rh <= 0 || rgba.empty()) {
            return fail("Failed to read back rendered frame for composition analysis");
        }
        const size_t npix = static_cast<size_t>(rw) * static_cast<size_t>(rh);
        uint64_t under_cnt = 0, mid_cnt = 0, over_cnt = 0;
        double sum_luma = 0.0, sum_luma2 = 0.0;
        double min_luma = 1.0, max_luma = 0.0;
        for (size_t i = 0; i < npix; ++i) {
            const double r = rgba[i * 4u + 0u] / 255.0;
            const double g = rgba[i * 4u + 1u] / 255.0;
            const double b = rgba[i * 4u + 2u] / 255.0;
            const double l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            sum_luma += l;
            sum_luma2 += l * l;
            min_luma = std::min(min_luma, l);
            max_luma = std::max(max_luma, l);
            if (l < 0.08) under_cnt++;
            else if (l > 0.92) over_cnt++;
            else mid_cnt++;
        }
        const double mean_luma = sum_luma / static_cast<double>(npix);
        const double luma_var = std::max(0.0, (sum_luma2 / static_cast<double>(npix)) - mean_luma * mean_luma);
        const double luma_std = std::sqrt(luma_var);
        const double michelson = (max_luma + min_luma > 1e-5) ? ((max_luma - min_luma) / (max_luma + min_luma)) : 0.0;
        const double under_pct = 100.0 * static_cast<double>(under_cnt) / static_cast<double>(npix);
        const double mid_pct   = 100.0 * static_cast<double>(mid_cnt) / static_cast<double>(npix);
        const double over_pct  = 100.0 * static_cast<double>(over_cnt) / static_cast<double>(npix);

        // Compute per-actor UUIDv7 projected framing coverage using active camera & GPU pick buffer
        std::unordered_map<Uuid7, uint64_t> actor_px;
        std::vector<uint32_t> pick_ids;
        int pw = 0, ph = 0;
        const auto pick_map = renderer_->GetLastPickIdMap();
        if (renderer_->Device() && renderer_->Device()->ReadbackActorPickIds(pick_ids, pw, ph) && !pick_ids.empty()) {
            for (uint32_t pid : pick_ids) {
                if (pid == 0u) continue;
                auto it = pick_map.find(pid);
                if (it != pick_map.end() && it->second.IsValid()) {
                    actor_px[it->second]++;
                }
            }
        }
        const double pick_denom = (pw > 0 && ph > 0) ? static_cast<double>(pw) * static_cast<double>(ph) : static_cast<double>(npix);
        std::string rec = "balanced_exposure_and_framing";
        if (under_pct > 55.0) rec = "increase_key_or_sky_exposure";
        else if (over_pct > 25.0) rec = "reduce_exposure_to_prevent_highlight_clipping";
        else if (luma_std < 0.05) rec = "increase_directional_contrast_or_accent_lights";

        auto rhiBackendStr = [](IRHIDevice* dev) -> std::string {
            if (!dev) return "none";
            switch (dev->BackendType()) {
                case RHIBackendType::Metal3:    return "metal3";
                case RHIBackendType::CUDA:      return "cuda";
                case RHIBackendType::DirectX12: return "dx12";
                case RHIBackendType::Vulkan:    return "vulkan";
            }
            return "unknown";
        };
        const std::string backend_name = rhiBackendStr(renderer_->Device());
        const std::string device_name = renderer_->Device() ? renderer_->Device()->DeviceName() : std::string("none");
        FBlake3 frame_hasher;
        frame_hasher.Update(rgba.data(), static_cast<uint64_t>(rgba.size()));
        const std::string frame_blake3 = frame_hasher.Finalize().ToHexStd();

        std::vector<std::pair<std::string, uint64_t>> sorted_framing;
        sorted_framing.reserve(actor_px.size());
        for (const auto& [aid, cnt] : actor_px) {
            sorted_framing.emplace_back(aid.ToString(), cnt);
        }
        std::sort(sorted_framing.begin(), sorted_framing.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::ostringstream ss;
        ss << "{\"ok\":true,\"backend\":\"" << backend_name << "\""
           << ",\"device_name\":\"" << Telemetry::EscapeJson(device_name) << "\""
           << ",\"width\":" << rw << ",\"height\":" << rh
           << ",\"mean_luminance\":" << mean_luma
           << ",\"luma_stddev\":" << luma_std
           << ",\"michelson_contrast\":" << michelson
           << ",\"frame_blake3\":\"" << frame_blake3 << "\""
           << ",\"exposure_histogram\":{\"underexposed_pct\":" << under_pct
           << ",\"midtone_pct\":" << mid_pct
           << ",\"highlight_clipped_pct\":" << over_pct << "}"
           << ",\"total_world_actors\":" << world_->Actors.Num()
           << ",\"visible_actors_framed\":" << sorted_framing.size()
           << ",\"recommendation\":\"" << rec << "\""
           << ",\"actor_framing\":[";
        bool first = true;
        int emitted = 0;
        for (const auto& [aid_str, cnt] : sorted_framing) {
            if (emitted >= 32) break;
            if (!first) ss << ",";
            first = false;
            ++emitted;
            const double cov = 100.0 * static_cast<double>(cnt) / std::max(1.0, pick_denom);
            ss << "{\"actor_id\":\"" << aid_str << "\",\"pixels\":" << cnt << ",\"screen_coverage_pct\":" << cov << "}";
        }
        ss << "]}";
        return ss.str();
    }

    // 116. qa_run_autonomous_playtest_swarm (Wave 8 Track 8 — Parallel Multi-World QA Swarm + Auto .vioreplay Export)
    if (tool_name == "qa_run_autonomous_playtest_swarm") {
        if (!world_) return fail("World not initialized");
        const int world_cnt = std::clamp(static_cast<int>(GetNum(args, "world_count", 8.0)), 1, 32);
        const int steps_per = std::clamp(static_cast<int>(GetNum(args, "steps_per_world", 20.0)), 1, 120);
        const uint64_t seed = static_cast<uint64_t>(std::max(1.0, GetNum(args, "seed", 1337.0)));
        const double max_fall_z = GetNum(args, "max_fall_z_cm", -500.0);
        const bool inject_fault = GetBool(args, "inject_synthetic_fault", false);
        const bool force_export = GetBool(args, "force_export_replay", false);
        std::string replay_path = GetStr(args, "export_failing_replay_path", "");

        FVioWorldCheckpointManager cpm;
        const Uuid7 base_cp_id = cpm.CaptureCheckpoint(world_, &articulated_physics_, seed);
        const FVioWorldCheckpoint* base_cp = cpm.FindCheckpoint(base_cp_id);
        if (!base_cp) return fail("Failed to capture base checkpoint for QA swarm");

        std::vector<uint8_t> world_failed(static_cast<size_t>(world_cnt), 0u);
        std::vector<std::string> fail_reasons(static_cast<size_t>(world_cnt));
        FVioBatchRolloutConfig cfg{};
        cfg.world_count = world_cnt;
        cfg.steps_per_world = steps_per;
        cfg.delta_seconds = 1.0f / 60.0f;
        cfg.base_seed = seed;
        cfg.step_hook = [&](int widx, int step_idx, uint64_t wseed, UWorld* w) {
            if (!w) return;
            for (AActor* a : w->Actors) {
                if (!a) continue;
                FVector loc = a->GetActorLocation();
                if (inject_fault && widx == (world_cnt - 1) && step_idx == (steps_per / 2)) {
                    loc.Z = max_fall_z - 250.0;
                    a->SetActorLocation(loc);
                } else {
                    const double ang = static_cast<double>((wseed + static_cast<uint64_t>(step_idx)) & 0xFFu) * 0.02454;
                    loc.X += std::cos(ang) * 2.5;
                    loc.Y += std::sin(ang) * 2.5;
                    a->SetActorLocation(loc);
                }
                if (!std::isfinite(loc.X) || !std::isfinite(loc.Y) || !std::isfinite(loc.Z)) {
                    world_failed[static_cast<size_t>(widx)] = 1u;
                    fail_reasons[static_cast<size_t>(widx)] = "nan_transform_detected";
                } else if (loc.Z < max_fall_z) {
                    world_failed[static_cast<size_t>(widx)] = 1u;
                    fail_reasons[static_cast<size_t>(widx)] = "actor_fell_below_max_fall_z_cm";
                }
            }
        };

        auto res = FVioWorldBatchPool::RunParallelBatch(*base_cp, cfg);
        int passed = 0, failed = 0;
        std::string first_reason;
        for (int i = 0; i < world_cnt; ++i) {
            if (world_failed[static_cast<size_t>(i)]) {
                failed++;
                if (first_reason.empty()) first_reason = fail_reasons[static_cast<size_t>(i)];
            } else {
                passed++;
            }
        }

        bool exported = false;
        if ((failed > 0 || force_export) && !replay_path.empty()) {
            FVioDeterministicReplayRecord rec;
            rec.rng_seed = seed;
            rec.fixed_dt = cfg.delta_seconds;
            rec.initial_checkpoint = *base_cp;
            rec.failure_reason = first_reason.empty() ? "requested_snapshot_replay" : first_reason;
            rec.frame_state_hashes.push_back(ComputeCheckpointHashHex(*base_cp));
            exported = rec.SaveToFile(replay_path);
        }

        std::vector<std::string> world_hashes;
        world_hashes.reserve(static_cast<size_t>(world_cnt));
        FBlake3 swarm_hasher;
        static const char kSwarmDomain[] = "ooo-qa-swarm-v1";
        swarm_hasher.Update(kSwarmDomain, sizeof(kSwarmDomain) - 1);
        for (int i = 0; i < world_cnt; ++i) {
            FBlake3 wh;
            const int32_t widx = i;
            const uint64_t wseed = (i < static_cast<int>(res.outcomes.size())) ? res.outcomes[static_cast<size_t>(i)].seed : (seed + static_cast<uint64_t>(i));
            const int32_t acnt = (i < static_cast<int>(res.outcomes.size())) ? res.outcomes[static_cast<size_t>(i)].actor_count : 0;
            const int64_t qdisp = (i < static_cast<int>(res.outcomes.size()))
                ? static_cast<int64_t>(std::llround(res.outcomes[static_cast<size_t>(i)].total_displacement_cm * 100.0))
                : 0;
            const int64_t qavgz = (i < static_cast<int>(res.outcomes.size()))
                ? static_cast<int64_t>(std::llround(res.outcomes[static_cast<size_t>(i)].avg_actor_z_cm * 100.0))
                : 0;
            const uint8_t failed_flag = world_failed[static_cast<size_t>(i)];
            const std::string& freason = fail_reasons[static_cast<size_t>(i)];
            wh.Update(&widx, sizeof(widx));
            wh.Update(&wseed, sizeof(wseed));
            wh.Update(&acnt, sizeof(acnt));
            wh.Update(&qdisp, sizeof(qdisp));
            wh.Update(&qavgz, sizeof(qavgz));
            wh.Update(&failed_flag, sizeof(failed_flag));
            if (!freason.empty()) wh.Update(freason.data(), static_cast<uint64_t>(freason.size()));
            const std::string hex = wh.Finalize().ToHexStd();
            swarm_hasher.Update(hex.data(), static_cast<uint64_t>(hex.size()));
            world_hashes.push_back(hex);
        }
        const std::string swarm_hash = swarm_hasher.Finalize().ToHexStd();

        std::string backend_name = "none";
        if (renderer_ && renderer_->Device()) {
            switch (renderer_->Device()->BackendType()) {
                case RHIBackendType::Metal3:    backend_name = "metal3"; break;
                case RHIBackendType::CUDA:      backend_name = "cuda"; break;
                case RHIBackendType::DirectX12: backend_name = "dx12"; break;
                case RHIBackendType::Vulkan:    backend_name = "vulkan"; break;
            }
        }

        std::ostringstream ss;
        ss << "{\"ok\":" << (res.ok ? "true" : "false")
           << ",\"backend\":\"" << backend_name << "\""
           << ",\"batch_id\":\"" << res.batch_id.ToString() << "\""
           << ",\"worlds_run\":" << res.world_count
           << ",\"steps_per_world\":" << res.steps_per_world
           << ",\"total_world_steps\":" << res.total_world_steps
           << ",\"passed\":" << passed
           << ",\"failed\":" << failed
           << ",\"swarm_hash\":\"" << swarm_hash << "\""
           << ",\"world_hashes\":[";
        for (size_t i = 0; i < world_hashes.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << world_hashes[i] << "\"";
        }
        ss << "],\"wall_time_ms\":" << res.wall_time_ms
           << ",\"world_steps_per_sec\":" << res.world_steps_per_sec
           << ",\"replay_exported\":" << (exported ? "true" : "false")
           << ",\"replay_path\":\"" << Telemetry::EscapeJson(replay_path) << "\""
           << ",\"failure_reason\":\"" << Telemetry::EscapeJson(first_reason) << "\"}";
        return ss.str();
    }

    // 117. render_inspect_gpu_scene_soa (Wave 8 Track 8 — Persistent GPU-Resident Scene SoA Telemetry)
    if (tool_name == "render_inspect_gpu_scene_soa") {
        if (!renderer_ || !renderer_ready_) return fail("Renderer not initialized");
        if (world_ && GetBool(args, "sync_first", true)) {
            renderer_->GetGpuSceneBuffer().SyncFromWorld(world_);
        }
        const auto gs = renderer_->GetGpuSceneBuffer().GetStats();
        const auto ind = renderer_->Device() ? renderer_->Device()->LastGpuDrivenStats() : GpuIndirectStats{};
        const auto vb = renderer_->Device() ? renderer_->Device()->LastVisBufStats() : GpuVisBufStats{};
        const auto simd = renderer_->GetGpuClothHairDiagnostics();
        std::ostringstream ss;
        ss << "{\"ok\":true,\"scene_id\":\"" << gs.scene_id.ToString() << "\""
           << ",\"total_slots\":" << gs.total_slots
           << ",\"active_instances\":" << gs.active_instances
           << ",\"dirty_uploaded_last_frame\":" << gs.dirty_uploaded_last_frame
           << ",\"free_slots\":" << gs.free_slots
           << ",\"gpu_bytes\":" << gs.gpu_bytes
           << ",\"last_sync_ms\":" << gs.last_sync_ms
           << ",\"sync_generation\":" << gs.sync_generation
           << ",\"indirect_submitted\":" << ind.indirect_submitted
           << ",\"indirect_visible\":" << ind.indirect_visible
           << ",\"visbuf_tiles_classified\":" << vb.tiles_classified
           << ",\"visbuf_binned_tile_count\":" << vb.binned_tile_count
           << ",\"visbuf_empty_tile_count\":" << vb.empty_tile_count
           << ",\"visbuf_bindless_texture_count\":" << vb.bindless_texture_count
           << ",\"visbuf_culled_cluster_count\":" << vb.culled_cluster_count
           << ",\"visbuf_lod_selected_cluster_count\":" << vb.lod_selected_cluster_count
           << ",\"visbuf_pool_compactions\":" << vb.pool_compactions
           << ",\"visbuf_material_buckets_active\":" << vb.material_buckets_active
           << ",\"async_compute_active\":" << (ind.async_compute_active ? "true" : "false")
           << ",\"async_compute_dispatches\":" << ind.async_compute_dispatches
           << ",\"gpu_cloth_steps\":" << renderer_->GetGpuClothStepCount()
           << ",\"gpu_groom_steps\":" << renderer_->GetGpuGroomStepCount()
           << ",\"gpu_sim_batched_dispatches\":" << simd.batched_dispatches
           << ",\"gpu_sim_solver_ms\":" << simd.total_solver_gpu_ms
           << ",\"gpu_sim_cpu_wait_ms\":" << simd.total_cpu_wait_ms
           << ",\"gpu_sim_bytes_uploaded\":" << simd.total_bytes_uploaded
           << ",\"gpu_sim_bytes_downloaded\":" << simd.total_bytes_downloaded
           << ",\"gpu_sim_resident_cloth\":" << simd.resident_cloth_count
           << ",\"gpu_sim_resident_groom\":" << simd.resident_groom_count
           << ",\"gpu_sim_resident_bytes\":" << simd.resident_gpu_bytes
           << ",\"gpu_sim_offscreen_policy\":\"" << (simd.offscreen_policy ? simd.offscreen_policy : "deterministic_world_tick") << "\"}";
        return ss.str();
    }

    // 118. jit_benchmark_pcg_and_script (Wave 8 Track 8 — ARM64 NEON JIT vs Scalar/Interpreter Benchmark)
    if (tool_name == "jit_benchmark_pcg_and_script") {
        const size_t pt_cnt = static_cast<size_t>(std::clamp(GetNum(args, "point_count", 16384.0), 256.0, 131072.0));
        const int64_t iters = static_cast<int64_t>(std::clamp(GetNum(args, "script_iters", 100000.0), 1000.0, 2000000.0));
        double pcg_jit_ms = 0.0, pcg_scalar_ms = 0.0, pcg_compile_ms = 0.0;
        const bool pcg_ok = UVioPCGGraph::BenchmarkJitVsScalar(pt_cnt, pcg_jit_ms, pcg_scalar_ms, pcg_compile_ms);
        const double pcg_speedup = (pcg_jit_ms > 1e-6) ? (pcg_scalar_ms / pcg_jit_ms) : 1.0;

        // Build a pure-numeric arithmetic loop FVioRegProgram: sum i=1..iters of (i*3 + 7)
        FVioRegProgram prog;
        prog.num_regs = 6u;
        prog.num_locals = 1u;
        auto pushOp = [&](EVioRegOp op, uint16_t d, uint16_t a = 0, uint16_t b = 0, int64_t imm = 0, uint32_t tgt = 0) {
            FVioRegInstr ins{};
            ins.op = op; ins.dst = d; ins.src_a = a; ins.src_b = b; ins.imm_i64 = imm; ins.target = tgt;
            prog.instrs.push_back(ins);
        };
        pushOp(EVioRegOp::LoadInt, 1, 0, 0, 0);     // 0: sum = 0
        pushOp(EVioRegOp::LoadInt, 2, 0, 0, 0);     // 1: i = 0
        pushOp(EVioRegOp::LoadInt, 3, 0, 0, 1);     // 2: one = 1
        pushOp(EVioRegOp::LoadInt, 4, 0, 0, 3);     // 3: three = 3
        pushOp(EVioRegOp::Less,    5, 2, 0, 0);     // 4: cond = (i < r0)
        pushOp(EVioRegOp::JumpIfNot, 0, 5, 0, 0, 10); // 5: if !cond goto 10
        pushOp(EVioRegOp::Mul,     5, 2, 4);        // 6: t = i * 3
        pushOp(EVioRegOp::Add,     1, 1, 5);        // 7: sum += t
        pushOp(EVioRegOp::Add,     2, 2, 3);        // 8: i += 1
        pushOp(EVioRegOp::Jump,    0, 0, 0, 0, 4);  // 9: goto 4
        pushOp(EVioRegOp::Return,  0, 1);           // 10: return sum

        double script_compile_ms = 0.0, script_jit_ms = 0.0, script_interp_ms = 0.0;
        int64_t jit_res = 0, interp_res = 0;
        const bool arm64_active = FVioArm64JitCompiler::IsSupportedOnHost();
        const bool x64_active = !arm64_active && FVioX64JitCompiler::IsSupportedOnHost();
        if (arm64_active) {
            FVioArm64JitHotCache cache;
            const Uuid7 sid = Uuid7::New();
            auto blk = cache.CompileOrGet(sid, 0xA11CE5EEDULL, prog, &script_compile_ms);
            if (blk) {
                int64_t regs[8] = {iters, 0, 0, 0, 0, 0, 0, 0};
                int64_t status = 0;
                const double t0 = FPlatformTime::Seconds();
                FVioArm64JitCompiler::ExecuteInt64(*blk, regs, 8, iters * 8 + 64, jit_res, status);
                script_jit_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
            }
        } else if (x64_active) {
            FVioX64JitHotCache cache;
            const Uuid7 sid = Uuid7::New();
            auto blk = cache.CompileOrGet(sid, 0xA11CE5EEDULL, prog, &script_compile_ms);
            if (blk) {
                int64_t regs[8] = {iters, 0, 0, 0, 0, 0, 0, 0};
                int64_t status = 0;
                const double t0 = FPlatformTime::Seconds();
                FVioX64JitCompiler::ExecuteInt64(*blk, regs, 8, iters * 8 + 64, jit_res, status);
                script_jit_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
            }
        }
        {
            std::vector<FVioScriptValue> sargs = {FVioScriptValue::MakeInt(iters)};
            FVioScriptValue rv;
            const double t0 = FPlatformTime::Seconds();
            FVioScriptOptimizer::Execute(prog, sargs, &rv, static_cast<uint64_t>(iters) * 8ULL + 64ULL);
            script_interp_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
            interp_res = rv.AsInt();
        }
        const double script_speedup = (script_jit_ms > 1e-6) ? (script_interp_ms / script_jit_ms) : 1.0;

        const bool any_jit = arm64_active || x64_active;
        std::ostringstream ss;
        ss << "{\"ok\":" << (pcg_ok ? "true" : "false")
           << ",\"arm64_native_active\":" << (arm64_active ? "true" : "false")
           << ",\"x64_native_active\":" << (x64_active ? "true" : "false")
           << ",\"point_count\":" << pt_cnt
           << ",\"compile_time_ms\":" << (pcg_compile_ms + script_compile_ms)
           << ",\"pcg_compile_ms\":" << pcg_compile_ms
           << ",\"pcg_jit_ms\":" << pcg_jit_ms
           << ",\"pcg_scalar_ms\":" << pcg_scalar_ms
           << ",\"pcg_speedup\":" << pcg_speedup
           << ",\"script_compile_ms\":" << script_compile_ms
           << ",\"script_jit_ms\":" << script_jit_ms
           << ",\"script_interp_ms\":" << script_interp_ms
           << ",\"script_speedup\":" << script_speedup
           << ",\"script_results_match\":" << ((!any_jit || jit_res == interp_res) ? "true" : "false") << "}";
        return ss.str();
    }

    // 119. net_run_rollback_determinism_test (Wave 8 Track 8 — Bit-Exact Rollback Netcode & BLAKE3 Convergence)
    if (tool_name == "net_run_rollback_determinism_test") {
        const int total_frames = std::clamp(static_cast<int>(GetNum(args, "total_frames", 60.0)), 10, 300);
        const int delay_frames = std::clamp(static_cast<int>(GetNum(args, "rollback_delay_frames", 8.0)), 1, 30);
        const uint64_t seed = static_cast<uint64_t>(std::max(1.0, GetNum(args, "seed", 42.0)));

        UWorld* world_oracle = NewObject<UWorld>(nullptr, TEXT("RollbackOracleWorld"));
        UWorld* world_rb     = NewObject<UWorld>(nullptr, TEXT("RollbackClientWorld"));
        const Uuid7 p1_id = Uuid7::New();
        const Uuid7 p2_id = Uuid7::New();

        auto spawnPlayer = [](UWorld* w, const Uuid7& pid, const FVector& pos) -> AActor* {
            AActor* a = w->SpawnActor<AActor>(pos, FRotator::ZeroRotator);
            a->ObjectId = pid;
            return a;
        };
        AActor* o_p1 = spawnPlayer(world_oracle, p1_id, FVector(0.0, 0.0, 0.0));
        AActor* o_p2 = spawnPlayer(world_oracle, p2_id, FVector(200.0, 0.0, 0.0));
        AActor* r_p1 = spawnPlayer(world_rb,     p1_id, FVector(0.0, 0.0, 0.0));
        AActor* r_p2 = spawnPlayer(world_rb,     p2_id, FVector(200.0, 0.0, 0.0));

        FVioDeterministicRollbackManager mgr_oracle;
        mgr_oracle.Initialize(world_oracle, seed, 1.0f / 60.0f, 64u);
        mgr_oracle.RegisterPlayer(p1_id, o_p1);
        mgr_oracle.RegisterPlayer(p2_id, o_p2);

        FVioDeterministicRollbackManager mgr_rb;
        mgr_rb.Initialize(world_rb, seed, 1.0f / 60.0f, 64u);
        mgr_rb.RegisterPlayer(p1_id, r_p1);
        mgr_rb.RegisterPlayer(p2_id, r_p2);

        std::vector<FVioPlayerFrameInput> p2_schedule(static_cast<size_t>(total_frames));
        for (int f = 0; f < total_frames; ++f) {
            FVioPlayerFrameInput in1{};
            in1.frame = static_cast<uint32_t>(f);
            in1.player_id = p1_id;
            in1.move_axis = FVector((f % 20 < 10) ? 1.0 : -0.5, 0.25, 0.0);
            in1.jump = (f == 15 || f == 40);

            FVioPlayerFrameInput in2{};
            in2.frame = static_cast<uint32_t>(f);
            in2.player_id = p2_id;
            in2.move_axis = FVector((f % 16 < 8) ? -1.0 : 1.0, (f % 12 < 6) ? 0.5 : -0.5, 0.0);
            in2.jump = (f == 12 || f == 34);
            p2_schedule[static_cast<size_t>(f)] = in2;

            // Oracle receives both inputs with 0 latency
            mgr_oracle.StepLocalFrame({in1, in2});

            // Rollback client steps with local p1 input only, predicting p2
            mgr_rb.StepLocalFrame({in1});
            // Deliver delayed p2 input from (f - delay_frames)
            if (f >= delay_frames) {
                mgr_rb.SubmitRemoteInputAndRollbackIfNeeded(p2_schedule[static_cast<size_t>(f - delay_frames)]);
            }
        }
        // Flush remaining delayed remote inputs so both worlds have all confirmed inputs
        for (int f = std::max(0, total_frames - delay_frames); f < total_frames; ++f) {
            mgr_rb.SubmitRemoteInputAndRollbackIfNeeded(p2_schedule[static_cast<size_t>(f)]);
        }

        const auto st_o = mgr_oracle.GetStats();
        const auto st_r = mgr_rb.GetStats();
        const bool converged = (!st_o.final_state_hash.empty() && st_o.final_state_hash == st_r.final_state_hash);

        std::ostringstream ss;
        ss << "{\"ok\":true,\"converged\":" << (converged ? "true" : "false")
           << ",\"total_frames\":" << total_frames
           << ",\"rollback_delay_frames\":" << delay_frames
           << ",\"hash_oracle\":\"" << st_o.final_state_hash << "\""
           << ",\"hash_rollback\":\"" << st_r.final_state_hash << "\""
           << ",\"rollback_count\":" << st_r.rollback_count
           << ",\"max_rollback_depth\":" << st_r.max_rollback_depth
           << ",\"resimulated_frames\":" << st_r.total_resimulated_frames
           << ",\"desync_count\":" << st_r.desync_count << "}";
        return ss.str();
    }

    // 120. render_configure_uber_visbuf (Wave 8 Track 8 — Zero-Stutter Uber-Material VisBuf Control & Telemetry)
    if (tool_name == "render_configure_uber_visbuf") {
        if (!renderer_ || !renderer_ready_ || !renderer_->Device()) return fail("Renderer device not initialized");
        IRHIDevice* dev = renderer_->Device();
        if (args.IsValid()) {
            bool bval = false;
            if (args->TryGetBoolField("enabled", bval)) dev->SetVisibilityBufferEnabled(bval);
            if (args->TryGetBoolField("tile_classification", bval)) dev->SetVisBufTileClassificationEnabled(bval);
            if (args->TryGetBoolField("sw_depth_resolve", bval)) dev->SetVisBufDepthResolveEnabled(bval);
        }
        const auto vb = dev->LastVisBufStats();
        std::ostringstream ss;
        ss << "{\"ok\":true,\"supported\":" << (dev->SupportsVisibilityBuffer() ? "true" : "false")
           << ",\"enabled\":" << (dev->IsVisibilityBufferEnabled() ? "true" : "false")
           << ",\"tile_classification\":" << (dev->IsVisBufTileClassificationEnabled() ? "true" : "false")
           << ",\"sw_depth_resolve\":" << (dev->IsVisBufDepthResolveEnabled() ? "true" : "false")
           << ",\"visbuf_passes\":" << vb.visbuf_passes
           << ",\"meshlets_hw\":" << vb.meshlets_hw
           << ",\"meshlets_sw\":" << vb.meshlets_sw
           << ",\"tasks_capacity\":" << vb.tasks_capacity
           << ",\"tasks_accepted_meshlets\":" << vb.tasks_accepted_meshlets
           << ",\"tasks_hw_requested\":" << vb.tasks_hw_requested
           << ",\"tasks_sw_requested\":" << vb.tasks_sw_requested
           << ",\"tasks_hw_emitted\":" << vb.tasks_hw_emitted
           << ",\"tasks_sw_emitted\":" << vb.tasks_sw_emitted
           << ",\"tasks_culled\":" << vb.tasks_culled
           << ",\"tasks_dropped_overflow\":" << vb.tasks_dropped_overflow
           << ",\"draws_rerouted_overflow\":" << vb.draws_rerouted_overflow
           << ",\"meshlets_rerouted_overflow\":" << vb.meshlets_rerouted_overflow
           << ",\"sw_tris_rasterized\":" << vb.sw_tris_rasterized
           << ",\"pixels_shaded\":" << vb.visbuf_pixels_shaded
           << ",\"tiles_classified\":" << vb.tiles_classified
           << ",\"material_buckets_active\":" << vb.material_buckets_active
           << ",\"sw_depth_resolved\":" << vb.sw_depth_resolved << "}";
        return ss.str();
    }

    // 122. capture_sequence (Issue #155: Bounded async GPU staging ring + encode queue sequence capture)
    if (tool_name == "capture_sequence") {
        if (!renderer_ || !renderer_ready_ || !renderer_->Device()) {
            if (renderer_ && !renderer_->LastInitError().empty()) {
                return fail("GPU renderer initialization failed: " + renderer_->LastInitError());
            }
            return fail("GPU renderer not available on this host");
        }
        auto writeTimingStats = [](std::ostringstream& ss, const FVioCaptureTimingStats& st) {
            ss << "{\"avg\":" << st.avg_ms
               << ",\"p50\":" << st.p50_ms
               << ",\"p95\":" << st.p95_ms
               << ",\"max\":" << st.max_ms
               << ",\"count\":" << st.count << "}";
        };
        auto formatSummaryJson = [&](const FVioCaptureSequenceSummary& s, bool include_frames, bool force_ok_true) -> std::string {
            std::ostringstream ss;
            ss.imbue(std::locale::classic());
            ss << "{\"ok\":" << ((force_ok_true || s.ok) ? "true" : "false")
               << ",\"active\":" << (s.active ? "true" : "false")
               << ",\"finished\":" << (s.finished ? "true" : "false")
               << ",\"cancelled\":" << (s.cancelled ? "true" : "false")
               << ",\"sequence_id\":\"" << s.sequence_id.ToString() << "\""
               << ",\"format\":\"" << CaptureFormatName(s.format) << "\""
               << ",\"output_dir\":\"" << EscapeJsonStr(s.output_dir) << "\""
               << ",\"stream_path\":\"" << EscapeJsonStr(s.stream_path) << "\""
               << ",\"compression_level\":" << s.compression_level
               << ",\"max_staging_buffers\":" << s.max_staging_buffers
               << ",\"max_encode_queue\":" << s.max_encode_queue
               << ",\"worker_threads\":" << s.worker_threads
               << ",\"submitted_frames\":" << s.submitted_frames
               << ",\"completed_frames\":" << s.completed_frames
               << ",\"failed_frames\":" << s.failed_frames
               << ",\"cancelled_frames\":" << s.cancelled_frames
               << ",\"staging_in_flight\":" << s.staging_in_flight
               << ",\"encode_queue_depth\":" << s.encode_queue_depth
               << ",\"peak_staging_in_flight\":" << s.peak_staging_in_flight
               << ",\"peak_encode_queue_depth\":" << s.peak_encode_queue_depth
               << ",\"backpressure_waits\":" << s.backpressure_waits
               << ",\"total_bytes_written\":" << s.total_bytes_written
               << ",\"wall_elapsed_ms\":" << s.wall_elapsed_ms
               << ",\"render_fps\":" << s.render_fps
               << ",\"end_to_end_fps\":" << s.end_to_end_fps
               << ",\"capture_fps\":" << s.end_to_end_fps
               << ",\"submit_ms\":";
            writeTimingStats(ss, s.submit_ms);
            ss << ",\"wait_ms\":";
            writeTimingStats(ss, s.wait_ms);
            ss << ",\"readback_ms\":";
            writeTimingStats(ss, s.readback_ms);
            ss << ",\"encode_ms\":";
            writeTimingStats(ss, s.encode_ms);
            ss << ",\"write_ms\":";
            writeTimingStats(ss, s.write_ms);
            ss << ",\"total_ms\":";
            writeTimingStats(ss, s.total_ms);
            ss << ",\"missing_frame_indices\":[";
            for (size_t i = 0; i < s.missing_frame_indices.size(); ++i) {
                if (i > 0) ss << ",";
                ss << s.missing_frame_indices[i];
            }
            ss << "],\"failures\":[";
            for (size_t i = 0; i < s.failures.size(); ++i) {
                if (i > 0) ss << ",";
                const auto& fl = s.failures[i];
                ss << "{\"seq_index\":" << fl.seq_index
                   << ",\"frame_id\":" << fl.frame_id
                   << ",\"tick_id\":" << fl.tick_id
                   << ",\"output_path\":\"" << EscapeJsonStr(fl.output_path) << "\""
                   << ",\"error\":\"" << EscapeJsonStr(fl.error) << "\"}";
            }
            ss << "],\"rt_tier_transitions\":" << s.rt_tier_transitions
               << ",\"pinned_rt_tier\":\"" << EscapeJsonStr(s.pinned_rt_tier) << "\""
               << ",\"capability_fallback\":" << (s.capability_fallback ? "true" : "false")
               << ",\"rt_policy_restored\":" << (s.rt_policy_restored ? "true" : "false");
            if (s.last_rt_metadata.valid) {
                ss << ",\"last_rt_metadata\":";
                AppendCaptureRtMetadataJson(ss, s.last_rt_metadata);
            }
            if (include_frames) {
                ss << ",\"frames\":[";
                for (size_t i = 0; i < s.frames.size(); ++i) {
                    if (i > 0) ss << ",";
                    const auto& fr = s.frames[i];
                    ss << "{\"seq_index\":" << fr.seq_index
                       << ",\"frame_id\":" << fr.frame_id
                       << ",\"tick_id\":" << fr.tick_id
                       << ",\"width\":" << fr.width
                       << ",\"height\":" << fr.height
                       << ",\"output_path\":\"" << EscapeJsonStr(fr.output_path) << "\""
                       << ",\"bytes_written\":" << fr.bytes_written
                       << ",\"submit_ms\":" << fr.submit_ms
                       << ",\"wait_ms\":" << fr.wait_ms
                       << ",\"readback_ms\":" << fr.readback_ms
                       << ",\"encode_ms\":" << fr.encode_ms
                       << ",\"write_ms\":" << fr.write_ms
                       << ",\"total_ms\":" << fr.total_ms
                       << ",\"status\":\"" << CaptureFrameStatusName(fr.status) << "\""
                       << ",\"ray_tracing\":";
                    AppendCaptureRtMetadataJson(ss, fr.rt_metadata);
                    if (!fr.error.empty()) {
                        ss << ",\"error\":\"" << EscapeJsonStr(fr.error) << "\"";
                    }
                    ss << "}";
                }
                ss << "]";
            }
            ss << "}";
            return ss.str();
        };

        const std::string action = LowerStr(GetStr(args, "action", "status"));
        if (action == "start") {
            if (capture_sequence_.IsActive()) {
                return fail("A capture sequence is already active; call finish or cancel first");
            }
            FVioCaptureSequenceConfig cfg{};
            cfg.output_dir = GetStr(args, "output_dir", "");
            cfg.stream_path = GetStr(args, "stream_path", "");
            std::string fmt_str = GetStr(args, "format", "png");
            if (!ParseCaptureFormat(fmt_str, cfg.format)) {
                return fail("Unsupported capture format '" + fmt_str + "' (expected png, raw_rgba8, or raw_framed)");
            }
            cfg.compression_level = std::clamp(static_cast<int>(GetNum(args, "compression_level", 1.0)), 0, 9);
            cfg.max_staging_buffers = static_cast<uint32_t>(std::clamp(static_cast<int>(GetNum(args, "max_staging_buffers", 4.0)), 1, 16));
            cfg.max_encode_queue = static_cast<uint32_t>(std::clamp(static_cast<int>(GetNum(args, "max_encode_queue", 4.0)), 1, 32));
            cfg.worker_threads = static_cast<uint32_t>(std::clamp(static_cast<int>(GetNum(args, "worker_threads", 2.0)), 1, 8));
            std::string arg_err;
            if (!ParseCaptureDimensionArg(args, "width", 0, cfg.default_width, arg_err) ||
                !ParseCaptureDimensionArg(args, "height", 0, cfg.default_height, arg_err)) {
                return fail(arg_err);
            }
            cfg.write_delay_ms = std::max(0.0, GetNum(args, "write_delay_ms", 0.0));

            if (!ParseCaptureRtPinArgs(args, cfg.pin_rt_tier, arg_err)) {
                return fail(arg_err);
            }
            int warmup_frames = 0;
            if (!ParseWarmupFramesArg(args, warmup_frames, arg_err)) {
                return fail(arg_err);
            }
            if (warmup_frames > 0 && !world_) {
                return fail("World is not initialized for capture_sequence warmup");
            }

            std::string start_err;
            if (!capture_sequence_.Start(renderer_->Device(), cfg, &start_err)) {
                return fail(start_err.empty() ? "Failed to start capture_sequence" : start_err);
            }

            // Issue #158: Warm up temporal/SVGF/denoiser history AFTER pinning the requested RT tier.
            if (warmup_frames > 0) {
                const int warm_w = (cfg.default_width > 0) ? cfg.default_width : renderer_->Width();
                const int warm_h = (cfg.default_height > 0) ? cfg.default_height : renderer_->Height();
                if (warm_w > 0 && warm_h > 0 &&
                    (warm_w != renderer_->Width() || warm_h != renderer_->Height())) {
                    renderer_->Resize(warm_w, warm_h);
                }
                void* native_layer = window_ ? window_->GetNativeHandle() : nullptr;
                for (int wi = 0; wi < warmup_frames; ++wi) {
                    FrameMetrics warmup_metrics{};
                    if (!renderer_->RenderWorld(world_, hud_, native_layer, warmup_metrics)) {
                        capture_sequence_.Cancel();
                        return fail("RenderWorld failed during capture_sequence warmup");
                    }
                }
            }

            const FVioCaptureRtMetadata start_rt = (warmup_frames > 0)
                ? renderer_->LastSubmittedRtMetadata()
                : renderer_->PreviewCaptureRtMetadata(cfg.default_width, cfg.default_height);
            capture_sequence_.SetStartRtMetadata(start_rt);

            const auto& ac = capture_sequence_.Config();
            std::ostringstream ss;
            ss.imbue(std::locale::classic());
            ss << "{\"ok\":true,\"sequence_id\":\"" << capture_sequence_.SequenceId().ToString() << "\""
               << ",\"format\":\"" << CaptureFormatName(ac.format) << "\""
               << ",\"output_dir\":\"" << EscapeJsonStr(ac.output_dir) << "\""
               << ",\"stream_path\":\"" << EscapeJsonStr(ac.stream_path) << "\""
               << ",\"compression_level\":" << ac.compression_level
               << ",\"max_staging_buffers\":" << ac.max_staging_buffers
               << ",\"max_encode_queue\":" << ac.max_encode_queue
               << ",\"worker_threads\":" << ac.worker_threads
               << ",\"write_delay_ms\":" << ac.write_delay_ms
               << ",\"warmup_frames\":" << warmup_frames
               << ",\"pinned_rt_tier\":\"" << CaptureRtPinModeName(ac.pin_rt_tier) << "\""
               << ",\"capability_fallback\":" << (start_rt.capability_fallback ? "true" : "false")
               << ",\"requested_tier\":\"" << EscapeJsonStr(start_rt.requested_tier) << "\""
               << ",\"effective_tier\":\"" << EscapeJsonStr(start_rt.effective_tier) << "\""
               << ",\"selection_reason\":\"" << EscapeJsonStr(start_rt.selection_reason) << "\""
               << ",\"ray_tracing\":";
            AppendCaptureRtMetadataJson(ss, start_rt);
            ss << ",\"async_gpu_supported\":" << (renderer_->Device()->SupportsAsyncFrameCapture() ? "true" : "false")
               << "}";
            return ss.str();
        }
        if (action == "capture") {
            if (!capture_sequence_.IsActive()) {
                return fail("No active capture sequence; call capture_sequence with action=\"start\" first");
            }
            FVioCaptureFrameRequest req{};
            req.output_path = GetStr(args, "output_path", "");
            std::string dim_err;
            if (!ParseCaptureDimensionArg(args, "width", 0, req.width, dim_err) ||
                !ParseCaptureDimensionArg(args, "height", 0, req.height, dim_err)) {
                return fail(dim_err);
            }
            const int advance_ticks = std::clamp(static_cast<int>(GetNum(args, "advance_ticks", 0.0)), 0, 600);
            const double dt = std::clamp(GetNum(args, "dt", 1.0 / 60.0), 1e-4, 0.25);
            if (advance_ticks > 0) {
                StepWorldTicks(advance_ticks, dt);
            }
            FVioCaptureStepResult step{};
            if (!capture_sequence_.CaptureFrame(renderer_.get(), world_, hud_,
                                                window_ ? window_->GetNativeHandle() : nullptr,
                                                last_metrics_, req, step)) {
                return fail(step.error.empty() ? "capture_sequence capture failed" : step.error);
            }
            std::ostringstream ss;
            ss.imbue(std::locale::classic());
            ss << "{\"ok\":true,\"seq_index\":" << step.seq_index
               << ",\"frame_id\":" << step.frame_id
               << ",\"tick_id\":" << step.tick_id
               << ",\"width\":" << step.width
               << ",\"height\":" << step.height
               << ",\"output_path\":\"" << EscapeJsonStr(step.output_path) << "\""
               << ",\"submit_ms\":" << step.submit_ms
               << ",\"wait_ms\":" << step.wait_ms
               << ",\"staging_in_flight\":" << step.staging_in_flight
               << ",\"encode_queue_depth\":" << step.encode_queue_depth
               << ",\"backpressure_waited\":" << (step.backpressure_waited ? "true" : "false")
               << ",\"completed_frames\":" << step.completed_frames
               << ",\"failed_frames\":" << step.failed_frames
               << ",\"ray_tracing\":";
            AppendCaptureRtMetadataJson(ss, step.rt_metadata);
            ss << "}";
            return ss.str();
        }
        if (action == "status") {
            FVioCaptureSequenceSummary sum{};
            capture_sequence_.PollStatus(sum);
            return formatSummaryJson(sum, false, true);
        }
        if (action == "finish") {
            if (!capture_sequence_.IsActive()) {
                return fail("No active capture sequence to finish");
            }
            FVioCaptureSequenceSummary sum{};
            capture_sequence_.Finish(sum);
            return formatSummaryJson(sum, true, false);
        }
        if (action == "cancel") {
            if (!capture_sequence_.IsActive()) {
                return fail("No active capture sequence to cancel");
            }
            FVioCaptureSequenceSummary sum{};
            capture_sequence_.Cancel(sum);
            return formatSummaryJson(sum, true, true);
        }
        return fail("Unknown capture_sequence action '" + action + "' (expected start, capture, status, finish, or cancel)");
    }

    return fail("Unknown tool: " + tool_name);
}

std::string McpServer::BuildToolsListJson() const {
    static const char* kChunks[] = {
        R"({
  "tools": [
    {"name":"world_get_snapshot","description":"Capture a full UUIDv7 snapshot of every actor, transform, and component in the live world.","inputSchema":{"type":"object","properties":{}}},
    {"name":"world_diff","description":"Diff current world state against a prior snapshot_id (spawned, destroyed, moved UUIDv7s).","inputSchema":{"type":"object","properties":{"from_snapshot_id":{"type":"string"}}}},
    {"name":"world_tick","description":"Step world gameplay, articulated rigid-body physics, and sequencer by dt * steps.","inputSchema":{"type":"object","properties":{"dt":{"type":"number"},"steps":{"type":"integer"}}}},
    {"name":"world_reset","description":"Reset the sandbox world to a clean default scene (camera, sun, sky, ground).","inputSchema":{"type":"object","properties":{}}},
    {"name":"actor_spawn","description":"Spawn an actor (static_mesh, camera, point_light, spot_light, directional_light, decal, landscape) and return its UUIDv7.","inputSchema":{"type":"object","properties":{"kind":{"type":"string"},"shape":{"type":"string"},"size_cm":{"type":"number"},"mesh_id":{"type":"string"},"mesh_path":{"type":"string"},"location":{"type":"array","items":{"type":"number"}},"rotation":{"type":"array","items":{"type":"number"}},"scale":{"type":"array","items":{"type":"number"}},"color":{"type":"array","items":{"type":"number"}},"roughness":{"type":"number"},"metallic":{"type":"number"},"intensity":{"type":"number"},"radius":{"type":"number"}}}},
    {"name":"actor_get","description":"Inspect an actor's transform, visibility, and component count by actor_id (UUIDv7).","inputSchema":{"type":"object","required":["actor_id"],"properties":{"actor_id":{"type":"string"}}}},
    {"name":"actor_set_transform","description":"Set an actor's location, rotation, and/or scale by actor_id (UUIDv7).","inputSchema":{"type":"object","required":["actor_id"],"properties":{"actor_id":{"type":"string"},"location":{"type":"array","items":{"type":"number"}},"rotation":{"type":"array","items":{"type":"number"}},"scale":{"type":"array","items":{"type":"number"}}}}},
    {"name":"actor_set_property","description":"Mutate actor material/light/decal/visibility properties or assign a compiled custom_shader_id by actor_id (UUIDv7).","inputSchema":{"type":"object","required":["actor_id"],"properties":{"actor_id":{"type":"string"},"hidden":{"type":"boolean"},"base_color":{"type":"array","items":{"type":"number"}},"roughness":{"type":"number"},"metallic":{"type":"number"},"light_intensity":{"type":"number"},"light_color":{"type":"array","items":{"type":"number"}},"custom_shader_id":{"type":"string"}}}},
    {"name":"actor_destroy","description":"Destroy an actor by actor_id (UUIDv7).","inputSchema":{"type":"object","required":["actor_id"],"properties":{"actor_id":{"type":"string"}}}},
    {"name":"camera_set_view","description":"Move and aim the active camera (location, rotation or look_at, fov, exposure, bloom, vignette).","inputSchema":{"type":"object","properties":{"location":{"type":"array","items":{"type":"number"}},"rotation":{"type":"array","items":{"type":"number"}},"look_at":{"type":"array","items":{"type":"number"}},"fov":{"type":"number"},"exposure":{"type":"number"},"bloom":{"type":"number"},"vignette":{"type":"number"}}}},
    {"name":"render_frame_and_capture","description":"Render a live GPU frame (Metal 3 / DX12 / Vulkan / CUDA AAA pipeline) to deterministic PNG, raw_rgba8, or raw_framed with separated per-stage timings (submit/wait/readback/encode/write/total), frame_id/tick_id, submission-time ray_tracing metadata (policy, requested_tier, effective_tier, selection_reason, acceleration_tier, resolution_divisor, internal_width/height, capability_fallback), render_fps vs capture_fps, and optional base64 image/png. For reproducible visual diffs pass pin_rt_tier (alias rt_quality: auto|off|low|medium|high or -1|0|1|2|3, auto-restored on completion/error) with optional warmup_frames (0..120), or pin via console_set_cvar r.RayTracing.Quality 1|2|3.","inputSchema":{"type":"object","properties":{"output_path":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"},"format":{"type":"string"},"compression_level":{"type":"integer"},"return_base64":{"type":"boolean"},"pin_rt_tier":{"type":["string","integer"],"description":"Optional RT tier pin applied before warmup/capture and restored automatically on exit: auto|off|low|medium|high or integer -1=auto,0=off,1=low,2=medium,3=high"},"rt_quality":{"type":["string","integer"],"description":"Alias for pin_rt_tier"},"warmup_frames":{"type":"integer","minimum":0,"maximum":120,"description":"Optional history warmup frames (0..120) rendered at the pinned RT tier before capturing"}}}},
    {"name":"physics_raycast","description":"Cast a visibility ray against the world BVH and return hit impact point, normal, distance, and hit actor UUIDv7.","inputSchema":{"type":"object","required":["start","end"],"properties":{"start":{"type":"array","items":{"type":"number"}},"end":{"type":"array","items":{"type":"number"}}}}},
    {"name":"physics_overlap","description":"Query all colliding actors overlapping a world-space sphere.","inputSchema":{"type":"object","required":["center","radius"],"properties":{"center":{"type":"array","items":{"type":"number"}},"radius":{"type":"number"}}}},
    {"name":"physics_add_rigid_body","description":"Add a GJK/EPA + CCD rigid body (box, sphere, capsule) to the articulated physics world and return body_id (UUIDv7).","inputSchema":{"type":"object","properties":{"shape":{"type":"string"},"position":{"type":"array","items":{"type":"number"}},"half_extents":{"type":"array","items":{"type":"number"}},"radius":{"type":"number"},"mass":{"type":"number"},"dynamic":{"type":"boolean"},"ccd":{"type":"boolean"}}}},
    {"name":"physics_add_joint","description":"Connect two articulated rigid bodies by UUIDv7 with a ball_socket, hinge, prismatic, cone_twist, fixed, or distance joint.","inputSchema":{"type":"object","required":["body_a","body_b"],"properties":{"body_a":{"type":"string"},"body_b":{"type":"string"},"joint_type":{"type":"string"},"anchor_a":{"type":"array","items":{"type":"number"}},"anchor_b":{"type":"array","items":{"type":"number"}},"enable_limits":{"type":"boolean"},"enable_motor":{"type":"boolean"},"motor_target_vel":{"type":"number"}}}},
    {"name":"physics_apply_impulse","description":"Apply a linear impulse vector to an articulated rigid body by body_id (UUIDv7).","inputSchema":{"type":"object","required":["body_id","impulse"],"properties":{"body_id":{"type":"string"},"impulse":{"type":"array","items":{"type":"number"}}}}},
    {"name":"asset_inspect","description":"Inspect any .uasset or .uproject file and return structured JSON metadata (imports, exports, meshes, textures, material graph).","inputSchema":{"type":"object","required":["path"],"properties":{"path":{"type":"string"},"header_only":{"type":"boolean"}}}},
    {"name":"asset_import","description":"Import a .glb, .gltf, or .obj file into engine UStaticMesh/USkeletalMesh/UMaterial assets and optionally spawn into the world.","inputSchema":{"type":"object","required":["path"],"properties":{"path":{"type":"string"},"spawn_into_world":{"type":"boolean"},"location":{"type":"array","items":{"type":"number"}}}}},
    {"name":"asset_cook_pak","description":"Cook a directory tree into a zlib-compressed .pak v11 archive mountable by PakVFS.","inputSchema":{"type":"object","required":["src_dir","out_pak_path"],"properties":{"src_dir":{"type":"string"},"out_pak_path":{"type":"string"}}}},
    {"name":"material_create_graph","description":"Create a node-based PBR UMaterialGraph (nodes + links or shorthand colors/roughness/metallic/emissive) and return material_id (UUIDv7).","inputSchema":{"type":"object","properties":{"name":{"type":"string"},"translucent":{"type":"boolean"},"base_color":{"type":"array","items":{"type":"number"}},"roughness":{"type":"number"},"metallic":{"type":"number"},"emissive":{"type":"array","items":{"type":"number"}},"nodes":{"type":"array","items":{"type":"object"}},"base_color_key":{"type":"string"},"roughness_key":{"type":"string"},"metallic_key":{"type":"string"},"emissive_key":{"type":"string"}}}},
    {"name":"material_compile","description":"Compile a UMaterialGraph by material_id (UUIDv7) to Metal MSL / HLSL / GLSL and live-build a GPU render PSO.","inputSchema":{"type":"object","required":["material_id"],"properties":{"material_id":{"type":"string"},"target":{"type":"string"}}}},
    {"name":"meshlet_build","description":"Build a multi-LOD VioMeshlet clustered geometry DAG for an actor's mesh (or test sphere) and return cluster/LOD stats.","inputSchema":{"type":"object","properties":{"actor_id":{"type":"string"},"max_lods":{"type":"integer"}}}},
    {"name":"navmesh_build_and_path","description":"Build a voxelized navigation mesh over the live world and compute an A* + string-pulled path between start and end.","inputSchema":{"type":"object","required":["start","end"],"properties":{"start":{"type":"array","items":{"type":"number"}},"end":{"type":"array","items":{"type":"number"}},"cell_size":{"type":"number"}}}},
    {"name":"sequencer_scrub","description":"Add optional transform keyframes by target_actor_id (UUIDv7) and scrub the active VioLevelSequence to time.","inputSchema":{"type":"object","properties":{"target_actor_id":{"type":"string"},"key_time":{"type":"number"},"key_location":{"type":"array","items":{"type":"number"}},"key_rotation":{"type":"array","items":{"type":"number"}},"time":{"type":"number"}}}},
    {"name":"vioscript_eval","description":"Compile and execute a VioScriptVM bytecode expression (add, sub, mul, div, lt, gt, eq) on the live engine VM.","inputSchema":{"type":"object","required":["op","a","b"],"properties":{"op":{"type":"string"},"a":{"type":"number"},"b":{"type":"number"}}}},
    {"name":"profiler_get_metrics","description":"Return live frame metrics, RSS MB, GPU MB, draw/cull counts, and per-pass VioRDG timings.","inputSchema":{"type":"object","properties":{}}},
)",
        R"(    {"name":"project_load","description":"Preflight and dynamically load a compiled .uproject module (or an explicit compatible selected_modules closure), spawn its GlobalDefaultGameMode, GameInstance, HUD, and optional map, and run StartPlay().","inputSchema":{"type":"object","required":["uproject_path"],"properties":{"uproject_path":{"type":"string"},"map":{"type":"string"},"module_dir":{"type":"string"},"args":{"type":"array","items":{"type":"string"}},"preflight_only":{"type":"boolean"},"selected_modules":{"type":"array","items":{"type":"string"}},"allow_partial_modules":{"type":"boolean"}}}},
    {"name":"world_load_level","description":"Load a .umap binary level or JSON level descriptor into the live UWorld.","inputSchema":{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}},
    {"name":"world_update_streaming","description":"Update open-world OFPA cell streaming and HLOD visibility around a viewer location.","inputSchema":{"type":"object","properties":{"viewer_location":{"type":"array","items":{"type":"number"}},"load_radius_cm":{"type":"number"},"unload_radius_cm":{"type":"number"}}}},
    {"name":"input_inject","description":"Inject keyboard (key_down/key_up/key_tap) and mouse (mouse_delta/mouse_pos) inputs into FirstPlayerController and step N frames.","inputSchema":{"type":"object","properties":{"key_down":{"type":"string"},"key_up":{"type":"string"},"key_tap":{"type":"string"},"mouse_delta":{"type":"array","items":{"type":"number"}},"mouse_pos":{"type":"array","items":{"type":"number"}},"steps":{"type":"integer"},"dt":{"type":"number"}}}},
    {"name":"console_set_cvar","description":"Read or update any engine console variable (e.g. r.GTAO, r.VioGI, r.Bloom, r.VioTAA, r.VolumetricFog, r.Shadow.Enable).","inputSchema":{"type":"object","required":["name"],"properties":{"name":{"type":"string"},"int_val":{"type":"integer"},"float_val":{"type":"number"},"str_val":{"type":"string"}}}},
    {"name":"audio_play_dsp","description":"Synthesize audio via a modular AudioDSPGraph (Oscillator -> Biquad -> Gain) and play it as a 3D spatial voice on AudioEngine.","inputSchema":{"type":"object","properties":{"waveform":{"type":"string"},"freq_hz":{"type":"number"},"cutoff_hz":{"type":"number"},"gain":{"type":"number"},"duration_s":{"type":"number"},"location":{"type":"array","items":{"type":"number"}}}}},
    {"name":"particles_spawn_emitter","description":"Spawn a live SoA VioParticles emitter actor with custom spawn rate, gravity, curl turbulence, and color.","inputSchema":{"type":"object","properties":{"location":{"type":"array","items":{"type":"number"}},"spawn_rate":{"type":"number"},"max_particles":{"type":"integer"},"gravity":{"type":"array","items":{"type":"number"}},"curl_strength":{"type":"number"},"color":{"type":"array","items":{"type":"number"}}}}},
    {"name":"physics_create_cloth","description":"Create a live XPBD cloth grid simulation (with wind and pinning) ticked automatically by world_tick.","inputSchema":{"type":"object","properties":{"nx":{"type":"integer"},"ny":{"type":"integer"},"spacing_cm":{"type":"number"},"origin":{"type":"array","items":{"type":"number"}},"wind":{"type":"array","items":{"type":"number"}},"pin_top_row":{"type":"boolean"}}}},
    {"name":"physics_fracture_box","description":"Fracture a 3D box into exact convex Voronoi polyhedra (optionally spawning rendered mesh actors for every chunk).","inputSchema":{"type":"object","properties":{"half_extents":{"type":"array","items":{"type":"number"}},"origin":{"type":"array","items":{"type":"number"}},"num_cells":{"type":"integer"},"seed":{"type":"integer"},"spawn_actors":{"type":"boolean"}}}},
    {"name":"pcg_execute_graph","description":"Execute a procedural content generation DAG (SurfaceSampler -> DensityNoise -> DensityFilter -> SelfPruning -> StaticMeshSpawner ISM).","inputSchema":{"type":"object","properties":{"bounds_min":{"type":"array","items":{"type":"number"}},"bounds_max":{"type":"array","items":{"type":"number"}},"grid_spacing_cm":{"type":"number"},"self_prune_cm":{"type":"number"},"min_density":{"type":"number"},"seed":{"type":"integer"},"spawn_ism":{"type":"boolean"},"shape":{"type":"string"},"size_cm":{"type":"number"}}}},
    {"name":"ai_run_eqs","description":"Run an Environment Query System query (grid/donut/ring/navmesh + distance & BVH visibility trace) and return ranked candidate points.","inputSchema":{"type":"object","properties":{"generator":{"type":"string"},"origin":{"type":"array","items":{"type":"number"}},"target_pos":{"type":"array","items":{"type":"number"}},"radius_cm":{"type":"number"},"inner_radius_cm":{"type":"number"},"spacing_cm":{"type":"number"},"prefer_closer":{"type":"boolean"},"test_visibility":{"type":"boolean"},"require_visible":{"type":"boolean"}}}},
    {"name":"ai_statetree_create_and_tick","description":"Create, start, send events to, and tick a hierarchical UVioStateTree with LCA stack transitions.","inputSchema":{"type":"object","properties":{"ticks":{"type":"integer"},"trigger_alert_event":{"type":"boolean"}}}},
    {"name":"ai_perception_update","description":"Register AI sight/hearing perception actors, emit noise stimuli, evaluate BVH LOS, and return perceived counts.","inputSchema":{"type":"object","properties":{"listener_pos":{"type":"array","items":{"type":"number"}},"source_pos":{"type":"array","items":{"type":"number"}},"noise_loudness":{"type":"number"},"noise_range_cm":{"type":"number"}}}},
    {"name":"ai_smart_object_manage","description":"Register tag-filtered UVioSmartObjectSubsystem slots, query nearby slots, and atomically claim by UUIDv7.","inputSchema":{"type":"object","properties":{"location":{"type":"array","items":{"type":"number"}},"tag":{"type":"string"},"claim_first":{"type":"boolean"}}}},
    {"name":"mass_ecs_spawn_and_tick","description":"Spawn N Archetype SoA Mass ECS entities and tick parallel VioJobs processors.","inputSchema":{"type":"object","properties":{"count":{"type":"integer"},"steps":{"type":"integer"},"dt":{"type":"number"}}}},
    {"name":"spline_create","description":"Create a Cubic Hermite USplineComponent with optional deformed USplineMeshComponent.","inputSchema":{"type":"object","properties":{"points":{"type":"array"},"closed_loop":{"type":"boolean"},"build_spline_mesh":{"type":"boolean"},"mesh_width_cm":{"type":"number"}}}},
    {"name":"postprocess_configure","description":"Spawn an APostProcessVolume (Bokeh DOF, Motion Blur, Chromatic Aberration, Saturation/Contrast, Film Grain, SSS) and optional UExponentialHeightFogComponent.","inputSchema":{"type":"object","properties":{"unbound":{"type":"boolean"},"priority":{"type":"number"},"dof_focal_distance_cm":{"type":"number"},"dof_focal_region_cm":{"type":"number"},"dof_strength":{"type":"number"},"motion_blur":{"type":"number"},"chromatic_aberration":{"type":"number"},"saturation":{"type":"number"},"contrast":{"type":"number"},"film_grain":{"type":"number"},"sss_strength":{"type":"number"},"spawn_height_fog":{"type":"boolean"},"fog_density":{"type":"number"}}}},
    {"name":"light_spawn_rect","description":"Spawn a URectLightComponent area light actor in the live world.","inputSchema":{"type":"object","properties":{"location":{"type":"array","items":{"type":"number"}},"rotation":{"type":"array","items":{"type":"number"}},"color":{"type":"array","items":{"type":"number"}},"intensity":{"type":"number"},"width_cm":{"type":"number"},"height_cm":{"type":"number"},"radius_cm":{"type":"number"}}}},
    {"name":"camera_shake","description":"Trigger a Perlin/oscillating UCameraShakeBase on the active camera modifier stack.","inputSchema":{"type":"object","properties":{"duration_s":{"type":"number"},"scale":{"type":"number"},"amplitude_cm":{"type":"number"},"rot_amplitude_deg":{"type":"number"},"trauma":{"type":"number"}}}},
    {"name":"anim_motion_match_and_ragdoll","description":"Build a UVioMotionMatcher feature database and search for the best matching animation pose for a target velocity/trajectory.","inputSchema":{"type":"object","properties":{"desired_speed_cm_s":{"type":"number"}}}},
    {"name":"physics_destructible_damage","description":"Spawn a UVioDestructibleComponent Voronoi box and apply radial fracture damage detaching live dynamic rigid-body chunks.","inputSchema":{"type":"object","properties":{"origin":{"type":"array","items":{"type":"number"}},"half_extents":{"type":"array","items":{"type":"number"}},"num_cells":{"type":"integer"},"threshold":{"type":"number"},"damage":{"type":"number"},"impulse":{"type":"number"},"seed":{"type":"integer"}}}},
    {"name":"physics_water_buoyancy","description":"Spawn a Gerstner + shallow-water ripple UVioWaterBodyComponent with a multi-pontoon buoyant vessel and step simulation.","inputSchema":{"type":"object","properties":{"origin":{"type":"array","items":{"type":"number"}},"nx":{"type":"integer"},"ny":{"type":"integer"},"cell_size_cm":{"type":"number"},"splash_cm":{"type":"number"}}}},
    {"name":"audio_configure_scene","description":"Spawn an AAudioVolume reverb zone, evaluate BVH geometry occlusion + Doppler pitch, and mix polyphonic synth audio through UVioAudioSubmix.","inputSchema":{"type":"object","properties":{"reverb_location":{"type":"array","items":{"type":"number"}},"listener_pos":{"type":"array","items":{"type":"number"}},"source_pos":{"type":"array","items":{"type":"number"}},"source_vel":{"type":"array","items":{"type":"number"}},"reverb_wet":{"type":"number"},"reverb_rt60":{"type":"number"},"room_size":{"type":"number"},"freq_hz":{"type":"number"}}}},
    {"name":"net_replay_control","description":"Record world deltas, scrub/seek timestamps, and save/load VioLZ-compressed BLAKE3-verified .vioreplay streams.","inputSchema":{"type":"object","properties":{"action":{"type":"string"},"keyframe_interval_s":{"type":"number"},"time_s":{"type":"number"},"path":{"type":"string"}}}},
)",
        R"(    {"name":"world_data_layer_set","description":"Create or toggle VioStream runtime Data Layers (Unloaded, Loaded, Activated) and attach actors by UUIDv7.","inputSchema":{"type":"object","properties":{"layer_id":{"type":"string"},"label":{"type":"string"},"actor_id":{"type":"string"},"state":{"type":"string"}}}},
    {"name":"savegame_slot","description":"Save, load, or list compressed BLAKE3 integrity-verified UVioSaveGame slots.","inputSchema":{"type":"object","properties":{"action":{"type":"string"},"directory":{"type":"string"},"slot":{"type":"string"},"value":{"type":"string"},"score":{"type":"number"}}}},
    {"name":"localization_set","description":"Register localized string tables, switch active culture, and format parameterized FVioText strings.","inputSchema":{"type":"object","properties":{"culture":{"type":"string"},"en_text":{"type":"string"},"es_text":{"type":"string"},"arg0":{"type":"string"}}}},
    {"name":"ui_create_widget","description":"Create and mount a live VioUI viewport widget (CanvasPanel, NineSliceBox, RichTextBlock, Slider, CheckBox, optional clickable Button) rendered with smooth SDF typography.","inputSchema":{"type":"object","properties":{"title":{"type":"string"},"rich_text":{"type":"string"},"slider_value":{"type":"number"},"checked":{"type":"boolean"},"button_name":{"type":"string"},"button_label":{"type":"string"}}}},
    {"name":"ui_click_widget","description":"Click a live viewport UMG/VioUI widget by registered widget_name or viewport screen coordinates (x, y), firing OnPressed/OnClicked and any bound Blueprint VM event.","inputSchema":{"type":"object","properties":{"widget_name":{"type":"string"},"x":{"type":"number"},"y":{"type":"number"}}}},
    {"name":"ui_list_viewport_widgets","description":"List all active viewport UUserWidgets along with named progress bar percents and text block values.","inputSchema":{"type":"object","properties":{}}},
    {"name":"net_start_listen_server","description":"Start an encrypted multi-client UDP Listen Server (UVioNetDriver) on the requested port (0 for ephemeral). Always requires a valid non-zero 64-hex-char encryption_key_hex (zero plaintext fallback) and enforces VioNetCrypto::IsProductionTransportApproved() unless allow_unapproved_dev_transport=true.","inputSchema":{"type":"object","required":["encryption_key_hex"],"properties":{"port":{"type":"integer"},"encryption_key_hex":{"type":"string"},"allow_unapproved_dev_transport":{"type":"boolean"}}}},
    {"name":"net_connect_client","description":"Bind an encrypted UDP client socket, connect to a remote listen server host:port with a required non-zero 64-hex-char VioNetCrypto key, and send initial handshake RPC. Always enforces encryption (zero plaintext fallback) and VioNetCrypto::IsProductionTransportApproved() unless allow_unapproved_dev_transport=true.","inputSchema":{"type":"object","required":["host","port","encryption_key_hex"],"properties":{"host":{"type":"string"},"port":{"type":"integer"},"local_port":{"type":"integer"},"encryption_key_hex":{"type":"string"},"allow_unapproved_dev_transport":{"type":"boolean"}}}},
    {"name":"net_send_rpc","description":"Send a reliable or unreliable RPC over the active UDP net driver to the server or a specific/all connected clients.","inputSchema":{"type":"object","required":["function_name"],"properties":{"target_actor_id":{"type":"string"},"function_name":{"type":"string"},"payload":{"type":"string"},"reliable":{"type":"boolean"},"client_id":{"type":"string"}}}},
    {"name":"net_poll_sync","description":"Tick the active UDP net driver, optionally map remote-to-local actor UUIDv7 aliases, poll/apply incoming actor transform + UPROPERTY(Replicated) deltas and RPCs into the live world, and optionally broadcast actor deltas.","inputSchema":{"type":"object","properties":{"dt_seconds":{"type":"number"},"replicate_actor_id":{"type":"string"},"broadcast_all_actors":{"type":"boolean"},"map_remote_actor_id":{"type":"string"},"map_local_actor_id":{"type":"string"},"actor_mappings":{"type":"array"}}}},
    {"name":"profiler_memory_breakdown","description":"Return per-UUIDv7 GPU VRAM breakdown by category, FVioTextureStreamingPool stats, and process RSS MB.","inputSchema":{"type":"object","properties":{}}},
    {"name":"render_visual_diff","description":"Compare two PNG captures and return SSIM, PSNR (dB), MAE, and max channel delta.","inputSchema":{"type":"object","required":["image_a","image_b"],"properties":{"image_a":{"type":"string"},"image_b":{"type":"string"}}}},
    {"name":"hot_reload_poll","description":"Poll watched files/directories via mtime + BLAKE3 content hash and hot-reload changed GPU shaders live.","inputSchema":{"type":"object","properties":{"watch_path":{"type":"string"},"force_reload_shaders":{"type":"boolean"}}}},
    {"name":"project_package","description":"Resolve fresh runtime modules and bundle a project into a standalone package directory with launcher, runtime binaries, full shader dependencies, IoStore (.utoc/.ucas) archive, and verified BLAKE3 manifest.","inputSchema":{"type":"object","required":["uproject_path","output_dir"],"properties":{"uproject_path":{"type":"string"},"output_dir":{"type":"string"},"module_dir":{"type":"string"},"build_iostore":{"type":"boolean"},"compress_iostore":{"type":"boolean"},"create_app_bundle":{"type":"boolean"},"max_content_files":{"type":"integer"},"max_content_file_bytes":{"type":"integer"}}}},
    {"name":"introspect_runtime","description":"Inspect live world actors/components, world light inventory (directional, point, spot, rect, sky, total) and visibility/limit-filtered active_render_lights, Blueprint runtimes, VioScript natives, and RHI hardware capabilities (MetalFX, Hardware RT, Indirect Draw, Mesh Shaders, PSO cache).","inputSchema":{"type":"object","properties":{}}},
    {"name":"render_hardware_benchmark","description":"Render N frames and report avg/min/p95 CPU ms, hardware GPU ms, FPS, draw/triangle counts, VRAM/RSS, and source/coverage-annotated per-pass GPU stage timings.","inputSchema":{"type":"object","properties":{"frames":{"type":"integer"},"warmup_frames":{"type":"integer"},"explicit_profiling":{"type":"boolean"},"include_encoders":{"type":"boolean"}}}},
    {"name":"hot_reload_module","description":"Live C++ game-module hot-reload: stage UUIDv7 copy, refresh UClass factories, and migrate live actors preserving UUIDv7 ObjectIds.","inputSchema":{"type":"object","required":["module_lib_path"],"properties":{"module_lib_path":{"type":"string"},"migrate_actors":{"type":"boolean"}}}},
    {"name":"profiler_export_trace","description":"Export Perfetto / chrome://tracing JSON flamegraph with CPU spans, GPU pass spans, and RSS/VRAM memory counters.","inputSchema":{"type":"object","properties":{"path":{"type":"string"}}}},
    {"name":"profiler_pass_breakdown","description":"Return structured per-RDG-pass CPU/GPU stage timings with timing source, coverage, spans, gaps, overlaps, and separate CPU-derived estimates when hardware counters are unavailable, plus audio/physics/anim/net stats.","inputSchema":{"type":"object","properties":{"render_fresh_frame":{"type":"boolean"},"explicit_profiling":{"type":"boolean"},"include_encoders":{"type":"boolean"}}}},
    {"name":"playtest_run","description":"Execute a deterministic JSON sequence of timed playtest actions (world_tick, input_key, mouse_move, actor_spawn, console_command, capture) and assertions (assert_actor, assert_visual_diff, assert_perf).","inputSchema":{"type":"object","required":["steps"],"properties":{"steps":{"type":"array"}}}},
    {"name":"project_rebuild_and_hot_reload","description":"Run incremental out-of-tree UHT + C++ module build for a .uproject and hot-reload the resulting module into the live world preserving actor UUIDv7 ObjectIds.","inputSchema":{"type":"object","properties":{"uproject_path":{"type":"string"},"migrate_actors":{"type":"boolean"}}}},
    {"name":"material_live_update_and_diff","description":"Apply scalar/vector/static-switch overrides to an actor's material (recompiling its GPU PSO live when static switches change), capture before/after PNGs, and return SSIM/PSNR visual diff metrics.","inputSchema":{"type":"object","required":["actor_id"],"properties":{"actor_id":{"type":"string"},"material_slot":{"type":"integer"},"scalars":{"type":"object"},"vectors":{"type":"object"},"static_switches":{"type":"object"},"before_path":{"type":"string"},"after_path":{"type":"string"}}}},
    {"name":"project_hot_reload","description":"Snapshot live UProperty state by UUIDv7, incrementally rebuild/reload the C++ project module, and restore actor state cleanly.","inputSchema":{"type":"object","properties":{"uproject_path":{"type":"string"},"module_lib_path":{"type":"string"}}}},
    {"name":"replay_record","description":"Start, step, stop, or save a deterministic world replay recording (.vioreplay) via UVioReplayDriver.","inputSchema":{"type":"object","properties":{"action":{"type":"string"},"path":{"type":"string"},"dt":{"type":"number"},"keyframe_interval_s":{"type":"number"}}}},
    {"name":"replay_play","description":"Load, play, seek, or step a recorded .vioreplay stream against the live world.","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"seek_time_s":{"type":"number"},"step_dt":{"type":"number"}}}},
)",
        R"(    {"name":"replay_assert_visual","description":"Render the current live frame, compare against a reference PNG via SSIM/PSNR, and assert SSIM, frame-time, and RSS memory budgets.","inputSchema":{"type":"object","required":["reference_png_path"],"properties":{"reference_png_path":{"type":"string"},"min_ssim":{"type":"number"},"max_frame_ms":{"type":"number"},"max_rss_mb":{"type":"number"}}}},
    {"name":"profile_gpu_passes","description":"Return live per-pass GPU stage timings (vertex, fragment, compute, active union, elapsed span, gaps, overlaps), timing source, coverage, paired CPU/GPU clock calibration, and separately labeled estimates when hardware counters are unavailable.","inputSchema":{"type":"object","properties":{"render_fresh_frame":{"type":"boolean"},"explicit_profiling":{"type":"boolean"},"include_encoders":{"type":"boolean"}}}},
    {"name":"profile_memory_breakdown","description":"Return aggregated GPU VRAM memory breakdown by resource category plus process RSS MB.","inputSchema":{"type":"object","properties":{}}},
    {"name":"audio_capture_wav","description":"Capture stereo 48kHz audio from live/recent voices into a 16-bit WAV file and return RMS, peak, dominant Hz, and recent sound events.","inputSchema":{"type":"object","properties":{"duration_ms":{"type":"integer"},"out_path":{"type":"string"}}}},
    {"name":"asset_create_material","description":"Create a persistent .viomat.json PBR material asset on disk and register it in AssetRegistry.","inputSchema":{"type":"object","required":["asset_path"],"properties":{"asset_path":{"type":"string"},"base_color":{"type":"array","items":{"type":"number"}},"roughness":{"type":"number"},"metallic":{"type":"number"},"emissive":{"type":"array","items":{"type":"number"}}}}},
    {"name":"asset_create_datatable","description":"Create a persistent .viodt.json DataTable asset on disk with structured rows and register it in AssetRegistry.","inputSchema":{"type":"object","required":["asset_path"],"properties":{"asset_path":{"type":"string"},"row_struct":{"type":"string"},"rows":{"type":"array"}}}},
    {"name":"asset_create_widget","description":"Create a persistent .vioui.json WidgetBlueprint asset on disk with named child widgets and optionally add it to viewport.","inputSchema":{"type":"object","required":["asset_path"],"properties":{"asset_path":{"type":"string"},"root_layout":{"type":"string"},"children":{"type":"array"},"add_to_viewport":{"type":"boolean"}}}},
    {"name":"asset_save_map","description":"Serialize the current UWorld actors, transforms, meshes, and lights to a persistent .viomap.json map file on disk.","inputSchema":{"type":"object","required":["map_path"],"properties":{"map_path":{"type":"string"}}}},
    {"name":"debug_inspect_object","description":"Inspect any live UObject, Actor, or Component by UUIDv7: reflected properties, dynamic Blueprint properties, components, AnimGraph params, and Foot-IK telemetry.","inputSchema":{"type":"object","required":["object_id"],"properties":{"object_id":{"type":"string"}}}},
    {"name":"debug_set_property","description":"Mutate any reflected FProperty or dynamic Blueprint property on a live UObject by UUIDv7.","inputSchema":{"type":"object","required":["object_id","property_name","value"],"properties":{"object_id":{"type":"string"},"property_name":{"type":"string"},"value":{}}}},
    {"name":"profiler_cpu_hotspots","description":"Return sorted top-N per-subsystem and per-actor CPU tick hotspots (total_ms, avg_ms, max_ms, call_count).","inputSchema":{"type":"object","properties":{"top_n":{"type":"integer"},"reset":{"type":"boolean"}}}},
    {"name":"blueprint_trace_execution","description":"Execute a Blueprint function on an actor/widget by UUIDv7 and return a step-by-step Kismet VM opcode/call trace.","inputSchema":{"type":"object","required":["actor_id","function_name"],"properties":{"actor_id":{"type":"string"},"function_name":{"type":"string"},"max_steps":{"type":"integer"}}}},
    {"name":"blueprint_create","description":"Author and persist a .viobp.json Blueprint asset with default properties and executable VioScriptVM event actions, registered in AssetRegistry.","inputSchema":{"type":"object","required":["asset_path"],"properties":{"asset_path":{"type":"string"},"parent_class":{"type":"string"},"properties":{"type":"object"},"events":{"type":"array"}}}},
    {"name":"blueprint_attach_and_run","description":"Attach a .viobp.json or .uasset Blueprint onto a live actor by UUIDv7 and invoke an event (e.g. BeginPlay), returning updated state and dynamic properties.","inputSchema":{"type":"object","required":["actor_id","asset_path"],"properties":{"actor_id":{"type":"string"},"asset_path":{"type":"string"},"event_name":{"type":"string"}}}},
    {"name":"asset_create_particle_system","description":"Author and persist a .vioniagara.json GPU particle system asset (emitters, rate, lifetime, colors, gravity, curl noise), optionally spawning it into the live world.","inputSchema":{"type":"object","required":["asset_path"],"properties":{"asset_path":{"type":"string"},"spawn_rate":{"type":"number"},"burst_count":{"type":"integer"},"min_lifetime":{"type":"number"},"max_lifetime":{"type":"number"},"start_size":{"type":"number"},"end_size":{"type":"number"},"start_color":{"type":"array","items":{"type":"number"}},"end_color":{"type":"array","items":{"type":"number"}},"gravity":{"type":"array","items":{"type":"number"}},"curl_strength":{"type":"number"},"spawn_actor_location":{"type":"array","items":{"type":"number"}}}}},
    {"name":"asset_create_metasound","description":"Author and persist a .viomsound.json procedural MetaSound DSP patch (oscillator, ADSR, biquad filter, gain), synthesize 48kHz PCM, and optionally play it spatially.","inputSchema":{"type":"object","required":["asset_path"],"properties":{"asset_path":{"type":"string"},"duration_s":{"type":"number"},"osc_freq_hz":{"type":"number"},"osc_amp":{"type":"number"},"waveform":{"type":"number"},"attack_s":{"type":"number"},"decay_s":{"type":"number"},"sustain":{"type":"number"},"release_s":{"type":"number"},"filter_cutoff_hz":{"type":"number"},"gain":{"type":"number"},"play_at_location":{"type":"array","items":{"type":"number"}}}}},
    {"name":"playtest_assert_av","description":"Run a combined Audio + Visual + Actor automated playtest assertion: frame luma/variance/SSIM, live AudioEngine RMS/event capture, and actor transform/property checks.","inputSchema":{"type":"object","properties":{"capture_path":{"type":"string"},"reference_png_path":{"type":"string"},"min_ssim":{"type":"number"},"min_luma_stddev":{"type":"number"},"require_non_blank":{"type":"boolean"},"audio_duration_ms":{"type":"integer"},"min_audio_rms":{"type":"number"},"require_audio_event":{"type":"boolean"},"actor_assertions":{"type":"array"}}}},
    {"name":"material_graph_edit","description":"Author or edit a full PBR UMaterialGraph with UUIDv7 nodes, compile both Metal MSL and Vulkan 1.3 GLSL/SPIR-V, live-build GPU PSO, persist .viomat.json, and optionally apply to an actor by UUIDv7.","inputSchema":{"type":"object","required":["asset_path"],"properties":{"asset_path":{"type":"string"},"name":{"type":"string"},"shading_model":{"type":"string"},"translucent":{"type":"boolean"},"nodes":{"type":"array","items":{"type":"object"}},"outputs":{"type":"object"},"base_color":{"type":"array","items":{"type":"number"}},"roughness":{"type":"number"},"metallic":{"type":"number"},"emissive":{"type":"array","items":{"type":"number"}},"apply_actor_id":{"type":"string"},"compile_vulkan":{"type":"boolean"}}}},
    {"name":"anim_bp_create","description":"Author a multi-state Animation Blueprint (.vioanimbp.json) with states and condition transitions, register in AssetRegistry, and optionally bind onto a skeletal actor by UUIDv7.","inputSchema":{"type":"object","required":["asset_path","entry_state","states"],"properties":{"asset_path":{"type":"string"},"name":{"type":"string"},"entry_state":{"type":"string"},"states":{"type":"array","items":{"type":"object"}},"transitions":{"type":"array","items":{"type":"object"}},"apply_actor_id":{"type":"string"}}}},
    {"name":"behavior_tree_create","description":"Author a persistent .viobt.json Behavior Tree with Selector/Sequence root and executable tasks, register in AssetRegistry, and optionally run on an actor by UUIDv7.","inputSchema":{"type":"object","required":["asset_path","root_type","nodes"],"properties":{"asset_path":{"type":"string"},"root_type":{"type":"string"},"nodes":{"type":"array","items":{"type":"object"}},"blackboard_keys":{"type":"object"},"apply_actor_id":{"type":"string"}}}},
    {"name":"input_mapping_create","description":"Author a persistent .vioinput.json Enhanced Input Mapping Context with UUIDv7 InputActions and key bindings, optionally registering on the live player subsystem.","inputSchema":{"type":"object","required":["asset_path","mappings"],"properties":{"asset_path":{"type":"string"},"mappings":{"type":"array","items":{"type":"object"}},"priority":{"type":"integer"},"apply_to_player":{"type":"boolean"}}}},
    {"name":"anim_montage_create","description":"Author a persistent .viomontage.json UAnimMontage with blend times, sections, and notifies, registered in AssetRegistry and optionally played on an actor by UUIDv7.","inputSchema":{"type":"object","required":["asset_path"],"properties":{"asset_path":{"type":"string"},"sequence_path":{"type":"string"},"slot_name":{"type":"string"},"blend_in":{"type":"number"},"blend_out":{"type":"number"},"length":{"type":"number"},"sections":{"type":"array","items":{"type":"object"}},"notifies":{"type":"array","items":{"type":"object"}},"apply_actor_id":{"type":"string"}}}},
    {"name":"level_author","description":"Compose a complete playable level with lighting, camera, geometry, materials, Blueprints, Behavior Trees, and optional NavMesh, persisting a reloadable .viomap.json on disk.","inputSchema":{"type":"object","required":["map_path"],"properties":{"map_path":{"type":"string"},"clear_world":{"type":"boolean"},"sun_pitch":{"type":"number"},"sun_yaw":{"type":"number"},"sun_intensity":{"type":"number"},"sky_intensity":{"type":"number"},"camera":{"type":"object"},"actors":{"type":"array","items":{"type":"object"}},"build_navmesh":{"type":"boolean"}}}},
)",
        R"(    {"name":"render_pick_actor_at_pixel","description":"Sample the GPU R32Uint semantic Actor-UUID pick buffer at pixel (x,y) and return the exact hit actor UUIDv7, class, and world transform.","inputSchema":{"type":"object","required":["x","y"],"properties":{"x":{"type":"integer"},"y":{"type":"integer"},"render_first":{"type":"boolean"}}}},
    {"name":"render_get_visible_actors_2d_bboxes","description":"Scan the GPU R32Uint semantic pick buffer and return exact screen-space 2D bounding boxes [x0,y0,x1,y1], pixel counts, and screen coverage % for every visible actor UUIDv7.","inputSchema":{"type":"object","properties":{"render_first":{"type":"boolean"}}}},
    {"name":"render_capture_segmentation_mask","description":"Export a false-color semantic Actor-UUID segmentation PNG (with optional 2D bounding-box overlays) directly from the GPU R32Uint pick buffer.","inputSchema":{"type":"object","required":["output_path"],"properties":{"output_path":{"type":"string"},"draw_bboxes":{"type":"boolean"},"render_first":{"type":"boolean"}}}},
    {"name":"world_checkpoint","description":"Capture a full deterministic world state checkpoint (actors, transforms, GAS attributes, dynamic props, physics poses) keyed by UUIDv7.","inputSchema":{"type":"object","properties":{"rng_seed":{"type":"integer"}}}},
    {"name":"world_restore","description":"Restore the live world and physics state to a previously captured checkpoint_id (deterministic time-travel rollback).","inputSchema":{"type":"object","required":["checkpoint_id"],"properties":{"checkpoint_id":{"type":"string"}}}},
    {"name":"world_fork","description":"Fork a world checkpoint into a new independent isolated UWorld instance and return its forked_world_id UUIDv7.","inputSchema":{"type":"object","properties":{"checkpoint_id":{"type":"string"}}}},
    {"name":"world_batch_simulate","description":"Run N (1..64) isolated headless world rollouts in parallel across all CPU cores via JobSystem and return aggregate throughput and outcomes.","inputSchema":{"type":"object","properties":{"checkpoint_id":{"type":"string"},"world_count":{"type":"integer"},"steps_per_world":{"type":"integer"},"delta_seconds":{"type":"number"},"base_seed":{"type":"integer"}}}},
    {"name":"audio_trace_acoustics","description":"Cast multi-bounce acoustic rays against the scene BVH to compute occlusion, early reflections, RT60, and stereo RIR, optionally applying HRTF + FFT convolution reverb to AudioEngine.","inputSchema":{"type":"object","properties":{"source_location":{"type":"array","items":{"type":"number"}},"listener_location":{"type":"array","items":{"type":"number"}},"listener_forward":{"type":"array","items":{"type":"number"}},"listener_right":{"type":"array","items":{"type":"number"}},"ray_count":{"type":"integer"},"max_bounces":{"type":"integer"},"wall_absorption":{"type":"number"},"wet_mix":{"type":"number"},"apply_to_audio_engine":{"type":"boolean"}}}},
    {"name":"world_export_usd","description":"Export the live UWorld (static/skeletal meshes, UsdPreviewSurface materials, lights, and cameras) to OpenUSD ASCII (.usda) or Binary Crate (.usdc).","inputSchema":{"type":"object","required":["output_path"],"properties":{"output_path":{"type":"string"}}}},
    {"name":"playtest_record_video","description":"Tick the live world, render each frame on GPU, and hardware-encode an H.264 .mp4 playtest video via VideoToolbox/AVAssetWriter.","inputSchema":{"type":"object","required":["output_path"],"properties":{"output_path":{"type":"string"},"steps":{"type":"integer"},"dt":{"type":"number"},"fps":{"type":"number"}}}},
    {"name":"playtest_assert_semantic_iou","description":"Read the GPU R32Uint semantic Actor-UUID pick buffer, compute the 2D bounding box for actor_id (UUIDv7), and assert IoU >= min_iou against expected_bbox.","inputSchema":{"type":"object","required":["actor_id","expected_bbox"],"properties":{"actor_id":{"type":"string"},"expected_bbox":{"type":"array","items":{"type":"number"}},"normalized":{"type":"boolean"},"min_iou":{"type":"number"},"render_first":{"type":"boolean"}}}},
    {"name":"physics_create_vehicle_or_softbody","description":"Create and step a live UUIDv7-tracked 4-wheel Pacejka vehicle, XPBD Neo-Hookean tetrahedral FEM soft body, or 6D Featherstone ABA articulated chain.","inputSchema":{"type":"object","properties":{"kind":{"type":"string"},"origin":{"type":"array","items":{"type":"number"}},"half_extents":{"type":"array","items":{"type":"number"}},"nx":{"type":"integer"},"ny":{"type":"integer"},"nz":{"type":"integer"},"mass":{"type":"number"},"youngs_modulus":{"type":"number"},"poisson_ratio":{"type":"number"},"throttle":{"type":"number"},"brake":{"type":"number"},"steer":{"type":"number"},"handbrake":{"type":"boolean"},"link_count":{"type":"integer"},"link_length_cm":{"type":"number"},"base_mass":{"type":"number"},"tip_mass":{"type":"number"},"initial_angle":{"type":"number"},"floor_z":{"type":"number"},"steps":{"type":"integer"},"dt":{"type":"number"}}}},
    {"name":"render_capture_gbuffer_views","description":"Capture a 2x2 diagnostic G-Buffer contact sheet (Color | Normals | Linearized Depth | Per-Object Velocity) from the live GPU RHI to PNG and/or base64.","inputSchema":{"type":"object","properties":{"output_path":{"type":"string"},"include_base64":{"type":"boolean"},"render_first":{"type":"boolean"}}}},
    {"name":"gi_inspect_radiance_cache","description":"Build/inspect the sparse 8x8x8 3D brick SDF and leak-free world-space radiance cache for the live world and optionally upload to GPU.","inputSchema":{"type":"object","properties":{"voxel_size_cm":{"type":"number"},"cell_size_cm":{"type":"number"},"upload_to_gpu":{"type":"boolean"}}}},
    {"name":"anim_configure_locomotion_warping","description":"Evaluate Orientation Warping, Stride Warping, Predictive Terrain Foot-Locking, and multi-effector Full-Body IK on a humanoid rig and return diagnostic metrics.","inputSchema":{"type":"object","properties":{"locomotion_angle_deg":{"type":"number"},"actual_speed_cm_s":{"type":"number"},"anim_speed_cm_s":{"type":"number"},"enable_foot_lock":{"type":"boolean"},"enable_fbik":{"type":"boolean"}}}},
    {"name":"net_run_lag_compensated_test","description":"Execute a live validation of Server-Rewind Lag-Compensated Hitscan, 2D Spatial Interest Grid bandwidth culling, and Bit-Packed Quantized Transform Delta compression.","inputSchema":{"type":"object","properties":{"target_speed_cm_s":{"type":"number"},"rtt_ms":{"type":"number"},"interp_ms":{"type":"number"},"actor_count":{"type":"integer"}}}},
    {"name":"scene_analyze_composition_and_lighting","description":"Analyze the live rendered frame's exposure histogram, Michelson contrast, luminance variance, and per-actor UUIDv7 screen-space framing coverage with actionable camera/lighting recommendations.","inputSchema":{"type":"object","properties":{"render_first":{"type":"boolean"}}}},
    {"name":"qa_run_autonomous_playtest_swarm","description":"Fork N parallel deterministic worlds via JobSystem, run autonomous playtest perturbations with transform/fall invariant checks, and automatically export a minimal failing .vioreplay record.","inputSchema":{"type":"object","properties":{"world_count":{"type":"integer"},"steps_per_world":{"type":"integer"},"seed":{"type":"integer"},"max_fall_z_cm":{"type":"number"},"inject_synthetic_fault":{"type":"boolean"},"force_export_replay":{"type":"boolean"},"export_failing_replay_path":{"type":"string"}}}},
    {"name":"render_inspect_gpu_scene_soa","description":"Inspect the persistent UUIDv7-keyed GPU-Resident Scene SoA instance table, sparse dirty-bit upload count, VRAM footprint, GPU cloth/groom step counts, and tile-classified VisBuf metrics.","inputSchema":{"type":"object","properties":{"sync_first":{"type":"boolean"}}}},
    {"name":"jit_benchmark_pcg_and_script","description":"Compile and benchmark native ARM64 NEON / x86-64 AVX2 JIT vs scalar/interpreter execution for PCG density/transform batches and Blueprint numeric loops.","inputSchema":{"type":"object","properties":{"point_count":{"type":"integer"},"script_iters":{"type":"integer"}}}},
    {"name":"net_run_rollback_determinism_test","description":"Simulate delayed remote inputs against an oracle world using FVioDeterministicRollbackManager, trigger multi-frame rollbacks and resimulations, and assert bit-exact BLAKE3 world-state hash convergence.","inputSchema":{"type":"object","properties":{"total_frames":{"type":"integer"},"rollback_delay_frames":{"type":"integer"},"seed":{"type":"integer"}}}},
    {"name":"render_configure_uber_visbuf","description":"Toggle zero-stutter Uber-Material VioVisBuf, 16x16 tile material classification, and SW+HW depth resolve on the active GPU RHI and return live VisBuf telemetry.","inputSchema":{"type":"object","properties":{"enabled":{"type":"boolean"},"tile_classification":{"type":"boolean"},"sw_depth_resolve":{"type":"boolean"}}}},
    {"name":"project_preflight","description":"Static read-only per-module C++ compatibility preflight BEFORE dispatching a compiler. Reports unavailable headers, first consuming file and line, include chains, public header providers, guarded warnings, transitive module blockers, and the buildable dependency closure with compiled=false.","inputSchema":{"type":"object","required":["uproject_path"],"properties":{"uproject_path":{"type":"string"},"engine_root":{"type":"string"}}}},
    {"name":"capture_sequence","description":"Ordered async capture sequence with bounded GPU staging ring, bounded parallel encode queue, backpressure, cancellation, explicit finish drain, per-stage timings, per-frame submission-time ray_tracing metadata preserved across queued readbacks, sequence rt_tier_transitions, and png / raw_rgba8 / raw_framed output. For reproducible sequences pass pin_rt_tier (alias rt_quality: auto|off|low|medium|high or -1|0|1|2|3) and optional warmup_frames (0..120) on action=start (prior r.RayTracing / r.RayTracing.Quality CVars are restored automatically on finish, cancel, failed start, or server shutdown), or pin globally via console_set_cvar r.RayTracing.Quality 1|2|3.","inputSchema":{"type":"object","required":["action"],"properties":{"action":{"type":"string"},"output_dir":{"type":"string"},"stream_path":{"type":"string"},"output_path":{"type":"string"},"format":{"type":"string"},"compression_level":{"type":"integer"},"max_staging_buffers":{"type":"integer"},"max_encode_queue":{"type":"integer"},"worker_threads":{"type":"integer"},"width":{"type":"integer"},"height":{"type":"integer"},"advance_ticks":{"type":"integer"},"dt":{"type":"number"},"write_delay_ms":{"type":"number"},"pin_rt_tier":{"type":["string","integer"],"description":"Optional RT tier pin on action=start applied before warmup_frames and restored automatically on finish/cancel/failure/shutdown: auto|off|low|medium|high or integer -1=auto,0=off,1=low,2=medium,3=high"},"rt_quality":{"type":["string","integer"],"description":"Alias for pin_rt_tier"},"warmup_frames":{"type":"integer","minimum":0,"maximum":120,"description":"Optional history warmup frames (0..120) rendered at the pinned RT tier on action=start before capturing"}}}}
  ]
})"
    };
    std::string out;
    out.reserve(32768);
    for (const char* chunk : kChunks) out.append(chunk);
    return out;
}

int McpServer::RunUnixSocketLoop(const std::string& socket_path, int max_frames) {
#ifdef _WIN32
    (void)socket_path; (void)max_frames;
    return RunStdioLoop();
#else
    if (socket_path.empty()) return RunStdioLoop();
    ::unlink(socket_path.c_str());
    int srv_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv_fd < 0) return 1;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);
    if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv_fd, 4) != 0) {
        ::close(srv_fd);
        return 1;
    }
    ::fcntl(srv_fd, F_SETFL, O_NONBLOCK);

    struct PendingReq {
        int client_fd = -1;
        std::string json;
    };
    std::mutex q_mu;
    std::queue<PendingReq> q;
    std::atomic<bool> stop_flag{false};

    std::thread net_thread([&]() {
        std::vector<int> clients;
        std::unordered_map<int, McpFrameDecoder> decoders;
        while (!stop_flag.load(std::memory_order_acquire)) {
            int cfd = ::accept(srv_fd, nullptr, nullptr);
            if (cfd >= 0) {
                ::fcntl(cfd, F_SETFL, O_NONBLOCK);
                clients.push_back(cfd);
            }
            for (size_t i = 0; i < clients.size();) {
                int fd = clients[i];
                char buf[4096];
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n > 0) {
                    auto& dec = decoders[fd];
                    dec.Feed(buf, static_cast<size_t>(n));
                    McpDecodedFrame frame;
                    std::string err;
                    while (true) {
                        const auto st = dec.NextFrame(false, frame, err);
                        if (st == McpFrameDecoder::PollStatus::NeedMoreData) break;
                        if (st == McpFrameDecoder::PollStatus::ProtocolError) {
                            const std::string er = MakeJsonRpcError("null", -32700, "Parse error: " + err) + "\n";
                            (void)::send(fd, er.data(), er.size(), 0);
                            continue;
                        }
                        if (!frame.payload.empty()) {
                            std::lock_guard<std::mutex> lk(q_mu);
                            q.push({fd, std::move(frame.payload)});
                        }
                    }
                    ++i;
                } else if (n == 0) {
                    ::close(fd);
                    decoders.erase(fd);
                    clients.erase(clients.begin() + static_cast<std::ptrdiff_t>(i));
                } else {
                    ++i;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        for (int fd : clients) ::close(fd);
    });

    int frames = 0;
    while (!stop_flag.load(std::memory_order_acquire)) {
        if (!config_.headless && window_) {
            window_->PumpEvents(world_ ? world_->FirstPlayerController : nullptr);
            if (window_->ShouldClose()) break;
        }
        while (true) {
            PendingReq req;
            {
                std::lock_guard<std::mutex> lk(q_mu);
                if (q.empty()) break;
                req = std::move(q.front());
                q.pop();
            }
            if (req.json.find("\"__vio_shutdown\"") != std::string::npos) {
                stop_flag.store(true, std::memory_order_release);
                std::string bye = "{\"jsonrpc\":\"2.0\",\"id\":0,\"result\":{\"ok\":true,\"shutdown\":true}}\n";
                (void)::send(req.client_fd, bye.data(), bye.size(), 0);
                break;
            }
            std::string reply = HandleJsonRpcMessage(req.json);
            if (!reply.empty()) {
                std::string line;
                line.reserve(reply.size() + 1);
                for (char c : reply) {
                    if (c != '\n' && c != '\r') line.push_back(c);
                }
                line.push_back('\n');
                size_t total_sent = 0;
                for (int tries = 0; total_sent < line.size() && tries < 200; ++tries) {
                    ssize_t w = ::send(req.client_fd, line.data() + total_sent, line.size() - total_sent, 0);
                    if (w > 0) {
                        total_sent += static_cast<size_t>(w);
                    } else {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
            }
        }
        if (world_ && !config_.headless && window_ && renderer_ready_ && renderer_) {
            world_->Tick(1.0f / 60.0f);
            FrameMetrics fm{};
            renderer_->RenderWorld(world_, hud_, window_->GetNativeHandle(), fm);
            last_metrics_ = fm;
        }
        ++frames;
        if (max_frames > 0 && frames >= max_frames) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }

    stop_flag.store(true, std::memory_order_release);
    if (net_thread.joinable()) net_thread.join();
    ::close(srv_fd);
    ::unlink(socket_path.c_str());
    return 0;
#endif
}

std::string McpServer::BuildResourcesListJson() const {
    return R"({
  "resources": [
    {"uri":"ooo://world/snapshot","name":"Live World Snapshot","description":"UUIDv7 snapshot of all actors and transforms","mimeType":"application/json"},
    {"uri":"ooo://metrics/frame","name":"Live Frame & RDG Profiler Metrics","description":"Render ms, draw/cull stats, RSS/GPU memory, and per-pass timings","mimeType":"application/json"},
    {"uri":"ooo://rhi/info","name":"RHI Device & AAA Pipeline Info","description":"Active GPU backend, device name, hardware RT, SDF font, and enabled render passes","mimeType":"application/json"},
    {"uri":"ooo://assets/list","name":"Loaded & Created Asset Registry","description":"UUIDv7 list of imported meshes, material graphs, and meshlet DAGs","mimeType":"application/json"},
    {"uri":"ooo://world/datalayers","name":"VioStream Data Layers","description":"UUIDv7 runtime Data Layers and actor counts","mimeType":"application/json"},
    {"uri":"ooo://ai/perception","name":"AI Perception & Mass ECS","description":"Live AI perception listener/source counts and Mass ECS entity count","mimeType":"application/json"},
    {"uri":"ooo://audio/submix","name":"Audio Submix & Reverb Bus","description":"Submix bus IDs, sample rate, and blended reverb state","mimeType":"application/json"},
    {"uri":"ooo://net/session","name":"Network & Replay State","description":"Active replay recording/playback status and frame counts","mimeType":"application/json"}
  ]
})";
}

std::string McpServer::BuildPromptsListJson() const {
    return R"({
  "prompts": [
    {"name":"inspect_and_render_scene","description":"Inspect the live world by UUIDv7, frame the camera, and capture a rendered screenshot."},
    {"name":"build_pbr_material_and_verify","description":"Build a custom PBR material expression graph, compile it live on the GPU, apply it to an actor, and visually verify via PNG capture."}
  ]
})";
}

} // namespace ooo
