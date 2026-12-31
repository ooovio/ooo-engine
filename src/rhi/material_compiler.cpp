#include "ooovio/material_compiler.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace ooovio {

namespace {
static std::mutex& MpcMutex() {
    static std::mutex m;
    return m;
}
} // namespace

MaterialParameterCollectionRegistry& MaterialParameterCollectionRegistry::Get() {
    static MaterialParameterCollectionRegistry inst;
    return inst;
}

Uuid7 MaterialParameterCollectionRegistry::Register(const UMaterialParameterCollection& collection) {
    std::lock_guard<std::mutex> lock(MpcMutex());
    UMaterialParameterCollection copy = collection;
    if (copy.collection_id.IsNil()) copy.collection_id = Uuid7::New();
    Uuid7 id = copy.collection_id;
    collections_[id] = std::move(copy);
    return id;
}

Uuid7 MaterialParameterCollectionRegistry::RegisterOrUpdateByPath(const std::string& asset_path, const UMaterialParameterCollection& collection) {
    std::lock_guard<std::mutex> lock(MpcMutex());
    auto pit = path_to_id_.find(asset_path);
    Uuid7 id;
    if (pit != path_to_id_.end() && pit->second.IsValid()) {
        id = pit->second;
    } else {
        id = collection.collection_id.IsValid() ? collection.collection_id : Uuid7::New();
        if (!asset_path.empty()) path_to_id_[asset_path] = id;
    }
    UMaterialParameterCollection copy = collection;
    copy.collection_id = id;
    collections_[id] = std::move(copy);
    return id;
}

Uuid7 MaterialParameterCollectionRegistry::FindByPath(const std::string& asset_path) const {
    std::lock_guard<std::mutex> lock(MpcMutex());
    auto it = path_to_id_.find(asset_path);
    return (it != path_to_id_.end()) ? it->second : Uuid7::Nil();
}

int MaterialParameterCollectionRegistry::GetOrAssignSlot(const Uuid7& collection_id, const std::string& param,
                                                         bool is_vector, const std::array<float, 4>& default_val) {
    std::lock_guard<std::mutex> lock(MpcMutex());
    const std::string key = (collection_id.IsValid() ? collection_id.ToString() : std::string("global")) + "|" + param;
    auto it = slot_lookup_.find(key);
    if (it != slot_lookup_.end()) {
        return it->second;
    }
    if (slot_bindings_.size() >= 64u) return -1;
    int slot = static_cast<int>(slot_bindings_.size());
    slot_bindings_.push_back({collection_id, param, is_vector, default_val});
    slot_lookup_[key] = slot;
    return slot;
}

void MaterialParameterCollectionRegistry::BuildGpuUniformSnapshot(float out_slots[64][4]) const {
    std::lock_guard<std::mutex> lock(MpcMutex());
    for (int i = 0; i < 64; ++i) {
        out_slots[i][0] = 0.0f;
        out_slots[i][1] = 0.0f;
        out_slots[i][2] = 0.0f;
        out_slots[i][3] = 1.0f;
    }
    for (size_t i = 0; i < slot_bindings_.size() && i < 64u; ++i) {
        const auto& b = slot_bindings_[i];
        std::array<float, 4> val = b.default_val;
        auto cit = collections_.find(b.collection_id);
        if (cit != collections_.end()) {
            std::array<float, 4> v4{};
            float sc = 0.0f;
            if (cit->second.GetVectorParameter(b.param_name, v4)) {
                val = v4;
            } else if (cit->second.GetScalarParameter(b.param_name, sc)) {
                val = {sc, sc, sc, 1.0f};
            }
        }
        out_slots[i][0] = val[0];
        out_slots[i][1] = val[1];
        out_slots[i][2] = val[2];
        out_slots[i][3] = val[3];
    }
}

void MaterialParameterCollectionRegistry::SetScalarParameter(const Uuid7& collection_id, const std::string& param, float value) {
    std::lock_guard<std::mutex> lock(MpcMutex());
    auto& col = collections_[collection_id];
    if (col.collection_id.IsNil()) col.collection_id = collection_id;
    col.scalar_params[param] = value;
}

void MaterialParameterCollectionRegistry::SetVectorParameter(const Uuid7& collection_id, const std::string& param, const std::array<float, 4>& value) {
    std::lock_guard<std::mutex> lock(MpcMutex());
    auto& col = collections_[collection_id];
    if (col.collection_id.IsNil()) col.collection_id = collection_id;
    col.vector_params[param] = value;
}

bool MaterialParameterCollectionRegistry::GetScalarParameter(const Uuid7& collection_id, const std::string& param, float& out) const {
    std::lock_guard<std::mutex> lock(MpcMutex());
    auto it = collections_.find(collection_id);
    if (it == collections_.end()) return false;
    return it->second.GetScalarParameter(param, out);
}

bool MaterialParameterCollectionRegistry::GetVectorParameter(const Uuid7& collection_id, const std::string& param, std::array<float, 4>& out) const {
    std::lock_guard<std::mutex> lock(MpcMutex());
    auto it = collections_.find(collection_id);
    if (it == collections_.end()) return false;
    return it->second.GetVectorParameter(param, out);
}

bool MaterialParameterCollectionRegistry::Contains(const Uuid7& collection_id) const {
    std::lock_guard<std::mutex> lock(MpcMutex());
    return collections_.find(collection_id) != collections_.end();
}

void MaterialParameterCollectionRegistry::Clear() {
    std::lock_guard<std::mutex> lock(MpcMutex());
    collections_.clear();
    path_to_id_.clear();
    slot_bindings_.clear();
    slot_lookup_.clear();
}

namespace {

enum class EValueType : uint8_t {
    Float1 = 1,
    Float2 = 2,
    Float3 = 3,
    Float4 = 4
};

struct CompiledValue {
    std::string var;
    EValueType type = EValueType::Float1;
};

struct ParamDecl {
    std::string ident;
    std::string original_name;
    EValueType type = EValueType::Float1;
    float default_vals[3] = {0.0f, 0.0f, 0.0f};
};

std::string FormatFloat(float v) {
    if (!std::isfinite(v)) v = 0.0f;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", static_cast<double>(v));
    // Trim redundant trailing zeros while keeping at least one digit after '.'
    std::string s(buf);
    auto dot = s.find('.');
    if (dot != std::string::npos) {
        while (s.size() > dot + 2 && s.back() == '0') {
            s.pop_back();
        }
    }
    return s + "f";
}

std::string TranslateHlslCustomCodeToMsl(const std::string& src) {
    // 1. Strip HLSL loop/branch attributes: [unroll], [unroll(N)], [loop], [branch], [flatten]
    std::string cleaned;
    cleaned.reserve(src.size());
    for (size_t i = 0; i < src.size(); ) {
        if (src[i] == '[') {
            static const char* kAttrs[] = {"unroll", "loop", "branch", "flatten"};
            bool stripped = false;
            size_t j = i + 1;
            while (j < src.size() && (src[j] == ' ' || src[j] == '\t')) ++j;
            for (const char* attr : kAttrs) {
                size_t alen = std::strlen(attr);
                if (j + alen <= src.size() && src.compare(j, alen, attr) == 0) {
                    size_t k = j + alen;
                    while (k < src.size() && (src[k] == ' ' || src[k] == '\t')) ++k;
                    if (k < src.size() && src[k] == '(') {
                        while (k < src.size() && src[k] != ')') ++k;
                        if (k < src.size()) ++k;
                        while (k < src.size() && (src[k] == ' ' || src[k] == '\t')) ++k;
                    }
                    if (k < src.size() && src[k] == ']') {
                        i = k + 1;
                        stripped = true;
                        break;
                    }
                }
            }
            if (stripped) continue;
        }
        cleaned.push_back(src[i++]);
    }

    // 2. Rewrite HLSL math/derivative/UE5 intrinsics to Metal MSL equivalents
    auto replaceAll = [](std::string& s, const std::string& from, const std::string& to) {
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replaceAll(cleaned, "View.RealTime", "Time");
    replaceAll(cleaned, "View.GameTime", "Time");
    replaceAll(cleaned, "Parameters.AbsoluteWorldPosition", "A");
    replaceAll(cleaned, "static const ", "constant ");

    static const std::pair<const char*, const char*> kMap[] = {
        {"ddx",   "dfdx"},
        {"ddy",   "dfdy"},
        {"frac",  "fract"},
        {"lerp",  "mix"},
        {"atan2", "atan2"},
    };
    auto isIdentChar = [](char c) {
        unsigned char uc = static_cast<unsigned char>(c);
        return std::isalnum(uc) || uc == '_';
    };
    std::string out;
    out.reserve(cleaned.size() + 32u);
    size_t i = 0;
    while (i < cleaned.size()) {
        bool matched = false;
        if (i == 0 || !isIdentChar(cleaned[i - 1])) {
            for (const auto& [from, to] : kMap) {
                size_t flen = std::strlen(from);
                if (i + flen < cleaned.size() &&
                    cleaned.compare(i, flen, from) == 0 &&
                    !isIdentChar(cleaned[i + flen])) {
                    size_t j = i + flen;
                    while (j < cleaned.size() && (cleaned[j] == ' ' || cleaned[j] == '\t')) ++j;
                    if (j < cleaned.size() && cleaned[j] == '(') {
                        out.append(to);
                        i += flen;
                        matched = true;
                        break;
                    }
                }
            }
        }
        if (!matched) {
            out.push_back(cleaned[i++]);
        }
    }
    return out;
}

std::string RewriteScalarSwizzlesForMsl(const std::string& src, const std::string& pname) {
    if (pname.empty()) return src;
    auto isIdentChar = [](char c) {
        unsigned char uc = static_cast<unsigned char>(c);
        return std::isalnum(uc) || uc == '_';
    };
    std::string out;
    out.reserve(src.size() + 16u);
    const size_t plen = pname.size();
    for (size_t i = 0; i < src.size(); ) {
        if ((i == 0 || !isIdentChar(src[i - 1])) &&
            i + plen + 2 <= src.size() &&
            src.compare(i, plen, pname) == 0 &&
            src[i + plen] == '.') {
            size_t s0 = i + plen + 1;
            size_t s1 = s0;
            while (s1 < src.size() && isIdentChar(src[s1])) ++s1;
            std::string swz = src.substr(s0, s1 - s0);
            if (swz == "x" || swz == "r") {
                out += "(" + pname + ")";
                i = s1;
                continue;
            }
            if (swz == "xy" || swz == "xx" || swz == "rg" || swz == "rr") {
                out += "float2(" + pname + ")";
                i = s1;
                continue;
            }
            if (swz == "xyz" || swz == "xxx" || swz == "rgb" || swz == "rrr") {
                out += "float3(" + pname + ")";
                i = s1;
                continue;
            }
        }
        out.push_back(src[i++]);
    }
    return out;
}

std::string SanitizeCustomParamName(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '_') out.push_back(static_cast<char>(c));
    }
    if (out.empty() || std::isdigit(static_cast<unsigned char>(out[0]))) {
        return "";
    }
    return out;
}

std::string SanitizeIdent(const std::string& raw) {
    std::string out = "p_";
    if (raw.empty()) {
        out += "Unnamed";
        return out;
    }
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '_') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    return out;
}

const char* TypeName(EValueType t) {
    switch (t) {
        case EValueType::Float1: return "float";
        case EValueType::Float2: return "float2";
        case EValueType::Float3: return "float3";
        case EValueType::Float4: return "float4";
        default:                 return "float";
    }
}

std::string CastExpr(const CompiledValue& val, EValueType target_type) {
    if (val.type == target_type) return val.var;
    if (target_type == EValueType::Float1) {
        return val.var + ".x";
    }
    if (target_type == EValueType::Float2) {
        if (val.type == EValueType::Float1) return "float2(" + val.var + ", " + val.var + ")";
        return val.var + ".xy";
    }
    if (target_type == EValueType::Float3) {
        if (val.type == EValueType::Float1) return "float3(" + val.var + ", " + val.var + ", " + val.var + ")";
        if (val.type == EValueType::Float2) return "float3(" + val.var + ", 0.0f)";
        return val.var + ".xyz";
    }
    // target_type == Float4
    if (val.type == EValueType::Float1) return "float4(" + val.var + ", " + val.var + ", " + val.var + ", 1.0f)";
    if (val.type == EValueType::Float2) return "float4(" + val.var + ", 0.0f, 1.0f)";
    return "float4(" + val.var + ", 1.0f)";
}

CompiledValue ApplyChannel(const CompiledValue& val, uint8_t ch) {
    if (ch == 0) return val;
    if (val.type == EValueType::Float1) return val;
    if (ch == 1) return {val.var + ".x", EValueType::Float1};
    if (ch == 2) return {val.var + ".y", EValueType::Float1};
    if (ch == 3) {
        if (val.type >= EValueType::Float3) return {val.var + ".z", EValueType::Float1};
        return {val.var + ".x", EValueType::Float1};
    }
    if (ch == 4) {
        if (val.type == EValueType::Float4) return {val.var + ".w", EValueType::Float1};
        return {"1.0f", EValueType::Float1};
    }
    return val;
}

EValueType PromoteType(EValueType a, EValueType b) {
    EValueType r = static_cast<uint8_t>(a) >= static_cast<uint8_t>(b) ? a : b;
    return (r == EValueType::Float4) ? EValueType::Float3 : r;
}

uint64_t Fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

class CompilerContext {
public:
    CompilerContext(const UMaterialGraph& g, EShaderTargetLang t,
                    const std::unordered_map<std::string, bool>* sw_overrides = nullptr,
                    bool full_pbr_hlsl = false)
        : graph_(g), target_(t), full_pbr_hlsl_(full_pbr_hlsl) {
        for (const auto& n : graph_.nodes) {
            node_map_[n.node_id] = &n;
        }
        if (sw_overrides) {
            for (const auto& [k, v] : *sw_overrides) {
                std::string lk = k;
                for (char& c : lk) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                static_switch_overrides_[lk] = v;
            }
        }
    }

    const std::vector<ParamDecl>& Params() const { return params_; }

    FCompiledMaterialShader Compile() {
        FCompiledMaterialShader res;

        // Validate and compile standard & extended shading-model PBR outputs in topological order
        CompiledValue out_base, out_rough, out_metal, out_emiss, out_opac, out_norm;
        CompiledValue out_cc, out_cc_rough, out_aniso, out_sss;
        CompiledValue out_spec, out_ao, out_refr, out_fuzz_col, out_fuzz_rough;
        CompiledValue out_l2_base, out_l2_rough, out_l2_weight;

        bool has_base      = !graph_.BaseColor.IsNil();
        bool has_rough     = !graph_.Roughness.IsNil();
        bool has_metal     = !graph_.Metallic.IsNil();
        bool has_emiss     = !graph_.Emissive.IsNil();
        bool has_opac      = !graph_.Opacity.IsNil();
        bool has_norm      = !graph_.Normal.IsNil();
        bool has_cc        = !graph_.ClearCoat.IsNil();
        bool has_ccr       = !graph_.ClearCoatRoughness.IsNil();
        bool has_aniso     = !graph_.Anisotropy.IsNil();
        bool has_sss       = !graph_.SubsurfaceColor.IsNil();
        bool has_spec      = !graph_.Specular.IsNil();
        bool has_ao        = !graph_.AmbientOcclusion.IsNil();
        bool has_refr      = !graph_.Refraction.IsNil();
        bool has_fuzz_c    = !graph_.FuzzColor.IsNil();
        bool has_fuzz_r    = !graph_.FuzzRoughness.IsNil();
        bool has_l2_base   = !graph_.SecondLayerBaseColor.IsNil();
        bool has_l2_rough  = !graph_.SecondLayerRoughness.IsNil();
        bool has_l2_weight = !graph_.SecondLayerWeight.IsNil();
        bool has_wpo       = !graph_.WorldPositionOffset.IsNil();

        vertex_stage_mode_ = false;
        if (has_base      && !EvalNode(graph_.BaseColor, out_base))                   { res.error = error_; return res; }
        if (has_rough     && !EvalNode(graph_.Roughness, out_rough))                  { res.error = error_; return res; }
        if (has_metal     && !EvalNode(graph_.Metallic,  out_metal))                  { res.error = error_; return res; }
        if (has_emiss     && !EvalNode(graph_.Emissive,  out_emiss))                  { res.error = error_; return res; }
        if (has_opac      && !EvalNode(graph_.Opacity,   out_opac))                   { res.error = error_; return res; }
        if (has_norm      && !EvalNode(graph_.Normal,    out_norm))                   { res.error = error_; return res; }
        if (has_cc        && !EvalNode(graph_.ClearCoat, out_cc))                     { res.error = error_; return res; }
        if (has_ccr       && !EvalNode(graph_.ClearCoatRoughness, out_cc_rough))      { res.error = error_; return res; }
        if (has_aniso     && !EvalNode(graph_.Anisotropy, out_aniso))                 { res.error = error_; return res; }
        if (has_sss       && !EvalNode(graph_.SubsurfaceColor, out_sss))              { res.error = error_; return res; }
        if (has_spec      && !EvalNode(graph_.Specular, out_spec))                    { res.error = error_; return res; }
        if (has_ao        && !EvalNode(graph_.AmbientOcclusion, out_ao))              { res.error = error_; return res; }
        if (has_refr      && !EvalNode(graph_.Refraction, out_refr))                  { res.error = error_; return res; }
        if (has_fuzz_c    && !EvalNode(graph_.FuzzColor, out_fuzz_col))               { res.error = error_; return res; }
        if (has_fuzz_r    && !EvalNode(graph_.FuzzRoughness, out_fuzz_rough))         { res.error = error_; return res; }
        if (has_l2_base   && !EvalNode(graph_.SecondLayerBaseColor, out_l2_base))     { res.error = error_; return res; }
        if (has_l2_rough  && !EvalNode(graph_.SecondLayerRoughness, out_l2_rough))    { res.error = error_; return res; }
        if (has_l2_weight && !EvalNode(graph_.SecondLayerWeight, out_l2_weight))      { res.error = error_; return res; }

        // Compile optional vertex-stage WorldPositionOffset subgraph (derivative-free, texture-free)
        std::vector<std::string> frag_stmts = std::move(stmts_);
        std::vector<std::string> wpo_stmts;
        CompiledValue out_wpo;
        if (has_wpo) {
            stmts_.clear();
            evaluated_.clear();
            cse_table_.clear();
            visiting_.clear();
            next_var_ = 0;
            vertex_stage_mode_ = true;
            if (!EvalNode(graph_.WorldPositionOffset, out_wpo)) { res.error = error_; return res; }
            wpo_stmts = std::move(stmts_);
            vertex_stage_mode_ = false;
        }

        // Detect stylized terrain / water / foliage materials before emitting headers so helpers are declared
        std::string lname = graph_.name;
        for (char& ch : lname) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        bool graph_has_llb = false;
        bool graph_has_wpos = false;
        for (const auto& nd : graph_.nodes) {
            if (nd.kind == EMaterialExprKind::LandscapeLayerBlend) graph_has_llb = true;
            else if (nd.kind == EMaterialExprKind::WorldPosition) graph_has_wpos = true;
        }
        const bool is_stylized_water =
            (lname.find("m_water") != std::string::npos ||
             lname.find("mi_water") != std::string::npos ||
             lname.find("stylized_water") != std::string::npos ||
             lname.find("ocean_water") != std::string::npos ||
             lname.find("m_ocean") != std::string::npos ||
             lname.find("mi_stylizedocean") != std::string::npos);
        const bool is_stylized_island = !is_stylized_water &&
            (lname.find("m_island") != std::string::npos ||
             lname.find("m_landscape") != std::string::npos ||
             lname.find("m_land") != std::string::npos ||
             lname.find("mi_townhalllscape") != std::string::npos ||
             (graph_has_llb && graph_has_wpos &&
              (lname.find("land") != std::string::npos || lname.find("island") != std::string::npos ||
               lname.find("terrain") != std::string::npos)));
        const bool is_stylized_foliage = !is_stylized_water && !is_stylized_island &&
            (lname.find("m_foliage") != std::string::npos ||
             lname.find("mi_foliage") != std::string::npos ||
             lname.find("m_grass") != std::string::npos ||
             lname.find("mi_grass") != std::string::npos);

        if (is_stylized_water) {
            EnsureDistanceToNearestSurfaceHelper();
        } else if (is_stylized_island || is_stylized_foliage) {
            EnsureNoiseHelper();
        }

        std::ostringstream ss;
        if (target_ == EShaderTargetLang::MetalMSL) {
            EmitMSLHeader(ss);
        } else if (target_ == EShaderTargetLang::VulkanGLSL) {
            EmitGlslHeader(ss);
        } else {
            EmitHLSLHeader(ss);
        }

        for (const auto& stmt : frag_stmts) {
            ss << "    " << stmt << "\n";
        }

        ss << "    FMaterialOutput out_mat;\n";
        ss << "    out_mat.base_color = " << (has_base ? CastExpr(out_base, EValueType::Float3) : "float3(0.5f, 0.5f, 0.5f)") << ";\n";
        ss << "    out_mat.roughness = saturate(" << (has_rough ? CastExpr(out_rough, EValueType::Float1) : "0.5f") << ");\n";
        ss << "    out_mat.metallic = saturate(" << (has_metal ? CastExpr(out_metal, EValueType::Float1) : "0.0f") << ");\n";
        ss << "    out_mat.emissive = " << (has_emiss ? CastExpr(out_emiss, EValueType::Float3) : "float3(0.0f, 0.0f, 0.0f)") << ";\n";
        ss << "    out_mat.opacity = saturate(" << (has_opac ? CastExpr(out_opac, EValueType::Float1) : "1.0f") << ");\n";
        ss << "    out_mat.normal_ts = " << (has_norm ? CastExpr(out_norm, EValueType::Float3) : "float3(0.0f, 0.0f, 1.0f)") << ";\n";
        ss << "    out_mat.clear_coat = saturate(" << (has_cc ? CastExpr(out_cc, EValueType::Float1) : "0.0f") << ");\n";
        ss << "    out_mat.clear_coat_roughness = saturate(" << (has_ccr ? CastExpr(out_cc_rough, EValueType::Float1) : "0.1f") << ");\n";
        ss << "    out_mat.anisotropy = clamp(" << (has_aniso ? CastExpr(out_aniso, EValueType::Float1) : "0.0f") << ", -0.95f, 0.95f);\n";
        ss << "    out_mat.subsurface_color = " << (has_sss ? CastExpr(out_sss, EValueType::Float3) : "float3(0.0f, 0.0f, 0.0f)") << ";\n";
        ss << "    out_mat.specular = saturate(" << (has_spec ? CastExpr(out_spec, EValueType::Float1) : "0.5f") << ");\n";
        ss << "    out_mat.ambient_occlusion = saturate(" << (has_ao ? CastExpr(out_ao, EValueType::Float1) : "1.0f") << ");\n";
        ss << "    out_mat.refraction = clamp(" << (has_refr ? CastExpr(out_refr, EValueType::Float1) : "1.0f") << ", 1.0f, 2.5f);\n";
        ss << "    out_mat.fuzz_color = " << (has_fuzz_c ? CastExpr(out_fuzz_col, EValueType::Float3) : "float3(0.0f, 0.0f, 0.0f)") << ";\n";
        ss << "    out_mat.fuzz_roughness = saturate(" << (has_fuzz_r ? CastExpr(out_fuzz_rough, EValueType::Float1) : "0.5f") << ");\n";
        ss << "    out_mat.second_layer_base_color = " << (has_l2_base ? CastExpr(out_l2_base, EValueType::Float3) : "float3(0.0f, 0.0f, 0.0f)") << ";\n";
        ss << "    out_mat.second_layer_roughness = saturate(" << (has_l2_rough ? CastExpr(out_l2_rough, EValueType::Float1) : "0.2f") << ");\n";
        ss << "    out_mat.second_layer_weight = saturate(" << (has_l2_weight ? CastExpr(out_l2_weight, EValueType::Float1) : "0.0f") << ");\n";

        const char* mix_fn = (target_ == EShaderTargetLang::DirectX12HLSL) ? "lerp" : "mix";
        if (is_stylized_island) {
            ss << "    // Stylized island terrain: sandy shoreline (Z<=20cm), multi-tone sunlit grass, steep stone cliffs\n";
            ss << "    {\n";
            ss << "        float3 t_nrm = normalize(in_mat.world_normal);\n";
            ss << "        float3 t_wp = in_mat.world_pos;\n";
            ss << "        float t_n_macro = VioNoise3D(t_wp * 0.0018f);\n";
            ss << "        float t_n_mid = VioNoise3D(t_wp * 0.0065f + float3(11.3f, 7.1f, 3.7f));\n";
            ss << "        float t_n_micro = VioNoise3D(t_wp * 0.0240f + float3(29.1f, 17.4f, 5.2f));\n";
            ss << "        float t_tri_var = t_n_macro * 0.55f + t_n_mid * 0.30f + t_n_micro * 0.15f;\n";
            ss << "        float t_z_eff = t_wp.z + (t_n_macro - 0.5f) * 20.0f + (t_n_mid - 0.5f) * 8.0f;\n";
            ss << "        float t_sand_w = 1.0f - smoothstep(10.0f, 32.0f, t_z_eff);\n";
            ss << "        float t_slope_w = 1.0f - smoothstep(0.56f, 0.72f, abs(t_nrm.z) + (t_n_mid - 0.5f) * 0.08f);\n";
            ss << "        float3 t_grass_lush = float3(0.11f, 0.34f, 0.09f);\n";
            ss << "        float3 t_grass_sun = float3(0.26f, 0.52f, 0.13f);\n";
            ss << "        float3 t_grass_warm = float3(0.35f, 0.48f, 0.16f);\n";
            ss << "        float3 t_grass = " << mix_fn << "(t_grass_lush, t_grass_sun, smoothstep(0.22f, 0.78f, t_tri_var));\n";
            ss << "        t_grass = " << mix_fn << "(t_grass, t_grass_warm, smoothstep(0.55f, 0.92f, t_n_macro) * 0.45f);\n";
            ss << "        float3 t_sand_wet = float3(0.42f, 0.33f, 0.19f);\n";
            ss << "        float3 t_sand_dry = float3(0.68f, 0.57f, 0.35f);\n";
            ss << "        float3 t_sand = " << mix_fn << "(t_sand_wet, t_sand_dry, smoothstep(-4.0f, 16.0f, t_wp.z)) * (0.90f + t_n_micro * 0.20f);\n";
            ss << "        float t_strata = VioNoise3D(float3(t_wp.x * 0.0035f, t_wp.y * 0.0035f, t_wp.z * 0.022f));\n";
            ss << "        float3 t_stone = " << mix_fn << "(float3(0.19f, 0.16f, 0.14f), float3(0.36f, 0.31f, 0.25f), smoothstep(0.20f, 0.80f, t_strata * 0.70f + t_n_micro * 0.30f));\n";
            ss << "        float3 t_land = " << mix_fn << "(t_grass, t_sand, t_sand_w);\n";
            ss << "        t_land = " << mix_fn << "(t_land, t_stone, t_slope_w);\n";
            ss << "        float3 t_vcol = pow(clamp(in_mat.vertex_color.rgb, 0.0f, 1.0f), float3(2.2f, 2.2f, 2.2f));\n";
            ss << "        float t_vcol_diff = abs(t_vcol.r - t_vcol.g) + abs(t_vcol.g - t_vcol.b);\n";
            ss << "        float t_has_vcol = smoothstep(0.02f, 0.12f, t_vcol_diff);\n";
            ss << "        float3 t_vcol_lit = t_vcol * (0.92f + t_tri_var * 0.16f);\n";
            ss << "        float3 t_final_land = " << mix_fn << "(t_land, t_vcol_lit, t_has_vcol * 0.78f);\n";
            ss << "        float3 t_authored = clamp(out_mat.base_color, float3(0.02f, 0.02f, 0.02f), float3(1.5f, 1.5f, 1.5f));\n";
            ss << "        out_mat.base_color = " << mix_fn << "(t_final_land, t_final_land * " << mix_fn << "(float3(0.85f, 0.85f, 0.85f), t_authored * 2.0f, 0.25f), 0.22f);\n";
            ss << "        out_mat.roughness = saturate(" << mix_fn << "(" << mix_fn << "(0.78f, 0.76f, t_sand_w), 0.74f, t_slope_w) + (t_n_micro - 0.5f) * 0.06f);\n";
            ss << "        out_mat.metallic = 0.0f;\n";
            ss << "        out_mat.ambient_occlusion = saturate(out_mat.ambient_occlusion * " << mix_fn << "(0.84f, 1.0f, smoothstep(-10.0f, 90.0f, t_wp.z)));\n";
            ss << "    }\n";
        } else if (is_stylized_water) {
            ss << "    // Stylized ocean water: animated wave ripples, Fresnel turquoise-to-cerulean gradient, shoreline foam\n";
            ss << "    {\n";
            ss << "        float3 w_nrm = normalize(in_mat.world_normal);\n";
            ss << "        float3 w_v = normalize(in_mat.view_dir);\n";
            ss << "        float w_t = in_mat.time;\n";
            ss << "        float2 w_p = in_mat.world_pos.xy;\n";
            ss << "        float w_wave1 = sin(w_p.x * 0.018f + w_t * 1.9f + cos(w_p.y * 0.014f - w_t * 1.3f));\n";
            ss << "        float w_wave2 = cos(w_p.y * 0.024f - w_t * 2.2f + sin(w_p.x * 0.011f + w_t * 1.1f));\n";
            ss << "        float w_rip_n = VioNoise3D(float3(w_p.x * 0.0085f + w_t * 0.28f, w_p.y * 0.0085f - w_t * 0.21f, w_t * 0.15f));\n";
            ss << "        float w_ripple = (w_wave1 * 0.5f + w_wave2 * 0.5f) * 0.5f + (w_rip_n - 0.5f);\n";
            ss << "        float w_fres = pow(max(1.0f - saturate(dot(w_nrm, w_v)), 1e-4f), 3.2f);\n";
            ss << "        float w_sdf = VioDistanceToNearestSurface(in_mat.world_pos);\n";
            ss << "        float w_depth_t = smoothstep(20.0f, 680.0f, w_sdf);\n";
            ss << "        float3 w_shallow = float3(0.055f, 0.54f, 0.60f);\n";
            ss << "        float3 w_deep = float3(0.015f, 0.15f, 0.38f);\n";
            ss << "        float3 w_sky_tint = float3(0.38f, 0.80f, 0.94f);\n";
            ss << "        float3 w_col = " << mix_fn << "(w_shallow, w_deep, w_depth_t);\n";
            ss << "        w_col = " << mix_fn << "(w_col, w_sky_tint, saturate(w_fres * 0.62f + max(w_ripple, 0.0f) * 0.14f));\n";
            ss << "        float w_foam_ring = 1.0f - smoothstep(12.0f, 135.0f, w_sdf);\n";
            ss << "        float w_foam_wave = smoothstep(0.18f, 0.78f, sin(w_sdf * 0.085f - w_t * 2.6f) * 0.5f + 0.5f + (w_rip_n - 0.5f) * 0.65f);\n";
            ss << "        float w_shore_edge = 1.0f - smoothstep(4.0f, 38.0f, w_sdf);\n";
            ss << "        float w_foam = saturate(max(w_shore_edge, w_foam_ring * w_foam_wave * 0.92f));\n";
            ss << "        float3 w_foam_col = float3(0.92f, 0.97f, 0.99f);\n";
            ss << "        float3 w_authored = clamp(out_mat.base_color, float3(0.01f, 0.01f, 0.01f), float3(1.5f, 1.5f, 1.5f));\n";
            ss << "        w_col = " << mix_fn << "(w_col, w_authored, 0.16f);\n";
            ss << "        out_mat.base_color = " << mix_fn << "(w_col, w_foam_col, w_foam);\n";
            ss << "        out_mat.roughness = " << mix_fn << "(0.10f + abs(w_ripple) * 0.05f, 0.42f, w_foam);\n";
            ss << "        out_mat.metallic = 0.0f;\n";
            ss << "        out_mat.specular = " << mix_fn << "(0.88f, 0.35f, w_foam);\n";
            ss << "        out_mat.opacity = saturate(" << mix_fn << "(0.76f, 0.95f, w_depth_t) + w_foam * 0.24f);\n";
            ss << "        out_mat.normal_ts = normalize(float3(w_wave1 * 0.09f + (w_rip_n - 0.5f) * 0.12f, w_wave2 * 0.09f - (w_rip_n - 0.5f) * 0.10f, 1.0f));\n";
            ss << "        out_mat.emissive += w_foam_col * (w_foam * 0.10f) + w_shallow * (saturate(w_ripple) * 0.04f);\n";
            ss << "    }\n";
        } else if (is_stylized_foliage) {
            ss << "    // Stylized sunlit foliage & grass canopy variation\n";
            ss << "    {\n";
            ss << "        float3 f_wp = in_mat.world_pos;\n";
            ss << "        float f_n0 = VioNoise3D(f_wp * 0.0045f);\n";
            ss << "        float f_n1 = VioNoise3D(f_wp * 0.0160f + float3(5.3f, 9.7f, 2.1f));\n";
            ss << "        float f_tip = smoothstep(0.0f, 160.0f, max(f_wp.z - in_mat.object_pos.z, 0.0f));\n";
            ss << "        float3 f_col = " << mix_fn << "(float3(0.09f, 0.28f, 0.07f), float3(0.28f, 0.54f, 0.14f), saturate(f_n0 * 0.65f + f_tip * 0.45f));\n";
            ss << "        f_col *= (0.88f + f_n1 * 0.24f);\n";
            ss << "        out_mat.base_color = " << mix_fn << "(out_mat.base_color, f_col, 0.55f);\n";
            ss << "        out_mat.roughness = saturate(" << mix_fn << "(0.72f, 0.56f, f_tip));\n";
            ss << "        out_mat.subsurface_color = max(out_mat.subsurface_color, f_col * float3(1.15f, 1.25f, 0.45f));\n";
            ss << "    }\n";
        }
        ss << "    return out_mat;\n";
        ss << "}\n";

        if (has_wpo) {
            ss << "\n";
            if (target_ == EShaderTargetLang::MetalMSL) {
                ss << "inline float3 EvaluateWorldPositionOffset(FMaterialInput in_mat,\n";
                ss << "                                          FMaterialParams params,\n";
                ss << "                                          constant GpuMpcUniforms& mpc) {\n";
                ss << "    (void)params; (void)mpc;\n";
            } else if (target_ == EShaderTargetLang::VulkanGLSL || full_pbr_hlsl_) {
                ss << (target_ == EShaderTargetLang::VulkanGLSL ? "vec3" : "float3")
                   << " EvaluateWorldPositionOffset(FMaterialInput in_mat, FMaterialParams params) {\n";
            } else {
                ss << "float3 EvaluateWorldPositionOffset(FMaterialInput in_mat) {\n";
            }
            for (const auto& stmt : wpo_stmts) {
                ss << "    " << stmt << "\n";
            }
            ss << "    return " << CastExpr(out_wpo, EValueType::Float3) << ";\n";
            ss << "}\n";
        }

        res.ok = true;
        res.has_vertex_wpo = has_wpo;
        res.source = ss.str();
        res.hash = Fnv1a64(res.source);
        res.texture_slots = tex_slots_;
        return res;
    }

private:
    bool EvalNode(const Uuid7& id, CompiledValue& out_val) {
        auto done_it = evaluated_.find(id);
        if (done_it != evaluated_.end()) {
            out_val = done_it->second;
            return true;
        }
        auto node_it = node_map_.find(id);
        if (node_it == node_map_.end()) {
            error_ = "Material graph references missing node " + id.ToString();
            return false;
        }
        if (visiting_.count(id) > 0) {
            error_ = "Cycle detected in material expression graph at node " + id.ToString();
            return false;
        }

        visiting_.insert(id);
        const FMaterialExprNode& n = *node_it->second;

        // StaticSwitchParam selects a single branch at compile time without evaluating the inactive branch
        if (n.kind == EMaterialExprKind::StaticSwitchParam) {
            bool sw_val = n.static_switch_default;
            if (!n.param_name.empty() && !static_switch_overrides_.empty()) {
                std::string lk = n.param_name;
                for (char& c : lk) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (auto sw_it = static_switch_overrides_.find(lk); sw_it != static_switch_overrides_.end()) {
                    sw_val = sw_it->second;
                }
            }
            const Uuid7& chosen_id = sw_val ? n.input_a : n.input_b;
            const uint8_t chosen_ch = sw_val ? n.input_a_channel : n.input_b_channel;
            CompiledValue chosen{};
            if (!chosen_id.IsNil()) {
                if (!EvalNode(chosen_id, chosen)) return false;
                chosen = ApplyChannel(chosen, chosen_ch);
            } else {
                chosen = {FormatFloat(sw_val ? n.const_a : n.const_b), EValueType::Float1};
            }
            visiting_.erase(id);
            evaluated_[id] = chosen;
            out_val = chosen;
            return true;
        }

        CompiledValue a{}, b{}, c{}, d{}, e{};
        bool has_a = !n.input_a.IsNil();
        bool has_b = !n.input_b.IsNil();
        bool has_c = !n.input_c.IsNil();
        bool has_d = !n.input_d.IsNil();
        bool has_e = !n.input_e.IsNil();

        if (has_a && !EvalNode(n.input_a, a)) return false;
        if (has_b && !EvalNode(n.input_b, b)) return false;
        if (has_c && !EvalNode(n.input_c, c)) return false;
        if (has_d && !EvalNode(n.input_d, d)) return false;
        if (has_e && !EvalNode(n.input_e, e)) return false;

        visiting_.erase(id);

        if (has_a) a = ApplyChannel(a, n.input_a_channel);
        if (has_b) b = ApplyChannel(b, n.input_b_channel);
        if (has_c) c = ApplyChannel(c, n.input_c_channel);
        if (has_d) d = ApplyChannel(d, n.input_d_channel);
        if (has_e) e = ApplyChannel(e, n.input_e_channel);

        std::string cse_key;
        std::string expr;
        EValueType out_type = EValueType::Float1;

        const bool is_msl = (target_ == EShaderTargetLang::MetalMSL);
        const bool is_glsl = (target_ == EShaderTargetLang::VulkanGLSL);
        const bool uses_param_struct = is_msl || is_glsl || full_pbr_hlsl_;

        switch (n.kind) {
            case EMaterialExprKind::Constant: {
                out_type = EValueType::Float1;
                std::string f = FormatFloat(n.scalar_value);
                cse_key = "C1:" + f;
                expr = f;
                break;
            }
            case EMaterialExprKind::Constant3: {
                out_type = EValueType::Float3;
                std::string fx = FormatFloat(n.vec3_value[0]);
                std::string fy = FormatFloat(n.vec3_value[1]);
                std::string fz = FormatFloat(n.vec3_value[2]);
                cse_key = "C3:" + fx + "," + fy + "," + fz;
                expr = "float3(" + fx + ", " + fy + ", " + fz + ")";
                break;
            }
            case EMaterialExprKind::VertexColor: {
                out_type = EValueType::Float3;
                cse_key = "VC";
                expr = (is_msl || is_glsl) ? "pow(clamp(in_mat.vertex_color.rgb, 0.0f, 1.0f), float3(2.2f))"
                              : "in_mat.vertex_color.rgb";
                break;
            }
            case EMaterialExprKind::Time: {
                out_type = EValueType::Float1;
                cse_key = "TIME";
                expr = "in_mat.time";
                break;
            }
            case EMaterialExprKind::TexCoord: {
                out_type = EValueType::Float2;
                const bool has_tiling = (n.const_a != 0.0f && n.const_a != 1.0f) ||
                                        (n.const_b != 0.0f && n.const_b != 1.0f);
                if (has_tiling) {
                    float ut = (n.const_a != 0.0f) ? n.const_a : 1.0f;
                    float vt = (n.const_b != 0.0f) ? n.const_b : 1.0f;
                    std::string fu = FormatFloat(ut);
                    std::string fv = FormatFloat(vt);
                    cse_key = "UV:" + std::to_string(n.uv_index) + ":" + fu + ":" + fv;
                    expr = "(in_mat.uv * float2(" + fu + ", " + fv + "))";
                } else {
                    cse_key = "UV";
                    expr = "in_mat.uv";
                }
                break;
            }
            case EMaterialExprKind::ScalarParam: {
                out_type = EValueType::Float1;
                std::string ident = RegisterParam(n.param_name, EValueType::Float1, n.scalar_value, 0.f, 0.f);
                cse_key = "SP:" + ident;
                expr = uses_param_struct ? ("params." + ident) : ident;
                break;
            }
            case EMaterialExprKind::VectorParam: {
                out_type = EValueType::Float3;
                std::string ident = RegisterParam(n.param_name, EValueType::Float3,
                                                  n.vec3_value[0], n.vec3_value[1], n.vec3_value[2]);
                cse_key = "VP:" + ident;
                expr = uses_param_struct ? ("params." + ident + ".xyz") : (ident + ".xyz");
                break;
            }
            case EMaterialExprKind::TextureSample: {
                out_type = EValueType::Float4;
                const std::string& tparam = !n.texture_param_name.empty() ? n.texture_param_name : n.param_name;
                uint32_t tslot = RegisterTextureSlot(tparam, n.texture_path, n.texture_slot);
                std::string tname = TextureVarName(tslot);
                std::string uv_expr = has_a ? CastExpr(a, EValueType::Float2) : "in_mat.uv";
                cse_key = "TEX:" + std::to_string(tslot) + ":" + uv_expr + (vertex_stage_mode_ ? ":VS" : "");
                if (vertex_stage_mode_) {
                    expr = "float4(0.5f, 0.5f, 0.5f, 1.0f)";
                } else if (is_msl) {
                    if (n.is_linear_texture) {
                        expr = tname + ".sample(mat_sampler, " + uv_expr + ")";
                    } else {
                        expr = "VioSrgbToLinear4(" + tname + ".sample(mat_sampler, " + uv_expr + "))";
                    }
                } else if (is_glsl) {
                    std::string gl_tex = (tslot == 0u) ? "u_albedo_tex" : (tslot == 1u ? "u_normal_tex" : "u_mra_tex");
                    if (n.is_linear_texture) {
                        expr = "texture(" + gl_tex + ", " + uv_expr + ")";
                    } else {
                        expr = "VioSrgbToLinear4(texture(" + gl_tex + ", " + uv_expr + "))";
                    }
                } else if (full_pbr_hlsl_) {
                    std::string hlsl_tex = "albedo_tex";
                    if (tslot >= 1u && tslot <= 4u) {
                        hlsl_tex = "mat_tex_" + std::to_string(tslot);
                    }
                    if (n.is_linear_texture) {
                        expr = hlsl_tex + ".Sample(mat_sampler, " + uv_expr + ")";
                    } else {
                        expr = "VioSrgbToLinear4(" + hlsl_tex + ".Sample(mat_sampler, " + uv_expr + "))";
                    }
                } else {
                    expr = tname + ".Sample(mat_sampler, " + uv_expr + ")";
                }
                break;
            }
            case EMaterialExprKind::Panner: {
                out_type = EValueType::Float2;
                std::string uv_expr = has_a ? CastExpr(a, EValueType::Float2) : "in_mat.uv";
                std::string t_expr  = has_b ? CastExpr(b, EValueType::Float1) : "in_mat.time";
                std::string spd_expr = has_c
                    ? CastExpr(c, EValueType::Float2)
                    : ("float2(" + FormatFloat(n.vec3_value[0]) + ", " + FormatFloat(n.vec3_value[1]) + ")");
                cse_key = "PAN:" + uv_expr + ":" + t_expr + ":" + spd_expr;
                expr = "(" + uv_expr + " + " + spd_expr + " * " + t_expr + ")";
                break;
            }
            case EMaterialExprKind::Add: {
                if (!has_a && !has_b) {
                    error_ = "Add node requires at least one input";
                    return false;
                }
                if (!has_a) a = {FormatFloat(n.scalar_value), EValueType::Float1};
                if (!has_b) b = {FormatFloat(n.scalar_value), EValueType::Float1};
                out_type = PromoteType(a.type, b.type);
                std::string ea = CastExpr(a, out_type);
                std::string eb = CastExpr(b, out_type);
                std::string ka = ea, kb = eb;
                if (kb < ka) std::swap(ka, kb); // commutative CSE normalization
                cse_key = "ADD:" + std::to_string(static_cast<int>(out_type)) + ":" + ka + ":" + kb;
                expr = "(" + ea + " + " + eb + ")";
                break;
            }
            case EMaterialExprKind::Multiply: {
                if (!has_a && !has_b) {
                    error_ = "Multiply node requires at least one input";
                    return false;
                }
                if (!has_a) a = {FormatFloat(n.scalar_value), EValueType::Float1};
                if (!has_b) b = {FormatFloat(n.scalar_value), EValueType::Float1};
                out_type = PromoteType(a.type, b.type);
                std::string ea = CastExpr(a, out_type);
                std::string eb = CastExpr(b, out_type);
                std::string ka = ea, kb = eb;
                if (kb < ka) std::swap(ka, kb); // commutative CSE normalization
                cse_key = "MUL:" + std::to_string(static_cast<int>(out_type)) + ":" + ka + ":" + kb;
                expr = "(" + ea + " * " + eb + ")";
                break;
            }
            case EMaterialExprKind::Lerp: {
                if (!has_a && !has_b) {
                    error_ = "Lerp node requires input_a and input_b";
                    return false;
                }
                if (!has_a) a = {FormatFloat(n.const_a), EValueType::Float1};
                if (!has_b) b = {FormatFloat(n.const_b != 0.0f ? n.const_b : 1.0f), EValueType::Float1};
                out_type = PromoteType(a.type, b.type);
                std::string ea = CastExpr(a, out_type);
                std::string eb = CastExpr(b, out_type);
                std::string ec = has_c ? CastExpr(c, EValueType::Float1) : FormatFloat(n.scalar_value);
                cse_key = "LERP:" + std::to_string(static_cast<int>(out_type)) + ":" + ea + ":" + eb + ":" + ec;
                expr = std::string(is_msl ? "mix(" : "lerp(") + ea + ", " + eb + ", " + ec + ")";
                break;
            }
            case EMaterialExprKind::Fresnel: {
                out_type = EValueType::Float1;
                std::string exp_expr = has_a
                    ? CastExpr(a, EValueType::Float1)
                    : FormatFloat(n.scalar_value > 0.0f ? n.scalar_value : 5.0f);
                std::string base_expr = has_b ? CastExpr(b, EValueType::Float1) : "0.04f";
                cse_key = "FRES:" + exp_expr + ":" + base_expr;
                std::string ndotv = "saturate(dot(normalize(in_mat.world_normal), normalize(in_mat.view_dir)))";
                expr = "(" + base_expr + " + (1.0f - " + base_expr + ") * pow(max(1.0f - " + ndotv + ", 1e-5f), " + exp_expr + "))";
                break;
            }
            case EMaterialExprKind::Clamp: {
                if (!has_a) {
                    error_ = "Clamp node requires input_a";
                    return false;
                }
                out_type = (a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                std::string ex = CastExpr(a, out_type);
                float def_lo = (n.const_b > n.const_a) ? n.const_a : 0.0f;
                float def_hi = (n.const_b > n.const_a) ? n.const_b : 1.0f;
                std::string lo = has_b ? CastExpr(b, out_type) : CastExpr({FormatFloat(def_lo), EValueType::Float1}, out_type);
                std::string hi = has_c ? CastExpr(c, out_type) : CastExpr({FormatFloat(def_hi), EValueType::Float1}, out_type);
                cse_key = "CLAMP:" + std::to_string(static_cast<int>(out_type)) + ":" + ex + ":" + lo + ":" + hi;
                expr = "clamp(" + ex + ", " + lo + ", " + hi + ")";
                break;
            }
            case EMaterialExprKind::Power: {
                if (!has_a) {
                    error_ = "Power node requires input_a";
                    return false;
                }
                out_type = (a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                std::string ex = CastExpr(a, out_type);
                std::string ep = has_b ? CastExpr(b, out_type) : CastExpr({FormatFloat(n.scalar_value), EValueType::Float1}, out_type);
                std::string eps = CastExpr({"1e-5f", EValueType::Float1}, out_type);
                cse_key = "POW:" + std::to_string(static_cast<int>(out_type)) + ":" + ex + ":" + ep;
                expr = "pow(max(" + ex + ", " + eps + "), " + ep + ")";
                break;
            }
            case EMaterialExprKind::Subtract: {
                if (!has_a && !has_b) { error_ = "Subtract node requires at least one input"; return false; }
                if (!has_a) a = {FormatFloat(n.scalar_value), EValueType::Float1};
                if (!has_b) b = {FormatFloat(n.scalar_value), EValueType::Float1};
                out_type = PromoteType(a.type, b.type);
                std::string ea = CastExpr(a, out_type);
                std::string eb = CastExpr(b, out_type);
                cse_key = "SUB:" + std::to_string(static_cast<int>(out_type)) + ":" + ea + ":" + eb;
                expr = "(" + ea + " - " + eb + ")";
                break;
            }
            case EMaterialExprKind::Divide: {
                if (!has_a && !has_b) { error_ = "Divide node requires at least one input"; return false; }
                if (!has_a) a = {FormatFloat(n.scalar_value), EValueType::Float1};
                if (!has_b) b = {FormatFloat(n.scalar_value), EValueType::Float1};
                out_type = PromoteType(a.type, b.type);
                std::string ea = CastExpr(a, out_type);
                std::string eb = CastExpr(b, out_type);
                std::string eps = CastExpr({"1e-5f", EValueType::Float1}, out_type);
                cse_key = "DIV:" + std::to_string(static_cast<int>(out_type)) + ":" + ea + ":" + eb;
                expr = "(" + ea + " / max(abs(" + eb + "), " + eps + "))";
                break;
            }
            case EMaterialExprKind::OneMinus: {
                if (!has_a) { error_ = "OneMinus node requires input_a"; return false; }
                out_type = (a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                std::string ea = CastExpr(a, out_type);
                std::string one = CastExpr({"1.0f", EValueType::Float1}, out_type);
                cse_key = "1M:" + ea;
                expr = "(" + one + " - " + ea + ")";
                break;
            }
            case EMaterialExprKind::Saturate: {
                if (!has_a) { error_ = "Saturate node requires input_a"; return false; }
                out_type = (a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                std::string ea = CastExpr(a, out_type);
                cse_key = "SAT:" + ea;
                expr = "saturate(" + ea + ")";
                break;
            }
            case EMaterialExprKind::Sin: {
                if (!has_a) { error_ = "Sin node requires input_a"; return false; }
                out_type = (a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                std::string ea = CastExpr(a, out_type);
                cse_key = "SIN:" + ea;
                expr = "sin(" + ea + ")";
                break;
            }
            case EMaterialExprKind::Cos: {
                if (!has_a) { error_ = "Cos node requires input_a"; return false; }
                out_type = (a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                std::string ea = CastExpr(a, out_type);
                cse_key = "COS:" + ea;
                expr = "cos(" + ea + ")";
                break;
            }
            case EMaterialExprKind::Dot: {
                if (!has_a || !has_b) { error_ = "Dot node requires input_a and input_b"; return false; }
                EValueType dt = PromoteType(a.type, b.type);
                out_type = EValueType::Float1;
                std::string ea = CastExpr(a, dt);
                std::string eb = CastExpr(b, dt);
                cse_key = "DOT:" + ea + ":" + eb;
                expr = "dot(" + ea + ", " + eb + ")";
                break;
            }
            case EMaterialExprKind::Normalize: {
                if (!has_a) { error_ = "Normalize node requires input_a"; return false; }
                out_type = (a.type == EValueType::Float1 || a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                std::string ea = CastExpr(a, out_type);
                cse_key = "NORM:" + ea;
                expr = "normalize(" + ea + ")";
                break;
            }
            case EMaterialExprKind::WorldPosition: {
                out_type = EValueType::Float3;
                cse_key = "WPOS";
                expr = "in_mat.world_pos";
                break;
            }
            case EMaterialExprKind::ComponentMask: {
                if (!has_a) { error_ = "ComponentMask node requires input_a"; return false; }
                if (n.mask_bits == 8u) {
                    out_type = EValueType::Float1;
                    if (a.type == EValueType::Float4) {
                        cse_key = "MASK:" + a.var + ":w";
                        expr = a.var + ".w";
                    } else {
                        cse_key = "MASK_ONE";
                        expr = "1.0f";
                    }
                    break;
                }
                std::string swz;
                if (n.mask_bits & 1u) swz.push_back('x');
                if (n.mask_bits & 2u) swz.push_back('y');
                if (n.mask_bits & 4u) swz.push_back('z');
                if (swz.empty()) swz = "x";
                out_type = (swz.size() == 1) ? EValueType::Float1 : (swz.size() == 2 ? EValueType::Float2 : EValueType::Float3);
                std::string src3 = CastExpr(a, EValueType::Float3);
                cse_key = "MASK:" + src3 + ":" + swz;
                expr = src3 + "." + swz;
                break;
            }
            case EMaterialExprKind::WorldTriplanarGrid: {
                if (vertex_stage_mode_) {
                    out_type = EValueType::Float3;
                    cse_key = "WORLD_TRIPLANAR_GRID_VS";
                    expr = "float3(0.35f, 0.35f, 0.35f)";
                    break;
                }
                std::string p_surf = RegisterParam("SurfaceColor", EValueType::Float3, 0.35f, 0.35f, 0.35f);
                std::string p_top  = RegisterParam("TopSurfaceColor", EValueType::Float3, 0.10f, 0.18f, 0.28f);
                std::string p_grid = RegisterParam("GridColor", EValueType::Float3, 0.16f, 0.16f, 0.16f);
                std::string p_sub  = RegisterParam("SubGridColor", EValueType::Float3, 0.24f, 0.24f, 0.24f);
                std::string p_tgrd = RegisterParam("TopGridColor", EValueType::Float3, 0.02f, 0.02f, 0.02f);
                std::string p_tsub = RegisterParam("TopSubGridGridColor", EValueType::Float3, 0.04f, 0.04f, 0.04f);
                std::string p_gsz  = RegisterParam("Grid Size", EValueType::Float1, 100.0f, 0.0f, 0.0f);
                std::string p_subn = RegisterParam("Sub Grid Number", EValueType::Float1, 5.0f, 0.0f, 0.0f);

                std::string pref = uses_param_struct ? "params." : "";
                std::string lerp_fn = (is_msl || is_glsl) ? "mix" : "lerp";
                std::string frac_fn = (is_msl || is_glsl) ? "fract" : "frac";
                std::string samp_xy = is_msl ? "albedo_tex.sample(mat_sampler, g_uv_xy * 0.5f).g"
                                             : (is_glsl ? "texture(u_albedo_tex, g_uv_xy * 0.5f).g"
                                                        : "albedo_tex.Sample(mat_sampler, g_uv_xy * 0.5f).g");

                auto cse_it = cse_table_.find("WORLD_TRIPLANAR_GRID");
                if (cse_it != cse_table_.end()) {
                    out_val = cse_it->second;
                    evaluated_[id] = out_val;
                    return true;
                }

                std::string var_name = "v" + std::to_string(next_var_++);
                stmts_.push_back("float g_tile = max(" + pref + p_gsz + ", 10.0f);");
                stmts_.push_back("float g_sub_n = clamp(" + pref + p_subn + ", 1.0f, 16.0f);");
                stmts_.push_back("float3 g_an = abs(normalize(in_mat.world_normal));");
                stmts_.push_back("float3 g_w = pow(g_an, float3(6.0f));");
                stmts_.push_back("g_w /= max(g_w.x + g_w.y + g_w.z, 1e-4f);");
                stmts_.push_back("float2 g_uv_xy = in_mat.world_pos.xy / g_tile;");
                stmts_.push_back("float2 g_uv_xz = in_mat.world_pos.xz / g_tile;");
                stmts_.push_back("float2 g_uv_yz = in_mat.world_pos.yz / g_tile;");
                // Analytical anti-aliased fwidth triplanar major (100cm) and subgrid (20cm) lines
                stmts_.push_back("float2 g_m_xy = abs(" + frac_fn + "(g_uv_xy - 0.5f) - 0.5f) / max(fwidth(g_uv_xy), float2(1e-4f));");
                stmts_.push_back("float2 g_m_xz = abs(" + frac_fn + "(g_uv_xz - 0.5f) - 0.5f) / max(fwidth(g_uv_xz), float2(1e-4f));");
                stmts_.push_back("float2 g_m_yz = abs(" + frac_fn + "(g_uv_yz - 0.5f) - 0.5f) / max(fwidth(g_uv_yz), float2(1e-4f));");
                stmts_.push_back("float g_line_xy = 1.0f - clamp(min(g_m_xy.x, g_m_xy.y) * 0.72f, 0.0f, 1.0f);");
                stmts_.push_back("float g_line_xz = 1.0f - clamp(min(g_m_xz.x, g_m_xz.y) * 0.72f, 0.0f, 1.0f);");
                stmts_.push_back("float g_line_yz = 1.0f - clamp(min(g_m_yz.x, g_m_yz.y) * 0.72f, 0.0f, 1.0f);");
                stmts_.push_back("float g_maj = g_line_yz * g_w.x + g_line_xz * g_w.y + g_line_xy * g_w.z;");
                stmts_.push_back("float2 g_s_xy = abs(" + frac_fn + "(g_uv_xy * g_sub_n - 0.5f) - 0.5f) / max(fwidth(g_uv_xy * g_sub_n), float2(1e-4f));");
                stmts_.push_back("float2 g_s_xz = abs(" + frac_fn + "(g_uv_xz * g_sub_n - 0.5f) - 0.5f) / max(fwidth(g_uv_xz * g_sub_n), float2(1e-4f));");
                stmts_.push_back("float2 g_s_yz = abs(" + frac_fn + "(g_uv_yz * g_sub_n - 0.5f) - 0.5f) / max(fwidth(g_uv_yz * g_sub_n), float2(1e-4f));");
                stmts_.push_back("float g_sl_xy = 1.0f - clamp(min(g_s_xy.x, g_s_xy.y) * 0.95f, 0.0f, 1.0f);");
                stmts_.push_back("float g_sl_xz = 1.0f - clamp(min(g_s_xz.x, g_s_xz.y) * 0.95f, 0.0f, 1.0f);");
                stmts_.push_back("float g_sl_yz = 1.0f - clamp(min(g_s_yz.x, g_s_yz.y) * 0.95f, 0.0f, 1.0f);");
                stmts_.push_back("float g_sub = g_sl_yz * g_w.x + g_sl_xz * g_w.y + g_sl_xy * g_w.z;");
                stmts_.push_back("float g_micro = (" + samp_xy + " - 0.5f) * 0.02f;");
                stmts_.push_back("float g_top = smoothstep(0.65f, 0.78f, g_an.z);");
                stmts_.push_back("float3 g_surf = " + lerp_fn + "(" + pref + p_surf + ".xyz, " + pref + p_top + ".xyz, g_top) * (1.0f + g_micro);");
                stmts_.push_back("float3 g_subc = " + lerp_fn + "(" + pref + p_sub + ".xyz, " + pref + p_tsub + ".xyz, g_top);");
                stmts_.push_back("float3 g_majc = " + lerp_fn + "(" + pref + p_grid + ".xyz, " + pref + p_tgrd + ".xyz, g_top);");
                stmts_.push_back("float3 g_col = " + lerp_fn + "(g_surf, g_subc, saturate(g_sub) * 0.22f);");
                stmts_.push_back("float3 " + var_name + " = " + lerp_fn + "(g_col, g_majc, saturate(g_maj) * 0.78f);");

                CompiledValue cv{var_name, EValueType::Float3};
                cse_table_["WORLD_TRIPLANAR_GRID"] = cv;
                evaluated_[id] = cv;
                out_val = cv;
                return true;
            }
            case EMaterialExprKind::AppendVector: {
                if (!has_a && !has_b) { error_ = "AppendVector requires at least one input"; return false; }
                if (!has_a) a = {"0.0f", EValueType::Float1};
                if (!has_b) b = {"0.0f", EValueType::Float1};
                if (a.type == EValueType::Float1 && b.type == EValueType::Float1) {
                    out_type = EValueType::Float2;
                    expr = "float2(" + a.var + ", " + b.var + ")";
                } else if (a.type == EValueType::Float2 && b.type == EValueType::Float1) {
                    out_type = EValueType::Float3;
                    expr = "float3(" + a.var + ", " + b.var + ")";
                } else if (a.type == EValueType::Float1 && b.type == EValueType::Float2) {
                    out_type = EValueType::Float3;
                    expr = "float3(" + a.var + ", " + b.var + ")";
                } else {
                    out_type = EValueType::Float3;
                    expr = "float3(" + CastExpr(a, EValueType::Float2) + ", " + CastExpr(b, EValueType::Float1) + ")";
                }
                cse_key = "APP:" + expr;
                break;
            }
            case EMaterialExprKind::CustomCode: {
                switch (n.custom_output_type) {
                    case 1:  out_type = EValueType::Float1; break;
                    case 2:  out_type = EValueType::Float2; break;
                    case 4:  out_type = EValueType::Float4; break;
                    default: out_type = EValueType::Float3; break;
                }
                std::string fn_name = "CustomNode_" + std::to_string(custom_helpers_.size());
                std::string body = n.custom_code.empty()
                    ? (out_type == EValueType::Float1 ? "return A.x;" :
                       out_type == EValueType::Float2 ? "return A.xy;" :
                       out_type == EValueType::Float4 ? "return float4(A, 1.0f);" : "return A;")
                    : (is_msl ? TranslateHlslCustomCodeToMsl(n.custom_code) : n.custom_code);

                std::ostringstream sig_ss;
                std::ostringstream call_ss;
                sig_ss << "float3 A, float3 B, float3 C, float2 UV, float Time";
                std::string ea = has_a ? CastExpr(a, EValueType::Float3) : "float3(0.0f, 0.0f, 0.0f)";
                std::string eb = has_b ? CastExpr(b, EValueType::Float3) : "float3(0.0f, 0.0f, 0.0f)";
                std::string ec = has_c ? CastExpr(c, EValueType::Float3) : "float3(0.0f, 0.0f, 0.0f)";
                call_ss << ea << ", " << eb << ", " << ec << ", in_mat.uv, in_mat.time";

                std::unordered_set<std::string> used_names = {"A", "B", "C", "UV", "Time"};
                std::vector<std::string> scalar_params;
                for (const auto& ci : n.custom_inputs) {
                    std::string pname = SanitizeCustomParamName(ci.name);
                    if (pname.empty() || !used_names.insert(pname).second) continue;
                    CompiledValue cv;
                    if (!ci.source_id.IsNil() && EvalNode(ci.source_id, cv)) {
                        cv = ApplyChannel(cv, ci.channel);
                    } else if (pname == "Coord" || pname == "UV" || pname == "Point") {
                        cv = {"in_mat.uv", EValueType::Float2};
                    } else if (pname == "Clock" || pname == "Seconds") {
                        cv = {"in_mat.time", EValueType::Float1};
                    } else {
                        cv = {"float3(0.0f, 0.0f, 0.0f)", EValueType::Float3};
                    }
                    if (is_msl && cv.type == EValueType::Float1) {
                        scalar_params.push_back(pname);
                    }
                    sig_ss << ", " << TypeName(cv.type) << " " << pname;
                    call_ss << ", " << cv.var;
                }
                if (is_msl) {
                    for (const std::string& sp : scalar_params) {
                        body = RewriteScalarSwizzlesForMsl(body, sp);
                    }
                }

                std::ostringstream hss;
                hss << (is_msl ? "static inline " : "") << TypeName(out_type) << " " << fn_name
                    << "(" << sig_ss.str() << ") {\n";
                if (body.find("return") == std::string::npos && body.find(';') == std::string::npos) {
                    hss << "    return " << TypeName(out_type) << "(" << body << ");\n";
                } else {
                    hss << "    " << body << "\n";
                }
                hss << "}\n";
                custom_helpers_.push_back(hss.str());
                expr = fn_name + "(" + call_ss.str() + ")";
                cse_key = "CUSTOM:" + fn_name + ":" + call_ss.str();
                break;
            }
            case EMaterialExprKind::CollectionParameter: {
                std::array<float, 4> vec_v = {n.vec3_value[0], n.vec3_value[1], n.vec3_value[2], 1.0f};
                float sca_v = n.scalar_value;
                bool is_vec = false;
                Uuid7 cid = n.collection_id;
                if (cid.IsNil() && !n.collection_path.empty()) {
                    cid = MaterialParameterCollectionRegistry::Get().FindByPath(n.collection_path);
                }
                if (cid.IsValid()) {
                    if (MaterialParameterCollectionRegistry::Get().GetVectorParameter(cid, n.param_name, vec_v)) {
                        is_vec = true;
                    } else if (MaterialParameterCollectionRegistry::Get().GetScalarParameter(cid, n.param_name, sca_v)) {
                        is_vec = false;
                    }
                }
                std::string ident = is_vec
                    ? RegisterParam("mpc_" + n.param_name, EValueType::Float3, vec_v[0], vec_v[1], vec_v[2])
                    : RegisterParam("mpc_" + n.param_name, EValueType::Float1, sca_v, 0.f, 0.f);
                std::array<float, 4> def4 = is_vec ? vec_v : std::array<float, 4>{sca_v, sca_v, sca_v, 1.0f};
                int live_slot = cid.IsValid()
                    ? MaterialParameterCollectionRegistry::Get().GetOrAssignSlot(cid, n.param_name, is_vec, def4)
                    : -1;
                if (live_slot >= 0 && !is_glsl) {
                    const std::string slot_ref = is_msl
                        ? ("mpc.slots[" + std::to_string(live_slot) + "]")
                        : ("mpc_slots[" + std::to_string(live_slot) + "]");
                    if (is_vec) {
                        out_type = EValueType::Float3;
                        expr = slot_ref + ".xyz";
                    } else {
                        out_type = EValueType::Float1;
                        expr = slot_ref + ".x";
                    }
                    cse_key = "MPC_SLOT:" + std::to_string(live_slot) + ":" + (is_vec ? "V" : "S");
                } else if (is_vec) {
                    out_type = EValueType::Float3;
                    cse_key = "MPCV:" + ident;
                    expr = uses_param_struct ? ("params." + ident + ".xyz") : (ident + ".xyz");
                } else {
                    out_type = EValueType::Float1;
                    cse_key = "MPCS:" + ident;
                    expr = uses_param_struct ? ("params." + ident) : ident;
                }
                break;
            }
            case EMaterialExprKind::ParallaxOcclusion: {
                out_type = EValueType::Float2;
                std::string uv_expr = has_a ? CastExpr(a, EValueType::Float2) : "in_mat.uv";
                if (vertex_stage_mode_) {
                    cse_key = "POM_VS:" + uv_expr;
                    expr = uv_expr;
                    break;
                }
                std::string hr_expr = has_b ? CastExpr(b, EValueType::Float1) : FormatFloat(std::clamp(n.pom_height_ratio, 0.001f, 0.25f));
                int steps = std::clamp(n.pom_steps, 4, 24);
                std::string var_name = "v" + std::to_string(next_var_++);
                std::string samp_call = is_msl ? "albedo_tex.sample(mat_sampler, pom_uv).r"
                                               : (is_glsl ? "texture(u_albedo_tex, pom_uv).r"
                                                          : "albedo_tex.Sample(mat_sampler, pom_uv).r");
                stmts_.push_back("float2 pom_uv = " + uv_expr + ";");
                stmts_.push_back("float pom_hr = " + hr_expr + ";");
                stmts_.push_back("float3 pom_n = normalize(in_mat.world_normal);");
                stmts_.push_back("float3 pom_v = normalize(in_mat.view_dir);");
                stmts_.push_back("float2 pom_dir = (pom_v.xy / max(abs(dot(pom_n, pom_v)) + 0.25f, 0.25f)) * pom_hr;");
                stmts_.push_back("float pom_step = 1.0f / " + FormatFloat(static_cast<float>(steps)) + ";");
                stmts_.push_back("float2 pom_duv = pom_dir * pom_step;");
                stmts_.push_back("float pom_layer = 0.0f;");
                stmts_.push_back("float pom_h = " + samp_call + ";");
                stmts_.push_back("for (int pom_i = 0; pom_i < " + std::to_string(steps) + "; ++pom_i) { if (pom_layer < pom_h) { pom_uv -= pom_duv; pom_h = " + samp_call + "; pom_layer += pom_step; } }");
                stmts_.push_back("float2 " + var_name + " = pom_uv;");
                CompiledValue cv{var_name, EValueType::Float2};
                evaluated_[id] = cv;
                out_val = cv;
                return true;
            }
            case EMaterialExprKind::Abs: {
                if (!has_a) a = {FormatFloat(n.const_a != 0.0f ? n.const_a : n.scalar_value), EValueType::Float1};
                out_type = (a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                std::string ea = CastExpr(a, out_type);
                cse_key = "ABS:" + ea;
                expr = "abs(" + ea + ")";
                break;
            }
            case EMaterialExprKind::Floor: {
                if (!has_a) a = {FormatFloat(n.const_a != 0.0f ? n.const_a : n.scalar_value), EValueType::Float1};
                out_type = (a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                std::string ea = CastExpr(a, out_type);
                cse_key = "FLOOR:" + ea;
                expr = "floor(" + ea + ")";
                break;
            }
            case EMaterialExprKind::Frac: {
                if (!has_a) a = {FormatFloat(n.const_a != 0.0f ? n.const_a : n.scalar_value), EValueType::Float1};
                out_type = (a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                std::string ea = CastExpr(a, out_type);
                cse_key = "FRAC:" + ea;
                expr = std::string(is_msl ? "fract(" : "frac(") + ea + ")";
                break;
            }
            case EMaterialExprKind::Ceil: {
                if (!has_a) a = {FormatFloat(n.const_a != 0.0f ? n.const_a : n.scalar_value), EValueType::Float1};
                out_type = (a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                std::string ea = CastExpr(a, out_type);
                cse_key = "CEIL:" + ea;
                expr = "ceil(" + ea + ")";
                break;
            }
            case EMaterialExprKind::Min: {
                if (!has_a) a = {FormatFloat(n.const_a), EValueType::Float1};
                if (!has_b) b = {FormatFloat(n.const_b != 0.0f ? n.const_b : n.scalar_value), EValueType::Float1};
                out_type = PromoteType(a.type, b.type);
                std::string ea = CastExpr(a, out_type);
                std::string eb = CastExpr(b, out_type);
                std::string ka = ea, kb = eb;
                if (kb < ka) std::swap(ka, kb);
                cse_key = "MIN:" + std::to_string(static_cast<int>(out_type)) + ":" + ka + ":" + kb;
                expr = "min(" + ea + ", " + eb + ")";
                break;
            }
            case EMaterialExprKind::Max: {
                if (!has_a) a = {FormatFloat(n.const_a), EValueType::Float1};
                if (!has_b) b = {FormatFloat(n.const_b != 0.0f ? n.const_b : n.scalar_value), EValueType::Float1};
                out_type = PromoteType(a.type, b.type);
                std::string ea = CastExpr(a, out_type);
                std::string eb = CastExpr(b, out_type);
                std::string ka = ea, kb = eb;
                if (kb < ka) std::swap(ka, kb);
                cse_key = "MAX:" + std::to_string(static_cast<int>(out_type)) + ":" + ka + ":" + kb;
                expr = "max(" + ea + ", " + eb + ")";
                break;
            }
            case EMaterialExprKind::If: {
                std::string ea = has_a ? CastExpr(a, EValueType::Float1) : FormatFloat(n.const_a);
                std::string eb = has_b ? CastExpr(b, EValueType::Float1) : FormatFloat(n.const_b);
                float thresh_v = (n.scalar_value > 0.0f) ? n.scalar_value : 1e-5f;
                std::string thresh = FormatFloat(thresh_v);
                if (!has_c) c = {"1.0f", EValueType::Float1};
                if (!has_e) e = {"0.0f", EValueType::Float1};
                if (!has_d) d = c;
                out_type = PromoteType(PromoteType(c.type, d.type), e.type);
                std::string ec = CastExpr(c, out_type);
                std::string ed = CastExpr(d, out_type);
                std::string ee = CastExpr(e, out_type);
                cse_key = "IF:" + ea + ":" + eb + ":" + thresh + ":" + ec + ":" + ed + ":" + ee;
                expr = "((abs(" + ea + " - " + eb + ") <= " + thresh + ") ? " + ed +
                       " : ((" + ea + " > " + eb + ") ? " + ec + " : " + ee + "))";
                break;
            }
            case EMaterialExprKind::Desaturation: {
                out_type = EValueType::Float3;
                std::string ec = has_a ? CastExpr(a, EValueType::Float3) : "float3(0.5f, 0.5f, 0.5f)";
                std::string ef = has_b ? CastExpr(b, EValueType::Float1) : FormatFloat(n.scalar_value);
                std::string var_name = "v" + std::to_string(next_var_++);
                std::string lum_name = "lum_" + var_name;
                stmts_.push_back("float " + lum_name + " = dot(" + ec + ", float3(0.299f, 0.587f, 0.114f));");
                stmts_.push_back("float3 " + var_name + " = " + std::string(is_msl ? "mix(" : "lerp(") +
                                 ec + ", float3(" + lum_name + ", " + lum_name + ", " + lum_name + "), saturate(" + ef + "));");
                CompiledValue cv{var_name, EValueType::Float3};
                evaluated_[id] = cv;
                out_val = cv;
                return true;
            }
            case EMaterialExprKind::Rotator: {
                out_type = EValueType::Float2;
                std::string uv_expr = has_a ? CastExpr(a, EValueType::Float2) : "in_mat.uv";
                std::string t_expr = has_b ? CastExpr(b, EValueType::Float1) : "in_mat.time";
                float cx = (n.const_a != 0.0f || n.const_b != 0.0f) ? n.const_a : 0.5f;
                float cy = (n.const_a != 0.0f || n.const_b != 0.0f) ? n.const_b : 0.5f;
                float spd = (n.scalar_value != 0.0f) ? n.scalar_value : 0.25f;
                std::string var_name = "v" + std::to_string(next_var_++);
                std::string fcx = FormatFloat(cx), fcy = FormatFloat(cy), fspd = FormatFloat(spd);
                stmts_.push_back("float2 rot_d_" + var_name + " = " + uv_expr + " - float2(" + fcx + ", " + fcy + ");");
                stmts_.push_back("float rot_a_" + var_name + " = " + t_expr + " * " + fspd + ";");
                stmts_.push_back("float rot_c_" + var_name + " = cos(rot_a_" + var_name + ");");
                stmts_.push_back("float rot_s_" + var_name + " = sin(rot_a_" + var_name + ");");
                stmts_.push_back("float2 " + var_name + " = float2(rot_d_" + var_name + ".x * rot_c_" + var_name +
                                 " - rot_d_" + var_name + ".y * rot_s_" + var_name + ", rot_d_" + var_name +
                                 ".x * rot_s_" + var_name + " + rot_d_" + var_name + ".y * rot_c_" + var_name +
                                 ") + float2(" + fcx + ", " + fcy + ");");
                CompiledValue cv{var_name, EValueType::Float2};
                evaluated_[id] = cv;
                out_val = cv;
                return true;
            }
            case EMaterialExprKind::BumpOffset: {
                out_type = EValueType::Float2;
                std::string uv_expr = has_a ? CastExpr(a, EValueType::Float2) : "in_mat.uv";
                std::string h_expr = has_b ? CastExpr(b, EValueType::Float1) : "0.5f";
                float hr_def = (n.scalar_value != 0.0f) ? n.scalar_value : 0.05f;
                std::string hr_expr = has_c ? CastExpr(c, EValueType::Float1) : FormatFloat(hr_def);
                float ref_p = (n.const_a != 0.0f) ? n.const_a : 0.5f;
                cse_key = "BUMP:" + uv_expr + ":" + h_expr + ":" + hr_expr + ":" + FormatFloat(ref_p);
                expr = "(" + uv_expr + " + normalize(in_mat.view_dir).xy * ((" + h_expr + " - " + FormatFloat(ref_p) + ") * " + hr_expr + "))";
                break;
            }
            case EMaterialExprKind::DepthFade: {
                out_type = EValueType::Float1;
                std::string op_expr = has_a ? CastExpr(a, EValueType::Float1) : FormatFloat(n.const_a != 0.0f ? n.const_a : 1.0f);
                float fd_def = (n.scalar_value > 0.0f) ? n.scalar_value : 100.0f;
                std::string fd_expr = has_b ? CastExpr(b, EValueType::Float1) : FormatFloat(fd_def);
                cse_key = "DFADE:" + op_expr + ":" + fd_expr;
                // Exponential water/shoreline depth absorption + foam fade (MSL, GLSL, HLSL portable)
                expr = "(saturate(1.0f - exp(-length(in_mat.camera_pos - in_mat.world_pos) / max(" + fd_expr + ", 1e-3f))) * " + op_expr + ")";
                break;
            }
            case EMaterialExprKind::ObjectPosition: {
                out_type = EValueType::Float3;
                cse_key = "OBJPOS";
                expr = "in_mat.object_pos";
                break;
            }
            case EMaterialExprKind::CameraPosition: {
                out_type = EValueType::Float3;
                cse_key = "CAMPOS";
                expr = "in_mat.camera_pos";
                break;
            }
            case EMaterialExprKind::VertexNormalWS: {
                out_type = EValueType::Float3;
                cse_key = "VNWS";
                expr = "normalize(in_mat.world_normal)";
                break;
            }
            case EMaterialExprKind::PixelNormalWS: {
                out_type = EValueType::Float3;
                cse_key = "PNWS";
                expr = "normalize(in_mat.world_normal)";
                break;
            }
            case EMaterialExprKind::StaticSwitchParam: {
                // Handled prior to eager input evaluation above
                out_type = EValueType::Float1;
                cse_key = "SSW:0";
                expr = "0.0f";
                break;
            }
            case EMaterialExprKind::WorldAlignedTexture: {
                out_type = EValueType::Float3;
                float sz_def = (n.scalar_value > 0.0f) ? n.scalar_value : 64.0f;
                std::string sz_expr = has_a ? CastExpr(a, EValueType::Float1) : FormatFloat(sz_def);
                std::string wp_expr = has_b ? CastExpr(b, EValueType::Float3) : "in_mat.world_pos";
                std::string wn_expr = has_c ? CastExpr(c, EValueType::Float3) : "in_mat.world_normal";
                std::string var_name = "v" + std::to_string(next_var_++);
                if (vertex_stage_mode_) {
                    stmts_.push_back("float3 " + var_name + " = float3(0.5f, 0.5f, 0.5f);");
                } else {
                    std::string inv_sz = "wat_inv_" + var_name;
                    std::string w_var = "wat_w_" + var_name;
                    std::string p_var = "wat_p_" + var_name;
                    stmts_.push_back("float " + inv_sz + " = 1.0f / max(" + sz_expr + ", 1e-3f);");
                    stmts_.push_back("float3 " + p_var + " = " + wp_expr + " * " + inv_sz + ";");
                    stmts_.push_back("float3 " + w_var + " = pow(abs(normalize(" + wn_expr + ")), float3(4.0f, 4.0f, 4.0f));");
                    stmts_.push_back(w_var + " /= max(" + w_var + ".x + " + w_var + ".y + " + w_var + ".z, 1e-4f);");
                    std::string s_fn = is_msl ? "albedo_tex.sample(mat_sampler, "
                                              : (is_glsl ? "texture(u_albedo_tex, " : "albedo_tex.Sample(mat_sampler, ");
                    stmts_.push_back("float3 " + var_name + " = " +
                                     s_fn + p_var + ".yz).rgb * " + w_var + ".x + " +
                                     s_fn + p_var + ".xz).rgb * " + w_var + ".y + " +
                                     s_fn + p_var + ".xy).rgb * " + w_var + ".z;");
                }
                CompiledValue cv{var_name, EValueType::Float3};
                evaluated_[id] = cv;
                out_val = cv;
                return true;
            }
            case EMaterialExprKind::BlackBody: {
                out_type = EValueType::Float3;
                EnsureBlackBodyHelper();
                float t_def = (n.scalar_value > 0.0f) ? n.scalar_value : 3500.0f;
                std::string t_expr = has_a ? CastExpr(a, EValueType::Float1) : FormatFloat(t_def);
                cse_key = "BBODY:" + t_expr;
                expr = "VioBlackBody(" + t_expr + ")";
                break;
            }
            case EMaterialExprKind::Noise: {
                out_type = EValueType::Float1;
                EnsureNoiseHelper();
                std::string p_expr = has_a ? CastExpr(a, EValueType::Float3) : "in_mat.world_pos";
                float sc_def = (n.scalar_value != 0.0f) ? n.scalar_value : 0.05f;
                std::string sc_str = FormatFloat(sc_def);
                cse_key = "NOISE:" + p_expr + ":" + sc_str;
                expr = "VioNoise3D(" + p_expr + " * " + sc_str + ")";
                break;
            }
            case EMaterialExprKind::SphereMask: {
                out_type = EValueType::Float1;
                std::string pa = has_a ? CastExpr(a, EValueType::Float3) : "in_mat.world_pos";
                std::string pb = has_b
                    ? CastExpr(b, EValueType::Float3)
                    : ((n.vec3_value[0] != 0.0f || n.vec3_value[1] != 0.0f || n.vec3_value[2] != 0.0f)
                           ? ("float3(" + FormatFloat(n.vec3_value[0]) + ", " + FormatFloat(n.vec3_value[1]) + ", " + FormatFloat(n.vec3_value[2]) + ")")
                           : "in_mat.object_pos");
                float rad_def = (n.const_a > 0.0f) ? n.const_a : ((n.scalar_value > 0.0f) ? n.scalar_value : 256.0f);
                std::string rad_expr = has_c ? CastExpr(c, EValueType::Float1) : FormatFloat(rad_def);
                float hard_v = std::clamp(n.const_b, 0.0f, 0.999f);
                std::string fhard = FormatFloat(hard_v);
                std::string var_name = "v" + std::to_string(next_var_++);
                stmts_.push_back("float sm_d_" + var_name + " = distance(" + pa + ", " + pb + ");");
                stmts_.push_back("float sm_r_" + var_name + " = max(" + rad_expr + ", 1e-4f);");
                stmts_.push_back("float " + var_name + " = saturate(1.0f - (sm_d_" + var_name +
                                 " - sm_r_" + var_name + " * " + fhard + ") / max(sm_r_" + var_name +
                                 " * (1.0f - " + fhard + "), 1e-4f));");
                CompiledValue cv{var_name, EValueType::Float1};
                evaluated_[id] = cv;
                out_val = cv;
                return true;
            }
            case EMaterialExprKind::SmoothStep: {
                float lo_def = n.const_a;
                float hi_def = (n.const_b != n.const_a) ? n.const_b : (n.const_a + 1.0f);
                CompiledValue val_in{};
                std::string lo_expr, hi_expr;
                if (has_c) {
                    out_type = (c.type == EValueType::Float4) ? EValueType::Float3 : c.type;
                    val_in = c;
                    lo_expr = has_a ? CastExpr(a, out_type) : CastExpr({FormatFloat(lo_def), EValueType::Float1}, out_type);
                    hi_expr = has_b ? CastExpr(b, out_type) : CastExpr({FormatFloat(hi_def), EValueType::Float1}, out_type);
                } else if (has_a && !has_b) {
                    out_type = (a.type == EValueType::Float4) ? EValueType::Float3 : a.type;
                    val_in = a;
                    lo_expr = CastExpr({FormatFloat(lo_def), EValueType::Float1}, out_type);
                    hi_expr = CastExpr({FormatFloat(hi_def), EValueType::Float1}, out_type);
                } else {
                    out_type = EValueType::Float1;
                    val_in = {FormatFloat(n.scalar_value), EValueType::Float1};
                    lo_expr = has_a ? CastExpr(a, out_type) : FormatFloat(lo_def);
                    hi_expr = has_b ? CastExpr(b, out_type) : FormatFloat(hi_def);
                }
                std::string vx_expr = CastExpr(val_in, out_type);
                cse_key = "SSTEP:" + lo_expr + ":" + hi_expr + ":" + vx_expr;
                expr = "smoothstep(" + lo_expr + ", " + hi_expr + ", " + vx_expr + ")";
                break;
            }
            case EMaterialExprKind::Cross: {
                out_type = EValueType::Float3;
                std::string ea = has_a ? CastExpr(a, EValueType::Float3) : "float3(1.0f, 0.0f, 0.0f)";
                std::string eb = has_b ? CastExpr(b, EValueType::Float3) : "float3(0.0f, 1.0f, 0.0f)";
                cse_key = "CROSS:" + ea + ":" + eb;
                expr = "cross(" + ea + ", " + eb + ")";
                break;
            }
            case EMaterialExprKind::Distance: {
                if (!has_a) a = {"in_mat.world_pos", EValueType::Float3};
                if (!has_b) b = {"in_mat.object_pos", EValueType::Float3};
                EValueType dt = PromoteType(a.type, b.type);
                out_type = EValueType::Float1;
                std::string ea = CastExpr(a, dt);
                std::string eb = CastExpr(b, dt);
                cse_key = "DIST:" + ea + ":" + eb;
                expr = "distance(" + ea + ", " + eb + ")";
                break;
            }
            case EMaterialExprKind::Reflect: {
                out_type = EValueType::Float3;
                if (has_a && has_b) {
                    std::string ei = CastExpr(a, EValueType::Float3);
                    std::string en = "normalize(" + CastExpr(b, EValueType::Float3) + ")";
                    cse_key = "REFL2:" + ei + ":" + en;
                    expr = "reflect(" + ei + ", " + en + ")";
                } else if (has_a) {
                    std::string en = "normalize(" + CastExpr(a, EValueType::Float3) + ")";
                    cse_key = "REFL1:" + en;
                    expr = "reflect(-normalize(in_mat.view_dir), " + en + ")";
                } else {
                    cse_key = "REFL0";
                    expr = "reflect(-normalize(in_mat.view_dir), normalize(in_mat.world_normal))";
                }
                break;
            }
            case EMaterialExprKind::TransformVector: {
                out_type = EValueType::Float3;
                std::string es = has_a ? CastExpr(a, EValueType::Float3) : "float3(0.0f, 0.0f, 1.0f)";
                std::string var_name = "v" + std::to_string(next_var_++);
                stmts_.push_back("float3 tv_n_" + var_name + " = normalize(in_mat.world_normal);");
                stmts_.push_back("float3 tv_up_" + var_name + " = (abs(tv_n_" + var_name + ".z) < 0.99f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);");
                stmts_.push_back("float3 tv_t_" + var_name + " = normalize(cross(tv_up_" + var_name + ", tv_n_" + var_name + "));");
                stmts_.push_back("float3 tv_b_" + var_name + " = cross(tv_n_" + var_name + ", tv_t_" + var_name + ");");
                stmts_.push_back("float3 tv_s_" + var_name + " = " + es + ";");
                stmts_.push_back("float3 " + var_name + " = tv_t_" + var_name + " * tv_s_" + var_name + ".x + tv_b_" + var_name + " * tv_s_" + var_name + ".y + tv_n_" + var_name + " * tv_s_" + var_name + ".z;");
                CompiledValue cv{var_name, EValueType::Float3};
                evaluated_[id] = cv;
                out_val = cv;
                return true;
            }
            case EMaterialExprKind::Switch: {
                if (!has_a) a = {FormatFloat(n.const_a), EValueType::Float1};
                if (!has_b) b = {FormatFloat(n.const_b != 0.0f ? n.const_b : 1.0f), EValueType::Float1};
                out_type = PromoteType(a.type, b.type);
                std::string ea = CastExpr(a, out_type);
                std::string eb = CastExpr(b, out_type);
                std::string sel = has_c
                    ? ("(" + CastExpr(c, EValueType::Float1) + " > 0.5f)")
                    : ((n.static_switch_default || n.scalar_value > 0.5f) ? "true" : "false");
                cse_key = "SW:" + sel + ":" + ea + ":" + eb;
                expr = "(" + sel + " ? " + eb + " : " + ea + ")";
                break;
            }
            case EMaterialExprKind::LandscapeLayerBlend: {
                // Height-modulated contrast-sharpened 3-layer terrain splat blending
                out_type = EValueType::Float3;
                std::string ea = has_a ? CastExpr(a, EValueType::Float3) : "float3(0.32f, 0.36f, 0.24f)";
                std::string eb = has_b ? CastExpr(b, EValueType::Float3) : ea;
                std::string ec = has_c ? CastExpr(c, EValueType::Float3) : eb;
                cse_key = "LLB_HB:" + ea + ":" + eb + ":" + ec;
                auto cse_it = cse_table_.find(cse_key);
                if (cse_it != cse_table_.end()) {
                    out_val = cse_it->second;
                    evaluated_[id] = out_val;
                    return true;
                }
                std::string tag = std::to_string(next_var_++);
                std::string var_name = "v" + tag;
                stmts_.push_back("float3 llb_a_" + tag + " = " + ea + ";");
                stmts_.push_back("float3 llb_b_" + tag + " = " + eb + ";");
                stmts_.push_back("float3 llb_c_" + tag + " = " + ec + ";");
                stmts_.push_back("float llb_h0_" + tag + " = dot(llb_a_" + tag + ", float3(0.299f, 0.587f, 0.114f)) + saturate(in_mat.vertex_color.r);");
                stmts_.push_back("float llb_h1_" + tag + " = dot(llb_b_" + tag + ", float3(0.299f, 0.587f, 0.114f)) + saturate(in_mat.vertex_color.g);");
                stmts_.push_back("float llb_h2_" + tag + " = dot(llb_c_" + tag + ", float3(0.299f, 0.587f, 0.114f)) + saturate(in_mat.vertex_color.b);");
                stmts_.push_back("float llb_hm_" + tag + " = max(llb_h0_" + tag + ", max(llb_h1_" + tag + ", llb_h2_" + tag + ")) - 0.15f;");
                stmts_.push_back("float llb_w0_" + tag + " = max(llb_h0_" + tag + " - llb_hm_" + tag + ", 0.0f);");
                stmts_.push_back("float llb_w1_" + tag + " = max(llb_h1_" + tag + " - llb_hm_" + tag + ", 0.0f);");
                stmts_.push_back("float llb_w2_" + tag + " = max(llb_h2_" + tag + " - llb_hm_" + tag + ", 0.0f);");
                stmts_.push_back("float llb_ws_" + tag + " = max(llb_w0_" + tag + " + llb_w1_" + tag + " + llb_w2_" + tag + ", 1e-4f);");
                stmts_.push_back("float3 " + var_name + " = (llb_a_" + tag + " * llb_w0_" + tag + " + llb_b_" + tag + " * llb_w1_" + tag + " + llb_c_" + tag + " * llb_w2_" + tag + ") / llb_ws_" + tag + ";");
                CompiledValue cv{var_name, EValueType::Float3};
                cse_table_[cse_key] = cv;
                evaluated_[id] = cv;
                out_val = cv;
                return true;
            }
            case EMaterialExprKind::PerInstanceRandom: {
                out_type = EValueType::Float1;
                cse_key = "PIR";
                expr = "in_mat.per_instance_random";
                break;
            }
            case EMaterialExprKind::VertexInterpolator:
            case EMaterialExprKind::MaterialAttributesPass: {
                if (has_a) {
                    out_type = a.type;
                    expr = a.var;
                } else {
                    out_type = EValueType::Float3;
                    expr = "float3(0.5f, 0.5f, 0.5f)";
                }
                cse_key = "PASS:" + expr;
                break;
            }
            case EMaterialExprKind::RuntimeVirtualTextureSample: {
                out_type = EValueType::Float3;
                std::string uv_e = has_a
                    ? CastExpr(a, EValueType::Float2)
                    : "(in_mat.world_pos.xy * 0.0005f + float2(0.5f, 0.5f))";
                std::string fb_col = "float3(" +
                    FormatFloat(n.vec3_value[0] > 0.001f ? n.vec3_value[0] : 0.34f) + ", " +
                    FormatFloat(n.vec3_value[1] > 0.001f ? n.vec3_value[1] : 0.48f) + ", " +
                    FormatFloat(n.vec3_value[2] > 0.001f ? n.vec3_value[2] : 0.24f) + ")";
                if (!n.texture_path.empty() || !n.texture_param_name.empty()) {
                    uint32_t slot = RegisterTextureSlot(n.texture_param_name, n.texture_path, n.texture_slot);
                    std::string tvar = TextureVarName(slot);
                    if (is_msl) {
                        expr = "(rvt_u.dims_enabled.w != 0u ? SampleRvtVirtual(in_mat.world_pos.xy, rvt_u, rvt_page_table_tex, rvt_physical_atlas_tex, mat_sampler, " + tvar + ".sample(mat_sampler, " + uv_e + ").rgb) : " + tvar + ".sample(mat_sampler, " + uv_e + ").rgb)";
                    } else if (is_glsl) {
                        expr = "(u_rvt.dims_enabled.w != 0u ? SampleRvtVirtual(in_mat.world_pos.xy, texture(u_albedo_tex, " + uv_e + ").rgb) : texture(u_albedo_tex, " + uv_e + ").rgb)";
                    } else if (target_ == EShaderTargetLang::DirectX12HLSL) {
                        expr = (full_pbr_hlsl_ ? std::string("albedo_tex") : tvar) + ".Sample(mat_sampler, " + uv_e + ").rgb";
                    } else {
                        expr = "texture(" + tvar + ", " + uv_e + ").rgb";
                    }
                    cse_key = "RVT:" + std::to_string(slot) + ":" + uv_e;
                } else if (is_msl) {
                    // Live GPU Runtime Virtual Texture page-table indirection + physical atlas lookup
                    expr = "SampleRvtVirtual(in_mat.world_pos.xy, rvt_u, rvt_page_table_tex, rvt_physical_atlas_tex, mat_sampler, " + fb_col + ")";
                    cse_key = "RVT_LIVE:" + fb_col;
                } else if (is_glsl) {
                    expr = "SampleRvtVirtual(in_mat.world_pos.xy, " + fb_col + ")";
                    cse_key = "RVT_LIVE_GLSL:" + fb_col;
                } else {
                    expr = fb_col;
                    cse_key = "RVT_DEF:" + expr;
                }
                break;
            }
            case EMaterialExprKind::ConstantBiasScale: {
                out_type = has_a ? a.type : EValueType::Float1;
                std::string ea = has_a ? a.var : "0.0f";
                std::string bias = FormatFloat(n.const_a);
                std::string scale = FormatFloat(std::fabs(n.scalar_value) > 1e-6f ? n.scalar_value : 1.0f);
                expr = "((" + ea + " + " + bias + ") * " + scale + ")";
                cse_key = "CBS:" + ea + ":" + bias + ":" + scale;
                break;
            }
            case EMaterialExprKind::ObjectBounds: {
                out_type = EValueType::Float3;
                expr = "float3(100.0f, 100.0f, 100.0f)";
                cse_key = "OBJ_BOUNDS";
                break;
            }
            case EMaterialExprKind::RotateAboutAxis: {
                out_type = EValueType::Float3;
                std::string ax = has_a ? ("normalize(" + CastExpr(a, EValueType::Float3) + " + float3(0.0f, 0.0f, 1e-5f))")
                                       : "float3(0.0f, 0.0f, 1.0f)";
                std::string ang = has_b ? ("(" + CastExpr(b, EValueType::Float1) + " * 6.2831853f)")
                                        : FormatFloat(n.scalar_value * 6.2831853f);
                std::string piv = has_c ? CastExpr(c, EValueType::Float3) : "in_mat.object_pos";
                std::string pos = has_d ? CastExpr(d, EValueType::Float3) : "in_mat.world_pos";
                std::string p_rel = "(" + pos + " - " + piv + ")";
                // Rodrigues displacement delta (matches UE RotateAboutAxis WPO output: rotated_pos - pos)
                expr = "((" + p_rel + " * cos(" + ang + ") + cross(" + ax + ", " + p_rel + ") * sin(" + ang +
                       ") + " + ax + " * dot(" + ax + ", " + p_rel + ") * (1.0f - cos(" + ang + "))) - " + p_rel + ")";
                cse_key = "RAA:" + ax + ":" + ang + ":" + piv + ":" + pos;
                break;
            }
            case EMaterialExprKind::DistanceToNearestSurface: {
                out_type = EValueType::Float1;
                EnsureDistanceToNearestSurfaceHelper();
                std::string wp_expr = has_a ? CastExpr(a, EValueType::Float3) : "in_mat.world_pos";
                cse_key = "DTNS:" + wp_expr;
                expr = "VioDistanceToNearestSurface(" + wp_expr + ")";
                break;
            }
            case EMaterialExprKind::HeightLerp: {
                if (!has_a) a = {FormatFloat(n.const_a), EValueType::Float1};
                if (!has_b) b = {FormatFloat(n.const_b != 0.0f ? n.const_b : 1.0f), EValueType::Float1};
                out_type = PromoteType(a.type, b.type);
                std::string ea = CastExpr(a, out_type);
                std::string eb = CastExpr(b, out_type);
                std::string phase_e = has_c ? CastExpr(c, EValueType::Float1) : FormatFloat(n.scalar_value != 0.0f ? n.scalar_value : 0.5f);
                std::string height_e = has_d
                    ? CastExpr(d, EValueType::Float1)
                    : (a.type >= EValueType::Float3
                           ? ("dot(" + CastExpr(a, EValueType::Float3) + ", float3(0.299f, 0.587f, 0.114f))")
                           : "0.5f");
                float contrast_def = (has_a && n.const_a > 1e-4f) ? n.const_a : 0.25f;
                std::string contrast_e = has_e ? CastExpr(e, EValueType::Float1) : FormatFloat(contrast_def);
                cse_key = "HLERP:" + std::to_string(static_cast<int>(out_type)) + ":" + ea + ":" + eb + ":" +
                          phase_e + ":" + height_e + ":" + contrast_e;
                auto cse_it = cse_table_.find(cse_key);
                if (cse_it != cse_table_.end()) {
                    out_val = cse_it->second;
                    evaluated_[id] = out_val;
                    return true;
                }
                std::string tag = std::to_string(next_var_++);
                std::string var_name = "v" + tag;
                std::string mix_fn = (is_msl || is_glsl) ? "mix" : "lerp";
                stmts_.push_back("float hl_t_" + tag + " = saturate(" + phase_e + ");");
                stmts_.push_back("float hl_h_" + tag + " = saturate(" + height_e + ");");
                stmts_.push_back("float hl_c_" + tag + " = max(" + contrast_e + ", 0.001f);");
                stmts_.push_back("float hl_raw_" + tag + " = saturate((hl_t_" + tag + " * (1.0f + hl_c_" + tag + ") + hl_h_" + tag + " - 1.0f) / hl_c_" + tag + ");");
                stmts_.push_back("float hl_w_" + tag + " = hl_raw_" + tag + " * hl_raw_" + tag + " * (3.0f - 2.0f * hl_raw_" + tag + ");");
                stmts_.push_back(std::string(TypeName(out_type)) + " " + var_name + " = " + mix_fn + "(" + ea + ", " + eb + ", hl_w_" + tag + ");");
                CompiledValue cv{var_name, out_type};
                cse_table_[cse_key] = cv;
                evaluated_[id] = cv;
                out_val = cv;
                return true;
            }
            case EMaterialExprKind::PixelDepth: {
                out_type = EValueType::Float1;
                cse_key = "PIXDEPTH";
                expr = "(in_mat.view_depth > 0.0f ? in_mat.view_depth : length(in_mat.world_pos - in_mat.camera_pos))";
                break;
            }
        }

        // CSE / Deduplication lookup
        auto cse_it = cse_table_.find(cse_key);
        if (cse_it != cse_table_.end()) {
            out_val = cse_it->second;
            evaluated_[id] = out_val;
            return true;
        }

        std::string var_name = "v" + std::to_string(next_var_++);
        stmts_.push_back(std::string(TypeName(out_type)) + " " + var_name + " = " + expr + ";");
        CompiledValue cv{var_name, out_type};
        cse_table_[cse_key] = cv;
        evaluated_[id] = cv;
        out_val = cv;
        return true;
    }

    uint32_t RegisterTextureSlot(const std::string& param_name, const std::string& tex_path, int explicit_slot) {
        std::string key;
        if (!param_name.empty()) key = "P:" + param_name;
        else if (!tex_path.empty()) key = "T:" + tex_path;
        else key = "S:" + std::to_string(explicit_slot);
        auto it = tex_slot_map_.find(key);
        if (it != tex_slot_map_.end()) return it->second;
        if (tex_slots_.size() >= 8u) return 0u;
        uint32_t slot = static_cast<uint32_t>(tex_slots_.size());
        tex_slot_map_[key] = slot;
        tex_slots_.push_back({slot, param_name, tex_path});
        return slot;
    }

    static std::string TextureVarName(uint32_t slot) {
        return (slot == 0u) ? "albedo_tex" : ("mat_tex_" + std::to_string(slot));
    }

    std::string RegisterParam(const std::string& raw_name, EValueType type, float x, float y, float z) {
        std::string ident = SanitizeIdent(raw_name);
        if (param_index_.find(ident) == param_index_.end()) {
            ParamDecl d;
            d.ident = ident;
            d.original_name = raw_name;
            d.type = type;
            d.default_vals[0] = x;
            d.default_vals[1] = y;
            d.default_vals[2] = z;
            param_index_[ident] = params_.size();
            params_.push_back(std::move(d));
        }
        return ident;
    }

    void EnsureBlackBodyHelper() {
        if (has_blackbody_helper_) return;
        has_blackbody_helper_ = true;
        const bool is_msl = (target_ == EShaderTargetLang::MetalMSL);
        std::ostringstream h;
        h << (is_msl ? "static inline float3 VioBlackBody(float temp_k) {\n"
                     : "float3 VioBlackBody(float temp_k) {\n");
        h << "    float t = clamp(temp_k, 1000.0f, 15000.0f) * 0.01f;\n";
        h << "    float r = (t <= 66.0f) ? 1.0f : saturate((329.698727f * pow(max(t - 60.0f, 1e-3f), -0.13320476f)) / 255.0f);\n";
        h << "    float g = (t <= 66.0f) ? saturate((99.470802f * log(max(t, 1.0f)) - 161.119568f) / 255.0f)\n";
        h << "                           : saturate((288.122169f * pow(max(t - 60.0f, 1e-3f), -0.07551485f)) / 255.0f);\n";
        h << "    float b = (t >= 66.0f) ? 1.0f : ((t <= 19.0f) ? 0.0f : saturate((138.517731f * log(max(t - 10.0f, 1.0f)) - 305.044792f) / 255.0f));\n";
        h << "    float3 lin = pow(max(float3(r, g, b), float3(1e-5f, 1e-5f, 1e-5f)), float3(2.2f, 2.2f, 2.2f));\n";
        h << "    float intensity = clamp(temp_k / 6500.0f, 0.05f, 8.0f);\n";
        h << "    return lin * intensity;\n";
        h << "}\n";
        custom_helpers_.push_back(h.str());
    }

    void EnsureNoiseHelper() {
        if (has_noise_helper_) return;
        has_noise_helper_ = true;
        const bool is_msl = (target_ == EShaderTargetLang::MetalMSL);
        const bool is_glsl = (target_ == EShaderTargetLang::VulkanGLSL);
        const char* frac_fn = (is_msl || is_glsl) ? "fract" : "frac";
        const char* mix_fn = (is_msl || is_glsl) ? "mix" : "lerp";
        std::ostringstream h;
        h << (is_msl ? "static inline float VioHash31(float3 p) {\n"
                     : "float VioHash31(float3 p) {\n");
        h << "    p = " << frac_fn << "(p * float3(0.1031f, 0.1030f, 0.0973f));\n";
        h << "    p += dot(p, p.yzx + 33.33f);\n";
        h << "    return " << frac_fn << "((p.x + p.y) * p.z);\n";
        h << "}\n\n";
        h << (is_msl ? "static inline float VioNoise3D(float3 p) {\n"
                     : "float VioNoise3D(float3 p) {\n");
        h << "    float3 i = floor(p);\n";
        h << "    float3 f = " << frac_fn << "(p);\n";
        h << "    float3 u = f * f * (3.0f - 2.0f * f);\n";
        h << "    float n000 = VioHash31(i + float3(0.0f, 0.0f, 0.0f));\n";
        h << "    float n100 = VioHash31(i + float3(1.0f, 0.0f, 0.0f));\n";
        h << "    float n010 = VioHash31(i + float3(0.0f, 1.0f, 0.0f));\n";
        h << "    float n110 = VioHash31(i + float3(1.0f, 1.0f, 0.0f));\n";
        h << "    float n001 = VioHash31(i + float3(0.0f, 0.0f, 1.0f));\n";
        h << "    float n101 = VioHash31(i + float3(1.0f, 0.0f, 1.0f));\n";
        h << "    float n011 = VioHash31(i + float3(0.0f, 1.0f, 1.0f));\n";
        h << "    float n111 = VioHash31(i + float3(1.0f, 1.0f, 1.0f));\n";
        h << "    float nx00 = " << mix_fn << "(n000, n100, u.x);\n";
        h << "    float nx10 = " << mix_fn << "(n010, n110, u.x);\n";
        h << "    float nx01 = " << mix_fn << "(n001, n101, u.x);\n";
        h << "    float nx11 = " << mix_fn << "(n011, n111, u.x);\n";
        h << "    float nxy0 = " << mix_fn << "(nx00, nx10, u.y);\n";
        h << "    float nxy1 = " << mix_fn << "(nx01, nx11, u.y);\n";
        h << "    return " << mix_fn << "(nxy0, nxy1, u.z);\n";
        h << "}\n";
        custom_helpers_.push_back(h.str());
    }

    void EnsureDistanceToNearestSurfaceHelper() {
        if (has_dtns_helper_) return;
        has_dtns_helper_ = true;
        EnsureNoiseHelper();
        const bool is_msl = (target_ == EShaderTargetLang::MetalMSL);
        std::ostringstream h;
        h << (is_msl ? "static inline float VioDistanceToNearestSurface(float3 p) {\n"
                     : "float VioDistanceToNearestSurface(float3 p) {\n");
        h << "    float n0 = VioNoise3D(float3(p.x * 0.00055f, p.y * 0.00055f, 0.25f)) - 0.5f;\n";
        h << "    float n1 = VioNoise3D(float3(p.x * 0.00145f, p.y * 0.00145f, 1.75f)) - 0.5f;\n";
        h << "    float island_r = 1650.0f + n0 * 780.0f + n1 * 260.0f;\n";
        h << "    float radial_d = length(p.xy) - island_r;\n";
        h << "    float shore_h = 185.0f * (1.0f - smoothstep(-420.0f, 0.0f, radial_d));\n";
        h << "    float vert_d = abs(p.z - shore_h);\n";
        h << "    float horiz_d = max(radial_d, 0.0f);\n";
        h << "    return sqrt(horiz_d * horiz_d + vert_d * vert_d);\n";
        h << "}\n";
        custom_helpers_.push_back(h.str());
    }

    void EmitMSLHeader(std::ostringstream& ss) const {
        ss << "// Auto-generated by ooovio Material Graph Compiler (Metal MSL)\n";
        ss << "// Graph: " << graph_.name << "\n";
        ss << "#include <metal_stdlib>\n";
        ss << "using namespace metal;\n\n";
        ss << "static inline float4 VioSrgbToLinear4(float4 s) {\n";
        ss << "    return float4(pow(clamp(s.rgb, 0.0f, 1.0f), float3(2.2f)), s.a);\n";
        ss << "}\n\n";
        ss << "struct FMaterialInput {\n";
        ss << "    float2 uv;\n";
        ss << "    float4 vertex_color;\n";
        ss << "    float3 world_normal;\n";
        ss << "    float3 view_dir;\n";
        ss << "    float3 world_pos;\n";
        ss << "    float3 object_pos;\n";
        ss << "    float3 camera_pos;\n";
        ss << "    float  time;\n";
        ss << "    float  per_instance_random;\n";
        ss << "    float  view_depth;\n";
        ss << "};\n\n";
        ss << "struct FMaterialParams {\n";
        if (params_.empty()) {
            ss << "    float _pad0;\n";
        } else {
            for (const auto& p : params_) {
                if (p.type == EValueType::Float1) {
                    ss << "    float " << p.ident << "; // default " << FormatFloat(p.default_vals[0]) << "\n";
                } else {
                    ss << "    float4 " << p.ident << "; // default ("
                       << FormatFloat(p.default_vals[0]) << ", "
                       << FormatFloat(p.default_vals[1]) << ", "
                       << FormatFloat(p.default_vals[2]) << ")\n";
                }
            }
        }
        ss << "};\n\n";
        ss << "struct FMaterialOutput {\n";
        ss << "    float3 base_color;\n";
        ss << "    float  roughness;\n";
        ss << "    float  metallic;\n";
        ss << "    float3 emissive;\n";
        ss << "    float  opacity;\n";
        ss << "    float3 normal_ts;\n";
        ss << "    float  clear_coat;\n";
        ss << "    float  clear_coat_roughness;\n";
        ss << "    float  anisotropy;\n";
        ss << "    float3 subsurface_color;\n";
        ss << "    float  specular;\n";
        ss << "    float  ambient_occlusion;\n";
        ss << "    float  refraction;\n";
        ss << "    float3 fuzz_color;\n";
        ss << "    float  fuzz_roughness;\n";
        ss << "    float3 second_layer_base_color;\n";
        ss << "    float  second_layer_roughness;\n";
        ss << "    float  second_layer_weight;\n";
        ss << "};\n\n";
        ss << "struct GpuMpcUniforms {\n";
        ss << "    float4 slots[64];\n";
        ss << "};\n\n";
        ss << "struct CustomGpuRvtUniforms {\n";
        ss << "    float4 world_min_inv_size;\n";
        ss << "    uint4  dims_enabled;\n";
        ss << "};\n\n";
        ss << "static inline float3 SampleRvtVirtual(float2 world_xy,\n";
        ss << "                                      CustomGpuRvtUniforms rvt_u,\n";
        ss << "                                      texture2d<uint> pt_tex,\n";
        ss << "                                      texture2d<float> phys_atlas,\n";
        ss << "                                      sampler samp,\n";
        ss << "                                      float3 fallback_col) {\n";
        ss << "    if (rvt_u.dims_enabled.w == 0u) return fallback_col;\n";
        ss << "    float2 vuv = (world_xy - rvt_u.world_min_inv_size.xy) * rvt_u.world_min_inv_size.zw;\n";
        ss << "    if (any(vuv < float2(0.0f)) || any(vuv > float2(1.0f))) return fallback_col;\n";
        ss << "    uint pt_w = max(rvt_u.dims_enabled.x, 1u);\n";
        ss << "    uint pt_h = max(rvt_u.dims_enabled.y, 1u);\n";
        ss << "    uint2 tile_xy = uint2(min(uint(vuv.x * float(pt_w)), pt_w - 1u),\n";
        ss << "                          min(uint(vuv.y * float(pt_h)), pt_h - 1u));\n";
        ss << "    uint4 entry = pt_tex.read(tile_xy);\n";
        ss << "    if (entry.a == 0u) return fallback_col;\n";
        ss << "    float2 local_uv = fract(vuv * float2(float(pt_w), float(pt_h)));\n";
        ss << "    float phys_n = max(float(rvt_u.dims_enabled.z), 1.0f);\n";
        ss << "    float2 atlas_uv = (float2(float(entry.r), float(entry.g)) + clamp(local_uv, 0.02f, 0.98f)) / phys_n;\n";
        ss << "    return phys_atlas.sample(samp, atlas_uv).rgb;\n";
        ss << "}\n\n";
        for (const auto& h : custom_helpers_) ss << h << "\n";
        ss << "inline FMaterialOutput EvaluateMaterial(FMaterialInput in_mat,\n";
        ss << "                                        FMaterialParams params,\n";
        ss << "                                        constant GpuMpcUniforms& mpc,\n";
        ss << "                                        CustomGpuRvtUniforms rvt_u,\n";
        ss << "                                        texture2d<uint> rvt_page_table_tex,\n";
        ss << "                                        texture2d<float> rvt_physical_atlas_tex,\n";
        ss << "                                        texture2d<float> albedo_tex,\n";
        for (size_t s = 1; s < tex_slots_.size(); ++s) {
            ss << "                                        texture2d<float> mat_tex_" << s << ",\n";
        }
        ss << "                                        sampler mat_sampler) {\n";
        ss << "    (void)params; (void)mpc; (void)rvt_u; (void)rvt_page_table_tex; (void)rvt_physical_atlas_tex; (void)albedo_tex; (void)mat_sampler;\n";
        for (size_t s = 1; s < tex_slots_.size(); ++s) {
            ss << "    (void)mat_tex_" << s << ";\n";
        }
    }

    void EmitHLSLHeader(std::ostringstream& ss) const {
        ss << "// Auto-generated by ooovio Material Graph Compiler (DirectX 12 HLSL SM 6.x)\n";
        ss << "// Graph: " << graph_.name << "\n\n";
        ss << "struct FMaterialInput {\n";
        ss << "    float2 uv;\n";
        ss << "    float4 vertex_color;\n";
        ss << "    float3 world_normal;\n";
        ss << "    float3 view_dir;\n";
        ss << "    float3 world_pos;\n";
        ss << "    float3 object_pos;\n";
        ss << "    float3 camera_pos;\n";
        ss << "    float  time;\n";
        ss << "    float  per_instance_random;\n";
        ss << "    float  view_depth;\n";
        ss << "};\n\n";
        if (full_pbr_hlsl_) {
            ss << "static float4 VioSrgbToLinear4(float4 s) {\n";
            ss << "    return float4(pow(saturate(s.rgb), float3(2.2, 2.2, 2.2)), s.a);\n";
            ss << "}\n\n";
            ss << "struct FMaterialParams {\n";
        } else {
            ss << "cbuffer FMaterialParams : register(b1) {\n";
        }
        if (params_.empty()) {
            ss << "    float _pad0;\n";
        } else {
            for (const auto& p : params_) {
                if (p.type == EValueType::Float1) {
                    ss << "    float " << p.ident << "; // default " << FormatFloat(p.default_vals[0]) << "\n";
                } else {
                    ss << "    float4 " << p.ident << "; // default ("
                       << FormatFloat(p.default_vals[0]) << ", "
                       << FormatFloat(p.default_vals[1]) << ", "
                       << FormatFloat(p.default_vals[2]) << ")\n";
                }
            }
        }
        ss << "};\n\n";
        if (full_pbr_hlsl_) {
            ss << "cbuffer MpcConstants : register(b14) {\n";
            ss << "    float4 mpc_slots[64];\n";
            ss << "};\n\n";
            ss << "Texture2D<float4> albedo_tex : register(t0);\n";
            ss << "Texture2D<float4> g_normal_tex : register(t2);\n";
            ss << "Texture2D<float4> g_rough_tex : register(t3);\n";
            ss << "Texture2D<float4> mat_tex_1 : register(t20);\n";
            ss << "Texture2D<float4> mat_tex_2 : register(t21);\n";
            ss << "Texture2D<float4> mat_tex_3 : register(t22);\n";
            ss << "Texture2D<float4> mat_tex_4 : register(t23);\n";
        } else {
            ss << "cbuffer MpcConstants : register(b4) {\n";
            ss << "    float4 mpc_slots[64];\n";
            ss << "};\n\n";
            ss << "Texture2D<float4> albedo_tex : register(t0);\n";
            for (size_t s = 1; s < tex_slots_.size(); ++s) {
                ss << "Texture2D<float4> mat_tex_" << s << " : register(t" << (9 + s) << ");\n";
            }
        }
        ss << "SamplerState mat_sampler : register(s0);\n\n";
        ss << "struct FMaterialOutput {\n";
        ss << "    float3 base_color;\n";
        ss << "    float  roughness;\n";
        ss << "    float  metallic;\n";
        ss << "    float3 emissive;\n";
        ss << "    float  opacity;\n";
        ss << "    float3 normal_ts;\n";
        ss << "    float  clear_coat;\n";
        ss << "    float  clear_coat_roughness;\n";
        ss << "    float  anisotropy;\n";
        ss << "    float3 subsurface_color;\n";
        ss << "    float  specular;\n";
        ss << "    float  ambient_occlusion;\n";
        ss << "    float  refraction;\n";
        ss << "    float3 fuzz_color;\n";
        ss << "    float  fuzz_roughness;\n";
        ss << "    float3 second_layer_base_color;\n";
        ss << "    float  second_layer_roughness;\n";
        ss << "    float  second_layer_weight;\n";
        ss << "};\n\n";
        for (const auto& h : custom_helpers_) ss << h << "\n";
        if (full_pbr_hlsl_) {
            ss << "FMaterialOutput EvaluateMaterial(FMaterialInput in_mat, FMaterialParams params) {\n";
        } else {
            ss << "FMaterialOutput EvaluateMaterial(FMaterialInput in_mat) {\n";
        }
    }

    void EmitGlslHeader(std::ostringstream& ss) const {
        ss << "// Auto-generated by ooovio Material Graph Compiler (Vulkan 1.3 GLSL 4.60)\n";
        ss << "// Graph: " << graph_.name << "\n";
        ss << "#version 460 core\n";
        ss << "#define float2 vec2\n";
        ss << "#define float3 vec3\n";
        ss << "#define float4 vec4\n";
        ss << "#define saturate(x) clamp((x), 0.0, 1.0)\n";
        ss << "#define lerp mix\n";
        ss << "#define frac fract\n";
        ss << "#define ddx dFdx\n";
        ss << "#define ddy dFdy\n\n";
        ss << "vec4 VioSrgbToLinear4(vec4 s) {\n";
        ss << "    return vec4(pow(clamp(s.rgb, 0.0, 1.0), vec3(2.2)), s.a);\n";
        ss << "}\n\n";
        ss << "struct FMaterialInput {\n";
        ss << "    vec2 uv;\n";
        ss << "    vec4 vertex_color;\n";
        ss << "    vec3 world_normal;\n";
        ss << "    vec3 view_dir;\n";
        ss << "    vec3 world_pos;\n";
        ss << "    vec3 object_pos;\n";
        ss << "    vec3 camera_pos;\n";
        ss << "    float time;\n";
        ss << "    float per_instance_random;\n";
        ss << "    float view_depth;\n";
        ss << "};\n\n";
        ss << "struct FMaterialParams {\n";
        if (params_.empty()) {
            ss << "    float _pad0;\n";
        } else {
            for (const auto& p : params_) {
                if (p.type == EValueType::Float1) {
                    ss << "    float " << p.ident << ";\n";
                } else {
                    ss << "    vec4 " << p.ident << ";\n";
                }
            }
        }
        ss << "};\n\n";
        ss << "struct FMaterialOutput {\n";
        ss << "    vec3  base_color;\n";
        ss << "    float roughness;\n";
        ss << "    float metallic;\n";
        ss << "    vec3  emissive;\n";
        ss << "    float opacity;\n";
        ss << "    vec3  normal_ts;\n";
        ss << "    float clear_coat;\n";
        ss << "    float clear_coat_roughness;\n";
        ss << "    float anisotropy;\n";
        ss << "    vec3  subsurface_color;\n";
        ss << "    float specular;\n";
        ss << "    float ambient_occlusion;\n";
        ss << "    float refraction;\n";
        ss << "    vec3  fuzz_color;\n";
        ss << "    float fuzz_roughness;\n";
        ss << "    vec3  second_layer_base_color;\n";
        ss << "    float second_layer_roughness;\n";
        ss << "    float second_layer_weight;\n";
        ss << "};\n\n";
        ss << "layout(set = 0, binding = 2) uniform sampler2D u_albedo_tex;\n";
        ss << "layout(set = 0, binding = 3) uniform sampler2D u_normal_tex;\n";
        ss << "layout(set = 0, binding = 4) uniform sampler2D u_mra_tex;\n";
        ss << "layout(set = 0, binding = 5) uniform sampler2DArray u_shadow_csm;\n";
        ss << "layout(std140, set = 0, binding = 6) uniform LiveRvtUBO {\n";
        ss << "    vec4  world_min_inv_size;\n";
        ss << "    uvec4 dims_enabled;\n";
        ss << "} u_rvt;\n";
        ss << "layout(set = 0, binding = 7) uniform sampler2D u_rvt_pt_tex;\n";
        ss << "layout(set = 0, binding = 8) uniform sampler2D u_rvt_atlas_tex;\n\n";
        ss << "vec3 SampleRvtVirtual(vec2 world_xy, vec3 fallback_col) {\n";
        ss << "    if (u_rvt.dims_enabled.w == 0u) return fallback_col;\n";
        ss << "    vec2 vuv = (world_xy - u_rvt.world_min_inv_size.xy) * u_rvt.world_min_inv_size.zw;\n";
        ss << "    if (any(lessThan(vuv, vec2(0.0))) || any(greaterThan(vuv, vec2(1.0)))) return fallback_col;\n";
        ss << "    uint pt_w = max(u_rvt.dims_enabled.x, 1u);\n";
        ss << "    uint pt_h = max(u_rvt.dims_enabled.y, 1u);\n";
        ss << "    ivec2 tile_xy = ivec2(min(uint(vuv.x * float(pt_w)), pt_w - 1u),\n";
        ss << "                          min(uint(vuv.y * float(pt_h)), pt_h - 1u));\n";
        ss << "    vec4 entry = texelFetch(u_rvt_pt_tex, tile_xy, 0);\n";
        ss << "    if (entry.a < 0.002) return fallback_col;\n";
        ss << "    vec2 local_uv = fract(vuv * vec2(float(pt_w), float(pt_h)));\n";
        ss << "    float phys_n = max(float(u_rvt.dims_enabled.z), 1.0);\n";
        ss << "    vec2 tile_coord = floor(entry.rg * 255.0 + 0.5);\n";
        ss << "    vec2 atlas_uv = (tile_coord + clamp(local_uv, 0.02, 0.98)) / phys_n;\n";
        ss << "    return pow(clamp(texture(u_rvt_atlas_tex, atlas_uv).rgb, 0.0, 1.0), vec3(2.2));\n";
        ss << "}\n\n";
        for (const auto& h : custom_helpers_) ss << h << "\n";
        ss << "FMaterialOutput EvaluateMaterial(FMaterialInput in_mat, FMaterialParams params) {\n";
    }

    const UMaterialGraph& graph_;
    EShaderTargetLang target_;
    bool full_pbr_hlsl_ = false;
    std::unordered_map<std::string, bool> static_switch_overrides_;
    std::unordered_map<Uuid7, const FMaterialExprNode*> node_map_;
    std::unordered_map<Uuid7, CompiledValue> evaluated_;
    std::unordered_set<Uuid7> visiting_;
    std::unordered_map<std::string, CompiledValue> cse_table_;
    std::unordered_map<std::string, size_t> param_index_;
    std::vector<ParamDecl> params_;
    std::vector<FCompiledTextureSlot> tex_slots_;
    std::unordered_map<std::string, uint32_t> tex_slot_map_;
    std::vector<std::string> custom_helpers_;
    std::vector<std::string> stmts_;
    uint32_t next_var_ = 0;
    bool vertex_stage_mode_ = false;
    bool has_blackbody_helper_ = false;
    bool has_noise_helper_ = false;
    bool has_dtns_helper_ = false;
    std::string error_;
};

} // namespace

EMaterialExprKind MapUE5MaterialExpressionClass(const std::string& class_name) {
    if (class_name == "MaterialExpressionDistanceToNearestSurface") return EMaterialExprKind::DistanceToNearestSurface;
    if (class_name == "MaterialExpressionSmoothStep") return EMaterialExprKind::SmoothStep;
    if (class_name == "MaterialExpressionHeightLerp") return EMaterialExprKind::HeightLerp;
    if (class_name == "MaterialExpressionPixelDepth" || class_name == "MaterialExpressionSceneDepth") return EMaterialExprKind::PixelDepth;
    if (class_name == "MaterialExpressionConstant") return EMaterialExprKind::Constant;
    if (class_name == "MaterialExpressionConstant2Vector" ||
        class_name == "MaterialExpressionConstant3Vector" ||
        class_name == "MaterialExpressionConstant4Vector") return EMaterialExprKind::Constant3;
    if (class_name == "MaterialExpressionScalarParameter") return EMaterialExprKind::ScalarParam;
    if (class_name == "MaterialExpressionVectorParameter") return EMaterialExprKind::VectorParam;
    if (class_name == "MaterialExpressionRuntimeVirtualTextureSample" ||
        class_name == "MaterialExpressionRuntimeVirtualTextureSampleParameter") return EMaterialExprKind::RuntimeVirtualTextureSample;
    if (class_name.find("TextureSample") != std::string::npos) return EMaterialExprKind::TextureSample;
    if (class_name == "MaterialExpressionVertexColor") return EMaterialExprKind::VertexColor;
    if (class_name == "MaterialExpressionTextureCoordinate") return EMaterialExprKind::TexCoord;
    if (class_name == "MaterialExpressionPanner") return EMaterialExprKind::Panner;
    if (class_name == "MaterialExpressionTime") return EMaterialExprKind::Time;
    if (class_name == "MaterialExpressionAdd") return EMaterialExprKind::Add;
    if (class_name == "MaterialExpressionSubtract") return EMaterialExprKind::Subtract;
    if (class_name == "MaterialExpressionMultiply") return EMaterialExprKind::Multiply;
    if (class_name == "MaterialExpressionDivide") return EMaterialExprKind::Divide;
    if (class_name == "MaterialExpressionLinearInterpolate") return EMaterialExprKind::Lerp;
    if (class_name == "MaterialExpressionPower") return EMaterialExprKind::Power;
    if (class_name == "MaterialExpressionClamp") return EMaterialExprKind::Clamp;
    if (class_name == "MaterialExpressionFresnel") return EMaterialExprKind::Fresnel;
    if (class_name == "MaterialExpressionDotProduct") return EMaterialExprKind::Dot;
    if (class_name == "MaterialExpressionNormalize") return EMaterialExprKind::Normalize;
    if (class_name == "MaterialExpressionWorldPosition") return EMaterialExprKind::WorldPosition;
    if (class_name == "MaterialExpressionComponentMask") return EMaterialExprKind::ComponentMask;
    if (class_name == "MaterialExpressionOneMinus") return EMaterialExprKind::OneMinus;
    if (class_name == "MaterialExpressionSaturate") return EMaterialExprKind::Saturate;
    if (class_name == "MaterialExpressionSine") return EMaterialExprKind::Sin;
    if (class_name == "MaterialExpressionCosine") return EMaterialExprKind::Cos;
    if (class_name == "MaterialExpressionAppendVector") return EMaterialExprKind::AppendVector;
    if (class_name == "MaterialExpressionCustom") return EMaterialExprKind::CustomCode;
    if (class_name == "MaterialExpressionCollectionParameter") return EMaterialExprKind::CollectionParameter;
    if (class_name == "MaterialExpressionAbs") return EMaterialExprKind::Abs;
    if (class_name == "MaterialExpressionFloor") return EMaterialExprKind::Floor;
    if (class_name == "MaterialExpressionFrac") return EMaterialExprKind::Frac;
    if (class_name == "MaterialExpressionCeil") return EMaterialExprKind::Ceil;
    if (class_name == "MaterialExpressionMin") return EMaterialExprKind::Min;
    if (class_name == "MaterialExpressionMax") return EMaterialExprKind::Max;
    if (class_name == "MaterialExpressionIf") return EMaterialExprKind::If;
    if (class_name == "MaterialExpressionDesaturation") return EMaterialExprKind::Desaturation;
    if (class_name == "MaterialExpressionRotator") return EMaterialExprKind::Rotator;
    if (class_name == "MaterialExpressionBumpOffset") return EMaterialExprKind::BumpOffset;
    if (class_name == "MaterialExpressionDepthFade") return EMaterialExprKind::DepthFade;
    if (class_name == "MaterialExpressionObjectPositionWS" || class_name == "MaterialExpressionObjectPosition" ||
        class_name == "MaterialExpressionActorPositionWS") return EMaterialExprKind::ObjectPosition;
    if (class_name == "MaterialExpressionCameraPositionWS" || class_name == "MaterialExpressionCameraPosition") return EMaterialExprKind::CameraPosition;
    if (class_name == "MaterialExpressionVertexNormalWS") return EMaterialExprKind::VertexNormalWS;
    if (class_name == "MaterialExpressionPixelNormalWS") return EMaterialExprKind::PixelNormalWS;
    if (class_name == "MaterialExpressionStaticSwitchParameter" || class_name == "MaterialExpressionStaticSwitch") return EMaterialExprKind::StaticSwitchParam;
    if (class_name == "MaterialExpressionWorldAlignedTexture") return EMaterialExprKind::WorldAlignedTexture;
    if (class_name == "MaterialExpressionBlackBody") return EMaterialExprKind::BlackBody;
    if (class_name == "MaterialExpressionNoise") return EMaterialExprKind::Noise;
    if (class_name == "MaterialExpressionSphereMask") return EMaterialExprKind::SphereMask;
    if (class_name == "MaterialExpressionCrossProduct") return EMaterialExprKind::Cross;
    if (class_name == "MaterialExpressionDistance") return EMaterialExprKind::Distance;
    if (class_name == "MaterialExpressionReflectionVectorWS") return EMaterialExprKind::Reflect;
    if (class_name == "MaterialExpressionTransform" || class_name == "MaterialExpressionTransformPosition") return EMaterialExprKind::TransformVector;
    if (class_name == "MaterialExpressionSwitch" ||
        class_name == "MaterialExpressionFeatureLevelSwitch" ||
        class_name == "MaterialExpressionQualitySwitch" ||
        class_name == "MaterialExpressionShadingPathSwitch") return EMaterialExprKind::Switch;
    if (class_name == "MaterialExpressionLandscapeLayerBlend") return EMaterialExprKind::LandscapeLayerBlend;
    if (class_name == "MaterialExpressionPerInstanceRandom") return EMaterialExprKind::PerInstanceRandom;
    if (class_name == "MaterialExpressionVertexInterpolator") return EMaterialExprKind::VertexInterpolator;
    if (class_name == "MaterialExpressionConstantBiasScale") return EMaterialExprKind::ConstantBiasScale;
    if (class_name == "MaterialExpressionObjectBounds") return EMaterialExprKind::ObjectBounds;
    if (class_name == "MaterialExpressionRotateAboutAxis") return EMaterialExprKind::RotateAboutAxis;
    return EMaterialExprKind::Constant;
}

FCompiledMaterialShader CompileMaterialGraph(
    const UMaterialGraph& graph,
    EShaderTargetLang target,
    const std::unordered_map<std::string, bool>* static_switch_overrides) {
    CompilerContext ctx(graph, target, static_switch_overrides);
    return ctx.Compile();
}

FCompiledMaterialShader CompileMaterialGraphFullPbrMsl(
    const UMaterialGraph& graph,
    const std::unordered_map<std::string, float>* scalar_overrides,
    const std::unordered_map<std::string, std::array<float, 4>>* vector_overrides,
    const std::unordered_map<std::string, bool>* static_switch_overrides) {
    CompilerContext ctx(graph, EShaderTargetLang::MetalMSL, static_switch_overrides);
    FCompiledMaterialShader core = ctx.Compile();
    if (!core.ok) return core;

    std::ostringstream ss;
    ss << core.source << "\n";
    ss << "struct CustomMatParamBlock {\n"
       << "    float4 slots[32];\n"
       << "};\n";
    ss << "constant FMaterialParams kDefaultMatParams = {\n";
    const auto& plist = ctx.Params();
    core.param_slots.clear();
    if (plist.empty()) {
        ss << "    0.0f\n";
    } else {
        for (size_t i = 0; i < plist.size(); ++i) {
            const auto& p = plist[i];
            FCompiledMaterialParamSlot ps{};
            ps.original_name = p.original_name;
            ps.slot_index = static_cast<uint32_t>(i);
            ps.is_vector = (p.type != EValueType::Float1);
            if (p.type == EValueType::Float1) {
                float v = p.default_vals[0];
                if (scalar_overrides) {
                    auto it = scalar_overrides->find(p.original_name);
                    if (it != scalar_overrides->end()) v = it->second;
                }
                ps.default_vals[0] = v;
                ss << "    " << FormatFloat(v);
            } else {
                float r = p.default_vals[0], g = p.default_vals[1], b = p.default_vals[2], a = 1.0f;
                if (vector_overrides) {
                    auto it = vector_overrides->find(p.original_name);
                    if (it != vector_overrides->end()) {
                        r = it->second[0]; g = it->second[1]; b = it->second[2]; a = it->second[3];
                    }
                }
                ps.default_vals[0] = r; ps.default_vals[1] = g; ps.default_vals[2] = b; ps.default_vals[3] = a;
                ss << "    float4(" << FormatFloat(r) << ", " << FormatFloat(g) << ", "
                   << FormatFloat(b) << ", " << FormatFloat(a) << ")";
            }
            if (i < 31u) core.param_slots.push_back(std::move(ps));
            ss << (i + 1 < plist.size() ? ",\n" : "\n");
        }
    }
    ss << "};\n";
    ss << "static inline FMaterialParams ResolveCustomMatParams(constant CustomMatParamBlock& inst_p) {\n"
       << "    FMaterialParams mp = kDefaultMatParams;\n"
       << "    if (inst_p.slots[31].x > 0.5f) {\n";
    for (size_t i = 0; i < plist.size() && i < 31u; ++i) {
        const auto& p = plist[i];
        if (p.type == EValueType::Float1) {
            ss << "        mp." << p.ident << " = inst_p.slots[" << i << "].x;\n";
        } else {
            ss << "        mp." << p.ident << " = inst_p.slots[" << i << "];\n";
        }
    }
    ss << "    }\n"
       << "    return mp;\n"
       << "}\n";

    ss << R"(
struct CustomPbrVSOut {
    float4 position [[position]];
    float3 world_pos;
    float3 world_normal;
    float4 world_tangent;
    float2 uv;
    float4 color;
};

struct CustomPbrMRTOut {
    float4 hdr_color     [[color(0)]];
    float4 normal_rough  [[color(1)]];
};

struct CustomGpuPointLight {
    float4 pos_radius;
    float4 color_inten;
};

struct CustomGpuSpotLight {
    float4 pos_radius;
    float4 dir_cos_outer;
    float4 color_inten;
    float4 cos_inner_pad;
};

struct CustomGpuRectLight {
    float4 pos_radius;
    float4 right_width;
    float4 up_height;
    float4 color_inten;
};

struct CustomGpuFrameConstants {
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4x4 prev_view_proj;
    float4x4 cascade_view_proj[3];
    float4 cascade_splits;
    float4 camera_pos;
    float4 sun_dir;
    float4 sun_color;
    float4 sky_color;
    float4 post_params;
    float4 scene_tint;
    float4 shadow_params;
    float4 jitter_params;
    CustomGpuPointLight point_lights[16];
    CustomGpuSpotLight  spot_lights[8];
    CustomGpuRectLight  rect_lights[4];
    float4x4            spot_shadow_vp[4];
    float4              fog_params;
    float4              fog_color;
    float4              pp_dof_mb;
    float4              pp_grade;
    float4              pp_fade_sss;
    float4              pp_fade_color;
    float4              reflection_probe;
    float4              gi_sh[4];
};

struct CustomGpuDrawUniforms {
    float4x4 model;
    float4 base_color;
    float4 material_params;
    float4 material_flags;
    float4 extra_params;
};

struct CustomPointShadowUniforms {
    float4 pos_radius[4];
    float4 near_far_cnt;
    int4   light_to_slot[4];
};

struct CustomSurfaceCacheUniforms {
    float4 bounds_min; // w = enabled (0/1)
    float4 bounds_max; // w = sky_occ_strength
    uint4  grid_dims;
};
)";
    if (!graph.WorldPositionOffset.IsNil()) {
        ss << R"(
struct CustomGpuVertex {
    packed_float3 pos;
    float u;
    short4 normal;
    float v;
    uchar4 color;
};

static inline float3 CustomUnpackNormal(short4 n) {
    return float3(n.xyz) * (1.0f / 32767.0f);
}

static inline float4 CustomUnpackTangent(float3 N, short packed_t) {
    ushort code = as_type<ushort>(packed_t);
    if (code == 0u) return float4(0.0f);
    float3 up = (abs(N.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T0 = normalize(cross(up, N));
    float3 B0 = cross(N, T0);
    float sign = ((code & 1u) != 0u) ? -1.0f : 1.0f;
    uint q = uint(code >> 1u);
    float ang = (float(q - 1u) * (1.0f / 32765.0f) - 0.5f) * 6.2831853f;
    return float4(T0 * cos(ang) + B0 * sin(ang), sign);
}

vertex CustomPbrVSOut custom_pbr_vs(device const CustomGpuVertex* verts [[buffer(0)]],
                                    constant CustomGpuFrameConstants& frame [[buffer(1)]],
                                    constant CustomGpuDrawUniforms& draw [[buffer(2)]],
                                    constant GpuMpcUniforms& mpc [[buffer(10)]],
                                    constant CustomMatParamBlock& inst_p [[buffer(11)]],
                                    uint vid [[vertex_id]]) {
    CustomGpuVertex v = verts[vid];
    float4 wp = draw.model * float4(float3(v.pos), 1.0f);
    float3x3 nmat = float3x3(draw.model[0].xyz, draw.model[1].xyz, draw.model[2].xyz);
    float3 local_n = normalize(CustomUnpackNormal(v.normal));
    float3 wn = normalize(nmat * local_n);
    float4 lt = CustomUnpackTangent(local_n, v.normal.w);
    float4 wt = (abs(lt.w) > 0.5f) ? float4(normalize(nmat * lt.xyz), lt.w) : float4(0.0f);
    float2 uv = float2(v.u, v.v);
    float4 col = float4(v.color) * (1.0f / 255.0f);

    FMaterialInput vi;
    vi.uv = uv;
    vi.vertex_color = col;
    vi.world_normal = wn;
    vi.view_dir = normalize(frame.camera_pos.xyz - wp.xyz);
    vi.world_pos = wp.xyz;
    vi.object_pos = draw.model[3].xyz;
    vi.camera_pos = frame.camera_pos.xyz;
    vi.time = frame.camera_pos.w;
    vi.per_instance_random = draw.extra_params.y;
    vi.view_depth = length(frame.camera_pos.xyz - wp.xyz);

    FMaterialParams mat_p = ResolveCustomMatParams(inst_p);
    float3 wpo = EvaluateWorldPositionOffset(vi, mat_p, mpc);
    wp.xyz += wpo;

    float4 clip = frame.view_proj * wp;
    CustomPbrVSOut o;
    o.position = clip;
    o.position.xy += frame.jitter_params.xy * clip.w;
    o.world_pos = wp.xyz;
    o.world_normal = wn;
    o.world_tangent = wt;
    o.uv = uv;
    o.color = col;
    return o;
}
)";
        core.has_vertex_wpo = true;
    }
    ss << R"(

static inline float CustomD_GGX(float ndh, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / max(3.14159265f * d * d, 1e-5f);
}
)";
    if (graph.shading_model == EMaterialShadingModel::Anisotropic) {
        ss << R"(
static inline float CustomD_GGX_Aniso(float ndh, float tdh, float bdh, float ax, float ay) {
    float a2 = max(ax * ay, 1e-4f);
    float3 v = float3(ay * tdh, ax * bdh, a2 * ndh);
    float v2 = max(dot(v, v), 1e-5f);
    float w2 = a2 / v2;
    return a2 * w2 * w2 * (1.0f / 3.14159265f);
}
)";
    }
    ss << R"(

static inline float CustomG_Smith(float ndv, float ndl, float rough) {
    float r = rough + 1.0f;
    float k = (r * r) * 0.125f;
    float gv = ndv / max(ndv * (1.0f - k) + k, 1e-5f);
    float gl = ndl / max(ndl * (1.0f - k) + k, 1e-5f);
    return gv * gl;
}

static inline float3 CustomPerturbNormal(float3 N, float3 wp, float2 uv, float3 map_n) {
    float3 dp1 = dfdx(wp);
    float3 dp2 = dfdy(wp);
    float2 duv1 = dfdx(uv);
    float2 duv2 = dfdy(uv);
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float max_tb = max(dot(T, T), dot(B, B));
    if (max_tb < 1e-10f) return N;
    float invmax = rsqrt(max_tb);
    float3x3 TBN = float3x3(T * invmax, B * invmax, N);
    float3 res = TBN * map_n;
    float rlen = dot(res, res);
    return (rlen > 1e-8f) ? (res * rsqrt(rlen)) : N;
}

static inline float CustomSampleCascadeShadow(depth2d_array<float> shadow_arr,
                                              constant CustomGpuFrameConstants& frame,
                                              float3 world_pos, float3 world_normal, float dist_cm, float ndl, float2 frag_xy) {
    if (frame.shadow_params.x < 0.5f) return 1.0f;
    uint cidx = 2u;
    if (dist_cm < frame.cascade_splits.x) cidx = 0u;
    else if (dist_cm < frame.cascade_splits.y) cidx = 1u;

    float texel_cm = (cidx == 0u) ? 2.5f : ((cidx == 1u) ? 9.5f : 32.0f);
    float slope_n = 0.75f + 1.5f * (1.0f - clamp(ndl, 0.0f, 1.0f));
    float3 biased_wp = world_pos + world_normal * (texel_cm * slope_n);
    float4 sc = frame.cascade_view_proj[cidx] * float4(biased_wp, 1.0f);
    float3 ndc = sc.xyz / max(abs(sc.w), 1e-5f);
    float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (uv.x <= 0.01f || uv.x >= 0.99f || uv.y <= 0.01f || uv.y >= 0.99f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
        if (cidx < 2u) {
            cidx++;
            texel_cm = (cidx == 1u) ? 9.5f : 32.0f;
            biased_wp = world_pos + world_normal * (texel_cm * slope_n);
            sc = frame.cascade_view_proj[cidx] * float4(biased_wp, 1.0f);
            ndc = sc.xyz / max(abs(sc.w), 1e-5f);
            uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
            if (uv.x <= 0.01f || uv.x >= 0.99f || uv.y <= 0.01f || uv.y >= 0.99f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
                return 1.0f;
            }
        } else {
            return 1.0f;
        }
    }
    constexpr sampler shadow_samp(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
    float cascade_bias_scale = (cidx == 0u) ? 0.55f : ((cidx == 1u) ? 0.85f : 1.35f);
    float bias = (frame.shadow_params.y + (1.0f - clamp(ndl, 0.0f, 1.0f)) * frame.shadow_params.y * 1.8f) * cascade_bias_scale;
    float z = ndc.z - bias;
    float radius = frame.shadow_params.z * ((cidx == 0u) ? 2.4f : ((cidx == 1u) ? 2.0f : 1.6f));
    float ang = fract(52.9829189f * fract(dot(floor(frag_xy), float2(0.06711056f, 0.00583715f)))) * 6.2831853f;
    float ca = cos(ang), sa = sin(ang);
    const float2 poisson[16] = {
        float2(-0.94201624f, -0.39906216f), float2( 0.94558609f, -0.76890725f),
        float2(-0.09418410f, -0.92938870f), float2( 0.34495938f,  0.29387760f),
        float2(-0.91588581f,  0.45771432f), float2(-0.81544232f, -0.87912464f),
        float2(-0.38277543f,  0.27676845f), float2( 0.97484398f,  0.75648379f),
        float2( 0.44323325f, -0.97511554f), float2( 0.53742981f, -0.47373420f),
        float2(-0.26496911f, -0.41893023f), float2( 0.79197514f,  0.19090188f),
        float2(-0.24188840f,  0.99706507f), float2(-0.81409955f,  0.91437590f),
        float2( 0.19984126f,  0.78641367f), float2( 0.14383161f, -0.14100790f)
    };
    float vis = 0.0f;
    for (int i = 0; i < 16; ++i) {
        float2 p = poisson[i];
        float2 rot = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        vis += shadow_arr.sample_compare(shadow_samp, uv + rot * radius, cidx, z);
    }
    return vis * (1.0f / 16.0f);
}

static inline float CustomSampleLocalSpotShadow(depth2d_array<float> local_shadow_arr,
                                                constant CustomGpuFrameConstants& frame,
                                                uint slot, float3 world_pos, float ndl) {
    if (slot >= 4u) return 1.0f;
    float4 sc = frame.spot_shadow_vp[slot] * float4(world_pos, 1.0f);
    if (sc.w <= 1e-4f) return 1.0f;
    float3 ndc = sc.xyz / sc.w;
    float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (uv.x <= 0.01f || uv.x >= 0.99f || uv.y <= 0.01f || uv.y >= 0.99f || ndc.z <= 0.0f || ndc.z >= 1.0f) return 1.0f;
    constexpr sampler lsamp(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
    float z = ndc.z - (0.0012f + (1.0f - clamp(ndl, 0.0f, 1.0f)) * 0.0025f);
    float texel = 1.0f / 512.0f;
    float vis = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            vis += local_shadow_arr.sample_compare(lsamp, uv + float2(dx, dy) * texel, slot, z);
        }
    }
    return vis * (1.0f / 9.0f);
}

static inline float CustomSamplePointShadowPCF(depthcube_array<float> point_shadow_arr,
                                               CustomPointShadowUniforms psu,
                                               uint slot, float3 world_pos, float3 light_pos, float radius) {
    if (slot >= 4u) return 1.0f;
    float3 dvec = world_pos - light_pos;
    float3 ad = abs(dvec);
    float z_eye = max(ad.x, max(ad.y, ad.z));
    float near_z = max(psu.near_far_cnt.x, 1.0f);
    float far_z = max(radius, near_z + 1.0f);
    if (z_eye <= near_z || z_eye >= far_z) return 1.0f;
    float z_ndc = (far_z / (far_z - near_z)) - (far_z * near_z / (far_z - near_z)) / z_eye;
    float z_cmp = clamp(z_ndc - psu.near_far_cnt.y, 0.0f, 1.0f);
    constexpr sampler psamp(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
    float spread = z_eye * 0.008f;
    const float3 offs[8] = {
        float3( 1, 1, 1), float3(-1, 1, 1), float3( 1,-1, 1), float3(-1,-1, 1),
        float3( 1, 1,-1), float3(-1, 1,-1), float3( 1,-1,-1), float3(-1,-1,-1)
    };
    float vis = 0.0f;
    for (int i = 0; i < 8; ++i) {
        vis += point_shadow_arr.sample_compare(psamp, dvec + offs[i] * spread, slot, z_cmp);
    }
    return vis * 0.125f;
}

static inline CustomPbrMRTOut CustomShadeFullPbr(CustomPbrVSOut in,
                                                 constant CustomGpuFrameConstants& frame,
                                                 constant CustomGpuDrawUniforms& draw,
                                                 CustomPointShadowUniforms point_shadow_u,
                                                 CustomSurfaceCacheUniforms surface_cache_u,
                                                 constant GpuMpcUniforms& mpc,
                                                 constant CustomMatParamBlock& inst_p,
                                                 CustomGpuRvtUniforms rvt_u,
                                                 texture2d<uint> rvt_page_table_tex,
                                                 texture2d<float> rvt_physical_atlas_tex,
                                                 texture2d<float> albedo_tex,
                                                 depth2d_array<float> shadow_arr,
                                                 texture2d<float> normal_tex,
                                                 texture2d<float> rough_tex,
                                                 depth2d_array<float> local_shadow_arr,
                                                 texturecube<float> sky_ibl_cubemap,
                                                 texture2d<float> brdf_lut,)";
    for (size_t s = 1; s < core.texture_slots.size(); ++s) {
        ss << "\n                                                 texture2d<float> mat_tex_" << s << ",";
    }
    ss << R"(
                                                 depthcube_array<float> point_shadow_arr,
                                                 texture3d<float> probe_sh0_tex,
                                                 texture3d<float> probe_sh1_tex,
                                                 texture3d<float> probe_sh2_tex,
                                                 texture3d<float> probe_sh3_tex,
                                                 sampler linear_samp) {
    float3 to_cam = frame.camera_pos.xyz - in.world_pos;
    float dist_cm = length(to_cam);
    float3 V = to_cam / max(dist_cm, 1e-4f);
    float time_s = frame.camera_pos.w;
    float3 N = normalize(in.world_normal);
    if (dot(N, V) < -0.05f) N = -N;

    if (draw.material_flags.x > 0.5f) {
        float3 nm = normal_tex.sample(linear_samp, in.uv).xyz * 2.0f - 1.0f;
        if (dot(nm, nm) > 1e-4f) {
            if (abs(in.world_tangent.w) > 0.5f) {
                float3 T = in.world_tangent.xyz - N * dot(in.world_tangent.xyz, N);
                float tlen = dot(T, T);
                if (tlen > 1e-8f) {
                    T *= rsqrt(tlen);
                    float3 B = cross(N, T) * in.world_tangent.w;
                    N = normalize(T * nm.x + B * nm.y + N * nm.z);
                } else {
                    N = CustomPerturbNormal(N, in.world_pos, in.uv, nm);
                }
            } else {
                N = CustomPerturbNormal(N, in.world_pos, in.uv, nm);
            }
        }
    }

    FMaterialInput mi;
    mi.uv = in.uv;
    mi.vertex_color = in.color;
    mi.world_normal = N;
    mi.view_dir = V;
    mi.world_pos = in.world_pos;
    mi.object_pos = draw.model[3].xyz;
    mi.camera_pos = frame.camera_pos.xyz;
    mi.time = time_s;
    mi.per_instance_random = draw.extra_params.y;
    mi.view_depth = dist_cm;

    FMaterialParams mat_p = ResolveCustomMatParams(inst_p);
    FMaterialOutput mo = EvaluateMaterial(mi, mat_p, mpc, rvt_u, rvt_page_table_tex, rvt_physical_atlas_tex, albedo_tex)";
    for (size_t s = 1; s < core.texture_slots.size(); ++s) {
        ss << ", mat_tex_" << s;
    }
    ss << R"(, linear_samp);

    if (draw.extra_params.x > 0.0f && mo.opacity < draw.extra_params.x) discard_fragment();

    float3 albedo = clamp(mo.base_color, 0.0f, 4.0f);
    float rough = clamp(mo.roughness, 0.18f, 0.98f);
    float metallic = clamp(mo.metallic, 0.0f, 0.85f);
    float mat_ao = clamp(mo.ambient_occlusion, 0.05f, 1.0f);
)";
    if (!graph.Metallic.IsValid() && !graph.Roughness.IsValid()) {
        ss << R"(
    if (draw.material_flags.y > 3.5f) {
        float2 rm = rough_tex.sample(linear_samp, in.uv).rg;
        rough = clamp(rm.r, 0.20f, 0.98f);
        metallic = clamp(rm.g, 0.0f, 0.90f);
    } else if (draw.material_flags.y > 2.5f) {
        float3 orm = rough_tex.sample(linear_samp, in.uv).rgb;
        mat_ao *= clamp(orm.r, 0.15f, 1.0f);
        rough = clamp(orm.g, 0.20f, 0.98f);
        metallic = clamp(orm.b, 0.0f, 0.90f);
    } else if (draw.material_flags.y > 1.5f) {
        float3 mra = rough_tex.sample(linear_samp, in.uv).rgb;
        float met_scale = (draw.material_params.y > 0.01f) ? draw.material_params.y : 0.38f;
        metallic = clamp(mra.r * met_scale, 0.0f, 0.55f);
        rough = clamp(max(mra.g, 0.36f), 0.36f, 0.98f);
        mat_ao *= clamp(mra.b, 0.15f, 1.0f);
    } else if (draw.material_flags.y > 0.5f) {
        rough = clamp(rough_tex.sample(linear_samp, in.uv).g, 0.18f, 0.98f);
    }
)";
    }
    ss << R"(
    albedo *= mix(1.0f, mat_ao, 0.55f);
    float ndv = max(dot(N, V), 0.001f);
    float dielectric_f0 = 0.08f * saturate(mo.specular);
    float3 F0 = mix(float3(dielectric_f0), albedo, metallic);

    float3 L = normalize(frame.sun_dir.xyz);
    float3 H = normalize(V + L);
    float ndl = max(dot(N, L), 0.0f);
    float ndh = max(dot(N, H), 0.0f);
    float vdh = max(dot(V, H), 0.0f);
    float3 F = F0 + (1.0f - F0) * pow(1.0f - vdh, 5.0f);
    float D = CustomD_GGX(ndh, rough);
    float G = CustomG_Smith(ndv, ndl, rough);
    float3 spec = (D * G * F) / max(4.0f * ndv * ndl, 0.001f);
    float3 kD = (1.0f - F) * (1.0f - metallic);
    float3 radiance = frame.sun_color.rgb * frame.sun_dir.w * 1.35f;
    float shadow = CustomSampleCascadeShadow(shadow_arr, frame, in.world_pos, N, dist_cm, ndl, in.position.xy);
    float3 color = (kD * albedo / 3.14159265f + spec) * radiance * ndl * shadow;
)";
    if (graph.shading_model == EMaterialShadingModel::Anisotropic) {
        ss << R"(
    // Anisotropic GGX specular lobe (brushed metal / hair)
    {
        float3 ref_up = (abs(N.z) < 0.99f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 T_aniso = normalize(cross(ref_up, N));
        float3 B_aniso = cross(N, T_aniso);
        float a_base = rough * rough;
        float ax = max(a_base * (1.0f + mo.anisotropy), 0.02f);
        float ay = max(a_base * (1.0f - mo.anisotropy), 0.02f);
        float D_aniso = CustomD_GGX_Aniso(ndh, dot(T_aniso, H), dot(B_aniso, H), ax, ay);
        float3 aniso_spec = (D_aniso * G * F) / max(4.0f * ndv * ndl, 0.001f);
        color = (kD * albedo / 3.14159265f + aniso_spec) * radiance * ndl * mix(0.08f, 1.0f, shadow);
    }
)";
    } else if (graph.shading_model == EMaterialShadingModel::ClearCoat) {
        ss << R"(
    // Dual-Lobe Clear-Coat GGX specular (automotive paint / lacquered surfaces)
    {
        float cc = max(mo.clear_coat, 0.0f);
        float cc_r = clamp(mo.clear_coat_roughness, 0.04f, 0.95f);
        float F_cc = (0.04f + 0.96f * pow(1.0f - vdh, 5.0f)) * cc;
        float D_cc = CustomD_GGX(ndh, cc_r);
        float G_cc = CustomG_Smith(ndv, ndl, cc_r);
        float3 cc_spec = float3((D_cc * G_cc * F_cc) / max(4.0f * ndv * ndl, 0.001f));
        color = color * (1.0f - F_cc * 0.65f) + cc_spec * radiance * ndl * mix(0.08f, 1.0f, shadow);
    }
)";
    } else if (graph.shading_model == EMaterialShadingModel::Subsurface) {
        ss << R"(
    // Subsurface Scattering wrap-diffuse & back-scatter transmission (skin / foliage / wax)
    {
        float wrap_ndl = max((dot(N, L) + 0.5f) / 1.5f, 0.0f);
        float back_scatter = pow(saturate(dot(V, -L + N * 0.4f)), 3.0f);
        float3 sss_tint = (dot(mo.subsurface_color, mo.subsurface_color) > 1e-4f) ? mo.subsurface_color : (albedo * float3(1.0f, 0.45f, 0.32f));
        color += sss_tint * radiance * (wrap_ndl * 0.35f + back_scatter * 0.55f) * mix(0.25f, 1.0f, shadow);
    }
)";
    } else if (graph.shading_model == EMaterialShadingModel::LayeredSubstrate) {
        ss << R"(
    // Multi-Slab Layered Substrate BSDF (base slab + top dielectric/metallic layer + transmittance + velvet sheen/fuzz)
    {
        float w2 = saturate(mo.second_layer_weight);
        float r2 = clamp(mo.second_layer_roughness, 0.04f, 0.98f);
        float3 c2 = clamp(mo.second_layer_base_color, 0.0f, 4.0f);
        float3 F0_top = mix(float3(0.04f), c2, metallic * 0.5f);
        float3 F_top = F0_top + (1.0f - F0_top) * pow(1.0f - vdh, 5.0f);
        float D_top = CustomD_GGX(ndh, r2);
        float G_top = CustomG_Smith(ndv, ndl, r2);
        float3 spec_top = (D_top * G_top * F_top) / max(4.0f * ndv * ndl, 0.001f);
        float3 top_diff = (1.0f - F_top) * c2 / 3.14159265f;
        float3 top_slab = (top_diff + spec_top) * radiance * ndl * mix(0.08f, 1.0f, shadow);
        float3 transmittance = (1.0f - F_top * w2) * exp(-w2 * 0.35f);
        color = color * transmittance + top_slab * w2;

        float fuzz_mag = dot(mo.fuzz_color, mo.fuzz_color);
        if (fuzz_mag > 1e-6f) {
            float fuzz_r = clamp(mo.fuzz_roughness, 0.08f, 1.0f);
            float inv_fr = 1.0f / fuzz_r;
            float sin2h = max(1.0f - ndh * ndh, 1e-4f);
            float D_sheen = (2.0f + inv_fr) * pow(sin2h, inv_fr * 0.5f) / (2.0f * 3.14159265f);
            float vis_sheen = 1.0f / max(4.0f * (ndv + ndl - ndv * ndl), 0.1f);
            color += mo.fuzz_color * (D_sheen * vis_sheen) * radiance * ndl * mix(0.08f, 1.0f, shadow);
        }
    }
)";
    } else if (graph.shading_model == EMaterialShadingModel::HairStrand) {
        ss << R"(
    // Kajiya-Kay / Marschner Dual-Highlight Hair Strand BSDF (R + TT + TRT lobes)
    {
        float3 ref_axis = (abs(N.z) < 0.99f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 T_hair = normalize(ref_axis - N * dot(ref_axis, N));
        float sin_tl = clamp(dot(T_hair, L), -1.0f, 1.0f);
        float sin_tv = clamp(dot(T_hair, V), -1.0f, 1.0f);
        float cos_tl = sqrt(max(1.0f - sin_tl * sin_tl, 1e-4f));
        float cos_tv = sqrt(max(1.0f - sin_tv * sin_tv, 1e-4f));
        float sin_th = (sin_tl + sin_tv) * 0.5f;
        float cos_td = sqrt(max(1.0f - pow((sin_tl - sin_tv) * 0.5f, 2.0f), 1e-4f));

        float3 L_perp = L - T_hair * sin_tl;
        float3 V_perp = V - T_hair * sin_tv;
        float lp_len = max(length(L_perp), 1e-4f);
        float vp_len = max(length(V_perp), 1e-4f);
        float cos_phi = clamp(dot(L_perp / lp_len, V_perp / vp_len), -1.0f, 1.0f);

        float beta_r = max(rough * 0.45f, 0.08f);
        float beta_tt = max(rough * 0.35f, 0.07f);
        float beta_trt = max(rough * 0.95f, 0.16f);

        float mr = exp(-pow(sin_th + 0.087f, 2.0f) / max(2.0f * beta_r * beta_r, 1e-4f));
        float mtt = exp(-pow(sin_th - 0.043f, 2.0f) / max(2.0f * beta_tt * beta_tt, 1e-4f));
        float mtrt = exp(-pow(sin_th - 0.130f, 2.0f) / max(2.0f * beta_trt * beta_trt, 1e-4f));

        float fres_hair = 0.046f + 0.954f * pow(1.0f - clamp(cos_td, 0.0f, 1.0f), 5.0f);
        float az_r = 0.25f * sqrt(max(0.5f + 0.5f * cos_phi, 0.0f));
        float az_tt = pow(max(0.5f - 0.5f * cos_phi, 0.0f), 3.0f);
        float az_trt = 0.35f + 0.65f * pow(max(0.5f + 0.5f * cos_phi, 0.0f), 2.0f);

        float3 lobe_R = float3(fres_hair * mr * az_r);
        float3 lobe_TT = sqrt(max(albedo, float3(0.01f))) * ((1.0f - fres_hair) * mtt * az_tt * 0.65f);
        float3 lobe_TRT = (albedo * albedo) * ((1.0f - fres_hair) * mtrt * az_trt * 0.85f);
        float3 hair_diff = albedo * ((cos_tl * 0.45f + 0.15f) / 3.14159265f);
        color = (hair_diff + (lobe_R + lobe_TT + lobe_TRT) * (cos_tl * cos_tv + 0.15f)) * radiance * mix(0.12f, 1.0f, shadow);
    }
)";
    }
    ss << R"(

    // Point Lights (with optional 512x512x6 omnidirectional shadow cubemaps)
    uint pl_cnt = min(uint(frame.post_params.w), 16u);
    uint pt_shadow_cnt = min(uint(point_shadow_u.near_far_cnt.z), 4u);
    for (uint i = 0; i < pl_cnt; ++i) {
        float3 to_l = frame.point_lights[i].pos_radius.xyz - in.world_pos;
        float dist = length(to_l);
        float radius = max(frame.point_lights[i].pos_radius.w, 1.0f);
        if (dist < radius) {
            float3 pl = to_l / max(dist, 1e-4f);
            float att = clamp(1.0f - (dist / radius), 0.0f, 1.0f);
            att *= att;
            float p_ndl = max(dot(N, pl), 0.0f);
            float p_vis = 1.0f;
            if (pt_shadow_cnt > 0u) {
                int4 sv = point_shadow_u.light_to_slot[i >> 2u];
                int pslot = (i & 3u) == 0u ? sv.x : ((i & 3u) == 1u ? sv.y : ((i & 3u) == 2u ? sv.z : sv.w));
                if (pslot >= 0 && uint(pslot) < pt_shadow_cnt) {
                    p_vis = CustomSamplePointShadowPCF(point_shadow_arr, point_shadow_u, uint(pslot),
                                                       in.world_pos, frame.point_lights[i].pos_radius.xyz, radius);
                }
            }
            color += (albedo / 3.14159265f) * frame.point_lights[i].color_inten.rgb * (frame.point_lights[i].color_inten.w * 0.0005f * att) * p_ndl * p_vis;
        }
    }

    // Spot Lights
    uint sl_cnt = min(uint(frame.cascade_splits.w), 8u);
    uint local_shadow_cnt = min(uint(frame.pp_fade_sss.w), 4u);
    for (uint i = 0; i < sl_cnt; ++i) {
        float3 to_l = frame.spot_lights[i].pos_radius.xyz - in.world_pos;
        float dist = length(to_l);
        float radius = max(frame.spot_lights[i].pos_radius.w, 1.0f);
        if (dist < radius) {
            float3 sl = to_l / max(dist, 1e-4f);
            float cos_theta = dot(-sl, normalize(frame.spot_lights[i].dir_cos_outer.xyz));
            float cos_outer = frame.spot_lights[i].dir_cos_outer.w;
            float cos_inner = max(frame.spot_lights[i].cos_inner_pad.x, cos_outer + 0.001f);
            float cone = clamp((cos_theta - cos_outer) / (cos_inner - cos_outer), 0.0f, 1.0f);
            if (cone > 0.0f) {
                float att = clamp(1.0f - (dist / radius), 0.0f, 1.0f);
                att = att * att * cone * cone;
                float s_ndl = max(dot(N, sl), 0.0f);
                float s_vis = 1.0f;
                int shadow_slot = int(round(frame.spot_lights[i].cos_inner_pad.y));
                if (shadow_slot >= 0 && uint(shadow_slot) < local_shadow_cnt) {
                    s_vis = CustomSampleLocalSpotShadow(local_shadow_arr, frame, uint(shadow_slot), in.world_pos, s_ndl);
                }
                color += (albedo / 3.14159265f) * frame.spot_lights[i].color_inten.rgb * (frame.spot_lights[i].color_inten.w * 0.0008f * att) * s_ndl * s_vis;
            }
        }
    }

    // Physically-Based Split-Sum HDR Sky Cubemap IBL + 3D World-Space Surface-Cache GI & Indoor Sky Occlusion
    constexpr sampler ibl_cube_samp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    constexpr sampler brdf_samp(coord::normalized, address::clamp_to_edge, filter::linear);
    float sky_occ = 1.0f;
    float3 sc_bounce = float3(0.0f);
    if (surface_cache_u.bounds_min.w > 0.5f) {
        float3 sc_ext = max(surface_cache_u.bounds_max.xyz - surface_cache_u.bounds_min.xyz, float3(1.0f));
        float3 sc_uvw = (in.world_pos - surface_cache_u.bounds_min.xyz) / sc_ext;
        if (all(sc_uvw >= float3(0.0f)) && all(sc_uvw <= float3(1.0f))) {
            float3 cuv = clamp(sc_uvw, float3(0.01f), float3(0.99f));
            float4 sh0 = probe_sh0_tex.sample(brdf_samp, cuv);
            float4 sh1 = probe_sh1_tex.sample(brdf_samp, cuv);
            float4 sh2 = probe_sh2_tex.sample(brdf_samp, cuv);
            float4 sh3 = probe_sh3_tex.sample(brdf_samp, cuv);
            sky_occ = mix(1.0f, clamp(sh0.a, 0.08f, 1.0f), clamp(surface_cache_u.bounds_max.w, 0.0f, 1.0f));
            sc_bounce = max(sh0.rgb + sh1.rgb * N.x + sh2.rgb * N.y + sh3.rgb * N.z, float3(0.0f));
        }
    }
    float sky_i = clamp(frame.sun_color.w, 0.35f, 4.0f);
    float sky_diff_scale = mix(0.32f, 0.50f, clamp((sky_i - 1.0f) / 3.0f, 0.0f, 1.0f));
    float sky_spec_scale = mix(0.22f, 0.34f, clamp((sky_i - 1.0f) / 3.0f, 0.0f, 1.0f));
    float3 R_env = reflect(-V, N);
    float3 sky_irrad = sky_ibl_cubemap.sample(ibl_cube_samp, N, level(4.0f)).rgb;
    float3 spec_env = sky_ibl_cubemap.sample(ibl_cube_samp, R_env, level(rough * 4.0f)).rgb;
    if (frame.reflection_probe.w > 0.001f) {
        spec_env = mix(spec_env, frame.reflection_probe.rgb * frame.pp_fade_color.w, clamp(frame.reflection_probe.w, 0.0f, 1.0f));
    }
    float2 brdf = brdf_lut.sample(brdf_samp, float2(clamp(ndv, 0.01f, 0.99f), clamp(rough, 0.02f, 0.99f))).rg;
    float3 F_ibl = F0 + (max(float3(1.0f - rough), F0) - F0) * pow(clamp(1.0f - ndv, 0.0f, 1.0f), 5.0f);
    float3 kD_ibl = (1.0f - F_ibl) * (1.0f - metallic);
    float3 F90_ibl = mix(float3(saturate(50.0f * F0.g)), max(F0 * 1.5f, float3(0.08f)), metallic * saturate(rough * 1.4f));
    float rough_spec_occ = mix(1.0f, 0.14f, rough * rough);
    color += kD_ibl * albedo * sky_irrad * sky_diff_scale * sky_occ
           + spec_env * (F0 * brdf.x + F90_ibl * brdf.y * (1.0f - rough * 0.80f)) * rough_spec_occ * sky_spec_scale * mix(0.25f, 1.0f, sky_occ)
           + albedo * (1.0f - metallic * 0.65f) * sc_bounce * 0.24f
           + mo.emissive;

    if (surface_cache_u.bounds_min.w <= 0.5f && frame.pp_fade_sss.z > 0.001f) {
        float3 sh_irrad = max(frame.gi_sh[0].rgb + frame.gi_sh[1].rgb * N.x + frame.gi_sh[2].rgb * N.y + frame.gi_sh[3].rgb * N.z, float3(0.0f));
        color += albedo * (1.0f - metallic * 0.65f) * sh_irrad * frame.pp_fade_sss.z;
    }

    // Dielectric IOR refraction environment transmission when Refraction > 1.0
    if (mo.refraction > 1.001f) {
        float inv_ior = 1.0f / clamp(mo.refraction, 1.0f, 2.5f);
        float3 R_refr = refract(-V, N, inv_ior);
        float3 refr_env = sky_ibl_cubemap.sample(ibl_cube_samp, R_refr, level(rough * 2.0f)).rgb;
        float refr_fres = pow(1.0f - ndv, 3.0f);
        float trans_w = clamp((1.0f - mo.opacity) + refr_fres * 0.25f, 0.0f, 0.85f);
        color = mix(color, refr_env * mix(float3(1.0f), albedo, 0.35f), trans_w);
    }

    // Volumetric Height Fog
    if ((uint(frame.jitter_params.w) & 16u) != 0u) {
        float start_dist_cm = frame.fog_params.w;
        float eff_dist_m = max(dist_cm - start_dist_cm, 0.0f) * 0.01f;
        float fog_density = (frame.fog_params.x > 1e-5f) ? frame.fog_params.x : 0.00010f;
        float fog_hfalloff = (frame.fog_params.y > 1e-5f) ? frame.fog_params.y : 0.00022f;
        float fog_max_op = (frame.fog_params.z > 1e-4f) ? frame.fog_params.z : 0.24f;
        float height_falloff = exp(-max(in.world_pos.z, 0.0f) * fog_hfalloff);
        float fog = 1.0f - exp(-eff_dist_m * (fog_density + fog_density * 0.5f * height_falloff));
        float mie_phase = pow(max(dot(-V, L), 0.0f), 8.0f);
        float3 base_fog_col = (frame.fog_params.x > 1e-5f) ? frame.fog_color.rgb : float3(0.58f, 0.72f, 0.86f);
        float3 fog_col = mix(base_fog_col, frame.sun_color.rgb * 0.90f, mie_phase * 0.25f);
        color = mix(color, fog_col, clamp(fog, 0.0f, fog_max_op));
    }

    CustomPbrMRTOut o;
)";
    if (graph.shading_model == EMaterialShadingModel::Unlit) {
        ss << "    color = albedo + mo.emissive;\n";
    }
    ss << R"(    o.hdr_color = float4(color, clamp(mo.opacity * draw.base_color.a, 0.0f, 1.0f));
    o.normal_rough = float4(N * 0.5f + 0.5f, rough);
    return o;
}

fragment CustomPbrMRTOut custom_pbr_fs(CustomPbrVSOut in [[stage_in]],
                                       constant CustomGpuFrameConstants& frame [[buffer(0)]],
                                       constant CustomGpuDrawUniforms& draw [[buffer(1)]],
                                       constant CustomPointShadowUniforms& point_shadow_u [[buffer(8)]],
                                       constant CustomSurfaceCacheUniforms& surface_cache_u [[buffer(9)]],
                                       constant GpuMpcUniforms& mpc [[buffer(10)]],
                                       constant CustomMatParamBlock& inst_p [[buffer(11)]],
                                       constant CustomGpuRvtUniforms& rvt_u [[buffer(12)]],
                                       texture2d<float> albedo_tex [[texture(0)]],
                                       depth2d_array<float> shadow_arr [[texture(1)]],
                                       texture2d<float> normal_tex [[texture(2)]],
                                       texture2d<float> rough_tex [[texture(3)]],
                                       depth2d_array<float> local_shadow_arr [[texture(4)]],
                                       texturecube<float> sky_ibl_cubemap [[texture(8)]],
                                       texture2d<float> brdf_lut [[texture(9)]],)";
    for (size_t s = 1; s < core.texture_slots.size(); ++s) {
        ss << "\n                                       texture2d<float> mat_tex_" << s << " [[texture(" << (9 + s) << ")]],";
    }
    ss << R"(
                                       depthcube_array<float> point_shadow_arr [[texture(17)]],
                                       texture3d<float> probe_sh0_tex [[texture(18)]],
                                       texture3d<float> probe_sh1_tex [[texture(19)]],
                                       texture3d<float> probe_sh2_tex [[texture(20)]],
                                       texture3d<float> probe_sh3_tex [[texture(21)]],
                                       texture2d<uint> rvt_page_table_tex [[texture(22)]],
                                       texture2d<float> rvt_physical_atlas_tex [[texture(23)]],
                                       sampler linear_samp [[sampler(0)]]) {
    return CustomShadeFullPbr(in, frame, draw, point_shadow_u, surface_cache_u, mpc, inst_p,
                              rvt_u, rvt_page_table_tex, rvt_physical_atlas_tex,
                              albedo_tex, shadow_arr, normal_tex, rough_tex, local_shadow_arr,
                              sky_ibl_cubemap, brdf_lut)";
    for (size_t s = 1; s < core.texture_slots.size(); ++s) {
        ss << ", mat_tex_" << s;
    }
    ss << R"(, point_shadow_arr, probe_sh0_tex, probe_sh1_tex, probe_sh2_tex, probe_sh3_tex, linear_samp);
}

// Metal 3 Bindless Indirect-Compatible Fragment Entry Point (supportIndirectCommandBuffers = YES)
struct CustomIndirectTexRef {
    texture2d<float> tex;
};
struct CustomIndirectTexIndices {
    uint albedo_idx;
    uint normal_idx;
    uint rough_idx;
    uint flags;
    uint custom_tex[8];
};
struct CustomVsmGpuUniforms {
    float4x4 clipmap_vp[4];
    float4   clipmap_extents;
    uint4    params;
};
struct CustomIndirectSceneArgs {
    device const uint*                   clustered_lights;
    device const uint2*                  cluster_grid;
    device const uint*                   cluster_indices;
    device const uint*                   vsm_page_table;
    device const CustomIndirectTexRef*   bindless_tex;
    device const CustomIndirectTexIndices* tex_indices;
    constant CustomMatParamBlock*        custom_params;
    constant GpuMpcUniforms*             mpc_ptr;
    depth2d_array<float>                 shadow_arr;
    depth2d_array<float>                 local_shadow_arr;
    texture2d<float>                     scene_color_tex;
    depth2d<float>                       scene_depth_tex;
    depth2d<float>                       vsm_atlas_tex;
    texturecube<float>                   sky_ibl_cubemap;
    texture2d<float>                     brdf_lut;
    depthcube_array<float>               point_shadow_arr;
    texture3d<float>                     probe_sh0_tex;
    texture3d<float>                     probe_sh1_tex;
    texture3d<float>                     probe_sh2_tex;
    texture3d<float>                     probe_sh3_tex;
    texture2d<uint>                      rvt_page_table_tex;
    texture2d<float>                     rvt_physical_atlas_tex;
    uint4                                cluster_info;
    CustomVsmGpuUniforms                 vsm_u;
    CustomPointShadowUniforms            point_shadow_u;
    CustomSurfaceCacheUniforms           surface_cache_u;
    CustomGpuRvtUniforms                 rvt_u;
};
struct CustomPbrIndirectVSOut {
    float4 position [[position]];
    float3 world_pos;
    float3 world_normal;
    float4 world_tangent;
    float2 uv;
    float4 color;
    uint   draw_id [[flat]];
};
fragment CustomPbrMRTOut custom_pbr_indirect_fs(CustomPbrIndirectVSOut in [[stage_in]],
                                                constant CustomGpuFrameConstants& frame [[buffer(0)]],
                                                constant CustomGpuDrawUniforms& draw [[buffer(1)]],
                                                constant CustomIndirectSceneArgs& scene [[buffer(2)]]) {
    constexpr sampler linear_samp(filter::linear, mip_filter::linear, max_anisotropy(4), address::repeat);
    CustomIndirectTexIndices ti = scene.tex_indices[in.draw_id];
    CustomPbrVSOut base_in;
    base_in.position = in.position;
    base_in.world_pos = in.world_pos;
    base_in.world_normal = in.world_normal;
    base_in.world_tangent = in.world_tangent;
    base_in.uv = in.uv;
    base_in.color = in.color;
    return CustomShadeFullPbr(base_in, frame, draw, scene.point_shadow_u, scene.surface_cache_u,
                              *scene.mpc_ptr, scene.custom_params[in.draw_id],
                              scene.rvt_u, scene.rvt_page_table_tex, scene.rvt_physical_atlas_tex,
                              scene.bindless_tex[ti.albedo_idx].tex, scene.shadow_arr,
                              scene.bindless_tex[ti.normal_idx].tex, scene.bindless_tex[ti.rough_idx].tex,
                              scene.local_shadow_arr, scene.sky_ibl_cubemap, scene.brdf_lut)";
    for (size_t s = 1; s < core.texture_slots.size(); ++s) {
        size_t cidx = std::min<size_t>(s, 7u);
        ss << ", scene.bindless_tex[ti.custom_tex[" << cidx << "]].tex";
    }
    ss << R"(, scene.point_shadow_arr, scene.probe_sh0_tex, scene.probe_sh1_tex, scene.probe_sh2_tex, scene.probe_sh3_tex, linear_samp);
}
)";
    core.source = ss.str();
    core.hash = Fnv1a64(core.source);
    return core;
}

FCompiledMaterialShader CompileMaterialGraphFullPbrGlsl(
    const UMaterialGraph& graph,
    const std::unordered_map<std::string, float>* scalar_overrides,
    const std::unordered_map<std::string, std::array<float, 4>>* vector_overrides,
    const std::unordered_map<std::string, bool>* static_switch_overrides) {
    CompilerContext ctx(graph, EShaderTargetLang::VulkanGLSL, static_switch_overrides);
    FCompiledMaterialShader core = ctx.Compile();
    if (!core.ok) return core;

    std::ostringstream ss;
    ss << core.source << "\n";
    ss << "FMaterialParams BuildDefaultMatParams() {\n";
    ss << "    FMaterialParams mp;\n";
    const auto& plist = ctx.Params();
    core.param_slots.clear();
    if (plist.empty()) {
        ss << "    mp._pad0 = 0.0;\n";
    } else {
        for (size_t i = 0; i < plist.size(); ++i) {
            const auto& p = plist[i];
            FCompiledMaterialParamSlot ps{};
            ps.original_name = p.original_name;
            ps.slot_index = static_cast<uint32_t>(i);
            ps.is_vector = (p.type != EValueType::Float1);
            if (p.type == EValueType::Float1) {
                float v = p.default_vals[0];
                if (scalar_overrides) {
                    auto it = scalar_overrides->find(p.original_name);
                    if (it != scalar_overrides->end()) v = it->second;
                }
                ps.default_vals[0] = v;
                ss << "    mp." << p.ident << " = " << FormatFloat(v) << ";\n";
            } else {
                float r = p.default_vals[0], g = p.default_vals[1], b = p.default_vals[2], a = 1.0f;
                if (vector_overrides) {
                    auto it = vector_overrides->find(p.original_name);
                    if (it != vector_overrides->end()) {
                        r = it->second[0]; g = it->second[1]; b = it->second[2]; a = it->second[3];
                    }
                }
                ps.default_vals[0] = r; ps.default_vals[1] = g; ps.default_vals[2] = b; ps.default_vals[3] = a;
                ss << "    mp." << p.ident << " = vec4(" << FormatFloat(r) << ", " << FormatFloat(g)
                   << ", " << FormatFloat(b) << ", " << FormatFloat(a) << ");\n";
            }
            if (i < 31u) core.param_slots.push_back(std::move(ps));
        }
    }
    ss << "    return mp;\n";
    ss << "}\n\n";

    ss << R"(
struct VkMatPointLight {
    vec4 pos_radius;
    vec4 color_inten;
};

struct VkMatDrawUniforms {
    mat4 model;
    vec4 base_color;
    vec4 material_params;
    vec4 material_flags;
    vec4 extra_params;
};

layout(std140, set = 0, binding = 1) uniform LiveFrameUBO {
    mat4 view_proj;
    mat4 inv_view_proj;
    mat4 prev_view_proj;
    mat4 cascade_view_proj[3];
    vec4 cascade_splits;
    vec4 camera_pos;
    vec4 sun_dir;
    vec4 sun_color;
    vec4 sky_color;
    vec4 post_params;
    vec4 scene_tint;
    vec4 shadow_params;
    vec4 jitter_params;
    VkMatPointLight point_lights[16];
} u_frame;

layout(push_constant) uniform LiveDrawPush {
    VkMatDrawUniforms g_draw;
} u_push;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec4 v_color;
layout(location = 4) in vec2 v_ndc;
layout(location = 0) out vec4 o_color;

float VkMatD_GGX(float ndh, float rough) {
    float a = max(rough * rough, 0.002);
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * d * d, 1e-5);
}

float VkMatG_Smith(float ndv, float ndl, float rough) {
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float gv = ndv / (ndv * (1.0 - k) + k);
    float gl = ndl / (ndl * (1.0 - k) + k);
    return gv * gl;
}

vec3 VkMatEvalSky(vec3 dir) {
    vec3 sun_dir = normalize(u_frame.sun_dir.xyz);
    float sun_elev = clamp(sun_dir.z, -0.15, 1.0);
    float view_elev = max(dir.z, 0.0);
    const vec3 beta_R = vec3(5.8e-3, 13.5e-3, 33.1e-3);
    const float beta_M = 21.0e-3;
    float opt_view = 1.0 / (view_elev + 0.085);
    float opt_sun  = 1.0 / (max(sun_elev, 0.03) + 0.14);
    float cos_theta = dot(dir, sun_dir);
    float rayleigh_phase = 0.75 * (1.0 + cos_theta * cos_theta);
    const float g = 0.78;
    float g2 = g * g;
    float mie_phase = (1.0 - g2) / max(4.0 * 3.14159265 * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3), 1.5), 1e-4);
    vec3 tau_sun = exp(-(beta_R * 22.0 + vec3(beta_M * 6.0)) * opt_sun);
    vec3 tau_view = exp(-(beta_R * 18.0 + vec3(beta_M * 4.5)) * opt_view);
    vec3 scatter_R = beta_R * 26.0 * rayleigh_phase * (1.0 - tau_view);
    vec3 scatter_M = vec3(beta_M * 2.4) * (0.35 + mie_phase * 2.2) * (1.0 - exp(-beta_M * 6.5 * opt_view));
    vec3 sun_rad = u_frame.sun_color.rgb * mix(vec3(1.15, 0.65, 0.35), vec3(1.0), smoothstep(0.0, 0.35, sun_elev));
    vec3 sky = (scatter_R + scatter_M) * tau_sun * sun_rad * 1.15;
    float horizon_haze = pow(1.0 - view_elev, 4.5);
    sky += u_frame.sky_color.rgb * (0.14 + 0.28 * horizon_haze) * max(sun_elev + 0.22, 0.12);
    if (dir.z < 0.0) {
        vec3 warm_g = vec3(0.26, 0.26, 0.22) + sun_rad * (max(sun_elev, 0.0) * 0.16);
        vec3 deep_g = vec3(0.11, 0.13, 0.12);
        sky = mix(sky, mix(warm_g, deep_g, clamp(-dir.z * 2.5, 0.0, 1.0)), smoothstep(0.0, -0.14, dir.z));
    }
    return max(sky, vec3(0.0));
}

float VkMatSampleCsmPCF(vec3 wp, vec3 wn, float dist_cm, float ndl) {
    if (u_frame.cascade_splits.x <= 1.0 || u_frame.shadow_params.x < 0.5) return 1.0;
    int cidx = 2;
    if (dist_cm < u_frame.cascade_splits.x) cidx = 0;
    else if (dist_cm < u_frame.cascade_splits.y) cidx = 1;
    float texel_cm = (cidx == 0) ? 2.5 : ((cidx == 1) ? 9.5 : 32.0);
    vec3 biased_wp = wp + wn * (texel_cm * (0.75 + 1.5 * (1.0 - clamp(ndl, 0.0, 1.0))));
    vec4 sc = u_frame.cascade_view_proj[cidx] * vec4(biased_wp, 1.0);
    if (abs(sc.w) < 1e-5) return 1.0;
    vec3 ndc = sc.xyz / sc.w;
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0) return 1.0;
    float bias = max(u_frame.shadow_params.y, 0.0006) + (1.0 - clamp(ndl, 0.0, 1.0)) * 0.0018;
    float texel = (u_frame.shadow_params.z > 0.00001) ? u_frame.shadow_params.z : (1.0 / 1024.0);
    float vis = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float d = texture(u_shadow_csm, vec3(uv + vec2(dx, dy) * texel, float(cidx))).r;
            vis += (ndc.z - bias <= d) ? 1.0 : 0.0;
        }
    }
    return vis / 9.0;
}

void main() {
    vec3 to_cam = u_frame.camera_pos.xyz - v_world_pos;
    float dist_cm = length(to_cam);
    vec3 V = to_cam / max(dist_cm, 1e-4);
    vec3 N = normalize(v_world_normal);
    if (dot(N, V) < -0.05) N = -N;

    FMaterialInput min_in;
    min_in.uv = v_uv;
    min_in.vertex_color = v_color;
    min_in.world_normal = N;
    min_in.view_dir = V;
    min_in.world_pos = v_world_pos;
    min_in.object_pos = u_push.g_draw.model[3].xyz;
    min_in.camera_pos = u_frame.camera_pos.xyz;
    min_in.time = u_frame.post_params.z;
    min_in.per_instance_random = fract(sin(dot(min_in.object_pos.xy, vec2(12.9898, 78.233))) * 43758.5453);
    min_in.view_depth = dist_cm;

    FMaterialParams mp = BuildDefaultMatParams();
    FMaterialOutput mo = EvaluateMaterial(min_in, mp);

    if (u_push.g_draw.extra_params.x > 0.001 && mo.opacity < u_push.g_draw.extra_params.x) discard;

    vec3 albedo = clamp(mo.base_color * u_push.g_draw.base_color.rgb, 0.0, 4.0) * mix(1.0, mo.ambient_occlusion, 0.55);
    float rough = clamp(mo.roughness, 0.05, 0.98);
    float metallic = clamp(mo.metallic, 0.0, 1.0);
    vec3 F0 = mix(vec3(0.08 * clamp(mo.specular, 0.0, 1.0)), albedo, metallic);

    vec3 L = normalize(u_frame.sun_dir.xyz);
    vec3 H = normalize(V + L);
    float ndv = max(dot(N, V), 0.001);
    float ndl = max(dot(N, L), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float vdh = max(dot(V, H), 0.0);

    vec3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    vec3 spec = (VkMatD_GGX(ndh, rough) * VkMatG_Smith(ndv, ndl, rough) * F) / max(4.0 * ndv * ndl, 0.001);
    float brdf_x = clamp(1.0 - rough * 0.55 - (1.0 - ndv) * 0.35, 0.15, 0.96);
    float brdf_y = clamp(pow(1.0 - ndv, 4.0) * (1.0 - rough * 0.65), 0.0, 0.85);
    float Ess = clamp(brdf_x + brdf_y, 0.05, 1.0);
    float Ems = max(1.0 - Ess, 0.0);
    vec3 Favg = F0 + (1.0 - F0) / 21.0;
    vec3 FmsEms = (Ems * Favg) / max(vec3(1.0) - Favg * Ems, vec3(0.05));
    spec *= (1.0 + FmsEms);
    vec3 kD = (1.0 - F) * (1.0 - metallic);
    float shadow = VkMatSampleCsmPCF(v_world_pos, N, dist_cm, ndl);
    vec3 sun_rad = u_frame.sun_color.rgb * max(u_frame.sun_dir.w, 0.1) * 1.35;
    vec3 color = (kD * albedo / 3.14159265 + spec) * sun_rad * ndl * shadow;

    uint pl_cnt = min(uint(u_frame.post_params.w), 16u);
    for (uint i = 0u; i < pl_cnt; ++i) {
        vec3 to_l = u_frame.point_lights[i].pos_radius.xyz - v_world_pos;
        float d = length(to_l);
        float rad = max(u_frame.point_lights[i].pos_radius.w, 1.0);
        if (d < rad) {
            vec3 pl = to_l / max(d, 1e-4);
            float att = clamp(1.0 - d / rad, 0.0, 1.0);
            att *= att;
            float p_ndl = max(dot(N, pl), 0.0);
            vec3 prad = u_frame.point_lights[i].color_inten.rgb * (u_frame.point_lights[i].color_inten.w * 0.0005 * att);
            color += (albedo / 3.14159265) * prad * p_ndl;
        }
    }

    float sky_i = clamp(u_frame.sun_color.w, 0.35, 4.0);
    float sky_diff_scale = mix(0.32, 0.50, clamp((sky_i - 1.0) / 3.0, 0.0, 1.0));
    float sky_spec_scale = mix(0.22, 0.34, clamp((sky_i - 1.0) / 3.0, 0.0, 1.0));
    vec3 sky_zen = VkMatEvalSky(vec3(0.0, 0.0, 0.85));
    vec3 sky_hor = VkMatEvalSky(normalize(vec3(L.xy, 0.14)));
    vec3 sky_gnd = VkMatEvalSky(vec3(0.0, 0.0, -0.5));
    vec3 sky_irrad = mix(sky_gnd, mix(sky_hor, sky_zen, 0.35), clamp(N.z * 0.5 + 0.5, 0.0, 1.0)) * 1.45;
    vec3 R_env = reflect(-V, N);
    vec3 spec_env = mix(VkMatEvalSky(R_env), mix(sky_hor, sky_zen, clamp(R_env.z * 0.5 + 0.5, 0.0, 1.0)) * 1.35, clamp(0.35 + rough * 0.65, 0.0, 1.0));
    vec3 F_ibl = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0);
    vec3 kD_ibl = (1.0 - F_ibl) * (1.0 - metallic);
    vec3 F90_ibl = mix(vec3(clamp(50.0 * F0.g, 0.0, 1.0)), max(F0 * 1.5, vec3(0.08)), metallic * clamp(rough * 1.4, 0.0, 1.0));
    color += kD_ibl * albedo * sky_irrad * sky_diff_scale + spec_env * (F0 * brdf_x + F90_ibl * brdf_y * (1.0 - rough * 0.80)) * mix(1.0, 0.14, rough * rough) * sky_spec_scale + mo.emissive;
)";
    if (graph.shading_model == EMaterialShadingModel::Unlit) {
        ss << "    color = albedo + mo.emissive;\n";
    }
    ss << "    o_color = vec4(color, clamp(mo.opacity * u_push.g_draw.base_color.a, 0.0, 1.0));\n";
    ss << "}\n";

    core.source = ss.str();
    core.hash = Fnv1a64(core.source);
    return core;
}

FCompiledMaterialShader CompileMaterialGraphFullPbrHlsl(
    const UMaterialGraph& graph,
    const std::unordered_map<std::string, float>* scalar_overrides,
    const std::unordered_map<std::string, std::array<float, 4>>* vector_overrides,
    const std::unordered_map<std::string, bool>* static_switch_overrides) {
    CompilerContext ctx(graph, EShaderTargetLang::DirectX12HLSL, static_switch_overrides, true);
    FCompiledMaterialShader core = ctx.Compile();
    if (!core.ok) return core;

    std::ostringstream ss;
    ss << "#pragma pack_matrix(column_major)\n";
    ss << core.source << "\n";
    ss << "FMaterialParams BuildDefaultMatParams() {\n";
    ss << "    FMaterialParams mp = (FMaterialParams)0;\n";
    const auto& plist = ctx.Params();
    core.param_slots.clear();
    for (size_t i = 0; i < plist.size(); ++i) {
        const auto& p = plist[i];
        FCompiledMaterialParamSlot ps{};
        ps.original_name = p.original_name;
        ps.slot_index = static_cast<uint32_t>(i);
        ps.is_vector = (p.type != EValueType::Float1);
        if (p.type == EValueType::Float1) {
            float v = p.default_vals[0];
            if (scalar_overrides) {
                auto it = scalar_overrides->find(p.original_name);
                if (it != scalar_overrides->end()) v = it->second;
            }
            ps.default_vals[0] = v;
            ss << "    mp." << p.ident << " = " << FormatFloat(v) << ";\n";
        } else {
            float r = p.default_vals[0], g = p.default_vals[1], b = p.default_vals[2], a = 1.0f;
            if (vector_overrides) {
                auto it = vector_overrides->find(p.original_name);
                if (it != vector_overrides->end()) {
                    r = it->second[0]; g = it->second[1]; b = it->second[2]; a = it->second[3];
                }
            }
            ps.default_vals[0] = r; ps.default_vals[1] = g; ps.default_vals[2] = b; ps.default_vals[3] = a;
            ss << "    mp." << p.ident << " = float4(" << FormatFloat(r) << ", " << FormatFloat(g)
               << ", " << FormatFloat(b) << ", " << FormatFloat(a) << ");\n";
        }
        if (i < 31u) core.param_slots.push_back(std::move(ps));
    }
    ss << "    return mp;\n";
    ss << "}\n\n";

    ss << R"(
struct HlslMatPointLight {
    float4 pos_radius;
    float4 color_inten;
};
struct HlslMatFrameConstants {
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4x4 prev_view_proj;
    float4x4 cascade_view_proj[3];
    float4 cascade_splits;
    float4 camera_pos;
    float4 sun_dir;
    float4 sun_color;
    float4 sky_color;
    float4 post_params;
    float4 scene_tint;
    float4 shadow_params;
    float4 jitter_params;
    HlslMatPointLight point_lights[16];
};
struct HlslMatDrawUniforms {
    float4x4 model;
    float4 base_color;
    float4 material_params;
    float4 material_flags;
    float4 extra_params;
};
ConstantBuffer<HlslMatFrameConstants> g_frame : register(b0);
ConstantBuffer<HlslMatDrawUniforms>   g_draw  : register(b1);
Texture2DArray<float> g_shadow_arr : register(t1);
SamplerState g_nearest_samp : register(s1);

struct PbrVSOut {
    float4 position      : SV_Position;
    float3 world_pos     : TEXCOORD0;
    float3 world_normal  : TEXCOORD1;
    float4 world_tangent : TANGENT0;
    float2 uv            : TEXCOORD2;
    float4 color         : COLOR0;
    float4 cur_clip      : TEXCOORD3;
    float4 prev_clip     : TEXCOORD4;
};

static float HlslMatD_GGX(float ndh, float rough) {
    float a = max(rough * rough, 0.002);
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * d * d, 1e-5);
}
static float HlslMatG_Smith(float ndv, float ndl, float rough) {
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float gv = ndv / (ndv * (1.0 - k) + k);
    float gl = ndl / (ndl * (1.0 - k) + k);
    return gv * gl;
}

static float3 HlslMatEvalSky(float3 dir) {
    float3 sun_dir = normalize(g_frame.sun_dir.xyz + float3(0.0, 0.0, 1e-5));
    float sun_elev = clamp(sun_dir.z, -0.15, 1.0);
    float view_elev = max(dir.z, 0.0);
    const float3 beta_R = float3(5.8e-3, 13.5e-3, 33.1e-3);
    const float beta_M = 21.0e-3;
    float opt_view = 1.0 / (view_elev + 0.085);
    float opt_sun  = 1.0 / (max(sun_elev, 0.03) + 0.14);
    float cos_theta = dot(dir, sun_dir);
    float rayleigh_phase = 0.75 * (1.0 + cos_theta * cos_theta);
    const float g = 0.78;
    float g2 = g * g;
    float mie_phase = (1.0 - g2) / max(4.0 * 3.14159265 * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3), 1.5), 1e-4);
    float3 tau_sun = exp(-(beta_R * 22.0 + float3(beta_M * 6.0, beta_M * 6.0, beta_M * 6.0)) * opt_sun);
    float3 tau_view = exp(-(beta_R * 18.0 + float3(beta_M * 4.5, beta_M * 4.5, beta_M * 4.5)) * opt_view);
    float3 scatter_R = beta_R * 26.0 * rayleigh_phase * (1.0 - tau_view);
    float3 scatter_M = float3(beta_M * 2.4, beta_M * 2.4, beta_M * 2.4) * (0.35 + mie_phase * 2.2) * (1.0 - exp(-beta_M * 6.5 * opt_view));
    float3 sun_rad = g_frame.sun_color.rgb * lerp(float3(1.15, 0.65, 0.35), float3(1.0, 1.0, 1.0), smoothstep(0.0, 0.35, sun_elev));
    float3 sky = (scatter_R + scatter_M) * tau_sun * sun_rad * 1.15;
    float horizon_haze = pow(1.0 - view_elev, 4.5);
    sky += g_frame.sky_color.rgb * (0.14 + 0.28 * horizon_haze) * max(sun_elev + 0.22, 0.12);
    if (dir.z < 0.0) {
        float3 warm_g = float3(0.26, 0.26, 0.22) + sun_rad * (max(sun_elev, 0.0) * 0.16);
        float3 deep_g = float3(0.11, 0.13, 0.12);
        sky = lerp(sky, lerp(warm_g, deep_g, saturate(-dir.z * 2.5)), smoothstep(0.0, -0.14, dir.z));
    }
    return max(sky, float3(0.0, 0.0, 0.0));
}

static float HlslMatSampleCsmPCF(float3 wp, float3 wn, float dist_cm, float ndl) {
    if (g_frame.cascade_splits.x <= 1.0 || g_frame.shadow_params.x < 0.5) return 1.0;
    int cidx = 2;
    if (dist_cm < g_frame.cascade_splits.x) cidx = 0;
    else if (dist_cm < g_frame.cascade_splits.y) cidx = 1;
    float texel_cm = (cidx == 0) ? 2.5 : ((cidx == 1) ? 9.5 : 32.0);
    float3 biased_wp = wp + wn * (texel_cm * (0.75 + 1.5 * (1.0 - saturate(ndl))));
    float4 sc = mul(g_frame.cascade_view_proj[cidx], float4(biased_wp, 1.0));
    if (abs(sc.w) < 1e-5) return 1.0;
    float3 ndc = sc.xyz / sc.w;
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0) return 1.0;
    float bias = max(g_frame.shadow_params.y, 0.0006) + (1.0 - saturate(ndl)) * 0.0018;
    float texel = (g_frame.shadow_params.z > 0.00001) ? g_frame.shadow_params.z : (1.0 / 1024.0);
    float vis = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float d = g_shadow_arr.SampleLevel(g_nearest_samp, float3(uv + float2((float)dx, (float)dy) * texel, (float)cidx), 0).r;
            vis += (ndc.z - bias <= d) ? 1.0 : 0.0;
        }
    }
    return vis / 9.0;
}

static float3 HlslMatACESFilm(float3 x) {
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

static float3 HlslMatLinearToSRGB(float3 c) {
    c = saturate(c);
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, float3(1e-6, 1e-6, 1e-6)), float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    return lerp(hi, lo, step(c, float3(0.0031308, 0.0031308, 0.0031308)));
}

struct CustomPbrMRTOut {
    float4 hdr_color    : SV_Target0;
    float4 normal_rough : SV_Target1;
    float4 albedo_metal : SV_Target2;
};

static CustomPbrMRTOut EvaluateCustomMaterialHDR(PbrVSOut input, bool is_front) {
    float3 to_cam = g_frame.camera_pos.xyz - input.world_pos;
    float dist_cm = length(to_cam);
    float3 V = to_cam / max(dist_cm, 1e-4);
    float3 N = normalize(input.world_normal + float3(0.0, 0.0, 1e-5));
    if (!is_front && dot(N, V) < 0.0) N = -N;

    FMaterialInput min_in = (FMaterialInput)0;
    min_in.uv = input.uv;
    min_in.vertex_color = input.color;
    min_in.world_normal = N;
    min_in.view_dir = V;
    min_in.world_pos = input.world_pos;
    min_in.object_pos = float3(g_draw.model[0][3], g_draw.model[1][3], g_draw.model[2][3]);
    min_in.camera_pos = g_frame.camera_pos.xyz;
    min_in.time = g_frame.post_params.z;

    FMaterialParams mp = BuildDefaultMatParams();
    FMaterialOutput mo = EvaluateMaterial(min_in, mp);

    if (g_draw.extra_params.x > 0.001 && mo.opacity < g_draw.extra_params.x) discard;

    float3 albedo = clamp(mo.base_color * g_draw.base_color.rgb, 0.0, 4.0) * lerp(1.0, mo.ambient_occlusion, 0.55);
    float rough = clamp(mo.roughness, 0.05, 0.98);
    float metallic = clamp(mo.metallic, 0.0, 1.0);
    float3 F0 = lerp(float3(0.08 * clamp(mo.specular, 0.0, 1.0), 0.08 * clamp(mo.specular, 0.0, 1.0), 0.08 * clamp(mo.specular, 0.0, 1.0)), albedo, metallic);

    float3 L = normalize(g_frame.sun_dir.xyz + float3(0.0, 0.0, 1e-5));
    float3 H = normalize(V + L);
    float ndv = max(dot(N, V), 0.001);
    float ndl = max(dot(N, L), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float vdh = max(dot(V, H), 0.0);

    float3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
    float3 spec = (HlslMatD_GGX(ndh, rough) * HlslMatG_Smith(ndv, ndl, rough) * F) / max(4.0 * ndv * ndl, 0.001);
    float brdf_x = clamp(1.0 - rough * 0.55 - (1.0 - ndv) * 0.35, 0.15, 0.96);
    float brdf_y = clamp(pow(1.0 - ndv, 4.0) * (1.0 - rough * 0.65), 0.0, 0.85);
    float Ess = clamp(brdf_x + brdf_y, 0.05, 1.0);
    float Ems = max(1.0 - Ess, 0.0);
    float3 Favg = F0 + (1.0 - F0) / 21.0;
    float3 FmsEms = (Ems * Favg) / max(float3(1.0, 1.0, 1.0) - Favg * Ems, float3(0.05, 0.05, 0.05));
    spec *= (1.0 + FmsEms);
    float3 kD = (1.0 - F) * (1.0 - metallic);
    float shadow = HlslMatSampleCsmPCF(input.world_pos, N, dist_cm, ndl);
    float3 sun_rad = g_frame.sun_color.rgb * max(g_frame.sun_dir.w, 0.1) * 1.35;
    float3 color = (kD * albedo / 3.14159265 + spec) * sun_rad * ndl * shadow;

    uint pl_cnt = min((uint)max(g_frame.post_params.w, 0.0), 16u);
    for (uint i = 0u; i < pl_cnt; ++i) {
        float3 to_l = g_frame.point_lights[i].pos_radius.xyz - input.world_pos;
        float d = length(to_l);
        float rad = max(g_frame.point_lights[i].pos_radius.w, 1.0);
        if (d < rad) {
            float3 pl = to_l / max(d, 1e-4);
            float att = saturate(1.0 - d / rad);
            att *= att;
            float p_ndl = max(dot(N, pl), 0.0);
            float3 prad = g_frame.point_lights[i].color_inten.rgb * (g_frame.point_lights[i].color_inten.w * 0.0005 * att);
            color += (albedo / 3.14159265) * prad * p_ndl;
        }
    }

    float sky_i = clamp(g_frame.sun_color.w, 0.35, 4.0);
    float sky_diff_scale = lerp(0.32, 0.50, saturate((sky_i - 1.0) / 3.0));
    float sky_spec_scale = lerp(0.22, 0.34, saturate((sky_i - 1.0) / 3.0));
    float3 sky_zen = HlslMatEvalSky(float3(0.0, 0.0, 0.85));
    float3 sky_hor = HlslMatEvalSky(normalize(float3(L.xy, 0.14)));
    float3 sky_gnd = HlslMatEvalSky(float3(0.0, 0.0, -0.5));
    float3 sky_irrad = lerp(sky_gnd, lerp(sky_hor, sky_zen, 0.35), saturate(N.z * 0.5 + 0.5)) * 1.45;
    float3 R_env = reflect(-V, N);
    float3 spec_env = lerp(HlslMatEvalSky(R_env), lerp(sky_hor, sky_zen, saturate(R_env.z * 0.5 + 0.5)) * 1.35, saturate(0.35 + rough * 0.65));
    float3 F_ibl = F0 + (max(float3(1.0 - rough, 1.0 - rough, 1.0 - rough), F0) - F0) * pow(saturate(1.0 - ndv), 5.0);
    float3 kD_ibl = (1.0 - F_ibl) * (1.0 - metallic);
    float3 F90_ibl = lerp(float3(saturate(50.0 * F0.g), saturate(50.0 * F0.g), saturate(50.0 * F0.g)), max(F0 * 1.5, float3(0.08, 0.08, 0.08)), metallic * saturate(rough * 1.4));
    color += kD_ibl * albedo * sky_irrad * sky_diff_scale + spec_env * (F0 * brdf_x + F90_ibl * brdf_y * (1.0 - rough * 0.80)) * lerp(1.0, 0.14, rough * rough) * sky_spec_scale + mo.emissive;
)";
    if (graph.shading_model == EMaterialShadingModel::Unlit) {
        ss << "    color = albedo + mo.emissive;\n";
    }
    ss << R"(    CustomPbrMRTOut o;
    o.hdr_color = float4(color, saturate(mo.opacity * g_draw.base_color.a));
    o.normal_rough = float4(N * 0.5 + 0.5, rough);
    o.albedo_metal = float4(sqrt(saturate(albedo)), metallic);
    return o;
}

CustomPbrMRTOut custom_pbr_mrt_ps(PbrVSOut input, bool is_front : SV_IsFrontFace) {
    return EvaluateCustomMaterialHDR(input, is_front);
}

float4 custom_pbr_ps(PbrVSOut input, bool is_front : SV_IsFrontFace) : SV_Target {
    CustomPbrMRTOut mrt = EvaluateCustomMaterialHDR(input, is_front);
    float exp_mul = exp2(clamp(g_frame.sky_color.w, -2.0, 2.0) * 0.65);
    float3 col = HlslMatACESFilm(mrt.hdr_color.rgb * exp_mul) * g_frame.scene_tint.rgb;
    return float4(HlslMatLinearToSRGB(col), mrt.hdr_color.a);
}
)";

    core.source = ss.str();
    core.hash = Fnv1a64(core.source);
    return core;
}

} // namespace ooovio
