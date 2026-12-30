#include "ooovio/vio_usd.h"

#include "ue/Camera/CameraActor.h"
#include "ue/Camera/CameraComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Materials/MaterialInstanceDynamic.h"

#include <zlib.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace ooovio {
namespace {

constexpr char kCrateMagic[8] = {'P', 'X', 'R', '-', 'U', 'S', 'D', 'C'};
constexpr uint8_t kCrateVersion[8] = {0, 8, 0, 0, 0, 0, 0, 0};

struct UsdCrateBootstrapHeader {
    char ident[8];
    uint8_t version[8];
    int64_t toc_offset;
    int64_t reserved[8];
};
static_assert(sizeof(UsdCrateBootstrapHeader) == 88, "Crate bootstrap header must be 88 bytes");

struct UsdCrateSectionEntry {
    char name[16];
    int64_t start;
    int64_t size;
};
static_assert(sizeof(UsdCrateSectionEntry) == 32, "Crate section entry must be 32 bytes");

enum class CrateFieldKind : uint8_t {
    String = 0,
    PayloadChunk = 1
};

enum class CratePayloadKind : uint8_t {
    Points3f = 1,
    Normals3f = 2,
    UVs2f = 3,
    FaceCountsI32 = 4,
    FaceIndicesI32 = 5,
    JointIndicesI32 = 6,
    JointWeightsF32 = 7,
    BindTransformsM4d = 8,
    RestTransformsM4d = 9,
    AnimTranslations = 10,
    AnimRotations = 11,
    AnimScales = 12
};

// ============================================================================
// String & Math Helpers
// ============================================================================
static std::string TrimUsd(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

static std::string ToLowerUsd(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

static std::string SanitizeUsdIdent(const std::string& raw, const std::string& fallback) {
    std::string out;
    out.reserve(raw.size() + 4);
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') out.push_back(c);
        else out.push_back('_');
    }
    if (out.empty()) out = fallback;
    if (std::isdigit(static_cast<unsigned char>(out.front()))) out.insert(out.begin(), '_');
    return out;
}

static FVector3f NormalizeUsd3f(const FVector3f& v, const FVector3f& fb = FVector3f(0.f, 0.f, 1.f)) {
    const float l2 = v.X * v.X + v.Y * v.Y + v.Z * v.Z;
    if (l2 <= 1e-12f) return fb;
    const float inv = 1.0f / std::sqrt(l2);
    return FVector3f(v.X * inv, v.Y * inv, v.Z * inv);
}

static FVector3f CrossUsd3f(const FVector3f& a, const FVector3f& b) {
    return FVector3f(a.Y * b.Z - a.Z * b.Y, a.Z * b.X - a.X * b.Z, a.X * b.Y - a.Y * b.X);
}

static FVector3f OrthoTangentUsd(const FVector3f& n) {
    const FVector3f ref = (std::fabs(n.Z) < 0.9f) ? FVector3f(0.f, 0.f, 1.f) : FVector3f(1.f, 0.f, 0.f);
    return NormalizeUsd3f(CrossUsd3f(ref, n), FVector3f(1.f, 0.f, 0.f));
}

static std::vector<double> ParseNumbers(const std::string& text) {
    std::vector<double> vals;
    const char* p = text.c_str();
    const char* end = p + text.size();
    while (p < end) {
        while (p < end && !(std::isdigit(static_cast<unsigned char>(*p)) || *p == '-' || *p == '+' || *p == '.')) {
            ++p;
        }
        if (p >= end) break;
        char* next = nullptr;
        double v = std::strtod(p, &next);
        if (next == p) {
            ++p;
        } else {
            vals.push_back(v);
            p = next;
        }
    }
    return vals;
}

static std::string ExtractQuotedString(const std::string& s) {
    size_t q1 = s.find('"');
    if (q1 == std::string::npos) return "";
    size_t q2 = s.find('"', q1 + 1);
    if (q2 == std::string::npos) return "";
    return s.substr(q1 + 1, q2 - q1 - 1);
}

static std::vector<std::string> ParseStringArray(const std::string& s) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t q1 = s.find('"', pos);
        if (q1 == std::string::npos) break;
        size_t q2 = q1 + 1;
        while (q2 < s.size() && !(s[q2] == '"' && s[q2 - 1] != '\\')) ++q2;
        if (q2 >= s.size()) break;
        out.push_back(s.substr(q1 + 1, q2 - q1 - 1));
        pos = q2 + 1;
    }
    return out;
}

static std::string ExtractAnglePath(const std::string& s) {
    size_t a1 = s.find('<');
    if (a1 == std::string::npos) return "";
    size_t a2 = s.find('>', a1 + 1);
    if (a2 == std::string::npos) return "";
    return s.substr(a1 + 1, a2 - a1 - 1);
}

static std::string EscapeUsdVec3(const FVector& v) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(4) << "(" << v.X << ", " << v.Y << ", " << v.Z << ")";
    return ss.str();
}

static void TransformToUsdRowMat4(const FTransform& xf, double out_m[16]) {
    const FVector r0 = xf.Rotation.RotateVector(FVector(xf.Scale3D.X, 0.0, 0.0));
    const FVector r1 = xf.Rotation.RotateVector(FVector(0.0, xf.Scale3D.Y, 0.0));
    const FVector r2 = xf.Rotation.RotateVector(FVector(0.0, 0.0, xf.Scale3D.Z));
    out_m[0] = r0.X; out_m[1] = r0.Y; out_m[2] = r0.Z; out_m[3] = 0.0;
    out_m[4] = r1.X; out_m[5] = r1.Y; out_m[6] = r1.Z; out_m[7] = 0.0;
    out_m[8] = r2.X; out_m[9] = r2.Y; out_m[10] = r2.Z; out_m[11] = 0.0;
    out_m[12] = xf.Translation.X; out_m[13] = xf.Translation.Y; out_m[14] = xf.Translation.Z; out_m[15] = 1.0;
}

static FTransform DecomposeUsdRowMat4(const double m[16], double unit_scale, bool y_up) {
    FVector trans(m[12] * unit_scale, m[13] * unit_scale, m[14] * unit_scale);
    if (y_up) trans = FVector(trans.X, trans.Z, trans.Y);

    FVector r0(m[0], m[1], m[2]);
    FVector r1(m[4], m[5], m[6]);
    FVector r2(m[8], m[9], m[10]);

    double sx = r0.Size();
    double sy = r1.Size();
    double sz = r2.Size();
    if (sx < 1e-8) sx = 1.0;
    if (sy < 1e-8) sy = 1.0;
    if (sz < 1e-8) sz = 1.0;

    FVector ax = r0 / sx;
    FVector ay = r1 / sy;
    FVector az = r2 / sz;
    if (FVector::DotProduct(FVector::CrossProduct(ax, ay), az) < 0.0) {
        sz = -sz;
        az = -az;
    }

    FMatrix rot_mat(ax, ay, az, FVector::ZeroVector);
    return FTransform(rot_mat.ToQuat(), trans, FVector(sx, sy, sz));
}

static std::string StripUsdComments(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    bool in_quote = false;
    bool in_at = false;
    bool in_comment = false;
    for (size_t i = 0; i < raw.size(); ++i) {
        char c = raw[i];
        if (in_comment) {
            if (c == '\n') {
                in_comment = false;
                out.push_back('\n');
            }
            continue;
        }
        if (!in_at && c == '"' && (i == 0 || raw[i - 1] != '\\')) {
            in_quote = !in_quote;
            out.push_back(c);
            continue;
        }
        if (!in_quote && c == '@') {
            in_at = !in_at;
            out.push_back(c);
            continue;
        }
        if (!in_quote && !in_at && c == '#') {
            in_comment = true;
            continue;
        }
        out.push_back(c);
    }
    return out;
}

// ============================================================================
// Internal Unified USD Layer DOM (shared by .usda, .usdc, Composition, UsdSkel)
// ============================================================================
struct UsdTimeSampleVec3 {
    double time_code = 0.0;
    std::vector<float> xyz; // 3 floats per joint
};

struct UsdTimeSampleQuat {
    double time_code = 0.0;
    std::vector<float> wxyz; // 4 floats per joint (OpenUSD GfQuatf order: w, x, y, z)
};

struct UsdPrimBinaryData {
    bool has_points = false;
    std::vector<float> points; // 3 floats per vertex

    bool has_normals = false;
    std::vector<float> normals; // 3 floats per vertex

    bool has_uvs = false;
    std::vector<float> uvs; // 2 floats per vertex

    bool has_face_counts = false;
    std::vector<int32_t> face_counts;

    bool has_face_indices = false;
    std::vector<int32_t> face_indices;

    bool has_joint_indices = false;
    uint32_t joint_elem_size = 4;
    std::vector<int32_t> joint_indices;

    bool has_joint_weights = false;
    std::vector<float> joint_weights;

    bool has_bind_transforms = false;
    std::vector<double> bind_transforms; // 16 doubles per joint

    bool has_rest_transforms = false;
    std::vector<double> rest_transforms; // 16 doubles per joint

    bool has_anim_translations = false;
    std::vector<UsdTimeSampleVec3> anim_translations;

    bool has_anim_rotations = false;
    std::vector<UsdTimeSampleQuat> anim_rotations;

    bool has_anim_scales = false;
    std::vector<UsdTimeSampleVec3> anim_scales;
};

struct UsdReferenceArc {
    std::string asset_path;
    std::string target_prim_path;
};

struct UsdPrimNode {
    std::string specifier = "def"; // "def", "over", "class"
    std::string type;
    std::string name;
    std::string path = "/";
    std::unordered_map<std::string, std::string> attrs;
    std::unordered_map<std::string, std::string> attr_meta;
    std::vector<std::string> api_schemas;
    std::vector<UsdReferenceArc> references;
    bool material_binding_overridden = false;
    UsdPrimBinaryData bin;
    std::vector<UsdPrimNode> children;
};

struct UsdLayer {
    std::string source_path;
    std::string default_prim;
    std::string up_axis = "Z";
    bool has_up_axis = false;
    double meters_per_unit = 0.01;
    bool has_meters_per_unit = false;
    double time_codes_per_second = 24.0;
    bool has_time_codes_per_second = false;
    double start_time_code = 0.0;
    double end_time_code = 0.0;
    bool has_time_range = false;
    std::vector<std::string> sublayers;
    UsdPrimNode root;
};

static void RecomputePrimPaths(UsdPrimNode& node, const std::string& parent_path) {
    if (parent_path.empty()) {
        node.path = "/";
    } else {
        node.path = (parent_path == "/" ? "" : parent_path) + "/" + node.name;
    }
    for (auto& ch : node.children) {
        RecomputePrimPaths(ch, node.path);
    }
}

// ============================================================================
// ASCII (.usda) Lexer & Parser
// ============================================================================
static void SkipWs(const std::string& src, size_t& pos) {
    while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
}

static std::string ReadBalancedBlock(const std::string& src, size_t& pos, char open_ch, char close_ch) {
    if (pos >= src.size() || src[pos] != open_ch) return "";
    size_t start = pos + 1;
    int depth = 0;
    bool in_q = false;
    bool in_at = false;
    while (pos < src.size()) {
        char c = src[pos++];
        if (!in_at && c == '"' && (pos < 2 || src[pos - 2] != '\\')) in_q = !in_q;
        else if (!in_q && c == '@') in_at = !in_at;
        if (!in_q && !in_at) {
            if (c == open_ch) ++depth;
            else if (c == close_ch) {
                --depth;
                if (depth == 0) {
                    return src.substr(start, pos - start - 1);
                }
            }
        }
    }
    return src.substr(start);
}

static std::string ReadValueUntilStmtEnd(const std::string& src, size_t& pos) {
    SkipWs(src, pos);
    size_t start = pos;
    int bracket_depth = 0;
    int paren_depth = 0;
    int brace_depth = 0;
    bool in_q = false;
    bool in_at = false;
    while (pos < src.size()) {
        char c = src[pos];
        if (!in_at && c == '"' && (pos == 0 || src[pos - 1] != '\\')) in_q = !in_q;
        else if (!in_q && c == '@') in_at = !in_at;
        if (!in_q && !in_at) {
            if (c == '[') ++bracket_depth;
            else if (c == ']') { if (bracket_depth > 0) --bracket_depth; }
            else if (c == '(') ++paren_depth;
            else if (c == ')') { if (paren_depth > 0) --paren_depth; }
            else if (c == '{') ++brace_depth;
            else if (c == '}') {
                if (brace_depth > 0) {
                    --brace_depth;
                    if (brace_depth == 0 && bracket_depth == 0 && paren_depth == 0) {
                        ++pos;
                        break;
                    }
                } else if (bracket_depth == 0 && paren_depth == 0) {
                    break;
                }
            } else if (bracket_depth == 0 && paren_depth == 0 && brace_depth == 0 &&
                       (c == '\n' || c == ';')) {
                break;
            }
        }
        ++pos;
    }
    std::string val = TrimUsd(src.substr(start, pos - start));
    if (pos < src.size() && src[pos] == ';') ++pos;
    return val;
}

static std::vector<UsdReferenceArc> ParseAssetRefList(const std::string& rhs) {
    std::vector<UsdReferenceArc> refs;
    size_t pos = 0;
    while (pos < rhs.size()) {
        size_t a1 = rhs.find('@', pos);
        if (a1 == std::string::npos) break;
        size_t a2 = rhs.find('@', a1 + 1);
        if (a2 == std::string::npos) break;
        UsdReferenceArc arc;
        arc.asset_path = rhs.substr(a1 + 1, a2 - a1 - 1);
        pos = a2 + 1;
        // Optional </TargetPrimPath> immediately following closing '@'
        size_t ws = pos;
        while (ws < rhs.size() && std::isspace(static_cast<unsigned char>(rhs[ws]))) ++ws;
        if (ws < rhs.size() && rhs[ws] == '<') {
            size_t gt = rhs.find('>', ws + 1);
            if (gt != std::string::npos) {
                arc.target_prim_path = rhs.substr(ws + 1, gt - ws - 1);
                pos = gt + 1;
            }
        }
        if (!arc.asset_path.empty()) refs.push_back(std::move(arc));
    }
    return refs;
}

static void ParseMetadataAssignments(const std::string& meta_str,
                                     std::function<void(const std::string&, const std::string&)> on_kv) {
    size_t pos = 0;
    while (pos < meta_str.size()) {
        SkipWs(meta_str, pos);
        if (pos >= meta_str.size()) break;
        size_t kstart = pos;
        size_t eq_pos = std::string::npos;
        while (pos < meta_str.size() && meta_str[pos] != '\n' && meta_str[pos] != ';') {
            if (meta_str[pos] == '=') {
                eq_pos = pos;
                ++pos;
                break;
            }
            ++pos;
        }
        if (eq_pos == std::string::npos) {
            if (pos < meta_str.size()) ++pos;
            continue;
        }
        std::string key = TrimUsd(meta_str.substr(kstart, eq_pos - kstart));
        std::string val = ReadValueUntilStmtEnd(meta_str, pos);
        if (!key.empty()) on_kv(key, val);
    }
}

static void ParsePrimMetadata(const std::string& meta_str, UsdPrimNode& prim) {
    ParseMetadataAssignments(meta_str, [&](const std::string& key, const std::string& val) {
        size_t last_sp = key.find_last_of(" \t");
        std::string clean_key = (last_sp == std::string::npos) ? key : key.substr(last_sp + 1);
        if (clean_key == "references") {
            auto parsed = ParseAssetRefList(val);
            for (auto& r : parsed) prim.references.push_back(std::move(r));
        } else if (clean_key == "apiSchemas") {
            auto schemas = ParseStringArray(val);
            for (auto& s : schemas) prim.api_schemas.push_back(std::move(s));
        }
    });
}

static void ParsePrimBody(const std::string& src, size_t& pos, UsdPrimNode& node) {
    while (pos < src.size()) {
        SkipWs(src, pos);
        if (pos >= src.size()) break;
        if (src[pos] == '}') {
            ++pos;
            break;
        }

        auto startsWithWord = [&](const char* kw) -> bool {
            size_t len = std::strlen(kw);
            if (pos + len > src.size()) return false;
            if (src.compare(pos, len, kw) != 0) return false;
            return (pos + len == src.size()) || std::isspace(static_cast<unsigned char>(src[pos + len]));
        };

        if (startsWithWord("def") || startsWithWord("over") || startsWithWord("class")) {
            size_t sp_start = pos;
            while (pos < src.size() && !std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
            std::string specifier = src.substr(sp_start, pos - sp_start);
            SkipWs(src, pos);

            UsdPrimNode child;
            child.specifier = specifier;
            if (pos < src.size() && src[pos] != '"') {
                size_t ts = pos;
                while (pos < src.size() && !std::isspace(static_cast<unsigned char>(src[pos])) &&
                       src[pos] != '"' && src[pos] != '{' && src[pos] != '(') {
                    ++pos;
                }
                child.type = src.substr(ts, pos - ts);
                SkipWs(src, pos);
            }
            if (pos < src.size() && src[pos] == '"') {
                ++pos;
                size_t ns = pos;
                while (pos < src.size() && src[pos] != '"') ++pos;
                child.name = src.substr(ns, pos - ns);
                if (pos < src.size() && src[pos] == '"') ++pos;
            }
            child.path = (node.path == "/" ? "" : node.path) + "/" + child.name;

            SkipWs(src, pos);
            if (pos < src.size() && src[pos] == '(') {
                std::string meta_str = ReadBalancedBlock(src, pos, '(', ')');
                ParsePrimMetadata(meta_str, child);
                SkipWs(src, pos);
            }
            if (pos < src.size() && src[pos] == '{') {
                ++pos;
                ParsePrimBody(src, pos, child);
            }
            node.children.push_back(std::move(child));
            continue;
        }

        size_t line_start = pos;
        bool found_eq = false;
        size_t eq_pos = pos;
        while (pos < src.size() && src[pos] != '\n' && src[pos] != '}' && src[pos] != '{') {
            if (src[pos] == '=') {
                found_eq = true;
                eq_pos = pos;
                ++pos;
                break;
            }
            ++pos;
        }
        if (found_eq) {
            std::string lhs = TrimUsd(src.substr(line_start, eq_pos - line_start));
            std::string rhs = ReadValueUntilStmtEnd(src, pos);

            // Check if trailing attribute metadata `(...)` follows immediately on same or next line
            std::string attr_meta_block;
            size_t save_pos = pos;
            SkipWs(src, pos);
            if (pos < src.size() && src[pos] == '(') {
                attr_meta_block = ReadBalancedBlock(src, pos, '(', ')');
            } else {
                pos = save_pos;
            }

            // Also handle case where trailing `(...)` got appended into rhs on same line
            // e.g. `int[] primvars:skel:jointIndices = [0, 1] ( elementSize = 4 )`
            if (attr_meta_block.empty() && !rhs.empty() && rhs.back() == ')') {
                // Only split if rhs starts with '[' or '{' and has a trailing '(...)' after matching close
                if (rhs.front() == '[') {
                    int bd = 0;
                    bool iq = false;
                    size_t close_br = std::string::npos;
                    for (size_t i = 0; i < rhs.size(); ++i) {
                        if (rhs[i] == '"' && (i == 0 || rhs[i - 1] != '\\')) iq = !iq;
                        if (!iq) {
                            if (rhs[i] == '[') ++bd;
                            else if (rhs[i] == ']') {
                                --bd;
                                if (bd == 0) { close_br = i; break; }
                            }
                        }
                    }
                    if (close_br != std::string::npos && close_br + 1 < rhs.size()) {
                        std::string tail = TrimUsd(rhs.substr(close_br + 1));
                        if (tail.size() >= 2 && tail.front() == '(' && tail.back() == ')') {
                            attr_meta_block = tail.substr(1, tail.size() - 2);
                            rhs = TrimUsd(rhs.substr(0, close_br + 1));
                        }
                    }
                }
            }

            size_t last_sp = lhs.find_last_of(" \t");
            std::string key = (last_sp == std::string::npos) ? lhs : lhs.substr(last_sp + 1);
            if (!key.empty()) {
                node.attrs[key] = rhs;
                if (!attr_meta_block.empty()) {
                    node.attr_meta[key] = attr_meta_block;
                }
            }
        } else {
            if (pos < src.size() && src[pos] == '{') {
                (void)ReadBalancedBlock(src, pos, '{', '}');
            } else if (pos < src.size() && src[pos] == '\n') {
                ++pos;
            } else if (pos < src.size() && src[pos] == '}') {
                // handled at top of loop
            } else {
                ++pos;
            }
        }
    }
}

static bool ParseUsdAsciiLayer(const std::string& path, UsdLayer& out_layer, std::string* out_err) {
    out_layer = UsdLayer{};
    out_layer.source_path = path;
    out_layer.root.specifier = "def";
    out_layer.root.type = "Stage";
    out_layer.root.name = "Root";
    out_layer.root.path = "/";

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (out_err) *out_err = "Failed to open USD file: " + path;
        return false;
    }
    std::ostringstream buf;
    buf << f.rdbuf();
    const std::string raw = buf.str();
    if (raw.empty()) {
        if (out_err) *out_err = "Empty USD file: " + path;
        return false;
    }

    const std::string cleaned = StripUsdComments(raw);
    size_t pos = 0;
    SkipWs(cleaned, pos);
    if (pos < cleaned.size() && cleaned[pos] == '(') {
        std::string hdr = ReadBalancedBlock(cleaned, pos, '(', ')');
        ParseMetadataAssignments(hdr, [&](const std::string& k, const std::string& v) {
            if (k == "upAxis") {
                std::string ax = ExtractQuotedString(v);
                if (!ax.empty()) {
                    out_layer.up_axis = ax;
                    out_layer.has_up_axis = true;
                }
            } else if (k == "metersPerUnit") {
                auto nums = ParseNumbers(v);
                if (!nums.empty() && nums[0] > 1e-6) {
                    out_layer.meters_per_unit = nums[0];
                    out_layer.has_meters_per_unit = true;
                }
            } else if (k == "defaultPrim") {
                std::string dp = ExtractQuotedString(v);
                if (!dp.empty()) out_layer.default_prim = dp;
            } else if (k == "timeCodesPerSecond" || k == "framesPerSecond") {
                auto nums = ParseNumbers(v);
                if (!nums.empty() && nums[0] > 1e-6) {
                    out_layer.time_codes_per_second = nums[0];
                    out_layer.has_time_codes_per_second = true;
                }
            } else if (k == "startTimeCode") {
                auto nums = ParseNumbers(v);
                if (!nums.empty()) { out_layer.start_time_code = nums[0]; out_layer.has_time_range = true; }
            } else if (k == "endTimeCode") {
                auto nums = ParseNumbers(v);
                if (!nums.empty()) { out_layer.end_time_code = nums[0]; out_layer.has_time_range = true; }
            } else if (k == "subLayers") {
                auto refs = ParseAssetRefList(v);
                for (const auto& r : refs) {
                    out_layer.sublayers.push_back(r.asset_path);
                }
            }
        });
    }

    ParsePrimBody(cleaned, pos, out_layer.root);
    RecomputePrimPaths(out_layer.root, "");
    return true;
}

static uint32_t ParseElementSizeFromMeta(const UsdPrimNode& node, const std::string& key, uint32_t fallback) {
    auto it = node.attr_meta.find(key);
    if (it == node.attr_meta.end()) return fallback;
    uint32_t result = fallback;
    ParseMetadataAssignments(it->second, [&](const std::string& k, const std::string& v) {
        if (k == "elementSize") {
            auto nums = ParseNumbers(v);
            if (!nums.empty() && nums[0] >= 1.0 && nums[0] <= 8.0) {
                result = static_cast<uint32_t>(std::lrint(nums[0]));
            }
        }
    });
    return result;
}

static void ParseUsdTimeSamplesDict(const std::string& raw,
                                    std::vector<std::pair<double, std::vector<double>>>& out_samples) {
    out_samples.clear();
    size_t pos = raw.find('{');
    if (pos == std::string::npos) return;
    ++pos;
    while (pos < raw.size()) {
        SkipWs(raw, pos);
        if (pos >= raw.size() || raw[pos] == '}') break;
        if (raw[pos] == ',') { ++pos; continue; }

        // Read timeCode up to ':'
        const char* start_ptr = raw.c_str() + pos;
        char* end_ptr = nullptr;
        double tc = std::strtod(start_ptr, &end_ptr);
        if (end_ptr == start_ptr) {
            ++pos;
            continue;
        }
        pos = static_cast<size_t>(end_ptr - raw.c_str());
        SkipWs(raw, pos);
        if (pos >= raw.size() || raw[pos] != ':') continue;
        ++pos;
        SkipWs(raw, pos);

        std::string val_slice;
        if (pos < raw.size() && raw[pos] == '[') {
            val_slice = ReadBalancedBlock(raw, pos, '[', ']');
        } else if (pos < raw.size() && raw[pos] == '(') {
            val_slice = ReadBalancedBlock(raw, pos, '(', ')');
        } else {
            size_t vs = pos;
            while (pos < raw.size() && raw[pos] != ',' && raw[pos] != '\n' && raw[pos] != '}') ++pos;
            val_slice = raw.substr(vs, pos - vs);
        }
        out_samples.emplace_back(tc, ParseNumbers(val_slice));
    }
    std::sort(out_samples.begin(), out_samples.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
}

// ============================================================================
// Binary Serialization Helpers for Clean-Room .usdc Crate Format
// ============================================================================
struct BinWriter {
    std::vector<uint8_t> buf;

    template <typename T>
    void WritePod(const T& v) {
        const size_t off = buf.size();
        buf.resize(off + sizeof(T));
        std::memcpy(buf.data() + off, &v, sizeof(T));
    }

    void WriteBytes(const void* data, size_t len) {
        if (len == 0) return;
        const size_t off = buf.size();
        buf.resize(off + len);
        std::memcpy(buf.data() + off, data, len);
    }

    void WriteString(const std::string& s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        WritePod(len);
        WriteBytes(s.data(), len);
    }
};

struct BinReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    template <typename T>
    bool ReadPod(T& out) {
        if (pos + sizeof(T) > size) return false;
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool ReadBytes(void* dst, size_t len) {
        if (pos + len > size) return false;
        if (len > 0) std::memcpy(dst, data + pos, len);
        pos += len;
        return true;
    }

    bool ReadString(std::string& out) {
        uint32_t len = 0;
        if (!ReadPod(len)) return false;
        if (pos + len > size) return false;
        out.assign(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
        return true;
    }
};

static bool CompressSectionBlob(const std::vector<uint8_t>& raw, std::vector<uint8_t>& out_blob) {
    out_blob.clear();
    const uint64_t raw_sz = static_cast<uint64_t>(raw.size());
    if (raw_sz == 0) {
        out_blob.resize(sizeof(uint64_t), 0);
        return true;
    }
    uLongf dest_len = compressBound(static_cast<uLong>(raw_sz));
    out_blob.resize(sizeof(uint64_t) + static_cast<size_t>(dest_len));
    std::memcpy(out_blob.data(), &raw_sz, sizeof(uint64_t));
    if (compress2(out_blob.data() + sizeof(uint64_t), &dest_len,
                  raw.data(), static_cast<uLong>(raw_sz), Z_DEFAULT_COMPRESSION) != Z_OK) {
        return false;
    }
    out_blob.resize(sizeof(uint64_t) + static_cast<size_t>(dest_len));
    return true;
}

static bool DecompressSectionBlob(const uint8_t* blob, size_t blob_len, std::vector<uint8_t>& out_raw) {
    out_raw.clear();
    if (blob_len < sizeof(uint64_t)) return false;
    uint64_t raw_sz = 0;
    std::memcpy(&raw_sz, blob, sizeof(uint64_t));
    if (raw_sz == 0) return true;
    if (raw_sz > (512ULL * 1024ULL * 1024ULL)) return false; // sanity cap 512 MiB
    out_raw.resize(static_cast<size_t>(raw_sz));
    uLongf dest_len = static_cast<uLongf>(raw_sz);
    if (uncompress(out_raw.data(), &dest_len,
                   blob + sizeof(uint64_t),
                   static_cast<uLong>(blob_len - sizeof(uint64_t))) != Z_OK) {
        return false;
    }
    out_raw.resize(static_cast<size_t>(dest_len));
    return true;
}

// ============================================================================
// Clean-Room .usdc Binary Crate Writer & Reader
// ============================================================================
static bool WriteUsdCrateLayer(const UsdLayer& layer,
                               const std::string& out_path,
                               uint64_t* out_bytes,
                               std::string* out_err) {
    std::error_code ec;
    fs::path p(out_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);

    // 1. Token & String interners
    std::vector<std::string> tokens;
    std::unordered_map<std::string, uint32_t> token_map;
    auto internToken = [&](const std::string& t) -> uint32_t {
        auto it = token_map.find(t);
        if (it != token_map.end()) return it->second;
        uint32_t idx = static_cast<uint32_t>(tokens.size());
        token_map[t] = idx;
        tokens.push_back(t);
        return idx;
    };

    std::vector<std::string> strings;
    std::unordered_map<std::string, uint32_t> string_map;
    auto internString = [&](const std::string& s) -> uint32_t {
        auto it = string_map.find(s);
        if (it != string_map.end()) return it->second;
        uint32_t idx = static_cast<uint32_t>(strings.size());
        string_map[s] = idx;
        strings.push_back(s);
        return idx;
    };
    const uint32_t empty_str_idx = internString("");

    struct CrateFieldRec {
        uint32_t name_token_idx = 0;
        uint8_t value_kind = 0;
        uint32_t value_index = 0;
        uint32_t meta_str_idx = 0;
    };
    std::vector<CrateFieldRec> fields;

    struct CratePayloadChunk {
        uint8_t kind = 0;
        uint32_t aux = 0; // e.g., elementSize for jointIndices/jointWeights
        std::vector<uint8_t> bytes;
    };
    std::vector<CratePayloadChunk> payload_chunks;

    auto addPayload = [&](CratePayloadKind kind, uint32_t aux, const void* data, size_t byte_len) -> uint32_t {
        uint32_t idx = static_cast<uint32_t>(payload_chunks.size());
        CratePayloadChunk ch;
        ch.kind = static_cast<uint8_t>(kind);
        ch.aux = aux;
        ch.bytes.resize(byte_len);
        if (byte_len > 0) std::memcpy(ch.bytes.data(), data, byte_len);
        payload_chunks.push_back(std::move(ch));
        return idx;
    };

    auto addTimeSamplesVec3Payload = [&](CratePayloadKind kind, const std::vector<UsdTimeSampleVec3>& ts) -> uint32_t {
        BinWriter w;
        const uint32_t cnt = static_cast<uint32_t>(ts.size());
        w.WritePod(cnt);
        for (const auto& s : ts) {
            w.WritePod(s.time_code);
            const uint32_t n = static_cast<uint32_t>(s.xyz.size());
            w.WritePod(n);
            w.WriteBytes(s.xyz.data(), n * sizeof(float));
        }
        return addPayload(kind, 0, w.buf.data(), w.buf.size());
    };

    auto addTimeSamplesQuatPayload = [&](const std::vector<UsdTimeSampleQuat>& ts) -> uint32_t {
        BinWriter w;
        const uint32_t cnt = static_cast<uint32_t>(ts.size());
        w.WritePod(cnt);
        for (const auto& s : ts) {
            w.WritePod(s.time_code);
            const uint32_t n = static_cast<uint32_t>(s.wxyz.size());
            w.WritePod(n);
            w.WriteBytes(s.wxyz.data(), n * sizeof(float));
        }
        return addPayload(CratePayloadKind::AnimRotations, 0, w.buf.data(), w.buf.size());
    };

    struct CratePrimSpecRec {
        int32_t parent_index = -1;
        uint32_t specifier_tok = 0;
        uint32_t type_tok = 0;
        uint32_t name_tok = 0;
        std::vector<uint32_t> api_schema_toks;
        std::vector<std::pair<uint32_t, uint32_t>> ref_arcs;
        uint32_t field_start = 0;
        uint32_t field_count = 0;
    };
    std::vector<CratePrimSpecRec> prim_specs;

    std::function<void(const UsdPrimNode&, int32_t)> emitPrim = [&](const UsdPrimNode& node, int32_t parent_idx) {
        const int32_t my_idx = static_cast<int32_t>(prim_specs.size());
        CratePrimSpecRec spec;
        spec.parent_index = parent_idx;
        spec.specifier_tok = internToken(node.specifier);
        spec.type_tok = internToken(node.type);
        spec.name_tok = internToken(node.name);
        for (const auto& s : node.api_schemas) spec.api_schema_toks.push_back(internToken(s));
        for (const auto& r : node.references) {
            spec.ref_arcs.emplace_back(internString(r.asset_path), internString(r.target_prim_path));
        }
        spec.field_start = static_cast<uint32_t>(fields.size());

        std::unordered_set<std::string> emitted_bin_keys;
        auto pushPayloadField = [&](const char* key, uint32_t chunk_idx) {
            emitted_bin_keys.insert(key);
            CrateFieldRec f;
            f.name_token_idx = internToken(key);
            f.value_kind = static_cast<uint8_t>(CrateFieldKind::PayloadChunk);
            f.value_index = chunk_idx;
            auto mit = node.attr_meta.find(key);
            f.meta_str_idx = (mit != node.attr_meta.end()) ? internString(mit->second) : empty_str_idx;
            fields.push_back(f);
        };

        const auto& b = node.bin;
        if (b.has_points) {
            pushPayloadField("points", addPayload(CratePayloadKind::Points3f, 0, b.points.data(), b.points.size() * sizeof(float)));
        }
        if (b.has_normals) {
            pushPayloadField("normals", addPayload(CratePayloadKind::Normals3f, 0, b.normals.data(), b.normals.size() * sizeof(float)));
        }
        if (b.has_uvs) {
            pushPayloadField("primvars:st", addPayload(CratePayloadKind::UVs2f, 0, b.uvs.data(), b.uvs.size() * sizeof(float)));
        }
        if (b.has_face_counts) {
            pushPayloadField("faceVertexCounts", addPayload(CratePayloadKind::FaceCountsI32, 0, b.face_counts.data(), b.face_counts.size() * sizeof(int32_t)));
        }
        if (b.has_face_indices) {
            pushPayloadField("faceVertexIndices", addPayload(CratePayloadKind::FaceIndicesI32, 0, b.face_indices.data(), b.face_indices.size() * sizeof(int32_t)));
        }
        if (b.has_joint_indices) {
            pushPayloadField("primvars:skel:jointIndices", addPayload(CratePayloadKind::JointIndicesI32, b.joint_elem_size, b.joint_indices.data(), b.joint_indices.size() * sizeof(int32_t)));
        }
        if (b.has_joint_weights) {
            pushPayloadField("primvars:skel:jointWeights", addPayload(CratePayloadKind::JointWeightsF32, b.joint_elem_size, b.joint_weights.data(), b.joint_weights.size() * sizeof(float)));
        }
        if (b.has_bind_transforms) {
            pushPayloadField("bindTransforms", addPayload(CratePayloadKind::BindTransformsM4d, 0, b.bind_transforms.data(), b.bind_transforms.size() * sizeof(double)));
        }
        if (b.has_rest_transforms) {
            pushPayloadField("restTransforms", addPayload(CratePayloadKind::RestTransformsM4d, 0, b.rest_transforms.data(), b.rest_transforms.size() * sizeof(double)));
        }
        if (b.has_anim_translations) {
            pushPayloadField("translations.timeSamples", addTimeSamplesVec3Payload(CratePayloadKind::AnimTranslations, b.anim_translations));
        }
        if (b.has_anim_rotations) {
            pushPayloadField("rotations.timeSamples", addTimeSamplesQuatPayload(b.anim_rotations));
        }
        if (b.has_anim_scales) {
            pushPayloadField("scales.timeSamples", addTimeSamplesVec3Payload(CratePayloadKind::AnimScales, b.anim_scales));
        }

        // Emit remaining attributes (deterministic sorted order)
        std::vector<std::string> keys;
        keys.reserve(node.attrs.size());
        for (const auto& [k, _] : node.attrs) {
            if (!emitted_bin_keys.count(k)) keys.push_back(k);
        }
        std::sort(keys.begin(), keys.end());
        for (const auto& k : keys) {
            CrateFieldRec f;
            f.name_token_idx = internToken(k);
            f.value_kind = static_cast<uint8_t>(CrateFieldKind::String);
            f.value_index = internString(node.attrs.at(k));
            auto mit = node.attr_meta.find(k);
            f.meta_str_idx = (mit != node.attr_meta.end()) ? internString(mit->second) : empty_str_idx;
            fields.push_back(f);
        }

        spec.field_count = static_cast<uint32_t>(fields.size()) - spec.field_start;
        prim_specs.push_back(std::move(spec));

        for (const auto& ch : node.children) {
            emitPrim(ch, my_idx);
        }
    };
    emitPrim(layer.root, -1);

    // 2. Serialize each structural section
    // SPECS
    BinWriter specs_w;
    specs_w.WritePod(internString(layer.default_prim));
    specs_w.WritePod(internToken(layer.up_axis));
    specs_w.WritePod(static_cast<uint8_t>(layer.has_up_axis ? 1 : 0));
    specs_w.WritePod(layer.meters_per_unit);
    specs_w.WritePod(static_cast<uint8_t>(layer.has_meters_per_unit ? 1 : 0));
    specs_w.WritePod(layer.time_codes_per_second);
    specs_w.WritePod(static_cast<uint8_t>(layer.has_time_codes_per_second ? 1 : 0));
    specs_w.WritePod(layer.start_time_code);
    specs_w.WritePod(layer.end_time_code);
    specs_w.WritePod(static_cast<uint8_t>(layer.has_time_range ? 1 : 0));
    const uint32_t sub_cnt = static_cast<uint32_t>(layer.sublayers.size());
    specs_w.WritePod(sub_cnt);
    for (const auto& sl : layer.sublayers) specs_w.WritePod(internString(sl));
    const uint32_t prim_cnt = static_cast<uint32_t>(prim_specs.size());
    specs_w.WritePod(prim_cnt);
    for (const auto& sp : prim_specs) {
        specs_w.WritePod(sp.parent_index);
        specs_w.WritePod(sp.specifier_tok);
        specs_w.WritePod(sp.type_tok);
        specs_w.WritePod(sp.name_tok);
        const uint32_t sc_cnt = static_cast<uint32_t>(sp.api_schema_toks.size());
        specs_w.WritePod(sc_cnt);
        for (uint32_t t : sp.api_schema_toks) specs_w.WritePod(t);
        const uint32_t rf_cnt = static_cast<uint32_t>(sp.ref_arcs.size());
        specs_w.WritePod(rf_cnt);
        for (const auto& [ap, tp] : sp.ref_arcs) {
            specs_w.WritePod(ap);
            specs_w.WritePod(tp);
        }
        specs_w.WritePod(sp.field_start);
        specs_w.WritePod(sp.field_count);
    }

    // TOKENS
    BinWriter tokens_w;
    tokens_w.WritePod(static_cast<uint32_t>(tokens.size()));
    for (const auto& t : tokens) tokens_w.WriteString(t);

    // STRINGS
    BinWriter strings_w;
    strings_w.WritePod(static_cast<uint32_t>(strings.size()));
    for (const auto& s : strings) strings_w.WriteString(s);

    // FIELDS
    BinWriter fields_w;
    fields_w.WritePod(static_cast<uint32_t>(fields.size()));
    for (const auto& f : fields) {
        fields_w.WritePod(f.name_token_idx);
        fields_w.WritePod(f.value_kind);
        fields_w.WritePod(f.value_index);
        fields_w.WritePod(f.meta_str_idx);
    }

    // PAYLOAD
    BinWriter payload_w;
    payload_w.WritePod(static_cast<uint32_t>(payload_chunks.size()));
    for (const auto& ch : payload_chunks) {
        payload_w.WritePod(ch.kind);
        payload_w.WritePod(ch.aux);
        payload_w.WritePod(static_cast<uint32_t>(ch.bytes.size()));
        payload_w.WriteBytes(ch.bytes.data(), ch.bytes.size());
    }

    // 3. Compress all 5 sections with zlib
    struct NamedBlob {
        const char* name;
        std::vector<uint8_t> compressed;
    };
    NamedBlob sections[5] = {
        {"TOKENS", {}},
        {"STRINGS", {}},
        {"FIELDS", {}},
        {"SPECS", {}},
        {"PAYLOAD", {}}
    };
    const std::vector<uint8_t>* raw_vecs[5] = {
        &tokens_w.buf, &strings_w.buf, &fields_w.buf, &specs_w.buf, &payload_w.buf
    };
    for (int i = 0; i < 5; ++i) {
        if (!CompressSectionBlob(*raw_vecs[i], sections[i].compressed)) {
            if (out_err) *out_err = "Failed to zlib-compress Crate section: " + std::string(sections[i].name);
            return false;
        }
    }

    // 4. Write bootstrap header + compressed sections + TOC
    std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
    if (!f) {
        if (out_err) *out_err = "Failed to open output .usdc path: " + out_path;
        return false;
    }

    UsdCrateBootstrapHeader hdr{};
    std::memcpy(hdr.ident, kCrateMagic, 8);
    std::memcpy(hdr.version, kCrateVersion, 8);
    hdr.toc_offset = 0;
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    UsdCrateSectionEntry toc_entries[5]{};
    for (int i = 0; i < 5; ++i) {
        std::strncpy(toc_entries[i].name, sections[i].name, sizeof(toc_entries[i].name) - 1);
        toc_entries[i].start = static_cast<int64_t>(f.tellp());
        toc_entries[i].size = static_cast<int64_t>(sections[i].compressed.size());
        if (!sections[i].compressed.empty()) {
            f.write(reinterpret_cast<const char*>(sections[i].compressed.data()),
                    static_cast<std::streamsize>(sections[i].compressed.size()));
        }
    }

    hdr.toc_offset = static_cast<int64_t>(f.tellp());
    const uint64_t num_sections = 5u;
    f.write(reinterpret_cast<const char*>(&num_sections), sizeof(num_sections));
    f.write(reinterpret_cast<const char*>(toc_entries), sizeof(toc_entries));

    const uint64_t total_bytes = static_cast<uint64_t>(f.tellp());

    // Patch bootstrap header with final toc_offset
    f.seekp(0, std::ios::beg);
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    f.flush();
    if (!f) {
        if (out_err) *out_err = "I/O error writing .usdc Crate file: " + out_path;
        return false;
    }
    if (out_bytes) *out_bytes = total_bytes;
    return true;
}

static bool ReadUsdCrateLayer(const std::string& path, UsdLayer& out_layer, std::string* out_err) {
    out_layer = UsdLayer{};
    out_layer.source_path = path;

    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (out_err) *out_err = "Failed to open .usdc file: " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < static_cast<std::streamoff>(sizeof(UsdCrateBootstrapHeader))) {
        if (out_err) *out_err = "File too small to be a valid .usdc Crate archive: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> file_bytes(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(file_bytes.data()), sz)) {
        if (out_err) *out_err = "Failed to read .usdc file: " + path;
        return false;
    }

    UsdCrateBootstrapHeader hdr{};
    std::memcpy(&hdr, file_bytes.data(), sizeof(hdr));
    if (std::memcmp(hdr.ident, kCrateMagic, 8) != 0) {
        if (out_err) *out_err = "Invalid .usdc magic header (expected PXR-USDC): " + path;
        return false;
    }
    if (hdr.toc_offset < static_cast<int64_t>(sizeof(hdr)) ||
        static_cast<size_t>(hdr.toc_offset) + sizeof(uint64_t) > file_bytes.size()) {
        if (out_err) *out_err = "Invalid .usdc TOC offset: " + path;
        return false;
    }

    BinReader toc_r{file_bytes.data(), file_bytes.size(), static_cast<size_t>(hdr.toc_offset)};
    uint64_t num_sections = 0;
    if (!toc_r.ReadPod(num_sections) || num_sections > 64u) {
        if (out_err) *out_err = "Invalid .usdc TOC section count: " + path;
        return false;
    }

    std::unordered_map<std::string, UsdCrateSectionEntry> sec_map;
    for (uint64_t i = 0; i < num_sections; ++i) {
        UsdCrateSectionEntry e{};
        if (!toc_r.ReadPod(e)) {
            if (out_err) *out_err = "Truncated .usdc TOC section table: " + path;
            return false;
        }
        e.name[15] = '\0';
        sec_map[std::string(e.name)] = e;
    }

    auto loadSection = [&](const char* name, std::vector<uint8_t>& out_raw) -> bool {
        auto it = sec_map.find(name);
        if (it == sec_map.end()) {
            if (out_err) *out_err = std::string("Missing .usdc section: ") + name;
            return false;
        }
        const auto& e = it->second;
        if (e.start < 0 || e.size < 0 ||
            static_cast<size_t>(e.start) + static_cast<size_t>(e.size) > file_bytes.size()) {
            if (out_err) *out_err = std::string("Out-of-bounds .usdc section: ") + name;
            return false;
        }
        if (!DecompressSectionBlob(file_bytes.data() + e.start, static_cast<size_t>(e.size), out_raw)) {
            if (out_err) *out_err = std::string("Failed to decompress .usdc section: ") + name;
            return false;
        }
        return true;
    };

    std::vector<uint8_t> tokens_raw, strings_raw, fields_raw, specs_raw, payload_raw;
    if (!loadSection("TOKENS", tokens_raw) ||
        !loadSection("STRINGS", strings_raw) ||
        !loadSection("FIELDS", fields_raw) ||
        !loadSection("SPECS", specs_raw) ||
        !loadSection("PAYLOAD", payload_raw)) {
        return false;
    }

    // Decode TOKENS
    std::vector<std::string> tokens;
    {
        BinReader r{tokens_raw.data(), tokens_raw.size(), 0};
        uint32_t cnt = 0;
        if (!r.ReadPod(cnt)) return false;
        tokens.resize(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!r.ReadString(tokens[i])) return false;
        }
    }

    // Decode STRINGS
    std::vector<std::string> strings;
    {
        BinReader r{strings_raw.data(), strings_raw.size(), 0};
        uint32_t cnt = 0;
        if (!r.ReadPod(cnt)) return false;
        strings.resize(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!r.ReadString(strings[i])) return false;
        }
    }

    // Decode FIELDS
    struct CrateFieldRec {
        uint32_t name_token_idx = 0;
        uint8_t value_kind = 0;
        uint32_t value_index = 0;
        uint32_t meta_str_idx = 0;
    };
    std::vector<CrateFieldRec> fields;
    {
        BinReader r{fields_raw.data(), fields_raw.size(), 0};
        uint32_t cnt = 0;
        if (!r.ReadPod(cnt)) return false;
        fields.resize(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!r.ReadPod(fields[i].name_token_idx) ||
                !r.ReadPod(fields[i].value_kind) ||
                !r.ReadPod(fields[i].value_index) ||
                !r.ReadPod(fields[i].meta_str_idx)) {
                return false;
            }
        }
    }

    // Decode PAYLOAD chunks
    struct CratePayloadChunk {
        uint8_t kind = 0;
        uint32_t aux = 0;
        std::vector<uint8_t> bytes;
    };
    std::vector<CratePayloadChunk> payload_chunks;
    {
        BinReader r{payload_raw.data(), payload_raw.size(), 0};
        uint32_t cnt = 0;
        if (!r.ReadPod(cnt)) return false;
        payload_chunks.resize(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t bsz = 0;
            if (!r.ReadPod(payload_chunks[i].kind) ||
                !r.ReadPod(payload_chunks[i].aux) ||
                !r.ReadPod(bsz)) {
                return false;
            }
            payload_chunks[i].bytes.resize(bsz);
            if (!r.ReadBytes(payload_chunks[i].bytes.data(), bsz)) return false;
        }
    }

    auto getTok = [&](uint32_t i) -> std::string { return i < tokens.size() ? tokens[i] : ""; };
    auto getStr = [&](uint32_t i) -> std::string { return i < strings.size() ? strings[i] : ""; };

    // Decode SPECS
    BinReader sr{specs_raw.data(), specs_raw.size(), 0};
    uint32_t dp_idx = 0, up_tok = 0;
    uint8_t has_up = 0, has_mpu = 0, has_tcps = 0, has_tr = 0;
    if (!sr.ReadPod(dp_idx) || !sr.ReadPod(up_tok) || !sr.ReadPod(has_up) ||
        !sr.ReadPod(out_layer.meters_per_unit) || !sr.ReadPod(has_mpu) ||
        !sr.ReadPod(out_layer.time_codes_per_second) || !sr.ReadPod(has_tcps) ||
        !sr.ReadPod(out_layer.start_time_code) || !sr.ReadPod(out_layer.end_time_code) ||
        !sr.ReadPod(has_tr)) {
        if (out_err) *out_err = "Truncated .usdc SPECS header: " + path;
        return false;
    }
    out_layer.default_prim = getStr(dp_idx);
    out_layer.up_axis = getTok(up_tok);
    if (out_layer.up_axis.empty()) out_layer.up_axis = "Z";
    out_layer.has_up_axis = (has_up != 0);
    out_layer.has_meters_per_unit = (has_mpu != 0);
    out_layer.has_time_codes_per_second = (has_tcps != 0);
    out_layer.has_time_range = (has_tr != 0);

    uint32_t sub_cnt = 0;
    if (!sr.ReadPod(sub_cnt)) return false;
    for (uint32_t i = 0; i < sub_cnt; ++i) {
        uint32_t si = 0;
        if (!sr.ReadPod(si)) return false;
        out_layer.sublayers.push_back(getStr(si));
    }

    uint32_t prim_cnt = 0;
    if (!sr.ReadPod(prim_cnt) || prim_cnt == 0) {
        if (out_err) *out_err = "Empty .usdc SPECS prim table: " + path;
        return false;
    }

    struct FlatPrim {
        int32_t parent_idx = -1;
        UsdPrimNode node;
    };
    std::vector<FlatPrim> flat(prim_cnt);

    for (uint32_t pi = 0; pi < prim_cnt; ++pi) {
        uint32_t sp_tok = 0, ty_tok = 0, nm_tok = 0;
        if (!sr.ReadPod(flat[pi].parent_idx) ||
            !sr.ReadPod(sp_tok) || !sr.ReadPod(ty_tok) || !sr.ReadPod(nm_tok)) {
            return false;
        }
        auto& nd = flat[pi].node;
        nd.specifier = getTok(sp_tok);
        nd.type = getTok(ty_tok);
        nd.name = getTok(nm_tok);

        uint32_t sc_cnt = 0;
        if (!sr.ReadPod(sc_cnt)) return false;
        for (uint32_t s = 0; s < sc_cnt; ++s) {
            uint32_t t = 0;
            if (!sr.ReadPod(t)) return false;
            nd.api_schemas.push_back(getTok(t));
        }
        uint32_t rf_cnt = 0;
        if (!sr.ReadPod(rf_cnt)) return false;
        for (uint32_t r = 0; r < rf_cnt; ++r) {
            uint32_t ap = 0, tp = 0;
            if (!sr.ReadPod(ap) || !sr.ReadPod(tp)) return false;
            nd.references.push_back(UsdReferenceArc{getStr(ap), getStr(tp)});
        }

        uint32_t f_start = 0, f_cnt = 0;
        if (!sr.ReadPod(f_start) || !sr.ReadPod(f_cnt)) return false;
        for (uint32_t fi = 0; fi < f_cnt; ++fi) {
            const uint32_t idx = f_start + fi;
            if (idx >= fields.size()) return false;
            const auto& fl = fields[idx];
            const std::string key = getTok(fl.name_token_idx);
            const std::string meta = getStr(fl.meta_str_idx);
            if (!meta.empty()) nd.attr_meta[key] = meta;

            if (fl.value_kind == static_cast<uint8_t>(CrateFieldKind::String)) {
                nd.attrs[key] = getStr(fl.value_index);
            } else if (fl.value_kind == static_cast<uint8_t>(CrateFieldKind::PayloadChunk)) {
                if (fl.value_index >= payload_chunks.size()) return false;
                const auto& ch = payload_chunks[fl.value_index];
                auto& bin = nd.bin;
                switch (static_cast<CratePayloadKind>(ch.kind)) {
                    case CratePayloadKind::Points3f: {
                        bin.has_points = true;
                        bin.points.resize(ch.bytes.size() / sizeof(float));
                        if (!bin.points.empty()) std::memcpy(bin.points.data(), ch.bytes.data(), bin.points.size() * sizeof(float));
                        break;
                    }
                    case CratePayloadKind::Normals3f: {
                        bin.has_normals = true;
                        bin.normals.resize(ch.bytes.size() / sizeof(float));
                        if (!bin.normals.empty()) std::memcpy(bin.normals.data(), ch.bytes.data(), bin.normals.size() * sizeof(float));
                        break;
                    }
                    case CratePayloadKind::UVs2f: {
                        bin.has_uvs = true;
                        bin.uvs.resize(ch.bytes.size() / sizeof(float));
                        if (!bin.uvs.empty()) std::memcpy(bin.uvs.data(), ch.bytes.data(), bin.uvs.size() * sizeof(float));
                        break;
                    }
                    case CratePayloadKind::FaceCountsI32: {
                        bin.has_face_counts = true;
                        bin.face_counts.resize(ch.bytes.size() / sizeof(int32_t));
                        if (!bin.face_counts.empty()) std::memcpy(bin.face_counts.data(), ch.bytes.data(), bin.face_counts.size() * sizeof(int32_t));
                        break;
                    }
                    case CratePayloadKind::FaceIndicesI32: {
                        bin.has_face_indices = true;
                        bin.face_indices.resize(ch.bytes.size() / sizeof(int32_t));
                        if (!bin.face_indices.empty()) std::memcpy(bin.face_indices.data(), ch.bytes.data(), bin.face_indices.size() * sizeof(int32_t));
                        break;
                    }
                    case CratePayloadKind::JointIndicesI32: {
                        bin.has_joint_indices = true;
                        bin.joint_elem_size = (ch.aux >= 1 && ch.aux <= 8) ? ch.aux : 4u;
                        bin.joint_indices.resize(ch.bytes.size() / sizeof(int32_t));
                        if (!bin.joint_indices.empty()) std::memcpy(bin.joint_indices.data(), ch.bytes.data(), bin.joint_indices.size() * sizeof(int32_t));
                        break;
                    }
                    case CratePayloadKind::JointWeightsF32: {
                        bin.has_joint_weights = true;
                        if (ch.aux >= 1 && ch.aux <= 8) bin.joint_elem_size = ch.aux;
                        bin.joint_weights.resize(ch.bytes.size() / sizeof(float));
                        if (!bin.joint_weights.empty()) std::memcpy(bin.joint_weights.data(), ch.bytes.data(), bin.joint_weights.size() * sizeof(float));
                        break;
                    }
                    case CratePayloadKind::BindTransformsM4d: {
                        bin.has_bind_transforms = true;
                        bin.bind_transforms.resize(ch.bytes.size() / sizeof(double));
                        if (!bin.bind_transforms.empty()) std::memcpy(bin.bind_transforms.data(), ch.bytes.data(), bin.bind_transforms.size() * sizeof(double));
                        break;
                    }
                    case CratePayloadKind::RestTransformsM4d: {
                        bin.has_rest_transforms = true;
                        bin.rest_transforms.resize(ch.bytes.size() / sizeof(double));
                        if (!bin.rest_transforms.empty()) std::memcpy(bin.rest_transforms.data(), ch.bytes.data(), bin.rest_transforms.size() * sizeof(double));
                        break;
                    }
                    case CratePayloadKind::AnimTranslations:
                    case CratePayloadKind::AnimScales: {
                        BinReader tr{ch.bytes.data(), ch.bytes.size(), 0};
                        uint32_t sc = 0;
                        if (!tr.ReadPod(sc)) return false;
                        auto& dst = (static_cast<CratePayloadKind>(ch.kind) == CratePayloadKind::AnimTranslations)
                            ? bin.anim_translations : bin.anim_scales;
                        if (static_cast<CratePayloadKind>(ch.kind) == CratePayloadKind::AnimTranslations)
                            bin.has_anim_translations = true;
                        else
                            bin.has_anim_scales = true;
                        dst.resize(sc);
                        for (uint32_t k = 0; k < sc; ++k) {
                            uint32_t nf = 0;
                            if (!tr.ReadPod(dst[k].time_code) || !tr.ReadPod(nf)) return false;
                            dst[k].xyz.resize(nf);
                            if (!tr.ReadBytes(dst[k].xyz.data(), nf * sizeof(float))) return false;
                        }
                        break;
                    }
                    case CratePayloadKind::AnimRotations: {
                        BinReader tr{ch.bytes.data(), ch.bytes.size(), 0};
                        uint32_t sc = 0;
                        if (!tr.ReadPod(sc)) return false;
                        bin.has_anim_rotations = true;
                        bin.anim_rotations.resize(sc);
                        for (uint32_t k = 0; k < sc; ++k) {
                            uint32_t nf = 0;
                            if (!tr.ReadPod(bin.anim_rotations[k].time_code) || !tr.ReadPod(nf)) return false;
                            bin.anim_rotations[k].wxyz.resize(nf);
                            if (!tr.ReadBytes(bin.anim_rotations[k].wxyz.data(), nf * sizeof(float))) return false;
                        }
                        break;
                    }
                }
            }
        }
    }

    // Reconstruct tree from flat pre-order array (reverse order so children move intact!)
    for (int32_t pi = static_cast<int32_t>(prim_cnt) - 1; pi >= 1; --pi) {
        const int32_t parent = flat[static_cast<size_t>(pi)].parent_idx;
        if (parent >= 0 && parent < pi) {
            flat[static_cast<size_t>(parent)].node.children.push_back(std::move(flat[static_cast<size_t>(pi)].node));
        }
    }
    // Reverse children lists back to original order
    std::function<void(UsdPrimNode&)> reverseChildren = [&](UsdPrimNode& n) {
        std::reverse(n.children.begin(), n.children.end());
        for (auto& ch : n.children) reverseChildren(ch);
    };
    out_layer.root = std::move(flat[0].node);
    reverseChildren(out_layer.root);
    RecomputePrimPaths(out_layer.root, "");
    return true;
}

static bool LoadSingleUsdLayer(const std::string& path, UsdLayer& out_layer, std::string* out_err) {
    if (IsUsdCrateFile(path)) {
        return ReadUsdCrateLayer(path, out_layer, out_err);
    }
    return ParseUsdAsciiLayer(path, out_layer, out_err);
}

// ============================================================================
// USD Layer Composition Engine (subLayers, references, over)
// ============================================================================
static std::string ResolveUsdAssetPath(const std::string& base_layer_path, const std::string& rel_or_abs) {
    fs::path p(rel_or_abs);
    if (p.is_absolute()) return p.lexically_normal().string();
    fs::path base_dir = fs::path(base_layer_path).parent_path();
    if (base_dir.empty()) return p.lexically_normal().string();
    return (base_dir / p).lexically_normal().string();
}

static void RemapPrimRelationshipPaths(UsdPrimNode& node,
                                       const std::string& old_prefix,
                                       const std::string& new_prefix) {
    if (old_prefix.empty() || old_prefix == new_prefix) return;
    for (auto& [k, v] : node.attrs) {
        if (v.find('<') == std::string::npos) continue;
        std::string target = ExtractAnglePath(v);
        if (target.empty()) continue;
        if (target == old_prefix || target.rfind(old_prefix + "/", 0) == 0) {
            std::string remapped = new_prefix + target.substr(old_prefix.size());
            size_t a1 = v.find('<');
            size_t a2 = v.find('>', a1 + 1);
            if (a1 != std::string::npos && a2 != std::string::npos) {
                v = v.substr(0, a1 + 1) + remapped + v.substr(a2);
            }
        }
    }
    for (auto& ch : node.children) {
        RemapPrimRelationshipPaths(ch, old_prefix, new_prefix);
    }
}

static UsdPrimNode* FindPrimByPath(UsdPrimNode& root, const std::string& prim_path) {
    if (prim_path.empty() || prim_path == "/") return &root;
    std::string clean = prim_path;
    if (!clean.empty() && clean.front() == '/') clean.erase(clean.begin());
    UsdPrimNode* cur = &root;
    size_t pos = 0;
    while (pos < clean.size()) {
        size_t sl = clean.find('/', pos);
        std::string seg = (sl == std::string::npos) ? clean.substr(pos) : clean.substr(pos, sl - pos);
        pos = (sl == std::string::npos) ? clean.size() : sl + 1;
        if (seg.empty()) continue;
        UsdPrimNode* next = nullptr;
        for (auto& ch : cur->children) {
            if (ch.name == seg) { next = &ch; break; }
        }
        if (!next) return nullptr;
        cur = next;
    }
    return cur;
}

static UsdPrimNode* FindUniqueDescendantByName(UsdPrimNode& root, const std::string& target_name) {
    UsdPrimNode* found = nullptr;
    int matches = 0;
    std::function<void(UsdPrimNode&)> dfs = [&](UsdPrimNode& n) {
        for (auto& ch : n.children) {
            if (ch.name == target_name) {
                found = &ch;
                ++matches;
            }
            dfs(ch);
        }
    };
    dfs(root);
    return (matches == 1) ? found : nullptr;
}

static void MergeBinaryOpinion(UsdPrimBinaryData& dst, const UsdPrimBinaryData& strong,
                               bool count_override, FUsdCompositionStats& stats) {
    auto apply = [&](bool& d_flag, auto& d_vec, bool s_flag, const auto& s_vec) {
        if (!s_flag) return;
        if (d_flag && count_override) stats.overrides_applied++;
        d_flag = true;
        d_vec = s_vec;
    };
    apply(dst.has_points, dst.points, strong.has_points, strong.points);
    apply(dst.has_normals, dst.normals, strong.has_normals, strong.normals);
    apply(dst.has_uvs, dst.uvs, strong.has_uvs, strong.uvs);
    apply(dst.has_face_counts, dst.face_counts, strong.has_face_counts, strong.face_counts);
    apply(dst.has_face_indices, dst.face_indices, strong.has_face_indices, strong.face_indices);
    if (strong.has_joint_indices) {
        if (dst.has_joint_indices && count_override) stats.overrides_applied++;
        dst.has_joint_indices = true;
        dst.joint_elem_size = strong.joint_elem_size;
        dst.joint_indices = strong.joint_indices;
    }
    apply(dst.has_joint_weights, dst.joint_weights, strong.has_joint_weights, strong.joint_weights);
    apply(dst.has_bind_transforms, dst.bind_transforms, strong.has_bind_transforms, strong.bind_transforms);
    apply(dst.has_rest_transforms, dst.rest_transforms, strong.has_rest_transforms, strong.rest_transforms);
    apply(dst.has_anim_translations, dst.anim_translations, strong.has_anim_translations, strong.anim_translations);
    apply(dst.has_anim_rotations, dst.anim_rotations, strong.has_anim_rotations, strong.anim_rotations);
    apply(dst.has_anim_scales, dst.anim_scales, strong.has_anim_scales, strong.anim_scales);
}

static void ClearBinaryForAttrKey(UsdPrimBinaryData& bin, const std::string& key) {
    if (key == "points") bin.has_points = false;
    else if (key == "normals") bin.has_normals = false;
    else if (key == "primvars:st") bin.has_uvs = false;
    else if (key == "faceVertexCounts") bin.has_face_counts = false;
    else if (key == "faceVertexIndices") bin.has_face_indices = false;
    else if (key == "primvars:skel:jointIndices") bin.has_joint_indices = false;
    else if (key == "primvars:skel:jointWeights") bin.has_joint_weights = false;
    else if (key == "bindTransforms") bin.has_bind_transforms = false;
    else if (key == "restTransforms") bin.has_rest_transforms = false;
    else if (key == "translations.timeSamples") bin.has_anim_translations = false;
    else if (key == "rotations.timeSamples") bin.has_anim_rotations = false;
    else if (key == "scales.timeSamples") bin.has_anim_scales = false;
}

static void MergePrimOpinion(UsdPrimNode& dst,
                             const UsdPrimNode& strong,
                             bool is_root_level,
                             FUsdCompositionStats& stats) {
    const bool is_over = (strong.specifier == "over");
    if (!is_over) {
        if (!strong.type.empty()) dst.type = strong.type;
        if (!strong.specifier.empty()) dst.specifier = strong.specifier;
    } else if (dst.type.empty() && !strong.type.empty()) {
        dst.type = strong.type;
    }

    for (const auto& s : strong.api_schemas) {
        if (std::find(dst.api_schemas.begin(), dst.api_schemas.end(), s) == dst.api_schemas.end()) {
            dst.api_schemas.push_back(s);
        }
    }

    for (const auto& [k, v] : strong.attrs) {
        auto it = dst.attrs.find(k);
        const bool had_attr = (it != dst.attrs.end());
        if (is_over || (had_attr && it->second != v)) {
            stats.overrides_applied++;
            if (k == "material:binding") dst.material_binding_overridden = true;
        }
        dst.attrs[k] = v;
        ClearBinaryForAttrKey(dst.bin, k);
    }
    for (const auto& [k, m] : strong.attr_meta) {
        dst.attr_meta[k] = m;
    }
    MergeBinaryOpinion(dst.bin, strong.bin, true, stats);

    for (const auto& strong_ch : strong.children) {
        UsdPrimNode* target = nullptr;
        for (auto& dst_ch : dst.children) {
            if (dst_ch.name == strong_ch.name) {
                target = &dst_ch;
                break;
            }
        }
        if (!target && is_root_level && strong_ch.specifier == "over") {
            // Support concise top-level `over "PrimName"` targeting a unique prim inside defaultPrim
            target = FindUniqueDescendantByName(dst, strong_ch.name);
        }
        if (target) {
            MergePrimOpinion(*target, strong_ch, false, stats);
        } else {
            dst.children.push_back(strong_ch);
        }
    }
}

static bool ComposeUsdLayerRecursive(const std::string& layer_path,
                                     UsdLayer& out_composed,
                                     FUsdCompositionStats& stats,
                                     std::unordered_set<std::string>& active_stack,
                                     std::string* out_err) {
    std::string canon = fs::path(layer_path).lexically_normal().string();
    if (active_stack.count(canon)) {
        if (out_err) *out_err = "Cyclic USD layer composition detected at: " + canon;
        return false;
    }
    active_stack.insert(canon);

    UsdLayer local;
    if (!LoadSingleUsdLayer(layer_path, local, out_err)) {
        active_stack.erase(canon);
        return false;
    }
    stats.layers_loaded++;

    // Start with empty stage root
    out_composed = UsdLayer{};
    out_composed.source_path = local.source_path;
    out_composed.root.specifier = "def";
    out_composed.root.type = "Stage";
    out_composed.root.name = "Root";
    out_composed.root.path = "/";

    // 1. Compose subLayers from weakest to strongest (reverse order of subLayers array)
    for (auto it = local.sublayers.rbegin(); it != local.sublayers.rend(); ++it) {
        const std::string sub_path = ResolveUsdAssetPath(layer_path, *it);
        UsdLayer sub_composed;
        if (!ComposeUsdLayerRecursive(sub_path, sub_composed, stats, active_stack, out_err)) {
            active_stack.erase(canon);
            return false;
        }
        stats.sublayers_resolved++;
        if (sub_composed.has_up_axis) {
            out_composed.up_axis = sub_composed.up_axis;
            out_composed.has_up_axis = true;
        }
        if (sub_composed.has_meters_per_unit) {
            out_composed.meters_per_unit = sub_composed.meters_per_unit;
            out_composed.has_meters_per_unit = true;
        }
        if (sub_composed.has_time_codes_per_second) {
            out_composed.time_codes_per_second = sub_composed.time_codes_per_second;
            out_composed.has_time_codes_per_second = true;
        }
        if (sub_composed.has_time_range) {
            out_composed.start_time_code = sub_composed.start_time_code;
            out_composed.end_time_code = sub_composed.end_time_code;
            out_composed.has_time_range = true;
        }
        if (!sub_composed.default_prim.empty()) {
            out_composed.default_prim = sub_composed.default_prim;
        }
        MergePrimOpinion(out_composed.root, sub_composed.root, true, stats);
    }

    // 2. Resolve references on local prims before merging local over subLayers
    std::vector<UsdPrimNode> extra_ref_materials;
    std::function<bool(UsdPrimNode&)> resolveRefs = [&](UsdPrimNode& prim) -> bool {
        if (!prim.references.empty()) {
            UsdPrimNode ref_base;
            ref_base.specifier = prim.specifier;
            ref_base.type = prim.type;
            ref_base.name = prim.name;
            ref_base.path = prim.path;

            // Compose references weakest -> strongest
            for (auto rit = prim.references.rbegin(); rit != prim.references.rend(); ++rit) {
                const std::string ref_path = ResolveUsdAssetPath(layer_path, rit->asset_path);
                UsdLayer ref_layer;
                if (!ComposeUsdLayerRecursive(ref_path, ref_layer, stats, active_stack, out_err)) {
                    return false;
                }
                stats.references_resolved++;

                UsdPrimNode* target_prim = nullptr;
                if (!rit->target_prim_path.empty()) {
                    target_prim = FindPrimByPath(ref_layer.root, rit->target_prim_path);
                }
                if (!target_prim && !ref_layer.default_prim.empty()) {
                    target_prim = FindPrimByPath(ref_layer.root, "/" + ref_layer.default_prim);
                }
                if (!target_prim) {
                    for (auto& ch : ref_layer.root.children) {
                        if (ch.specifier == "def" && ch.type != "Scope") {
                            target_prim = &ch;
                            break;
                        }
                    }
                    if (!target_prim && !ref_layer.root.children.empty()) {
                        target_prim = &ref_layer.root.children[0];
                    }
                }

                if (target_prim) {
                    UsdPrimNode cloned = *target_prim;
                    const std::string old_prefix = cloned.path;
                    cloned.name = prim.name;
                    cloned.path = prim.path;
                    RemapPrimRelationshipPaths(cloned, old_prefix, prim.path);

                    // Also carry over any top-level Materials scope from the referenced layer
                    for (const auto& ch : ref_layer.root.children) {
                        if (&ch != target_prim && (ch.type == "Scope" || ch.type == "Material")) {
                            extra_ref_materials.push_back(ch);
                        }
                    }
                    MergePrimOpinion(ref_base, cloned, false, stats);
                }
            }

            // Local prim opinions win over referenced base!
            // Preserve specialized referenced prim types (e.g. SkelRoot/Mesh/Camera/Light) when local wrapper is generic Xform.
            const std::string ref_specialized_type = ref_base.type;
            UsdPrimNode local_copy = std::move(prim);
            local_copy.references.clear();
            if (local_copy.type == "Xform" && !ref_specialized_type.empty() && ref_specialized_type != "Xform") {
                local_copy.type = ref_specialized_type;
            }
            MergePrimOpinion(ref_base, local_copy, false, stats);
            prim = std::move(ref_base);
        }

        for (auto& ch : prim.children) {
            if (!resolveRefs(ch)) return false;
        }
        return true;
    };
    if (!resolveRefs(local.root)) {
        active_stack.erase(canon);
        return false;
    }

    for (auto& mat_scope : extra_ref_materials) {
        UsdPrimNode wrapper;
        wrapper.children.push_back(std::move(mat_scope));
        MergePrimOpinion(out_composed.root, wrapper, true, stats);
    }

    // 3. Apply stronger local stage metadata & prim opinions on top of subLayers
    if (local.has_up_axis) {
        out_composed.up_axis = local.up_axis;
        out_composed.has_up_axis = true;
    }
    if (local.has_meters_per_unit) {
        out_composed.meters_per_unit = local.meters_per_unit;
        out_composed.has_meters_per_unit = true;
    }
    if (local.has_time_codes_per_second) {
        out_composed.time_codes_per_second = local.time_codes_per_second;
        out_composed.has_time_codes_per_second = true;
    }
    if (local.has_time_range) {
        out_composed.start_time_code = local.start_time_code;
        out_composed.end_time_code = local.end_time_code;
        out_composed.has_time_range = true;
    }
    if (!local.default_prim.empty()) {
        out_composed.default_prim = local.default_prim;
    }

    MergePrimOpinion(out_composed.root, local.root, true, stats);
    RecomputePrimPaths(out_composed.root, "");

    active_stack.erase(canon);
    return true;
}

static bool LoadComposedUsdLayer(const std::string& root_path,
                                 UsdLayer& out_composed,
                                 FUsdCompositionStats* out_comp,
                                 std::string* out_err) {
    FUsdCompositionStats stats;
    std::unordered_set<std::string> active_stack;
    if (!ComposeUsdLayerRecursive(root_path, out_composed, stats, active_stack, out_err)) {
        return false;
    }
    if (out_comp) *out_comp = stats;
    return true;
}

// ============================================================================
// Geometry, UsdSkel & Scene Extraction from Composed UsdLayer
// ============================================================================
static FTransform ExtractLocalTransform(const UsdPrimNode& node, double unit_scale, bool y_up) {
    FVector trans = FVector::ZeroVector;
    FRotator rot = FRotator::ZeroRotator;
    FVector scale = FVector::OneVector;

    auto mapVec = [&](double x, double y, double z, double sc) -> FVector {
        if (y_up) return FVector(x * sc, z * sc, y * sc);
        return FVector(x * sc, y * sc, z * sc);
    };

    for (const auto& [k, v] : node.attrs) {
        if (k == "xformOp:translate" || k.rfind("xformOp:translate:", 0) == 0) {
            auto n = ParseNumbers(v);
            if (n.size() >= 3) trans = mapVec(n[0], n[1], n[2], unit_scale);
        } else if (k == "xformOp:rotateXYZ" || k.rfind("xformOp:rotateXYZ:", 0) == 0) {
            auto n = ParseNumbers(v);
            if (n.size() >= 3) {
                rot = FRotator(n[1], n[2], n[0]);
            }
        } else if (k == "xformOp:scale" || k.rfind("xformOp:scale:", 0) == 0) {
            auto n = ParseNumbers(v);
            if (n.size() >= 3) scale = FVector(n[0], n[1], n[2]);
        }
    }
    return FTransform(rot.Quaternion(), trans, scale);
}

static bool ExtractMeshGeometry(const UsdPrimNode& node,
                                double unit_scale,
                                bool y_up,
                                std::vector<FVector3f>& out_positions,
                                std::vector<FVector3f>& out_normals,
                                std::vector<FVector2f>& out_uvs,
                                std::vector<uint32_t>& out_tri_indices) {
    out_positions.clear();
    out_normals.clear();
    out_uvs.clear();
    out_tri_indices.clear();

    // Positions
    if (node.bin.has_points) {
        const auto& pts = node.bin.points;
        out_positions.reserve(pts.size() / 3u);
        for (size_t i = 0; i + 2 < pts.size(); i += 3) {
            const float x = static_cast<float>(pts[i + 0] * unit_scale);
            const float y = static_cast<float>(pts[i + 1] * unit_scale);
            const float z = static_cast<float>(pts[i + 2] * unit_scale);
            out_positions.push_back(y_up ? FVector3f(x, z, y) : FVector3f(x, y, z));
        }
    } else if (auto pts_it = node.attrs.find("points"); pts_it != node.attrs.end()) {
        const auto pts_raw = ParseNumbers(pts_it->second);
        out_positions.reserve(pts_raw.size() / 3u);
        for (size_t i = 0; i + 2 < pts_raw.size(); i += 3) {
            const float x = static_cast<float>(pts_raw[i + 0] * unit_scale);
            const float y = static_cast<float>(pts_raw[i + 1] * unit_scale);
            const float z = static_cast<float>(pts_raw[i + 2] * unit_scale);
            out_positions.push_back(y_up ? FVector3f(x, z, y) : FVector3f(x, y, z));
        }
    }
    if (out_positions.empty()) return false;

    // Normals
    if (node.bin.has_normals) {
        const auto& ns = node.bin.normals;
        out_normals.reserve(ns.size() / 3u);
        for (size_t i = 0; i + 2 < ns.size(); i += 3) {
            FVector3f nv(ns[i + 0], ns[i + 1], ns[i + 2]);
            if (y_up) nv = FVector3f(nv.X, nv.Z, nv.Y);
            out_normals.push_back(NormalizeUsd3f(nv));
        }
    } else if (auto nit = node.attrs.find("normals"); nit != node.attrs.end()) {
        const auto n_raw = ParseNumbers(nit->second);
        out_normals.reserve(n_raw.size() / 3u);
        for (size_t i = 0; i + 2 < n_raw.size(); i += 3) {
            FVector3f nv(static_cast<float>(n_raw[i + 0]), static_cast<float>(n_raw[i + 1]), static_cast<float>(n_raw[i + 2]));
            if (y_up) nv = FVector3f(nv.X, nv.Z, nv.Y);
            out_normals.push_back(NormalizeUsd3f(nv));
        }
    }

    // UVs
    if (node.bin.has_uvs) {
        const auto& u = node.bin.uvs;
        out_uvs.reserve(u.size() / 2u);
        for (size_t i = 0; i + 1 < u.size(); i += 2) {
            out_uvs.emplace_back(u[i + 0], u[i + 1]);
        }
    } else {
        for (const char* uv_key : {"primvars:st", "primvars:UVMap", "uvs"}) {
            if (auto uit = node.attrs.find(uv_key); uit != node.attrs.end()) {
                const auto u_raw = ParseNumbers(uit->second);
                out_uvs.reserve(u_raw.size() / 2u);
                for (size_t i = 0; i + 1 < u_raw.size(); i += 2) {
                    out_uvs.emplace_back(static_cast<float>(u_raw[i + 0]), static_cast<float>(u_raw[i + 1]));
                }
                break;
            }
        }
    }

    // Faces -> triangles
    std::vector<int32_t> face_counts;
    std::vector<int32_t> face_indices;
    if (node.bin.has_face_counts && node.bin.has_face_indices) {
        face_counts = node.bin.face_counts;
        face_indices = node.bin.face_indices;
    } else {
        auto cnt_it = node.attrs.find("faceVertexCounts");
        auto idx_it = node.attrs.find("faceVertexIndices");
        if (cnt_it != node.attrs.end() && idx_it != node.attrs.end()) {
            const auto cnt_raw = ParseNumbers(cnt_it->second);
            const auto idx_raw = ParseNumbers(idx_it->second);
            face_counts.reserve(cnt_raw.size());
            for (double v : cnt_raw) face_counts.push_back(static_cast<int32_t>(std::max(0.0, v)));
            face_indices.reserve(idx_raw.size());
            for (double v : idx_raw) face_indices.push_back(static_cast<int32_t>(std::max(0.0, v)));
        }
    }

    size_t cursor = 0;
    for (int32_t fc_i : face_counts) {
        const size_t fc = static_cast<size_t>(std::max(0, fc_i));
        if (fc >= 3u && cursor + fc <= face_indices.size()) {
            const uint32_t i0 = static_cast<uint32_t>(std::max(0, face_indices[cursor]));
            for (size_t k = 1; k + 1 < fc; ++k) {
                const uint32_t i1 = static_cast<uint32_t>(std::max(0, face_indices[cursor + k]));
                const uint32_t i2 = static_cast<uint32_t>(std::max(0, face_indices[cursor + k + 1]));
                if (i0 < out_positions.size() && i1 < out_positions.size() && i2 < out_positions.size()) {
                    out_tri_indices.push_back(i0);
                    out_tri_indices.push_back(i1);
                    out_tri_indices.push_back(i2);
                }
            }
        }
        cursor += fc;
    }
    if (out_tri_indices.empty()) return false;

    if (out_normals.size() != out_positions.size()) {
        out_normals.assign(out_positions.size(), FVector3f(0.f, 0.f, 0.f));
        for (size_t ti = 0; ti + 2 < out_tri_indices.size(); ti += 3) {
            const uint32_t i0 = out_tri_indices[ti], i1 = out_tri_indices[ti + 1], i2 = out_tri_indices[ti + 2];
            const FVector3f e1(out_positions[i1].X - out_positions[i0].X,
                               out_positions[i1].Y - out_positions[i0].Y,
                               out_positions[i1].Z - out_positions[i0].Z);
            const FVector3f e2(out_positions[i2].X - out_positions[i0].X,
                               out_positions[i2].Y - out_positions[i0].Y,
                               out_positions[i2].Z - out_positions[i0].Z);
            const FVector3f fn = CrossUsd3f(e1, e2);
            for (uint32_t vi : {i0, i1, i2}) {
                out_normals[vi].X += fn.X;
                out_normals[vi].Y += fn.Y;
                out_normals[vi].Z += fn.Z;
            }
        }
        for (auto& n : out_normals) n = NormalizeUsd3f(n);
    }
    return true;
}

static std::string LeafJointName(const std::string& joint_path) {
    size_t sl = joint_path.rfind('/');
    return (sl == std::string::npos) ? joint_path : joint_path.substr(sl + 1);
}

static bool ExtractSkelRootPrim(const UsdPrimNode& skel_root,
                                const UsdPrimNode& stage_root,
                                double unit_scale,
                                bool y_up,
                                double tcps,
                                UObject* outer,
                                const std::unordered_map<std::string, int>& mat_path_to_idx,
                                const std::vector<UMaterialInterface*>& materials,
                                USkeletalMesh*& out_skel_mesh,
                                UAnimSequence*& out_anim_seq,
                                int& out_mat_idx) {
    out_skel_mesh = nullptr;
    out_anim_seq = nullptr;
    out_mat_idx = -1;

    const UsdPrimNode* skel_prim = nullptr;
    const UsdPrimNode* mesh_prim = nullptr;
    const UsdPrimNode* anim_prim = nullptr;

    std::function<void(const UsdPrimNode&)> findDesc = [&](const UsdPrimNode& n) {
        if (n.type == "Skeleton" && !skel_prim) skel_prim = &n;
        else if (n.type == "Mesh" && !mesh_prim) mesh_prim = &n;
        else if (n.type == "SkelAnimation" && !anim_prim) anim_prim = &n;
        for (const auto& ch : n.children) findDesc(ch);
    };
    findDesc(skel_root);

    // Follow explicit `rel skel:skeleton` or `rel skel:animationSource` if set on Mesh or SkelRoot
    auto findByRel = [&](const UsdPrimNode* holder, const char* rel_key) -> const UsdPrimNode* {
        if (!holder) return nullptr;
        auto it = holder->attrs.find(rel_key);
        if (it == holder->attrs.end()) return nullptr;
        std::string tp = ExtractAnglePath(it->second);
        if (tp.empty()) return nullptr;
        return FindPrimByPath(const_cast<UsdPrimNode&>(stage_root), tp);
    };
    if (const UsdPrimNode* rel_sk = findByRel(mesh_prim, "skel:skeleton")) skel_prim = rel_sk;
    else if (const UsdPrimNode* rel_sk2 = findByRel(&skel_root, "skel:skeleton")) skel_prim = rel_sk2;

    if (const UsdPrimNode* rel_an = findByRel(mesh_prim, "skel:animationSource")) anim_prim = rel_an;
    else if (const UsdPrimNode* rel_an2 = findByRel(&skel_root, "skel:animationSource")) anim_prim = rel_an2;
    else if (const UsdPrimNode* rel_an3 = findByRel(skel_prim, "skel:animationSource")) anim_prim = rel_an3;

    if (!skel_prim && !mesh_prim) return false;

    const std::string asset_name = !skel_root.name.empty() ? skel_root.name : "UsdSkeletalMesh";
    auto* sk = NewObject<USkeletalMesh>(outer, FName(asset_name.c_str()));
    auto* skeleton = NewObject<USkeleton>(sk, FName((asset_name + "_Skeleton").c_str()));
    sk->Skeleton = skeleton;

    // 1. Parse Skeleton (joints, bindTransforms, restTransforms)
    std::vector<std::string> joint_paths;
    if (skel_prim) {
        if (auto jit = skel_prim->attrs.find("joints"); jit != skel_prim->attrs.end()) {
            joint_paths = ParseStringArray(jit->second);
        }

        std::vector<double> rest_raw;
        if (skel_prim->bin.has_rest_transforms) {
            rest_raw = skel_prim->bin.rest_transforms;
        } else if (auto rit = skel_prim->attrs.find("restTransforms"); rit != skel_prim->attrs.end()) {
            rest_raw = ParseNumbers(rit->second);
        }

        std::vector<double> bind_raw;
        if (skel_prim->bin.has_bind_transforms) {
            bind_raw = skel_prim->bin.bind_transforms;
        } else if (auto bit = skel_prim->attrs.find("bindTransforms"); bit != skel_prim->attrs.end()) {
            bind_raw = ParseNumbers(bit->second);
        }

        std::unordered_map<std::string, int32> path_to_bone_idx;
        for (size_t b = 0; b < joint_paths.size(); ++b) {
            path_to_bone_idx[joint_paths[b]] = static_cast<int32>(b);
        }

        std::vector<FTransform> bind_xforms(joint_paths.size(), FTransform::Identity);
        for (size_t b = 0; b < joint_paths.size(); ++b) {
            if ((b + 1) * 16 <= bind_raw.size()) {
                bind_xforms[b] = DecomposeUsdRowMat4(&bind_raw[b * 16], unit_scale, y_up);
            }
        }

        for (size_t b = 0; b < joint_paths.size(); ++b) {
            const std::string& jp = joint_paths[b];
            const std::string leaf = LeafJointName(jp);
            int32 parent_idx = INDEX_NONE;
            size_t sl = jp.rfind('/');
            if (sl != std::string::npos) {
                std::string parent_path = jp.substr(0, sl);
                auto pit = path_to_bone_idx.find(parent_path);
                if (pit != path_to_bone_idx.end()) parent_idx = pit->second;
            }
            FTransform local_xf = FTransform::Identity;
            if ((b + 1) * 16 <= rest_raw.size()) {
                local_xf = DecomposeUsdRowMat4(&rest_raw[b * 16], unit_scale, y_up);
            } else if ((b + 1) * 16 <= bind_raw.size()) {
                local_xf = (parent_idx != INDEX_NONE && parent_idx < static_cast<int32>(b))
                    ? bind_xforms[b].GetRelativeTransform(bind_xforms[static_cast<size_t>(parent_idx)])
                    : bind_xforms[b];
            }
            sk->RefSkeleton.RefBoneInfo.Add(FMeshBoneInfo{FName(leaf.c_str()), parent_idx});
            sk->RefSkeleton.RefBonePose.Add(local_xf);
        }
        skeleton->ReferenceSkeleton = sk->RefSkeleton;
    }

    // 2. Parse Skinned Mesh Geometry + SkinInfluences
    if (mesh_prim) {
        std::vector<FVector3f> positions, normals;
        std::vector<FVector2f> uvs;
        std::vector<uint32_t> tri_indices;
        if (ExtractMeshGeometry(*mesh_prim, unit_scale, y_up, positions, normals, uvs, tri_indices)) {
            const size_t nv = positions.size();

            // Skinning indices & weights
            std::vector<int32_t> j_indices;
            std::vector<float> j_weights;
            uint32_t elem_size = 4u;

            if (mesh_prim->bin.has_joint_indices) {
                j_indices = mesh_prim->bin.joint_indices;
                elem_size = mesh_prim->bin.joint_elem_size;
            } else if (auto ji_it = mesh_prim->attrs.find("primvars:skel:jointIndices"); ji_it != mesh_prim->attrs.end()) {
                const auto raw = ParseNumbers(ji_it->second);
                j_indices.reserve(raw.size());
                for (double v : raw) j_indices.push_back(static_cast<int32_t>(std::max<long>(0L, std::lrint(v))));
                elem_size = ParseElementSizeFromMeta(*mesh_prim, "primvars:skel:jointIndices", 0u);
            }
            if (mesh_prim->bin.has_joint_weights) {
                j_weights = mesh_prim->bin.joint_weights;
                if (elem_size == 0u) elem_size = mesh_prim->bin.joint_elem_size;
            } else if (auto jw_it = mesh_prim->attrs.find("primvars:skel:jointWeights"); jw_it != mesh_prim->attrs.end()) {
                const auto raw = ParseNumbers(jw_it->second);
                j_weights.reserve(raw.size());
                for (double v : raw) j_weights.push_back(static_cast<float>(v));
                if (elem_size == 0u) elem_size = ParseElementSizeFromMeta(*mesh_prim, "primvars:skel:jointWeights", 0u);
            }

            if (elem_size == 0u) {
                if (nv > 0 && !j_indices.empty() && (j_indices.size() % nv) == 0) {
                    elem_size = static_cast<uint32_t>(FMath::Clamp<size_t>(j_indices.size() / nv, 1u, 8u));
                } else {
                    elem_size = 4u;
                }
            }
            elem_size = FMath::Clamp(elem_size, 1u, 8u);

            FBox bounds;
            const uint32_t num_bones = static_cast<uint32_t>(std::max<int32>(1, sk->RefSkeleton.GetNum()));
            for (size_t v = 0; v < nv; ++v) {
                sk->BasePositions.Add(positions[v]);
                sk->BaseNormals.Add(normals[v]);
                sk->BaseTangents.Add(OrthoTangentUsd(normals[v]));
                sk->BaseUVs.Add(v < uvs.size() ? uvs[v] : FVector2f(0.f, 0.f));
                sk->BaseColors.Add(FColor::White);
                sk->SourceVertexIds.Add(static_cast<uint32>(v));
                bounds += FVector(positions[v].X, positions[v].Y, positions[v].Z);

                FSkinVertexInfluence inf{};
                const size_t base = v * elem_size;
                if (base + elem_size <= j_indices.size() && base + elem_size <= j_weights.size()) {
                    float raw_w[8]{};
                    float wsum = 0.0f;
                    for (uint32_t k = 0; k < elem_size; ++k) {
                        uint32_t bi = static_cast<uint32_t>(std::max(0, j_indices[base + k]));
                        if (bi >= num_bones) bi = 0u;
                        inf.BoneIndices[k] = static_cast<uint16>(bi);
                        raw_w[k] = std::max(0.0f, j_weights[base + k]);
                        wsum += raw_w[k];
                    }
                    if (wsum > 1e-6f) {
                        uint32_t byte_sum = 0;
                        uint32_t max_k = 0;
                        for (uint32_t k = 0; k < elem_size; ++k) {
                            const float nw = raw_w[k] / wsum;
                            inf.BoneWeights[k] = static_cast<uint8>(FMath::Clamp<long>(std::lrint(nw * 255.0f), 0L, 255L));
                            byte_sum += inf.BoneWeights[k];
                            if (raw_w[k] > raw_w[max_k]) max_k = k;
                        }
                        if (byte_sum != 255u) {
                            int diff = 255 - static_cast<int>(byte_sum);
                            inf.BoneWeights[max_k] = static_cast<uint8>(FMath::Clamp(static_cast<int>(inf.BoneWeights[max_k]) + diff, 0, 255));
                        }
                    } else {
                        inf.BoneIndices[0] = 0;
                        inf.BoneWeights[0] = 255u;
                    }
                } else {
                    inf.BoneIndices[0] = 0;
                    inf.BoneWeights[0] = 255u;
                }
                sk->SkinInfluences.Add(inf);
            }
            for (uint32_t idx : tri_indices) sk->Indices.Add(idx);

            // Resolve material binding (check SkelRoot override first, then Mesh)
            UMaterialInterface* bound_mat = nullptr;
            auto tryMat = [&](const UsdPrimNode& n) {
                if (auto mit = n.attrs.find("material:binding"); mit != n.attrs.end()) {
                    std::string mp = ExtractAnglePath(mit->second);
                    auto it = mat_path_to_idx.find(mp);
                    if (it != mat_path_to_idx.end() && it->second >= 0 &&
                        static_cast<size_t>(it->second) < materials.size()) {
                        out_mat_idx = it->second;
                        bound_mat = materials[static_cast<size_t>(it->second)];
                    }
                }
            };
            if (skel_root.material_binding_overridden) {
                tryMat(skel_root);
                if (!bound_mat) tryMat(*mesh_prim);
            } else {
                tryMat(*mesh_prim);
                if (!bound_mat) tryMat(skel_root);
            }

            sk->Materials.Add(bound_mat);
            sk->Sections.Add(FMeshSectionRange{0u, 0u, static_cast<uint32_t>(tri_indices.size())});
            sk->Bounds = bounds;
            sk->RawVertexCount = static_cast<uint32>(sk->BasePositions.Num());
            sk->CachedVertexCount = static_cast<uint32>(sk->BasePositions.Num());
            sk->CachedIndexCount = static_cast<uint32>(sk->Indices.Num());
        }
    }

    // 3. Parse SkelAnimation -> UAnimSequence
    if (anim_prim) {
        std::vector<std::string> anim_joints;
        if (auto jit = anim_prim->attrs.find("joints"); jit != anim_prim->attrs.end()) {
            anim_joints = ParseStringArray(jit->second);
        } else {
            anim_joints = joint_paths;
        }

        std::vector<UsdTimeSampleVec3> trans_ts;
        std::vector<UsdTimeSampleQuat> rot_ts;
        std::vector<UsdTimeSampleVec3> scale_ts;

        if (anim_prim->bin.has_anim_translations) {
            trans_ts = anim_prim->bin.anim_translations;
        } else if (auto it = anim_prim->attrs.find("translations.timeSamples"); it != anim_prim->attrs.end()) {
            std::vector<std::pair<double, std::vector<double>>> parsed;
            ParseUsdTimeSamplesDict(it->second, parsed);
            for (const auto& [tc, vals] : parsed) {
                UsdTimeSampleVec3 s;
                s.time_code = tc;
                s.xyz.reserve(vals.size());
                for (double d : vals) s.xyz.push_back(static_cast<float>(d));
                trans_ts.push_back(std::move(s));
            }
        }

        if (anim_prim->bin.has_anim_rotations) {
            rot_ts = anim_prim->bin.anim_rotations;
        } else if (auto it = anim_prim->attrs.find("rotations.timeSamples"); it != anim_prim->attrs.end()) {
            std::vector<std::pair<double, std::vector<double>>> parsed;
            ParseUsdTimeSamplesDict(it->second, parsed);
            for (const auto& [tc, vals] : parsed) {
                UsdTimeSampleQuat s;
                s.time_code = tc;
                s.wxyz.reserve(vals.size());
                for (double d : vals) s.wxyz.push_back(static_cast<float>(d));
                rot_ts.push_back(std::move(s));
            }
        }

        if (anim_prim->bin.has_anim_scales) {
            scale_ts = anim_prim->bin.anim_scales;
        } else if (auto it = anim_prim->attrs.find("scales.timeSamples"); it != anim_prim->attrs.end()) {
            std::vector<std::pair<double, std::vector<double>>> parsed;
            ParseUsdTimeSamplesDict(it->second, parsed);
            for (const auto& [tc, vals] : parsed) {
                UsdTimeSampleVec3 s;
                s.time_code = tc;
                s.xyz.reserve(vals.size());
                for (double d : vals) s.xyz.push_back(static_cast<float>(d));
                scale_ts.push_back(std::move(s));
            }
        }

        if (!anim_joints.empty() && (!trans_ts.empty() || !rot_ts.empty() || !scale_ts.empty())) {
            const std::string aname = !anim_prim->name.empty() ? anim_prim->name : (asset_name + "_Anim");
            auto* anim = NewObject<UAnimSequence>(outer, FName(aname.c_str()));

            double min_tc = 1e30, max_tc = -1e30;
            auto accumTc = [&](double tc) {
                if (tc < min_tc) min_tc = tc;
                if (tc > max_tc) max_tc = tc;
            };
            for (const auto& s : trans_ts) accumTc(s.time_code);
            for (const auto& s : rot_ts) accumTc(s.time_code);
            for (const auto& s : scale_ts) accumTc(s.time_code);

            const double span_tc = (max_tc > min_tc) ? (max_tc - min_tc) : 0.0;
            const double safe_tcps = (tcps > 1e-6) ? tcps : 24.0;
            anim->SequenceLength = (span_tc > 1e-6) ? static_cast<float>(span_tc / safe_tcps) : 1.0f;

            for (size_t j = 0; j < anim_joints.size(); ++j) {
                FRawAnimSequenceTrack tr;
                tr.BoneName = FName(LeafJointName(anim_joints[j]).c_str());

                for (const auto& ts : trans_ts) {
                    if ((j + 1) * 3 <= ts.xyz.size()) {
                        double x = ts.xyz[j * 3 + 0] * unit_scale;
                        double y = ts.xyz[j * 3 + 1] * unit_scale;
                        double z = ts.xyz[j * 3 + 2] * unit_scale;
                        tr.PosKeys.Add(y_up ? FVector(x, z, y) : FVector(x, y, z));
                    }
                }
                for (const auto& rs : rot_ts) {
                    if ((j + 1) * 4 <= rs.wxyz.size()) {
                        // OpenUSD GfQuatf stores (w, x, y, z) -> FQuat(x, y, z, w)
                        double w = rs.wxyz[j * 4 + 0];
                        double x = rs.wxyz[j * 4 + 1];
                        double y = rs.wxyz[j * 4 + 2];
                        double z = rs.wxyz[j * 4 + 3];
                        tr.RotKeys.Add(FQuat(x, y, z, w).GetNormalized());
                    }
                }
                for (const auto& ss : scale_ts) {
                    if ((j + 1) * 3 <= ss.xyz.size()) {
                        tr.ScaleKeys.Add(FVector(ss.xyz[j * 3 + 0], ss.xyz[j * 3 + 1], ss.xyz[j * 3 + 2]));
                    }
                }
                anim->BoneTracks.Add(std::move(tr));
            }
            out_anim_seq = anim;
        }
    }

    out_skel_mesh = sk;
    return true;
}

static bool ExtractComposedUsdScene(const UsdLayer& layer,
                                    FImportedSceneResult& out,
                                    FUsdSceneMetadata* out_meta,
                                    UObject* outer) {
    out = FImportedSceneResult{};
    out.import_id = Uuid7::New();

    FUsdSceneMetadata meta;
    meta.up_axis = layer.up_axis;
    meta.meters_per_unit = layer.meters_per_unit;
    meta.time_codes_per_second = layer.time_codes_per_second;

    const double unit_scale = layer.meters_per_unit * 100.0; // convert stage units -> cm
    const bool y_up = (layer.up_axis == "Y" || layer.up_axis == "y");

    // Pass 1: Collect all Material prims (and nested UsdPreviewSurface Shader children)
    std::unordered_map<std::string, int> mat_path_to_idx;
    std::unordered_map<std::string, int> mat_name_to_idx;
    std::function<void(const UsdPrimNode&)> collectMaterials = [&](const UsdPrimNode& node) {
        if (node.type == "Material") {
            auto* mat = NewObject<UMaterial>(outer, FName(node.name.c_str()));
            mat->BlendMode = BLEND_Opaque;
            FLinearColor diffuse(0.8f, 0.8f, 0.8f, 1.0f);
            FLinearColor emissive(0.0f, 0.0f, 0.0f, 1.0f);
            float roughness = 0.5f;
            float metallic = 0.0f;

            auto readShaderAttrs = [&](const UsdPrimNode& sh) {
                if (auto it = sh.attrs.find("inputs:diffuseColor"); it != sh.attrs.end()) {
                    auto n = ParseNumbers(it->second);
                    if (n.size() >= 3) {
                        diffuse = FLinearColor(static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2]), 1.0f);
                    }
                }
                if (auto it = sh.attrs.find("inputs:emissiveColor"); it != sh.attrs.end()) {
                    auto n = ParseNumbers(it->second);
                    if (n.size() >= 3) {
                        emissive = FLinearColor(static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2]), 1.0f);
                    }
                }
                if (auto it = sh.attrs.find("inputs:roughness"); it != sh.attrs.end()) {
                    auto n = ParseNumbers(it->second);
                    if (!n.empty()) roughness = static_cast<float>(n[0]);
                }
                if (auto it = sh.attrs.find("inputs:metallic"); it != sh.attrs.end()) {
                    auto n = ParseNumbers(it->second);
                    if (!n.empty()) metallic = static_cast<float>(n[0]);
                }
            };
            readShaderAttrs(node);
            for (const auto& ch : node.children) {
                if (ch.type == "Shader") readShaderAttrs(ch);
            }

            mat->VectorParameters.Add(FName(TEXT("BaseColor")), diffuse);
            mat->VectorParameters.Add(FName(TEXT("EmissiveColor")), emissive);
            mat->ScalarParameters.Add(FName(TEXT("Roughness")), roughness);
            mat->ScalarParameters.Add(FName(TEXT("Metallic")), metallic);
            const int idx = static_cast<int>(out.materials.size());
            out.materials.push_back(mat);
            mat_path_to_idx[node.path] = idx;
            mat_name_to_idx[node.name] = idx;
        }
        for (const auto& ch : node.children) collectMaterials(ch);
    };
    collectMaterials(layer.root);

    auto resolveMatIndex = [&](const std::string& mpath) -> int {
        if (mpath.empty()) return -1;
        auto it = mat_path_to_idx.find(mpath);
        if (it != mat_path_to_idx.end()) return it->second;
        // Fallback by leaf material name (helps cross-reference scopes)
        std::string leaf = LeafJointName(mpath);
        auto nit = mat_name_to_idx.find(leaf);
        if (nit != mat_name_to_idx.end()) return nit->second;
        return -1;
    };

    // Pass 2: Traverse hierarchy composing world transforms
    std::function<void(const UsdPrimNode&, const FTransform&, const std::string&, const std::string&, bool)> walkStage =
        [&](const UsdPrimNode& node,
            const FTransform& parent_xf,
            const std::string& parent_xform_name,
            const std::string& inherited_mat_binding,
            bool inherited_mat_overridden) {
            const FTransform local_xf = ExtractLocalTransform(node, unit_scale, y_up);
            const FTransform world_xf = local_xf * parent_xf;

            std::string cur_mat_binding = inherited_mat_binding;
            bool cur_mat_overridden = inherited_mat_overridden;
            if (auto mit = node.attrs.find("material:binding"); mit != node.attrs.end()) {
                std::string mp = ExtractAnglePath(mit->second);
                if (!mp.empty()) {
                    if (node.material_binding_overridden || !cur_mat_overridden) {
                        cur_mat_binding = mp;
                        cur_mat_overridden = node.material_binding_overridden;
                    }
                }
            }

            if (node.type == "SkelRoot") {
                USkeletalMesh* sk = nullptr;
                UAnimSequence* anim = nullptr;
                int mat_idx = -1;
                if (ExtractSkelRootPrim(node, layer.root, unit_scale, y_up,
                                        layer.time_codes_per_second, outer,
                                        mat_path_to_idx, out.materials,
                                        sk, anim, mat_idx) && sk) {
                    const int sk_idx = static_cast<int>(out.skeletal_meshes.size());
                    out.skeletal_meshes.push_back(sk);
                    int an_idx = -1;
                    if (anim) {
                        an_idx = static_cast<int>(out.animations.size());
                        out.animations.push_back(anim);
                    }
                    meta.skeleton_count++;

                    FUsdSkelInstance sinst;
                    sinst.prim_path = node.path;
                    sinst.name = node.name;
                    sinst.world_transform = world_xf;
                    sinst.skeletal_mesh_index = sk_idx;
                    sinst.animation_index = an_idx;
                    sinst.material_index = mat_idx;
                    meta.skel_instances.push_back(std::move(sinst));
                }
                // Do not emit skinned Mesh children of SkelRoot as static meshes
                return;
            } else if (node.type == "Skeleton") {
                meta.skeleton_count++;
            } else if (node.type == "DistantLight" || node.type == "SphereLight") {
                FUsdPrimLight l;
                l.name = node.name;
                l.type = node.type;
                l.transform = world_xf;
                if (auto it = node.attrs.find("inputs:color"); it != node.attrs.end()) {
                    auto n = ParseNumbers(it->second);
                    if (n.size() >= 3) {
                        l.color = FLinearColor(static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2]), 1.0f);
                    }
                }
                if (auto it = node.attrs.find("inputs:intensity"); it != node.attrs.end()) {
                    auto n = ParseNumbers(it->second);
                    if (!n.empty()) l.intensity = static_cast<float>(n[0]);
                }
                if (auto it = node.attrs.find("inputs:radius"); it != node.attrs.end()) {
                    auto n = ParseNumbers(it->second);
                    if (!n.empty()) l.radius_cm = static_cast<float>(n[0] * unit_scale);
                }
                meta.lights.push_back(std::move(l));
            } else if (node.type == "Camera") {
                FUsdPrimCamera c;
                c.name = node.name;
                c.transform = world_xf;
                if (auto it = node.attrs.find("focalLength"); it != node.attrs.end()) {
                    auto n = ParseNumbers(it->second);
                    if (!n.empty() && n[0] > 0.1) c.focal_length_mm = static_cast<float>(n[0]);
                }
                if (auto it = node.attrs.find("horizontalAperture"); it != node.attrs.end()) {
                    auto n = ParseNumbers(it->second);
                    if (!n.empty() && n[0] > 0.1) c.horizontal_aperture_mm = static_cast<float>(n[0]);
                }
                c.fov_deg = static_cast<float>(2.0 * std::atan(c.horizontal_aperture_mm / (2.0 * c.focal_length_mm)) * (180.0 / PI));
                meta.cameras.push_back(std::move(c));
            } else if (node.type == "Mesh") {
                std::vector<FVector3f> positions, normals;
                std::vector<FVector2f> uvs;
                std::vector<uint32_t> tri_indices;
                if (ExtractMeshGeometry(node, unit_scale, y_up, positions, normals, uvs, tri_indices)) {
                    const std::string inst_name = (node.name == "Mesh" && !parent_xform_name.empty())
                        ? parent_xform_name : node.name;
                    auto* mesh = NewObject<UStaticMesh>(outer, FName(inst_name.c_str()));
                    mesh->RenderData->LODResources.SetNum(1);
                    auto& lod = mesh->RenderData->LODResources[0];

                    int bound_mat_idx = -1;
                    if (inherited_mat_overridden && !inherited_mat_binding.empty()) {
                        bound_mat_idx = resolveMatIndex(inherited_mat_binding);
                    }
                    if (bound_mat_idx < 0) {
                        if (auto mit = node.attrs.find("material:binding"); mit != node.attrs.end()) {
                            bound_mat_idx = resolveMatIndex(ExtractAnglePath(mit->second));
                        }
                    }
                    if (bound_mat_idx < 0 && !inherited_mat_binding.empty()) {
                        bound_mat_idx = resolveMatIndex(inherited_mat_binding);
                    }

                    UMaterialInterface* mat = (bound_mat_idx >= 0 && static_cast<size_t>(bound_mat_idx) < out.materials.size())
                        ? out.materials[static_cast<size_t>(bound_mat_idx)] : nullptr;
                    if (!mat) {
                        auto* def_mat = NewObject<UMaterial>(outer, FName((inst_name + "_Mat").c_str()));
                        def_mat->BlendMode = BLEND_Opaque;
                        def_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(0.8f, 0.8f, 0.8f, 1.0f));
                        def_mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.5f);
                        def_mat->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);
                        bound_mat_idx = static_cast<int>(out.materials.size());
                        out.materials.push_back(def_mat);
                        mat = def_mat;
                    }
                    mesh->MaterialSlotNames.Add(mat->GetFName());
                    mesh->StaticMaterials.Add(FStaticMaterial(mat, mat->GetFName()));

                    FBox bounds;
                    for (size_t vi = 0; vi < positions.size(); ++vi) {
                        lod.Positions.Add(positions[vi]);
                        lod.Normals.Add(normals[vi]);
                        lod.Tangents.Add(OrthoTangentUsd(normals[vi]));
                        lod.UVs.Add(vi < uvs.size() ? uvs[vi] : FVector2f(0.f, 0.f));
                        bounds += FVector(positions[vi].X, positions[vi].Y, positions[vi].Z);
                    }
                    for (uint32_t idx : tri_indices) lod.Indices.Add(idx);
                    for (size_t t = 0; t + 2 < tri_indices.size(); t += 3) lod.TriangleMaterialSlots.Add(0);
                    lod.Sections.Add(FMeshSectionRange{0u, 0u, static_cast<uint32_t>(tri_indices.size())});
                    lod.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, static_cast<uint32>(lod.Positions.Num()));
                    lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
                    lod.CachedIndexCount = static_cast<uint32>(lod.Indices.Num());
                    mesh->RenderData->Bounds = bounds;

                    const int mesh_idx = static_cast<int>(out.static_meshes.size());
                    out.static_meshes.push_back(mesh);

                    FUsdMeshInstance inst;
                    inst.prim_path = node.path;
                    inst.name = inst_name;
                    inst.world_transform = world_xf;
                    inst.mesh_index = mesh_idx;
                    inst.material_index = bound_mat_idx;
                    meta.mesh_instances.push_back(std::move(inst));
                }
            }

            const std::string next_parent_name = (node.type == "Xform" && node.name != "World") ? node.name : parent_xform_name;
            for (const auto& ch : node.children) {
                walkStage(ch, world_xf, next_parent_name, cur_mat_binding, cur_mat_overridden);
            }
        };
    walkStage(layer.root, FTransform::Identity, "", "", false);

    const bool has_any = !out.static_meshes.empty() || !out.skeletal_meshes.empty() ||
                         !meta.lights.empty() || !meta.cameras.empty();
    if (out_meta) *out_meta = std::move(meta);
    if (!has_any) {
        out.error = "USD stage contained no meshes, skeletal characters, lights, or cameras: " + layer.source_path;
        return false;
    }

    out.ok = true;
    return true;
}

// ============================================================================
// Building UsdLayer from USkeletalMesh / UAnimSequence & UWorld
// ============================================================================
static std::vector<std::string> BuildUsdJointPaths(const FReferenceSkeleton& ref_skel) {
    const int32 num_bones = ref_skel.GetNum();
    std::vector<std::string> paths(static_cast<size_t>(num_bones));
    std::function<std::string(int32, int)> buildOne = [&](int32 idx, int depth) -> std::string {
        if (idx < 0 || idx >= num_bones || depth > 256) return "Bone";
        if (!paths[static_cast<size_t>(idx)].empty()) return paths[static_cast<size_t>(idx)];
        std::string bname = ref_skel.GetBoneName(idx).ToString().Std();
        if (bname.empty() || bname == "None") bname = "Bone_" + std::to_string(idx);
        for (char& c : bname) {
            if (c == '/' || c == '"' || std::isspace(static_cast<unsigned char>(c))) c = '_';
        }
        const int32 parent = ref_skel.GetParentIndex(idx);
        std::string full = (parent >= 0 && parent < num_bones && parent != idx)
            ? (buildOne(parent, depth + 1) + "/" + bname)
            : bname;
        paths[static_cast<size_t>(idx)] = full;
        return full;
    };
    for (int32 b = 0; b < num_bones; ++b) (void)buildOne(b, 0);
    return paths;
}

static std::string FormatTokenArray(const std::vector<std::string>& toks) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << "\"" << toks[i] << "\"";
    }
    ss << "]";
    return ss.str();
}

static UsdPrimNode BuildSkelRootNode(const USkeletalMesh* skel_mesh,
                                     const UAnimSequence* anim_seq,
                                     const std::string& root_name,
                                     const std::string& root_abs_path,
                                     const FTransform* opt_xf,
                                     const std::string& opt_mat_abs_path,
                                     double tcps,
                                     double& out_end_tc) {
    UsdPrimNode root;
    root.specifier = "def";
    root.type = "SkelRoot";
    root.name = root_name;
    root.path = root_abs_path;

    if (opt_xf) {
        const FVector t = opt_xf->GetLocation();
        const FRotator r = opt_xf->Rotator();
        const FVector s = opt_xf->GetScale3D();
        root.attrs["xformOp:translate"] = EscapeUsdVec3(t);
        {
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(4) << "(" << r.Roll << ", " << r.Pitch << ", " << r.Yaw << ")";
            root.attrs["xformOp:rotateXYZ"] = rs.str();
        }
        root.attrs["xformOp:scale"] = EscapeUsdVec3(s);
        root.attrs["xformOpOrder"] = "[\"xformOp:translate\", \"xformOp:rotateXYZ\", \"xformOp:scale\"]";
    }

    const FReferenceSkeleton& ref_skel = skel_mesh->GetRefSkeleton();
    const int32 num_bones = ref_skel.GetNum();
    const std::vector<std::string> joint_paths = BuildUsdJointPaths(ref_skel);

    // 1. def Skeleton "Skeleton"
    UsdPrimNode skel_node;
    skel_node.specifier = "def";
    skel_node.type = "Skeleton";
    skel_node.name = "Skeleton";
    skel_node.path = root_abs_path + "/Skeleton";
    skel_node.attrs["joints"] = FormatTokenArray(joint_paths);

    // Compute local (restTransforms) and component-space (bindTransforms)
    std::vector<FTransform> local_poses(static_cast<size_t>(num_bones), FTransform::Identity);
    std::vector<FTransform> bind_poses(static_cast<size_t>(num_bones), FTransform::Identity);
    for (int32 b = 0; b < num_bones; ++b) {
        local_poses[static_cast<size_t>(b)] = ref_skel.RefBonePose.IsValidIndex(b)
            ? ref_skel.RefBonePose[b] : FTransform::Identity;
    }
    std::vector<bool> bind_done(static_cast<size_t>(num_bones), false);
    std::function<FTransform(int32, int)> computeBind = [&](int32 b, int depth) -> FTransform {
        if (b < 0 || b >= num_bones || depth > 256) return FTransform::Identity;
        if (bind_done[static_cast<size_t>(b)]) return bind_poses[static_cast<size_t>(b)];
        const int32 p = ref_skel.GetParentIndex(b);
        FTransform res = (p >= 0 && p < num_bones && p != b)
            ? (local_poses[static_cast<size_t>(b)] * computeBind(p, depth + 1))
            : local_poses[static_cast<size_t>(b)];
        bind_poses[static_cast<size_t>(b)] = res;
        bind_done[static_cast<size_t>(b)] = true;
        return res;
    };
    for (int32 b = 0; b < num_bones; ++b) (void)computeBind(b, 0);

    skel_node.bin.has_bind_transforms = true;
    skel_node.bin.has_rest_transforms = true;
    skel_node.bin.bind_transforms.resize(static_cast<size_t>(num_bones) * 16u);
    skel_node.bin.rest_transforms.resize(static_cast<size_t>(num_bones) * 16u);
    for (int32 b = 0; b < num_bones; ++b) {
        TransformToUsdRowMat4(bind_poses[static_cast<size_t>(b)], &skel_node.bin.bind_transforms[static_cast<size_t>(b) * 16u]);
        TransformToUsdRowMat4(local_poses[static_cast<size_t>(b)], &skel_node.bin.rest_transforms[static_cast<size_t>(b) * 16u]);
    }
    root.children.push_back(std::move(skel_node));

    // 2. def Mesh "Mesh"
    UsdPrimNode mesh_node;
    mesh_node.specifier = "def";
    mesh_node.type = "Mesh";
    mesh_node.name = "Mesh";
    mesh_node.path = root_abs_path + "/Mesh";
    mesh_node.api_schemas.push_back("SkelBindingAPI");
    mesh_node.attrs["skel:skeleton"] = "<" + root_abs_path + "/Skeleton>";
    if (anim_seq) {
        mesh_node.attrs["skel:animationSource"] = "<" + root_abs_path + "/Anim>";
    }
    if (!opt_mat_abs_path.empty()) {
        mesh_node.attrs["material:binding"] = "<" + opt_mat_abs_path + ">";
    }

    const int32 nv = skel_mesh->BasePositions.Num();
    const int32 num_tris = skel_mesh->Indices.Num() / 3;
    mesh_node.bin.has_face_counts = true;
    mesh_node.bin.face_counts.assign(static_cast<size_t>(num_tris), 3);

    mesh_node.bin.has_face_indices = true;
    mesh_node.bin.face_indices.resize(static_cast<size_t>(num_tris * 3));
    for (int32 i = 0; i < num_tris * 3; ++i) {
        mesh_node.bin.face_indices[static_cast<size_t>(i)] = static_cast<int32_t>(skel_mesh->Indices[i]);
    }

    mesh_node.bin.has_points = true;
    mesh_node.bin.points.resize(static_cast<size_t>(nv) * 3u);
    for (int32 v = 0; v < nv; ++v) {
        mesh_node.bin.points[static_cast<size_t>(v) * 3u + 0] = skel_mesh->BasePositions[v].X;
        mesh_node.bin.points[static_cast<size_t>(v) * 3u + 1] = skel_mesh->BasePositions[v].Y;
        mesh_node.bin.points[static_cast<size_t>(v) * 3u + 2] = skel_mesh->BasePositions[v].Z;
    }

    if (skel_mesh->BaseNormals.Num() == nv) {
        mesh_node.bin.has_normals = true;
        mesh_node.bin.normals.resize(static_cast<size_t>(nv) * 3u);
        for (int32 v = 0; v < nv; ++v) {
            mesh_node.bin.normals[static_cast<size_t>(v) * 3u + 0] = skel_mesh->BaseNormals[v].X;
            mesh_node.bin.normals[static_cast<size_t>(v) * 3u + 1] = skel_mesh->BaseNormals[v].Y;
            mesh_node.bin.normals[static_cast<size_t>(v) * 3u + 2] = skel_mesh->BaseNormals[v].Z;
        }
    }

    if (skel_mesh->BaseUVs.Num() == nv) {
        mesh_node.bin.has_uvs = true;
        mesh_node.bin.uvs.resize(static_cast<size_t>(nv) * 2u);
        for (int32 v = 0; v < nv; ++v) {
            mesh_node.bin.uvs[static_cast<size_t>(v) * 2u + 0] = skel_mesh->BaseUVs[v].X;
            mesh_node.bin.uvs[static_cast<size_t>(v) * 2u + 1] = skel_mesh->BaseUVs[v].Y;
        }
    }

    uint32_t elem_size = 4u;
    if (skel_mesh->SkinInfluences.Num() == nv) {
        for (int32 v = 0; v < nv; ++v) {
            for (int k = 4; k < 8; ++k) {
                if (skel_mesh->SkinInfluences[v].BoneWeights[k] > 0) {
                    elem_size = 8u;
                    break;
                }
            }
            if (elem_size == 8u) break;
        }
    }
    mesh_node.bin.has_joint_indices = true;
    mesh_node.bin.has_joint_weights = true;
    mesh_node.bin.joint_elem_size = elem_size;
    mesh_node.bin.joint_indices.assign(static_cast<size_t>(nv) * elem_size, 0);
    mesh_node.bin.joint_weights.assign(static_cast<size_t>(nv) * elem_size, 0.0f);
    for (int32 v = 0; v < nv; ++v) {
        const size_t base = static_cast<size_t>(v) * elem_size;
        if (v < skel_mesh->SkinInfluences.Num()) {
            const auto& inf = skel_mesh->SkinInfluences[v];
            for (uint32_t k = 0; k < elem_size; ++k) {
                mesh_node.bin.joint_indices[base + k] = static_cast<int32_t>(inf.BoneIndices[k]);
                mesh_node.bin.joint_weights[base + k] = static_cast<float>(inf.BoneWeights[k]) / 255.0f;
            }
        } else {
            mesh_node.bin.joint_indices[base + 0] = 0;
            mesh_node.bin.joint_weights[base + 0] = 1.0f;
        }
    }
    const std::string elem_meta = "elementSize = " + std::to_string(elem_size) + "; interpolation = \"vertex\"";
    mesh_node.attr_meta["primvars:skel:jointIndices"] = elem_meta;
    mesh_node.attr_meta["primvars:skel:jointWeights"] = elem_meta;
    root.children.push_back(std::move(mesh_node));

    // 3. def SkelAnimation "Anim" (when anim_seq != nullptr)
    if (anim_seq) {
        UsdPrimNode anim_node;
        anim_node.specifier = "def";
        anim_node.type = "SkelAnimation";
        anim_node.name = "Anim";
        anim_node.path = root_abs_path + "/Anim";

        // Map bone name -> track
        std::unordered_map<std::string, const FRawAnimSequenceTrack*> track_map;
        int32 max_keys = 1;
        for (int32 ti = 0; ti < anim_seq->BoneTracks.Num(); ++ti) {
            const auto& tr = anim_seq->BoneTracks[ti];
            track_map[tr.BoneName.ToString().Std()] = &tr;
            max_keys = std::max(max_keys, tr.PosKeys.Num());
            max_keys = std::max(max_keys, tr.RotKeys.Num());
            max_keys = std::max(max_keys, tr.ScaleKeys.Num());
        }

        // Export all joints of the skeleton (or track bones if skeleton is empty)
        std::vector<std::string> anim_joints = joint_paths;
        if (anim_joints.empty()) {
            for (int32 ti = 0; ti < anim_seq->BoneTracks.Num(); ++ti) {
                anim_joints.push_back(anim_seq->BoneTracks[ti].BoneName.ToString().Std());
            }
        }
        anim_node.attrs["joints"] = FormatTokenArray(anim_joints);

        const double seq_len = (anim_seq->SequenceLength > 1e-5f) ? static_cast<double>(anim_seq->SequenceLength) : 1.0;
        const double safe_tcps = (tcps > 1e-6) ? tcps : 24.0;

        anim_node.bin.has_anim_translations = true;
        anim_node.bin.has_anim_rotations = true;
        anim_node.bin.has_anim_scales = true;
        anim_node.bin.anim_translations.reserve(static_cast<size_t>(max_keys));
        anim_node.bin.anim_rotations.reserve(static_cast<size_t>(max_keys));
        anim_node.bin.anim_scales.reserve(static_cast<size_t>(max_keys));

        for (int32 k = 0; k < max_keys; ++k) {
            const double norm = (max_keys > 1) ? (static_cast<double>(k) / static_cast<double>(max_keys - 1)) : 0.0;
            const double tc = norm * seq_len * safe_tcps;
            if (tc > out_end_tc) out_end_tc = tc;

            UsdTimeSampleVec3 t_samp;
            t_samp.time_code = tc;
            t_samp.xyz.reserve(anim_joints.size() * 3u);

            UsdTimeSampleQuat r_samp;
            r_samp.time_code = tc;
            r_samp.wxyz.reserve(anim_joints.size() * 4u);

            UsdTimeSampleVec3 s_samp;
            s_samp.time_code = tc;
            s_samp.xyz.reserve(anim_joints.size() * 3u);

            for (size_t j = 0; j < anim_joints.size(); ++j) {
                const std::string leaf = LeafJointName(anim_joints[j]);
                FTransform def_xf = (j < local_poses.size()) ? local_poses[j] : FTransform::Identity;
                FVector pos = def_xf.Translation;
                FQuat rot = def_xf.Rotation.GetNormalized();
                FVector scl = def_xf.Scale3D;

                auto tit = track_map.find(leaf);
                if (tit != track_map.end() && tit->second) {
                    const auto* tr = tit->second;
                    if (!tr->PosKeys.IsEmpty()) {
                        double fk = norm * static_cast<double>(tr->PosKeys.Num() - 1);
                        int32 i0 = FMath::Clamp(static_cast<int32>(std::floor(fk)), 0, tr->PosKeys.Num() - 1);
                        int32 i1 = FMath::Clamp(i0 + 1, 0, tr->PosKeys.Num() - 1);
                        pos = FMath::Lerp(tr->PosKeys[i0], tr->PosKeys[i1], fk - i0);
                    }
                    if (!tr->RotKeys.IsEmpty()) {
                        double fk = norm * static_cast<double>(tr->RotKeys.Num() - 1);
                        int32 i0 = FMath::Clamp(static_cast<int32>(std::floor(fk)), 0, tr->RotKeys.Num() - 1);
                        int32 i1 = FMath::Clamp(i0 + 1, 0, tr->RotKeys.Num() - 1);
                        rot = FQuat::Slerp(tr->RotKeys[i0], tr->RotKeys[i1], fk - i0).GetNormalized();
                    }
                    if (!tr->ScaleKeys.IsEmpty()) {
                        double fk = norm * static_cast<double>(tr->ScaleKeys.Num() - 1);
                        int32 i0 = FMath::Clamp(static_cast<int32>(std::floor(fk)), 0, tr->ScaleKeys.Num() - 1);
                        int32 i1 = FMath::Clamp(i0 + 1, 0, tr->ScaleKeys.Num() - 1);
                        scl = FMath::Lerp(tr->ScaleKeys[i0], tr->ScaleKeys[i1], fk - i0);
                    }
                }

                t_samp.xyz.push_back(static_cast<float>(pos.X));
                t_samp.xyz.push_back(static_cast<float>(pos.Y));
                t_samp.xyz.push_back(static_cast<float>(pos.Z));

                // OpenUSD quatf order: (w, x, y, z)
                r_samp.wxyz.push_back(static_cast<float>(rot.W));
                r_samp.wxyz.push_back(static_cast<float>(rot.X));
                r_samp.wxyz.push_back(static_cast<float>(rot.Y));
                r_samp.wxyz.push_back(static_cast<float>(rot.Z));

                s_samp.xyz.push_back(static_cast<float>(scl.X));
                s_samp.xyz.push_back(static_cast<float>(scl.Y));
                s_samp.xyz.push_back(static_cast<float>(scl.Z));
            }

            anim_node.bin.anim_translations.push_back(std::move(t_samp));
            anim_node.bin.anim_rotations.push_back(std::move(r_samp));
            anim_node.bin.anim_scales.push_back(std::move(s_samp));
        }
        root.children.push_back(std::move(anim_node));
    }

    return root;
}

static UsdPrimNode BuildMaterialNode(const std::string& mname,
                                     const std::string& mat_scope_path,
                                     UMaterialInterface* mi) {
    FLinearColor base_color(0.75f, 0.75f, 0.75f, 1.0f);
    FLinearColor emissive(0.0f, 0.0f, 0.0f, 1.0f);
    float roughness = 0.5f;
    float metallic = 0.0f;
    if (mi) {
        base_color = mi->GetEffectiveBaseColorTint();
        emissive = mi->GetEffectiveVector(FName(TEXT("EmissiveColor")), FLinearColor(0.f, 0.f, 0.f, 1.f));
        roughness = mi->GetEffectiveScalar(FName(TEXT("Roughness")), 0.5f);
        metallic = mi->GetEffectiveScalar(FName(TEXT("Metallic")), 0.0f);
    }

    UsdPrimNode mat_node;
    mat_node.specifier = "def";
    mat_node.type = "Material";
    mat_node.name = mname;
    mat_node.path = mat_scope_path + "/" + mname;
    mat_node.attrs["outputs:surface.connect"] = "<" + mat_node.path + "/PreviewSurface.outputs:surface>";

    UsdPrimNode sh;
    sh.specifier = "def";
    sh.type = "Shader";
    sh.name = "PreviewSurface";
    sh.path = mat_node.path + "/PreviewSurface";
    sh.attrs["info:id"] = "\"UsdPreviewSurface\"";
    {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4) << "(" << base_color.R << ", " << base_color.G << ", " << base_color.B << ")";
        sh.attrs["inputs:diffuseColor"] = ss.str();
    }
    {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4) << "(" << emissive.R << ", " << emissive.G << ", " << emissive.B << ")";
        sh.attrs["inputs:emissiveColor"] = ss.str();
    }
    {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4) << roughness;
        sh.attrs["inputs:roughness"] = ss.str();
    }
    {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(4) << metallic;
        sh.attrs["inputs:metallic"] = ss.str();
    }
    mat_node.children.push_back(std::move(sh));
    return mat_node;
}

static bool BuildWorldUsdLayer(UWorld* world, UsdLayer& out_layer, FUsdExportResult* out_res, std::string* out_err) {
    if (!world) {
        if (out_err) *out_err = "Null UWorld pointer";
        return false;
    }

    out_layer = UsdLayer{};
    out_layer.default_prim = "World";
    out_layer.up_axis = "Z";
    out_layer.has_up_axis = true;
    out_layer.meters_per_unit = 0.01;
    out_layer.has_meters_per_unit = true;
    out_layer.time_codes_per_second = 24.0;
    out_layer.has_time_codes_per_second = true;
    out_layer.root.specifier = "def";
    out_layer.root.type = "Stage";
    out_layer.root.name = "Root";
    out_layer.root.path = "/";

    UsdPrimNode world_node;
    world_node.specifier = "def";
    world_node.type = "Xform";
    world_node.name = "World";
    world_node.path = "/World";

    UsdPrimNode mat_scope;
    mat_scope.specifier = "def";
    mat_scope.type = "Scope";
    mat_scope.name = "Materials";
    mat_scope.path = "/World/Materials";

    std::unordered_map<std::string, int> used_names;
    auto uniquePrimName = [&](const std::string& raw, const std::string& fallback) {
        std::string base = SanitizeUsdIdent(raw, fallback);
        int& cnt = used_names[base];
        ++cnt;
        return (cnt == 1) ? base : (base + "_" + std::to_string(cnt));
    };

    std::vector<UsdPrimNode> scene_children;
    double max_end_tc = 0.0;

    // 1. Static meshes
    for (AActor* act : world->Actors) {
        if (!act || act->IsActorBeingDestroyed() || act->bHidden) continue;
        TArray<UStaticMeshComponent*> smcs;
        act->GetComponents<UStaticMeshComponent>(smcs);
        for (UStaticMeshComponent* smc : smcs) {
            if (!smc || !smc->IsVisible() || !smc->StaticMesh || !smc->StaticMesh->RenderData) continue;
            if (smc->StaticMesh->RenderData->LODResources.Num() == 0) continue;
            const auto& lod = smc->StaticMesh->RenderData->LODResources[0];
            if (lod.Positions.Num() == 0 || lod.Indices.Num() < 3) continue;

            const std::string pname = uniquePrimName(act->GetName().Std(), "MeshActor");
            const std::string mname = pname + "_Mat";

            UMaterialInterface* mi = smc->GetMaterial(0);
            if (!mi && smc->StaticMesh->StaticMaterials.Num() > 0) {
                mi = smc->StaticMesh->StaticMaterials[0].MaterialInterface;
            }
            mat_scope.children.push_back(BuildMaterialNode(mname, "/World/Materials", mi));
            if (out_res) out_res->material_count++;

            const FTransform xf = smc->GetComponentTransform();
            const FVector t = xf.GetLocation();
            const FRotator r = xf.Rotator();
            const FVector s = xf.GetScale3D();

            UsdPrimNode xform;
            xform.specifier = "def";
            xform.type = "Xform";
            xform.name = pname;
            xform.path = "/World/" + pname;
            xform.attrs["xformOp:translate"] = EscapeUsdVec3(t);
            {
                std::ostringstream rs;
                rs << std::fixed << std::setprecision(4) << "(" << r.Roll << ", " << r.Pitch << ", " << r.Yaw << ")";
                xform.attrs["xformOp:rotateXYZ"] = rs.str();
            }
            xform.attrs["xformOp:scale"] = EscapeUsdVec3(s);
            xform.attrs["xformOpOrder"] = "[\"xformOp:translate\", \"xformOp:rotateXYZ\", \"xformOp:scale\"]";

            UsdPrimNode mesh;
            mesh.specifier = "def";
            mesh.type = "Mesh";
            mesh.name = "Mesh";
            mesh.path = xform.path + "/Mesh";
            mesh.attrs["material:binding"] = "</World/Materials/" + mname + ">";

            const int32 num_tris = lod.Indices.Num() / 3;
            mesh.bin.has_face_counts = true;
            mesh.bin.face_counts.assign(static_cast<size_t>(num_tris), 3);

            mesh.bin.has_face_indices = true;
            mesh.bin.face_indices.resize(static_cast<size_t>(num_tris * 3));
            for (int32 ii = 0; ii < num_tris * 3; ++ii) {
                mesh.bin.face_indices[static_cast<size_t>(ii)] = static_cast<int32_t>(lod.Indices[ii]);
            }

            mesh.bin.has_points = true;
            mesh.bin.points.resize(static_cast<size_t>(lod.Positions.Num()) * 3u);
            for (int32 vi = 0; vi < lod.Positions.Num(); ++vi) {
                mesh.bin.points[static_cast<size_t>(vi) * 3u + 0] = lod.Positions[vi].X;
                mesh.bin.points[static_cast<size_t>(vi) * 3u + 1] = lod.Positions[vi].Y;
                mesh.bin.points[static_cast<size_t>(vi) * 3u + 2] = lod.Positions[vi].Z;
            }
            if (lod.Normals.Num() == lod.Positions.Num()) {
                mesh.bin.has_normals = true;
                mesh.bin.normals.resize(static_cast<size_t>(lod.Normals.Num()) * 3u);
                for (int32 vi = 0; vi < lod.Normals.Num(); ++vi) {
                    mesh.bin.normals[static_cast<size_t>(vi) * 3u + 0] = lod.Normals[vi].X;
                    mesh.bin.normals[static_cast<size_t>(vi) * 3u + 1] = lod.Normals[vi].Y;
                    mesh.bin.normals[static_cast<size_t>(vi) * 3u + 2] = lod.Normals[vi].Z;
                }
            }
            if (lod.UVs.Num() == lod.Positions.Num()) {
                mesh.bin.has_uvs = true;
                mesh.bin.uvs.resize(static_cast<size_t>(lod.UVs.Num()) * 2u);
                for (int32 vi = 0; vi < lod.UVs.Num(); ++vi) {
                    mesh.bin.uvs[static_cast<size_t>(vi) * 2u + 0] = lod.UVs[vi].X;
                    mesh.bin.uvs[static_cast<size_t>(vi) * 2u + 1] = lod.UVs[vi].Y;
                }
            }

            xform.children.push_back(std::move(mesh));
            scene_children.push_back(std::move(xform));
            if (out_res) out_res->static_mesh_count++;
        }
    }

    // 2. Skeletal meshes (SkelRoot + Skeleton + Mesh + optional SkelAnimation)
    for (AActor* act : world->Actors) {
        if (!act || act->IsActorBeingDestroyed() || act->bHidden) continue;
        TArray<USkeletalMeshComponent*> skcs;
        act->GetComponents<USkeletalMeshComponent>(skcs);
        for (USkeletalMeshComponent* skc : skcs) {
            if (!skc || !skc->IsVisible()) continue;
            USkeletalMesh* skm = skc->GetSkeletalMeshAsset();
            if (!skm || (skm->BasePositions.Num() == 0 && skm->RefSkeleton.GetNum() == 0)) continue;

            const std::string pname = uniquePrimName(act->GetName().Std(), "SkelActor");
            const std::string mname = pname + "_Mat";
            UMaterialInterface* mi = skc->GetMaterial(0);
            if (!mi && skm->Materials.Num() > 0) mi = skm->Materials[0];
            mat_scope.children.push_back(BuildMaterialNode(mname, "/World/Materials", mi));
            if (out_res) out_res->material_count++;

            const FTransform xf = skc->GetComponentTransform();
            UsdPrimNode sr = BuildSkelRootNode(skm, skc->SingleNodeAnim, pname,
                                               "/World/" + pname, &xf,
                                               "/World/Materials/" + mname,
                                               out_layer.time_codes_per_second, max_end_tc);
            scene_children.push_back(std::move(sr));
            if (out_res) out_res->skeletal_mesh_count++;
        }
    }

    // 3. Lights & Cameras
    for (AActor* act : world->Actors) {
        if (!act || act->IsActorBeingDestroyed() || act->bHidden) continue;

        if (auto* dlc = act->FindComponentByClass<UDirectionalLightComponent>()) {
            const std::string lname = uniquePrimName(act->GetName().Std(), "SunLight");
            const FTransform xf = dlc->GetComponentTransform();
            const FRotator r = xf.Rotator();
            const FLinearColor lc = dlc->LightColor;
            UsdPrimNode ln;
            ln.specifier = "def";
            ln.type = "DistantLight";
            ln.name = lname;
            ln.path = "/World/" + lname;
            ln.attrs["xformOp:translate"] = EscapeUsdVec3(xf.GetLocation());
            {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(4) << "(" << r.Roll << ", " << r.Pitch << ", " << r.Yaw << ")";
                ln.attrs["xformOp:rotateXYZ"] = ss.str();
            }
            {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(4) << "(" << lc.R << ", " << lc.G << ", " << lc.B << ")";
                ln.attrs["inputs:color"] = ss.str();
            }
            {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(4) << dlc->Intensity;
                ln.attrs["inputs:intensity"] = ss.str();
            }
            scene_children.push_back(std::move(ln));
            if (out_res) out_res->light_count++;
        }
        if (auto* plc = act->FindComponentByClass<UPointLightComponent>()) {
            const std::string lname = uniquePrimName(act->GetName().Std(), "PointLight");
            const FTransform xf = plc->GetComponentTransform();
            const FLinearColor lc = plc->LightColor;
            UsdPrimNode ln;
            ln.specifier = "def";
            ln.type = "SphereLight";
            ln.name = lname;
            ln.path = "/World/" + lname;
            ln.attrs["xformOp:translate"] = EscapeUsdVec3(xf.GetLocation());
            {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(4) << "(" << lc.R << ", " << lc.G << ", " << lc.B << ")";
                ln.attrs["inputs:color"] = ss.str();
            }
            {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(4) << plc->Intensity;
                ln.attrs["inputs:intensity"] = ss.str();
            }
            {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(4) << plc->AttenuationRadius;
                ln.attrs["inputs:radius"] = ss.str();
            }
            scene_children.push_back(std::move(ln));
            if (out_res) out_res->light_count++;
        }
        if (auto* cam = act->FindComponentByClass<UCameraComponent>()) {
            const std::string cname = uniquePrimName(act->GetName().Std(), "Camera");
            const FTransform xf = cam->GetComponentTransform();
            const FRotator r = xf.Rotator();
            const float fov_rad = FMath::DegreesToRadians(FMath::Clamp(cam->FieldOfView, 10.0f, 150.0f));
            const float horiz_ap = 36.0f;
            const float focal = horiz_ap / (2.0f * std::tan(fov_rad * 0.5f));
            UsdPrimNode cn;
            cn.specifier = "def";
            cn.type = "Camera";
            cn.name = cname;
            cn.path = "/World/" + cname;
            cn.attrs["xformOp:translate"] = EscapeUsdVec3(xf.GetLocation());
            {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(4) << "(" << r.Roll << ", " << r.Pitch << ", " << r.Yaw << ")";
                cn.attrs["xformOp:rotateXYZ"] = ss.str();
            }
            {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(4) << focal;
                cn.attrs["focalLength"] = ss.str();
            }
            {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(4) << horiz_ap;
                cn.attrs["horizontalAperture"] = ss.str();
            }
            scene_children.push_back(std::move(cn));
            if (out_res) out_res->camera_count++;
        }
    }

    if (max_end_tc > 0.0) {
        out_layer.start_time_code = 0.0;
        out_layer.end_time_code = max_end_tc;
        out_layer.has_time_range = true;
    }

    world_node.children.push_back(std::move(mat_scope));
    for (auto& ch : scene_children) world_node.children.push_back(std::move(ch));
    out_layer.root.children.push_back(std::move(world_node));
    RecomputePrimPaths(out_layer.root, "");
    return true;
}

// ============================================================================
// ASCII (.usda) Writer from UsdLayer
// ============================================================================
static const char* InferUsdAttrTypePrefix(const std::string& key) {
    if (key == "xformOp:translate") return "double3 ";
    if (key == "xformOp:rotateXYZ") return "float3 ";
    if (key == "xformOp:scale") return "float3 ";
    if (key == "xformOpOrder") return "uniform token[] ";
    if (key == "material:binding") return "rel ";
    if (key == "skel:skeleton") return "rel ";
    if (key == "skel:animationSource") return "rel ";
    if (key == "joints") return "uniform token[] ";
    if (key == "outputs:surface.connect") return "token ";
    if (key == "info:id") return "uniform token ";
    if (key == "inputs:diffuseColor" || key == "inputs:emissiveColor" || key == "inputs:color") return "color3f ";
    if (key == "inputs:roughness" || key == "inputs:metallic" || key == "inputs:intensity" ||
        key == "inputs:radius" || key == "focalLength" || key == "horizontalAperture") return "float ";
    return "";
}

static void WriteUsdAsciiPrim(std::ostream& os, const UsdPrimNode& node, int indent_level) {
    const std::string ind(static_cast<size_t>(indent_level) * 4u, ' ');
    const std::string bind(static_cast<size_t>(indent_level + 1) * 4u, ' ');

    os << ind << node.specifier;
    if (!node.type.empty()) os << " " << node.type;
    os << " \"" << node.name << "\"";

    const bool has_meta = !node.api_schemas.empty() || !node.references.empty();
    if (has_meta) {
        os << " (\n";
        if (!node.api_schemas.empty()) {
            os << bind << "prepend apiSchemas = " << FormatTokenArray(node.api_schemas) << "\n";
        }
        if (!node.references.empty()) {
            os << bind << "prepend references = ";
            if (node.references.size() == 1) {
                os << "@" << node.references[0].asset_path << "@";
                if (!node.references[0].target_prim_path.empty()) {
                    os << "<" << node.references[0].target_prim_path << ">";
                }
            } else {
                os << "[";
                for (size_t i = 0; i < node.references.size(); ++i) {
                    if (i > 0) os << ", ";
                    os << "@" << node.references[i].asset_path << "@";
                    if (!node.references[i].target_prim_path.empty()) {
                        os << "<" << node.references[i].target_prim_path << ">";
                    }
                }
                os << "]";
            }
            os << "\n";
        }
        os << ind << ")";
    }

    os << "\n" << ind << "{\n";
    os << std::fixed << std::setprecision(4);

    // Emit string attributes in deterministic order
    std::vector<std::string> keys;
    keys.reserve(node.attrs.size());
    for (const auto& [k, _] : node.attrs) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    for (const auto& k : keys) {
        os << bind << InferUsdAttrTypePrefix(k) << k << " = " << node.attrs.at(k);
        if (auto mit = node.attr_meta.find(k); mit != node.attr_meta.end() && !mit->second.empty()) {
            os << " (\n" << bind << "    " << mit->second << "\n" << bind << ")";
        }
        os << "\n";
    }
    if (node.type == "Shader") {
        os << bind << "token outputs:surface\n";
    }

    // Emit binary arrays as authentic OpenUSD ASCII arrays
    const auto& b = node.bin;
    if (b.has_bind_transforms) {
        os << bind << "uniform matrix4d[] bindTransforms = [";
        const size_t nb = b.bind_transforms.size() / 16u;
        for (size_t i = 0; i < nb; ++i) {
            if (i > 0) os << ", ";
            const double* m = &b.bind_transforms[i * 16u];
            os << "( (" << m[0] << ", " << m[1] << ", " << m[2] << ", " << m[3] << "), "
               << "(" << m[4] << ", " << m[5] << ", " << m[6] << ", " << m[7] << "), "
               << "(" << m[8] << ", " << m[9] << ", " << m[10] << ", " << m[11] << "), "
               << "(" << m[12] << ", " << m[13] << ", " << m[14] << ", " << m[15] << ") )";
        }
        os << "]\n";
    }
    if (b.has_rest_transforms) {
        os << bind << "uniform matrix4d[] restTransforms = [";
        const size_t nb = b.rest_transforms.size() / 16u;
        for (size_t i = 0; i < nb; ++i) {
            if (i > 0) os << ", ";
            const double* m = &b.rest_transforms[i * 16u];
            os << "( (" << m[0] << ", " << m[1] << ", " << m[2] << ", " << m[3] << "), "
               << "(" << m[4] << ", " << m[5] << ", " << m[6] << ", " << m[7] << "), "
               << "(" << m[8] << ", " << m[9] << ", " << m[10] << ", " << m[11] << "), "
               << "(" << m[12] << ", " << m[13] << ", " << m[14] << ", " << m[15] << ") )";
        }
        os << "]\n";
    }
    if (b.has_face_counts) {
        os << bind << "int[] faceVertexCounts = [";
        for (size_t i = 0; i < b.face_counts.size(); ++i) {
            if (i > 0) os << ", ";
            os << b.face_counts[i];
        }
        os << "]\n";
    }
    if (b.has_face_indices) {
        os << bind << "int[] faceVertexIndices = [";
        for (size_t i = 0; i < b.face_indices.size(); ++i) {
            if (i > 0) os << ", ";
            os << b.face_indices[i];
        }
        os << "]\n";
    }
    if (b.has_points) {
        os << bind << "point3f[] points = [";
        for (size_t i = 0; i + 2 < b.points.size(); i += 3) {
            if (i > 0) os << ", ";
            os << "(" << b.points[i] << ", " << b.points[i + 1] << ", " << b.points[i + 2] << ")";
        }
        os << "]\n";
    }
    if (b.has_normals) {
        os << bind << "normal3f[] normals = [";
        for (size_t i = 0; i + 2 < b.normals.size(); i += 3) {
            if (i > 0) os << ", ";
            os << "(" << b.normals[i] << ", " << b.normals[i + 1] << ", " << b.normals[i + 2] << ")";
        }
        os << "]\n";
    }
    if (b.has_uvs) {
        os << bind << "texCoord2f[] primvars:st = [";
        for (size_t i = 0; i + 1 < b.uvs.size(); i += 2) {
            if (i > 0) os << ", ";
            os << "(" << b.uvs[i] << ", " << b.uvs[i + 1] << ")";
        }
        os << "]\n";
    }
    if (b.has_joint_indices) {
        os << bind << "int[] primvars:skel:jointIndices = [";
        for (size_t i = 0; i < b.joint_indices.size(); ++i) {
            if (i > 0) os << ", ";
            os << b.joint_indices[i];
        }
        os << "] (\n" << bind << "    elementSize = " << b.joint_elem_size << "\n"
           << bind << "    interpolation = \"vertex\"\n" << bind << ")\n";
    }
    if (b.has_joint_weights) {
        os << bind << "float[] primvars:skel:jointWeights = [";
        for (size_t i = 0; i < b.joint_weights.size(); ++i) {
            if (i > 0) os << ", ";
            os << b.joint_weights[i];
        }
        os << "] (\n" << bind << "    elementSize = " << b.joint_elem_size << "\n"
           << bind << "    interpolation = \"vertex\"\n" << bind << ")\n";
    }
    if (b.has_anim_translations) {
        os << bind << "float3[] translations.timeSamples = {\n";
        for (size_t s = 0; s < b.anim_translations.size(); ++s) {
            const auto& ts = b.anim_translations[s];
            os << bind << "    " << ts.time_code << ": [";
            for (size_t i = 0; i + 2 < ts.xyz.size(); i += 3) {
                if (i > 0) os << ", ";
                os << "(" << ts.xyz[i] << ", " << ts.xyz[i + 1] << ", " << ts.xyz[i + 2] << ")";
            }
            os << "],\n";
        }
        os << bind << "}\n";
    }
    if (b.has_anim_rotations) {
        os << bind << "quatf[] rotations.timeSamples = {\n";
        for (size_t s = 0; s < b.anim_rotations.size(); ++s) {
            const auto& rs = b.anim_rotations[s];
            os << bind << "    " << rs.time_code << ": [";
            for (size_t i = 0; i + 3 < rs.wxyz.size(); i += 4) {
                if (i > 0) os << ", ";
                os << "(" << rs.wxyz[i] << ", " << rs.wxyz[i + 1] << ", " << rs.wxyz[i + 2] << ", " << rs.wxyz[i + 3] << ")";
            }
            os << "],\n";
        }
        os << bind << "}\n";
    }
    if (b.has_anim_scales) {
        os << bind << "half3[] scales.timeSamples = {\n";
        for (size_t s = 0; s < b.anim_scales.size(); ++s) {
            const auto& ss = b.anim_scales[s];
            os << bind << "    " << ss.time_code << ": [";
            for (size_t i = 0; i + 2 < ss.xyz.size(); i += 3) {
                if (i > 0) os << ", ";
                os << "(" << ss.xyz[i] << ", " << ss.xyz[i + 1] << ", " << ss.xyz[i + 2] << ")";
            }
            os << "],\n";
        }
        os << bind << "}\n";
    }

    for (const auto& ch : node.children) {
        WriteUsdAsciiPrim(os, ch, indent_level + 1);
    }
    os << ind << "}\n";
}

static bool WriteUsdAsciiLayer(const UsdLayer& layer,
                               const std::string& out_path,
                               uint64_t* out_bytes,
                               std::string* out_err) {
    std::error_code ec;
    fs::path p(out_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);

    std::ofstream f(out_path, std::ios::out | std::ios::trunc);
    if (!f) {
        if (out_err) *out_err = "Failed to open output .usda path: " + out_path;
        return false;
    }

    f << "#usda 1.0\n"
      << "(\n";
    if (!layer.default_prim.empty()) {
        f << "    defaultPrim = \"" << layer.default_prim << "\"\n";
    }
    f << "    metersPerUnit = " << layer.meters_per_unit << "\n"
      << "    upAxis = \"" << layer.up_axis << "\"\n";
    if (layer.has_time_codes_per_second) {
        f << "    timeCodesPerSecond = " << layer.time_codes_per_second << "\n";
    }
    if (layer.has_time_range) {
        f << "    startTimeCode = " << layer.start_time_code << "\n"
          << "    endTimeCode = " << layer.end_time_code << "\n";
    }
    if (!layer.sublayers.empty()) {
        f << "    subLayers = [";
        for (size_t i = 0; i < layer.sublayers.size(); ++i) {
            if (i > 0) f << ", ";
            f << "@" << layer.sublayers[i] << "@";
        }
        f << "]\n";
    }
    f << ")\n\n";

    for (const auto& ch : layer.root.children) {
        WriteUsdAsciiPrim(f, ch, 0);
    }

    f.flush();
    if (!f) {
        if (out_err) *out_err = "I/O error writing USD file: " + out_path;
        return false;
    }
    if (out_bytes) *out_bytes = static_cast<uint64_t>(f.tellp());
    return true;
}

} // namespace

// ============================================================================
// Public API Implementations
// ============================================================================
bool IsUsdCrateFile(const std::string& file_path) {
    std::ifstream f(file_path, std::ios::binary);
    if (!f) return false;
    char magic[8]{};
    f.read(magic, 8);
    return f.gcount() == 8 && std::memcmp(magic, kCrateMagic, 8) == 0;
}

bool ImportUsdAsciiFile(const std::string& path,
                        FImportedSceneResult& out,
                        FUsdSceneMetadata* out_meta) {
    UsdLayer composed;
    std::string err;
    if (!LoadComposedUsdLayer(path, composed, nullptr, &err)) {
        out = FImportedSceneResult{};
        out.import_id = Uuid7::New();
        out.error = err;
        return false;
    }
    return ExtractComposedUsdScene(composed, out, out_meta, nullptr);
}

bool ImportUsdCrateFile(const std::string& usdc_path,
                        FImportedSceneResult& out,
                        FUsdSceneMetadata* out_meta,
                        FUsdCompositionStats* out_comp) {
    if (!IsUsdCrateFile(usdc_path)) {
        out = FImportedSceneResult{};
        out.import_id = Uuid7::New();
        out.error = "File is not a valid PXR-USDC binary Crate archive: " + usdc_path;
        return false;
    }
    UsdLayer composed;
    std::string err;
    if (!LoadComposedUsdLayer(usdc_path, composed, out_comp, &err)) {
        out = FImportedSceneResult{};
        out.import_id = Uuid7::New();
        out.error = err;
        return false;
    }
    return ExtractComposedUsdScene(composed, out, out_meta, nullptr);
}

bool ExportWorldToUsda(UWorld* world,
                       const std::string& out_usda_path,
                       FUsdExportResult* out_res) {
    FUsdExportResult res;
    UsdLayer layer;
    if (!BuildWorldUsdLayer(world, layer, &res, &res.error)) {
        if (out_res) *out_res = std::move(res);
        return false;
    }
    if (!WriteUsdAsciiLayer(layer, out_usda_path, &res.bytes_written, &res.error)) {
        if (out_res) *out_res = std::move(res);
        return false;
    }
    res.ok = true;
    if (out_res) *out_res = std::move(res);
    return true;
}

bool ExportWorldToUsdAscii(UWorld* world,
                           const std::string& out_usda_path,
                           std::string* out_error) {
    FUsdExportResult res;
    if (!ExportWorldToUsda(world, out_usda_path, &res)) {
        if (out_error) *out_error = res.error;
        return false;
    }
    return true;
}

bool ExportWorldToUsdCrate(UWorld* world,
                           const std::string& out_usdc_path,
                           FUsdExportResult* out_res) {
    FUsdExportResult res;
    UsdLayer layer;
    if (!BuildWorldUsdLayer(world, layer, &res, &res.error)) {
        if (out_res) *out_res = std::move(res);
        return false;
    }
    if (!WriteUsdCrateLayer(layer, out_usdc_path, &res.bytes_written, &res.error)) {
        if (out_res) *out_res = std::move(res);
        return false;
    }
    res.ok = true;
    if (out_res) *out_res = std::move(res);
    return true;
}

bool ImportUsdStageComposed(UWorld* world,
                            const std::string& root_usd_path,
                            FUsdImportResult* out_res,
                            FUsdCompositionStats* out_comp) {
    FUsdImportResult res;
    if (!world) {
        res.error = "Null UWorld pointer";
        if (out_res) *out_res = std::move(res);
        return false;
    }

    UsdLayer composed;
    FUsdCompositionStats comp;
    if (!LoadComposedUsdLayer(root_usd_path, composed, &comp, &res.error)) {
        if (out_comp) *out_comp = comp;
        if (out_res) *out_res = std::move(res);
        return false;
    }

    FImportedSceneResult scene;
    FUsdSceneMetadata meta;
    if (!ExtractComposedUsdScene(composed, scene, &meta, world)) {
        res.error = scene.error;
        if (out_comp) *out_comp = comp;
        if (out_res) *out_res = std::move(res);
        return false;
    }

    res.static_meshes = scene.static_meshes;
    res.skeletal_meshes = scene.skeletal_meshes;
    res.animations = scene.animations;
    res.materials = scene.materials;
    res.static_meshes_imported = static_cast<uint32_t>(scene.static_meshes.size());
    res.skeletal_meshes_imported = static_cast<uint32_t>(scene.skeletal_meshes.size());
    res.animations_imported = static_cast<uint32_t>(scene.animations.size());
    res.materials_imported = static_cast<uint32_t>(scene.materials.size());

    // 1. Spawn static mesh actors
    for (const auto& inst : meta.mesh_instances) {
        if (inst.mesh_index < 0 || static_cast<size_t>(inst.mesh_index) >= scene.static_meshes.size()) continue;
        FActorSpawnParameters sp;
        sp.Name = FName(inst.name.c_str());
        AActor* actor = NewObject<AActor>(world, sp.Name);
        world->RegisterActor(actor);

        auto* smc = NewObject<UStaticMeshComponent>(actor, FName(TEXT("StaticMesh")));
        smc->SetStaticMesh(scene.static_meshes[static_cast<size_t>(inst.mesh_index)]);
        if (inst.material_index >= 0 && static_cast<size_t>(inst.material_index) < scene.materials.size()) {
            smc->SetMaterial(0, scene.materials[static_cast<size_t>(inst.material_index)]);
        }
        actor->SetRootComponent(smc);
        smc->SetWorldTransform(inst.world_transform);
        smc->RegisterComponent();

        res.spawned_actors.push_back(actor);
        res.actors_spawned++;
    }

    // 2. Spawn skeletal mesh actors (SkelRoot)
    for (const auto& sinst : meta.skel_instances) {
        if (sinst.skeletal_mesh_index < 0 ||
            static_cast<size_t>(sinst.skeletal_mesh_index) >= scene.skeletal_meshes.size()) continue;
        AActor* actor = NewObject<AActor>(world, FName(sinst.name.c_str()));
        world->RegisterActor(actor);

        auto* skc = NewObject<USkeletalMeshComponent>(actor, FName(TEXT("SkeletalMesh")));
        skc->SetSkeletalMesh(scene.skeletal_meshes[static_cast<size_t>(sinst.skeletal_mesh_index)]);
        if (sinst.material_index >= 0 && static_cast<size_t>(sinst.material_index) < scene.materials.size()) {
            skc->SetMaterial(0, scene.materials[static_cast<size_t>(sinst.material_index)]);
        }
        if (sinst.animation_index >= 0 && static_cast<size_t>(sinst.animation_index) < scene.animations.size()) {
            skc->PlayAnimation(scene.animations[static_cast<size_t>(sinst.animation_index)], true);
        }
        actor->SetRootComponent(skc);
        skc->SetWorldTransform(sinst.world_transform);
        skc->RegisterComponent();

        res.spawned_actors.push_back(actor);
        res.actors_spawned++;
    }

    // 3. Spawn lights
    for (const auto& l : meta.lights) {
        AActor* actor = NewObject<AActor>(world, FName(l.name.c_str()));
        world->RegisterActor(actor);
        if (l.type == "DistantLight") {
            auto* dlc = NewObject<UDirectionalLightComponent>(actor, FName(TEXT("DirectionalLight")));
            dlc->SetLightColor(l.color);
            dlc->SetIntensity(l.intensity);
            actor->SetRootComponent(dlc);
            dlc->SetWorldTransform(l.transform);
            dlc->RegisterComponent();
        } else {
            auto* plc = NewObject<UPointLightComponent>(actor, FName(TEXT("PointLight")));
            plc->SetLightColor(l.color);
            plc->SetIntensity(l.intensity);
            plc->SetAttenuationRadius(l.radius_cm);
            actor->SetRootComponent(plc);
            plc->SetWorldTransform(l.transform);
            plc->RegisterComponent();
        }
        res.spawned_actors.push_back(actor);
        res.actors_spawned++;
        res.lights_imported++;
    }

    // 4. Spawn cameras
    for (const auto& c : meta.cameras) {
        auto* cam_actor = NewObject<ACameraActor>(world, FName(c.name.c_str()));
        world->RegisterActor(cam_actor);
        if (cam_actor->CameraComponent) {
            cam_actor->CameraComponent->SetFieldOfView(c.fov_deg);
            cam_actor->CameraComponent->SetWorldTransform(c.transform);
            cam_actor->CameraComponent->RegisterComponent();
        }
        res.spawned_actors.push_back(cam_actor);
        res.actors_spawned++;
        res.cameras_imported++;
    }

    res.ok = true;
    if (out_comp) *out_comp = comp;
    if (out_res) *out_res = std::move(res);
    return true;
}

bool ImportUsdaIntoWorld(UWorld* world,
                         const std::string& usda_path,
                         FUsdImportResult* out_res,
                         FUsdCompositionStats* out_comp) {
    return ImportUsdStageComposed(world, usda_path, out_res, out_comp);
}

bool ImportUsdCrateIntoWorld(UWorld* world,
                             const std::string& usdc_path,
                             FUsdImportResult* out_res,
                             FUsdCompositionStats* out_comp) {
    if (!IsUsdCrateFile(usdc_path)) {
        if (out_res) {
            *out_res = FUsdImportResult{};
            out_res->error = "File is not a valid PXR-USDC binary Crate archive: " + usdc_path;
        }
        return false;
    }
    return ImportUsdStageComposed(world, usdc_path, out_res, out_comp);
}

bool ExportSkeletalMeshToUsd(const USkeletalMesh* skel_mesh,
                             const UAnimSequence* anim_seq,
                             const std::string& out_path,
                             std::string* out_error) {
    if (!skel_mesh) {
        if (out_error) *out_error = "Null USkeletalMesh pointer";
        return false;
    }

    UsdLayer layer;
    layer.default_prim = "Root";
    layer.up_axis = "Z";
    layer.has_up_axis = true;
    layer.meters_per_unit = 0.01;
    layer.has_meters_per_unit = true;
    layer.time_codes_per_second = 24.0;
    layer.has_time_codes_per_second = true;
    layer.root.specifier = "def";
    layer.root.type = "Stage";
    layer.root.name = "Root";
    layer.root.path = "/";

    double end_tc = 0.0;
    UsdPrimNode sr = BuildSkelRootNode(skel_mesh, anim_seq, "Root", "/Root", nullptr, "",
                                       layer.time_codes_per_second, end_tc);
    if (anim_seq) {
        layer.start_time_code = 0.0;
        layer.end_time_code = end_tc;
        layer.has_time_range = true;
    }
    layer.root.children.push_back(std::move(sr));
    RecomputePrimPaths(layer.root, "");

    const std::string ext = ToLowerUsd(fs::path(out_path).extension().string());
    if (ext == ".usdc") {
        return WriteUsdCrateLayer(layer, out_path, nullptr, out_error);
    }
    return WriteUsdAsciiLayer(layer, out_path, nullptr, out_error);
}

FUsdSkelImportResult ImportUsdSkelFile(const std::string& usd_path, UObject* outer) {
    FUsdSkelImportResult res;
    UsdLayer composed;
    if (!LoadComposedUsdLayer(usd_path, composed, nullptr, &res.error)) {
        return res;
    }

    FImportedSceneResult scene;
    FUsdSceneMetadata meta;
    if (!ExtractComposedUsdScene(composed, scene, &meta, outer)) {
        res.error = scene.error;
        return res;
    }
    if (scene.skeletal_meshes.empty()) {
        res.error = "USD file contains no UsdSkel SkelRoot prim: " + usd_path;
        return res;
    }

    res.skeletal_mesh = scene.skeletal_meshes[0];
    res.bone_count = static_cast<uint32_t>(res.skeletal_mesh->RefSkeleton.GetNum());
    res.vertex_count = static_cast<uint32_t>(res.skeletal_mesh->BasePositions.Num());
    if (!scene.animations.empty()) {
        res.anim_sequence = scene.animations[0];
        uint32_t max_k = 0;
        for (int32 i = 0; i < res.anim_sequence->BoneTracks.Num(); ++i) {
            const auto& tr = res.anim_sequence->BoneTracks[i];
            max_k = std::max(max_k, static_cast<uint32_t>(tr.PosKeys.Num()));
            max_k = std::max(max_k, static_cast<uint32_t>(tr.RotKeys.Num()));
            max_k = std::max(max_k, static_cast<uint32_t>(tr.ScaleKeys.Num()));
        }
        res.keyframe_count = max_k;
    }
    res.ok = true;
    return res;
}

} // namespace ooovio
