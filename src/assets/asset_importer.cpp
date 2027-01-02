#include "ooo/asset_importer.h"
#include "ooo/ddc.h"
#include "ooo/pak_vfs.h"
#include "ooo/uasset_reader.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_usd.h"
#include "ue/Engine/Engine.h"
#include "ue/Serialization/JsonSerializer.h"

#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace ooo {
namespace {

constexpr uint32_t kGltfMagic = 0x46546C67u;     // "glTF"
constexpr uint32_t kGltfChunkJson = 0x4E4F534Au; // "JSON"
constexpr uint32_t kGltfChunkBin = 0x004E4942u;  // "BIN\0"

constexpr uint32_t kPakMagicV11 = 0x5A6F12E1u;
constexpr uint32_t kPakVersionV11 = 11u;

std::string ToLowerAscii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string TrimStr(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) {
        ++start;
    }
    size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

bool ReadFileBytes(const std::string& path, std::vector<uint8_t>& out_bytes, std::string* out_err = nullptr) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (out_err) *out_err = "Failed to open file: " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < 0) {
        if (out_err) *out_err = "Failed to determine file size: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    out_bytes.resize(static_cast<size_t>(sz));
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out_bytes.data()), sz)) {
        if (out_err) *out_err = "Failed to read file: " + path;
        return false;
    }
    return true;
}

FVector3f Normalize3f(const FVector3f& v, const FVector3f& fallback = FVector3f(0.f, 0.f, 1.f)) {
    const float len_sq = v.X * v.X + v.Y * v.Y + v.Z * v.Z;
    if (len_sq <= 1e-12f) return fallback;
    const float inv = 1.0f / std::sqrt(len_sq);
    return FVector3f(v.X * inv, v.Y * inv, v.Z * inv);
}

FVector3f Cross3f(const FVector3f& a, const FVector3f& b) {
    return FVector3f(
        a.Y * b.Z - a.Z * b.Y,
        a.Z * b.X - a.X * b.Z,
        a.X * b.Y - a.Y * b.X);
}

FVector3f Sub3f(const FVector3f& a, const FVector3f& b) {
    return FVector3f(a.X - b.X, a.Y - b.Y, a.Z - b.Z);
}

FVector3f ComputeOrthoTangent(const FVector3f& n) {
    const FVector3f ref = (std::fabs(n.Z) < 0.9f) ? FVector3f(0.f, 0.f, 1.f) : FVector3f(1.f, 0.f, 0.f);
    return Normalize3f(Cross3f(ref, n), FVector3f(1.f, 0.f, 0.f));
}

std::vector<FVector3f> ComputeSmoothNormalsForIndexedMesh(const std::vector<FVector3f>& positions,
                                                          const std::vector<uint32_t>& indices) {
    std::vector<FVector3f> accum(positions.size(), FVector3f(0.f, 0.f, 0.f));
    for (size_t i = 0; i + 2 < indices.size(); i += 3) {
        const uint32_t i0 = indices[i + 0];
        const uint32_t i1 = indices[i + 1];
        const uint32_t i2 = indices[i + 2];
        if (i0 >= positions.size() || i1 >= positions.size() || i2 >= positions.size()) continue;
        const FVector3f e1 = Sub3f(positions[i1], positions[i0]);
        const FVector3f e2 = Sub3f(positions[i2], positions[i0]);
        const FVector3f fn = Cross3f(e1, e2); // area-weighted face normal
        for (uint32_t idx : {i0, i1, i2}) {
            accum[idx].X += fn.X;
            accum[idx].Y += fn.Y;
            accum[idx].Z += fn.Z;
        }
    }
    for (auto& n : accum) {
        n = Normalize3f(n, FVector3f(0.f, 0.f, 1.f));
    }
    return accum;
}

bool Base64Decode(std::string_view input, std::vector<uint8_t>& out) {
    out.clear();
    out.reserve((input.size() * 3u) / 4u);

    auto decode_char = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+' || c == '-') return 62;
        if (c == '/' || c == '_') return 63;
        return -1;
    };

    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : input) {
        if (std::isspace(c)) continue;
        if (c == '=') break;
        const int d = decode_char(c);
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return true;
}

std::string UrlDecode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            int hi = hex(s[i + 1]);
            int lo = hex(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

template <typename T>
void WritePod(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

// ============================================================================
// Wavefront .obj + .mtl parsing helpers
// ============================================================================
struct ObjCorner {
    int32_t pos = -1;
    int32_t uv = -1;
    int32_t norm = -1;

    bool operator==(const ObjCorner& o) const {
        return pos == o.pos && uv == o.uv && norm == o.norm;
    }
};

struct ObjCornerHash {
    size_t operator()(const ObjCorner& c) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(c.pos)) * 73856093ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c.uv)) * 19349663ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c.norm)) * 83492791ULL;
        return static_cast<size_t>(h);
    }
};

struct ObjTri {
    ObjCorner v[3];
};

int32_t ResolveObjIndex(int32_t raw_idx, size_t array_size) {
    if (raw_idx > 0) {
        const size_t idx = static_cast<size_t>(raw_idx - 1);
        return (idx < array_size) ? static_cast<int32_t>(idx) : -1;
    }
    if (raw_idx < 0) {
        const int64_t resolved = static_cast<int64_t>(array_size) + static_cast<int64_t>(raw_idx);
        return (resolved >= 0 && static_cast<size_t>(resolved) < array_size)
            ? static_cast<int32_t>(resolved)
            : -1;
    }
    return -1;
}

bool ParseObjFaceVertex(const std::string& token,
                        size_t pos_count,
                        size_t uv_count,
                        size_t norm_count,
                        ObjCorner& out_corner) {
    out_corner = ObjCorner{};
    const size_t s1 = token.find('/');
    try {
        if (s1 == std::string::npos) {
            out_corner.pos = ResolveObjIndex(std::stoi(token), pos_count);
            return out_corner.pos >= 0;
        }
        const std::string p_str = token.substr(0, s1);
        if (p_str.empty()) return false;
        out_corner.pos = ResolveObjIndex(std::stoi(p_str), pos_count);
        if (out_corner.pos < 0) return false;

        const size_t s2 = token.find('/', s1 + 1);
        if (s2 == std::string::npos) {
            const std::string t_str = token.substr(s1 + 1);
            if (!t_str.empty()) {
                out_corner.uv = ResolveObjIndex(std::stoi(t_str), uv_count);
            }
        } else {
            const std::string t_str = token.substr(s1 + 1, s2 - (s1 + 1));
            const std::string n_str = token.substr(s2 + 1);
            if (!t_str.empty()) {
                out_corner.uv = ResolveObjIndex(std::stoi(t_str), uv_count);
            }
            if (!n_str.empty()) {
                out_corner.norm = ResolveObjIndex(std::stoi(n_str), norm_count);
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}

void ParseMtlLibrary(const fs::path& mtl_path,
                     std::unordered_map<std::string, UMaterialInterface*>& mtl_map) {
    std::ifstream f(mtl_path);
    if (!f) return;

    UMaterial* current = nullptr;
    std::string line;
    while (std::getline(f, line)) {
        const size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) line.resize(hash_pos);
        line = TrimStr(line);
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string key;
        iss >> key;
        if (key == "newmtl") {
            std::string name;
            std::getline(iss, name);
            name = TrimStr(name);
            if (!name.empty()) {
                auto it = mtl_map.find(name);
                if (it != mtl_map.end()) {
                    current = Cast<UMaterial>(it->second);
                } else {
                    current = NewObject<UMaterial>(nullptr, FName(name.c_str()));
                    current->BlendMode = BLEND_Opaque;
                    current->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor::White);
                    current->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);
                    current->ScalarParameters.Add(FName(TEXT("Roughness")), 0.5f);
                    mtl_map[name] = current;
                }
            }
        } else if (current) {
            if (key == "Kd") {
                float r = 1.f, g = 1.f, b = 1.f;
                if (iss >> r >> g >> b) {
                    FLinearColor c = current->GetEffectiveVector(FName(TEXT("BaseColor")), FLinearColor::White);
                    c.R = r; c.G = g; c.B = b;
                    current->VectorParameters.Add(FName(TEXT("BaseColor")), c);
                }
            } else if (key == "d") {
                float alpha = 1.f;
                if (iss >> alpha) {
                    FLinearColor c = current->GetEffectiveVector(FName(TEXT("BaseColor")), FLinearColor::White);
                    c.A = alpha;
                    current->VectorParameters.Add(FName(TEXT("BaseColor")), c);
                    if (alpha < 0.999f) current->BlendMode = BLEND_Translucent;
                }
            } else if (key == "Tr") {
                float tr = 0.f;
                if (iss >> tr) {
                    float alpha = 1.f - tr;
                    FLinearColor c = current->GetEffectiveVector(FName(TEXT("BaseColor")), FLinearColor::White);
                    c.A = alpha;
                    current->VectorParameters.Add(FName(TEXT("BaseColor")), c);
                    if (alpha < 0.999f) current->BlendMode = BLEND_Translucent;
                }
            } else if (key == "Pr") {
                float rough = 0.5f;
                if (iss >> rough) {
                    current->ScalarParameters.Add(FName(TEXT("Roughness")), FMath::Clamp(rough, 0.f, 1.f));
                }
            } else if (key == "Pm") {
                float metal = 0.f;
                if (iss >> metal) {
                    current->ScalarParameters.Add(FName(TEXT("Metallic")), FMath::Clamp(metal, 0.f, 1.f));
                }
            } else if (key == "Ns") {
                float ns = 0.f;
                if (iss >> ns) {
                    float rough = FMath::Clamp(1.0f - std::sqrt(std::max(0.f, ns) / 1000.f), 0.04f, 1.0f);
                    current->ScalarParameters.Add(FName(TEXT("Roughness")), rough);
                }
            }
        }
    }
}

// ============================================================================
// glTF 2.0 helper structures & accessor readers
// ============================================================================
struct GltfBufferView {
    int32_t buffer = -1;
    size_t byte_offset = 0;
    size_t byte_length = 0;
    size_t byte_stride = 0;
};

struct GltfAccessor {
    int32_t buffer_view = -1;
    size_t byte_offset = 0;
    int32_t component_type = 0;
    size_t count = 0;
    int num_components = 0;
    bool normalized = false;
};

struct GltfNode {
    std::string name;
    int32_t mesh = -1;
    int32_t skin = -1;
    int32_t parent = -1;
    std::vector<int32_t> children;
    FTransform local_transform = FTransform::Identity;
    double local_matrix[16] = {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    };
};

struct GltfSkin {
    std::string name;
    int32_t skeleton_root = -1;
    std::vector<int32_t> joints;
    int32_t inverse_bind_matrices = -1;
};

int GltfTypeComponentCount(const std::string& type_str) {
    if (type_str == "SCALAR") return 1;
    if (type_str == "VEC2") return 2;
    if (type_str == "VEC3") return 3;
    if (type_str == "VEC4") return 4;
    if (type_str == "MAT2") return 4;
    if (type_str == "MAT3") return 9;
    if (type_str == "MAT4") return 16;
    return 0;
}

size_t GltfComponentByteSize(int32_t comp_type) {
    switch (comp_type) {
        case 5120: return 1; // BYTE
        case 5121: return 1; // UNSIGNED_BYTE
        case 5122: return 2; // SHORT
        case 5123: return 2; // UNSIGNED_SHORT
        case 5125: return 4; // UNSIGNED_INT
        case 5126: return 4; // FLOAT
        default:   return 0;
    }
}

FTransform DecomposeGltfColumnMajorMat4(const double m[16]) {
    // glTF matrices are column-major:
    // col0 = (m[0], m[1], m[2]), col1 = (m[4], m[5], m[6]), col2 = (m[8], m[9], m[10]), trans = (m[12], m[13], m[14])
    FVector trans(m[12], m[13], m[14]);
    FVector c0(m[0], m[1], m[2]);
    FVector c1(m[4], m[5], m[6]);
    FVector c2(m[8], m[9], m[10]);

    double sx = c0.Size();
    double sy = c1.Size();
    double sz = c2.Size();
    if (sx < 1e-8) sx = 1.0;
    if (sy < 1e-8) sy = 1.0;
    if (sz < 1e-8) sz = 1.0;

    FVector rx = c0 / sx;
    FVector ry = c1 / sy;
    FVector rz = c2 / sz;
    if (FVector::DotProduct(FVector::CrossProduct(rx, ry), rz) < 0.0) {
        sz = -sz;
        rz = -rz;
    }

    FMatrix rot_mat(rx, ry, rz, FVector::ZeroVector);
    return FTransform(rot_mat.ToQuat(), trans, FVector(sx, sy, sz));
}

void BuildGltfColumnMajorMat4(const FTransform& xf, double out_m[16]) {
    const FVector c0 = xf.Rotation.RotateVector(FVector(xf.Scale3D.X, 0.0, 0.0));
    const FVector c1 = xf.Rotation.RotateVector(FVector(0.0, xf.Scale3D.Y, 0.0));
    const FVector c2 = xf.Rotation.RotateVector(FVector(0.0, 0.0, xf.Scale3D.Z));
    out_m[0] = c0.X; out_m[1] = c0.Y; out_m[2] = c0.Z; out_m[3] = 0.0;
    out_m[4] = c1.X; out_m[5] = c1.Y; out_m[6] = c1.Z; out_m[7] = 0.0;
    out_m[8] = c2.X; out_m[9] = c2.Y; out_m[10] = c2.Z; out_m[11] = 0.0;
    out_m[12] = xf.Translation.X; out_m[13] = xf.Translation.Y; out_m[14] = xf.Translation.Z; out_m[15] = 1.0;
}

void MulGltfColumnMajorMat4(const double a[16], const double b[16], double out_m[16]) {
    double r[16]{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            double sum = 0.0;
            for (int k = 0; k < 4; ++k) {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            r[col * 4 + row] = sum;
        }
    }
    std::memcpy(out_m, r, sizeof(r));
}

bool ReadGltfAccessorAsFloats(const std::vector<std::vector<uint8_t>>& buffers,
                              const std::vector<GltfBufferView>& views,
                              const std::vector<GltfAccessor>& accessors,
                              int32_t accessor_idx,
                              std::vector<float>& out_vals,
                              int& out_num_comps) {
    out_vals.clear();
    out_num_comps = 0;
    if (accessor_idx < 0 || static_cast<size_t>(accessor_idx) >= accessors.size()) return false;
    const auto& acc = accessors[static_cast<size_t>(accessor_idx)];
    if (acc.num_components <= 0) return false;
    out_num_comps = acc.num_components;
    out_vals.assign(acc.count * static_cast<size_t>(acc.num_components), 0.0f);
    if (acc.count == 0) return true;
    if (acc.buffer_view < 0 || static_cast<size_t>(acc.buffer_view) >= views.size()) {
        return true; // glTF allows omitted bufferView (zero-initialized)
    }

    const auto& bv = views[static_cast<size_t>(acc.buffer_view)];
    if (bv.buffer < 0 || static_cast<size_t>(bv.buffer) >= buffers.size()) return false;
    const auto& buf = buffers[static_cast<size_t>(bv.buffer)];

    const size_t comp_sz = GltfComponentByteSize(acc.component_type);
    if (comp_sz == 0) return false;
    const size_t elem_sz = comp_sz * static_cast<size_t>(acc.num_components);
    const size_t stride = (bv.byte_stride > 0) ? bv.byte_stride : elem_sz;
    if (stride < elem_sz) return false;

    const size_t base_off = bv.byte_offset + acc.byte_offset;
    const size_t needed_end = base_off + (acc.count - 1) * stride + elem_sz;
    if (needed_end > buf.size()) return false;

    for (size_t i = 0; i < acc.count; ++i) {
        const uint8_t* elem_ptr = buf.data() + base_off + i * stride;
        for (int c = 0; c < acc.num_components; ++c) {
            const uint8_t* p = elem_ptr + static_cast<size_t>(c) * comp_sz;
            float v = 0.0f;
            switch (acc.component_type) {
                case 5126: { // FLOAT
                    std::memcpy(&v, p, sizeof(float));
                    break;
                }
                case 5120: { // BYTE
                    int8_t s = static_cast<int8_t>(*p);
                    v = acc.normalized ? std::max(static_cast<float>(s) / 127.0f, -1.0f) : static_cast<float>(s);
                    break;
                }
                case 5121: { // UNSIGNED_BYTE
                    uint8_t u = *p;
                    v = acc.normalized ? (static_cast<float>(u) / 255.0f) : static_cast<float>(u);
                    break;
                }
                case 5122: { // SHORT
                    int16_t s = 0;
                    std::memcpy(&s, p, sizeof(int16_t));
                    v = acc.normalized ? std::max(static_cast<float>(s) / 32767.0f, -1.0f) : static_cast<float>(s);
                    break;
                }
                case 5123: { // UNSIGNED_SHORT
                    uint16_t u = 0;
                    std::memcpy(&u, p, sizeof(uint16_t));
                    v = acc.normalized ? (static_cast<float>(u) / 65535.0f) : static_cast<float>(u);
                    break;
                }
                case 5125: { // UNSIGNED_INT
                    uint32_t u = 0;
                    std::memcpy(&u, p, sizeof(uint32_t));
                    v = static_cast<float>(u);
                    break;
                }
                default:
                    return false;
            }
            out_vals[i * static_cast<size_t>(acc.num_components) + static_cast<size_t>(c)] = v;
        }
    }
    return true;
}

bool ReadGltfAccessorAsUInts(const std::vector<std::vector<uint8_t>>& buffers,
                             const std::vector<GltfBufferView>& views,
                             const std::vector<GltfAccessor>& accessors,
                             int32_t accessor_idx,
                             std::vector<uint32_t>& out_vals,
                             int& out_num_comps) {
    out_vals.clear();
    out_num_comps = 0;
    if (accessor_idx < 0 || static_cast<size_t>(accessor_idx) >= accessors.size()) return false;
    const auto& acc = accessors[static_cast<size_t>(accessor_idx)];
    if (acc.num_components <= 0) return false;
    out_num_comps = acc.num_components;
    out_vals.assign(acc.count * static_cast<size_t>(acc.num_components), 0u);
    if (acc.count == 0) return true;
    if (acc.buffer_view < 0 || static_cast<size_t>(acc.buffer_view) >= views.size()) {
        return true;
    }

    const auto& bv = views[static_cast<size_t>(acc.buffer_view)];
    if (bv.buffer < 0 || static_cast<size_t>(bv.buffer) >= buffers.size()) return false;
    const auto& buf = buffers[static_cast<size_t>(bv.buffer)];

    const size_t comp_sz = GltfComponentByteSize(acc.component_type);
    if (comp_sz == 0) return false;
    const size_t elem_sz = comp_sz * static_cast<size_t>(acc.num_components);
    const size_t stride = (bv.byte_stride > 0) ? bv.byte_stride : elem_sz;
    if (stride < elem_sz) return false;

    const size_t base_off = bv.byte_offset + acc.byte_offset;
    const size_t needed_end = base_off + (acc.count - 1) * stride + elem_sz;
    if (needed_end > buf.size()) return false;

    for (size_t i = 0; i < acc.count; ++i) {
        const uint8_t* elem_ptr = buf.data() + base_off + i * stride;
        for (int c = 0; c < acc.num_components; ++c) {
            const uint8_t* p = elem_ptr + static_cast<size_t>(c) * comp_sz;
            uint32_t u = 0;
            switch (acc.component_type) {
                case 5121: u = *p; break;
                case 5123: { uint16_t v = 0; std::memcpy(&v, p, 2); u = v; break; }
                case 5125: { std::memcpy(&u, p, 4); break; }
                case 5120: { int8_t v = static_cast<int8_t>(*p); u = v > 0 ? static_cast<uint32_t>(v) : 0u; break; }
                case 5122: { int16_t v = 0; std::memcpy(&v, p, 2); u = v > 0 ? static_cast<uint32_t>(v) : 0u; break; }
                case 5126: { float v = 0.f; std::memcpy(&v, p, 4); u = v > 0.f ? static_cast<uint32_t>(v) : 0u; break; }
                default: return false;
            }
            out_vals[i * static_cast<size_t>(acc.num_components) + static_cast<size_t>(c)] = u;
        }
    }
    return true;
}

} // namespace

// ============================================================================
// Wavefront .obj Importer
// ============================================================================
bool ImportObjFile(const std::string& path, FImportedSceneResult& out) {
    out = FImportedSceneResult{};
    out.import_id = Uuid7::New();

    std::ifstream file(path);
    if (!file) {
        out.error = "Failed to open OBJ file: " + path;
        return false;
    }

    const fs::path obj_path(path);
    const fs::path parent_dir = obj_path.parent_path();
    std::string mesh_name = obj_path.stem().string();
    if (mesh_name.empty()) mesh_name = "ImportedObjMesh";

    std::vector<FVector3f> raw_positions;
    std::vector<FVector2f> raw_uvs;
    std::vector<FVector3f> raw_normals;

    std::unordered_map<std::string, UMaterialInterface*> mtl_library;
    std::unordered_map<std::string, uint32_t> slot_name_to_idx;
    std::vector<std::string> slot_names;
    std::vector<std::vector<ObjTri>> slot_tris;

    auto ensure_slot = [&](const std::string& mat_name) -> uint32_t {
        auto it = slot_name_to_idx.find(mat_name);
        if (it != slot_name_to_idx.end()) return it->second;
        uint32_t idx = static_cast<uint32_t>(slot_names.size());
        slot_name_to_idx[mat_name] = idx;
        slot_names.push_back(mat_name);
        slot_tris.emplace_back();
        return idx;
    };

    int32_t active_slot = -1;
    std::string line;
    while (std::getline(file, line)) {
        const size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) line.resize(hash_pos);
        line = TrimStr(line);
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "v") {
            float x = 0.f, y = 0.f, z = 0.f;
            if (iss >> x >> y >> z) {
                raw_positions.emplace_back(x, y, z);
            }
        } else if (cmd == "vt") {
            float u = 0.f, v = 0.f;
            if (iss >> u >> v) {
                raw_uvs.emplace_back(u, v);
            }
        } else if (cmd == "vn") {
            float x = 0.f, y = 0.f, z = 0.f;
            if (iss >> x >> y >> z) {
                raw_normals.push_back(Normalize3f(FVector3f(x, y, z)));
            }
        } else if (cmd == "o") {
            std::string o_name;
            std::getline(iss, o_name);
            o_name = TrimStr(o_name);
            if (!o_name.empty() && raw_positions.empty()) {
                mesh_name = o_name;
            }
        } else if (cmd == "mtllib") {
            std::string mtl_rel;
            std::getline(iss, mtl_rel);
            mtl_rel = TrimStr(mtl_rel);
            if (!mtl_rel.empty()) {
                ParseMtlLibrary(parent_dir / mtl_rel, mtl_library);
            }
        } else if (cmd == "usemtl") {
            std::string mname;
            std::getline(iss, mname);
            mname = TrimStr(mname);
            if (mname.empty()) mname = "DefaultMaterial";
            active_slot = static_cast<int32_t>(ensure_slot(mname));
        } else if (cmd == "f") {
            std::vector<ObjCorner> poly;
            std::string tok;
            while (iss >> tok) {
                ObjCorner c;
                if (ParseObjFaceVertex(tok, raw_positions.size(), raw_uvs.size(), raw_normals.size(), c)) {
                    poly.push_back(c);
                }
            }
            if (poly.size() < 3) continue;
            if (active_slot < 0) {
                active_slot = static_cast<int32_t>(ensure_slot("DefaultMaterial"));
            }
            auto& bucket = slot_tris[static_cast<size_t>(active_slot)];
            for (size_t k = 1; k + 1 < poly.size(); ++k) {
                bucket.push_back(ObjTri{{poly[0], poly[k], poly[k + 1]}});
            }
        }
    }

    size_t total_tris = 0;
    for (const auto& b : slot_tris) total_tris += b.size();
    if (raw_positions.empty() || total_tris == 0) {
        out.error = "OBJ file contains no valid geometry: " + path;
        return false;
    }

    // Precompute smooth normals per raw position for any face corners lacking explicit normals
    std::vector<FVector3f> smooth_pos_normals(raw_positions.size(), FVector3f(0.f, 0.f, 0.f));
    bool any_missing_normals = false;
    for (const auto& bucket : slot_tris) {
        for (const auto& tri : bucket) {
            for (int k = 0; k < 3; ++k) {
                if (tri.v[k].norm < 0) any_missing_normals = true;
            }
            const FVector3f& p0 = raw_positions[static_cast<size_t>(tri.v[0].pos)];
            const FVector3f& p1 = raw_positions[static_cast<size_t>(tri.v[1].pos)];
            const FVector3f& p2 = raw_positions[static_cast<size_t>(tri.v[2].pos)];
            const FVector3f fn = Cross3f(Sub3f(p1, p0), Sub3f(p2, p0));
            for (int k = 0; k < 3; ++k) {
                auto& acc = smooth_pos_normals[static_cast<size_t>(tri.v[k].pos)];
                acc.X += fn.X;
                acc.Y += fn.Y;
                acc.Z += fn.Z;
            }
        }
    }
    if (any_missing_normals) {
        for (auto& n : smooth_pos_normals) {
            n = Normalize3f(n, FVector3f(0.f, 0.f, 1.f));
        }
    }

    // Build UStaticMesh with welded vertices & contiguous material sections
    auto* mesh = NewObject<UStaticMesh>(nullptr, FName(mesh_name.c_str()));
    mesh->RenderData->LODResources.SetNum(1);
    auto& lod = mesh->RenderData->LODResources[0];

    std::unordered_map<ObjCorner, uint32_t, ObjCornerHash> vertex_dedup;
    FBox bounds;

    // Remap only non-empty slots to compact 0..M-1 material indices
    std::vector<uint32_t> active_slot_indices;
    for (size_t s = 0; s < slot_tris.size(); ++s) {
        if (!slot_tris[s].empty()) active_slot_indices.push_back(static_cast<uint32_t>(s));
    }

    for (uint32_t mat_idx = 0; mat_idx < active_slot_indices.size(); ++mat_idx) {
        const uint32_t raw_slot = active_slot_indices[mat_idx];
        const std::string& slot_name = slot_names[raw_slot];

        UMaterialInterface* mat = nullptr;
        auto mtl_it = mtl_library.find(slot_name);
        if (mtl_it != mtl_library.end()) {
            mat = mtl_it->second;
        } else {
            auto* default_mat = NewObject<UMaterial>(nullptr, FName(slot_name.c_str()));
            default_mat->BlendMode = BLEND_Opaque;
            default_mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor::White);
            default_mat->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);
            default_mat->ScalarParameters.Add(FName(TEXT("Roughness")), 0.5f);
            mat = default_mat;
        }
        out.materials.push_back(mat);
        mesh->MaterialSlotNames.Add(FName(slot_name.c_str()));
        mesh->StaticMaterials.Add(FStaticMaterial(mat, FName(slot_name.c_str())));

        const uint32_t first_index = static_cast<uint32_t>(lod.Indices.Num());
        const auto& bucket = slot_tris[raw_slot];
        for (const auto& tri : bucket) {
            for (int k = 0; k < 3; ++k) {
                const ObjCorner& corner = tri.v[k];
                auto vit = vertex_dedup.find(corner);
                uint32_t v_idx = 0;
                if (vit != vertex_dedup.end()) {
                    v_idx = vit->second;
                } else {
                    v_idx = static_cast<uint32_t>(lod.Positions.Num());
                    vertex_dedup[corner] = v_idx;

                    const FVector3f pos = raw_positions[static_cast<size_t>(corner.pos)];
                    const FVector3f nrm = (corner.norm >= 0)
                        ? raw_normals[static_cast<size_t>(corner.norm)]
                        : smooth_pos_normals[static_cast<size_t>(corner.pos)];
                    const FVector2f uv = (corner.uv >= 0)
                        ? raw_uvs[static_cast<size_t>(corner.uv)]
                        : FVector2f(0.f, 0.f);

                    lod.Positions.Add(pos);
                    lod.Normals.Add(nrm);
                    lod.Tangents.Add(ComputeOrthoTangent(nrm));
                    lod.UVs.Add(uv);
                    bounds += FVector(pos.X, pos.Y, pos.Z);
                }
                lod.Indices.Add(v_idx);
            }
            lod.TriangleMaterialSlots.Add(static_cast<int32>(mat_idx));
        }
        const uint32_t index_count = static_cast<uint32_t>(lod.Indices.Num()) - first_index;
        lod.Sections.Add(FMeshSectionRange{mat_idx, first_index, index_count});
    }

    lod.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(FColor::White, static_cast<uint32>(lod.Positions.Num()));
    lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
    lod.CachedIndexCount = static_cast<uint32>(lod.Indices.Num());
    mesh->RenderData->Bounds = bounds;

    out.static_meshes.push_back(mesh);
    out.ok = true;
    return true;
}

// ============================================================================
// glTF 2.0 (.gltf + .glb) Importer
// ============================================================================
bool ImportGltfFile(const std::string& path, FImportedSceneResult& out) {
    out = FImportedSceneResult{};
    out.import_id = Uuid7::New();

    std::vector<uint8_t> raw_file;
    if (!ReadFileBytes(path, raw_file, &out.error)) {
        return false;
    }
    if (raw_file.empty()) {
        out.error = "Empty glTF file: " + path;
        return false;
    }

    std::string json_text;
    std::vector<uint8_t> glb_bin_chunk;
    bool is_glb = false;

    if (raw_file.size() >= 12) {
        uint32_t magic = 0;
        std::memcpy(&magic, raw_file.data(), 4);
        if (magic == kGltfMagic) {
            is_glb = true;
            uint32_t version = 0;
            uint32_t total_len = 0;
            std::memcpy(&version, raw_file.data() + 4, 4);
            std::memcpy(&total_len, raw_file.data() + 8, 4);
            if (version != 2u) {
                out.error = "Unsupported GLB version: " + std::to_string(version);
                return false;
            }
            if (total_len > raw_file.size() || total_len < 12u) {
                out.error = "Invalid GLB container length";
                return false;
            }

            size_t pos = 12;
            while (pos + 8 <= total_len) {
                uint32_t chunk_len = 0;
                uint32_t chunk_type = 0;
                std::memcpy(&chunk_len, raw_file.data() + pos, 4);
                std::memcpy(&chunk_type, raw_file.data() + pos + 4, 4);
                pos += 8;
                if (pos + chunk_len > total_len) {
                    out.error = "Truncated GLB chunk";
                    return false;
                }
                if (chunk_type == kGltfChunkJson && json_text.empty()) {
                    json_text.assign(reinterpret_cast<const char*>(raw_file.data() + pos), chunk_len);
                } else if (chunk_type == kGltfChunkBin && glb_bin_chunk.empty()) {
                    glb_bin_chunk.assign(raw_file.data() + pos, raw_file.data() + pos + chunk_len);
                }
                pos += chunk_len;
            }
            if (json_text.empty()) {
                out.error = "GLB missing JSON chunk";
                return false;
            }
        }
    }

    if (!is_glb) {
        json_text.assign(reinterpret_cast<const char*>(raw_file.data()), raw_file.size());
    }

    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(json_text)), root) || !root.IsValid()) {
        out.error = "Failed to parse glTF JSON: " + path;
        return false;
    }

    const fs::path base_dir = fs::path(path).parent_path();

    // 1. Load buffers
    std::vector<std::vector<uint8_t>> buffers;
    const auto& j_buffers = root->GetArrayField(TEXT("buffers"));
    buffers.reserve(static_cast<size_t>(j_buffers.Num()));
    for (int32 i = 0; i < j_buffers.Num(); ++i) {
        const auto& jbuf = j_buffers[i]->AsObject();
        std::vector<uint8_t> data;
        if (jbuf.IsValid()) {
            FString uri_fstr;
            if (jbuf->TryGetStringField(TEXT("uri"), uri_fstr) && !uri_fstr.IsEmpty()) {
                const std::string uri = uri_fstr.Std();
                if (uri.rfind("data:", 0) == 0) {
                    const size_t comma = uri.find(',');
                    if (comma == std::string::npos) {
                        out.error = "Invalid glTF data URI in buffer " + std::to_string(i);
                        return false;
                    }
                    const std::string header = uri.substr(0, comma);
                    const std::string payload = uri.substr(comma + 1);
                    if (header.find(";base64") != std::string::npos) {
                        if (!Base64Decode(payload, data)) {
                            out.error = "Failed to decode base64 buffer " + std::to_string(i);
                            return false;
                        }
                    } else {
                        const std::string decoded = UrlDecode(payload);
                        data.assign(decoded.begin(), decoded.end());
                    }
                } else {
                    const fs::path ext_path = base_dir / UrlDecode(uri);
                    if (!ReadFileBytes(ext_path.string(), data, &out.error)) {
                        return false;
                    }
                }
            } else if (is_glb && i == 0) {
                data = glb_bin_chunk;
            }
        }
        buffers.push_back(std::move(data));
    }

    // 2. Parse bufferViews
    std::vector<GltfBufferView> buffer_views;
    const auto& j_views = root->GetArrayField(TEXT("bufferViews"));
    buffer_views.reserve(static_cast<size_t>(j_views.Num()));
    for (int32 i = 0; i < j_views.Num(); ++i) {
        GltfBufferView bv;
        const auto& jv = j_views[i]->AsObject();
        if (jv.IsValid()) {
            bv.buffer = jv->GetIntegerField(TEXT("buffer"));
            double bo = 0.0, bl = 0.0, bs = 0.0;
            if (jv->TryGetNumberField(TEXT("byteOffset"), bo) && bo > 0.0) bv.byte_offset = static_cast<size_t>(bo);
            if (jv->TryGetNumberField(TEXT("byteLength"), bl) && bl > 0.0) bv.byte_length = static_cast<size_t>(bl);
            if (jv->TryGetNumberField(TEXT("byteStride"), bs) && bs > 0.0) bv.byte_stride = static_cast<size_t>(bs);
        }
        buffer_views.push_back(bv);
    }

    // 3. Parse accessors
    std::vector<GltfAccessor> accessors;
    const auto& j_accessors = root->GetArrayField(TEXT("accessors"));
    accessors.reserve(static_cast<size_t>(j_accessors.Num()));
    for (int32 i = 0; i < j_accessors.Num(); ++i) {
        GltfAccessor acc;
        const auto& ja = j_accessors[i]->AsObject();
        if (ja.IsValid()) {
            int32 bv_idx = -1;
            if (ja->TryGetNumberField(TEXT("bufferView"), bv_idx)) acc.buffer_view = bv_idx;
            double bo = 0.0, cnt = 0.0;
            if (ja->TryGetNumberField(TEXT("byteOffset"), bo) && bo > 0.0) acc.byte_offset = static_cast<size_t>(bo);
            if (ja->TryGetNumberField(TEXT("count"), cnt) && cnt > 0.0) acc.count = static_cast<size_t>(cnt);
            acc.component_type = ja->GetIntegerField(TEXT("componentType"));
            acc.num_components = GltfTypeComponentCount(ja->GetStringField(TEXT("type")).Std());
            acc.normalized = ja->GetBoolField(TEXT("normalized"));
        }
        accessors.push_back(acc);
    }

    // 4. Parse materials
    const auto& j_materials = root->GetArrayField(TEXT("materials"));
    out.materials.reserve(static_cast<size_t>(j_materials.Num()));
    for (int32 i = 0; i < j_materials.Num(); ++i) {
        const auto& jm = j_materials[i]->AsObject();
        std::string mat_name = "GltfMaterial_" + std::to_string(i);
        if (jm.IsValid()) {
            FString n;
            if (jm->TryGetStringField(TEXT("name"), n) && !n.IsEmpty()) mat_name = n.Std();
        }
        auto* mat = NewObject<UMaterial>(nullptr, FName(mat_name.c_str()));
        mat->BlendMode = BLEND_Opaque;
        FLinearColor base_color = FLinearColor::White;
        float metallic = 1.0f;
        float roughness = 1.0f;

        if (jm.IsValid()) {
            const TSharedPtr<FJsonObject>* pbr = nullptr;
            if (jm->TryGetObjectField(TEXT("pbrMetallicRoughness"), pbr) && pbr && pbr->IsValid()) {
                const TArray<TSharedPtr<FJsonValue>>* bcf = nullptr;
                if ((*pbr)->TryGetArrayField(TEXT("baseColorFactor"), bcf) && bcf && bcf->Num() >= 3) {
                    base_color.R = static_cast<float>((*bcf)[0]->AsNumber());
                    base_color.G = static_cast<float>((*bcf)[1]->AsNumber());
                    base_color.B = static_cast<float>((*bcf)[2]->AsNumber());
                    base_color.A = (bcf->Num() >= 4) ? static_cast<float>((*bcf)[3]->AsNumber()) : 1.0f;
                }
                double mf = 0.0, rf = 0.0;
                if ((*pbr)->TryGetNumberField(TEXT("metallicFactor"), mf)) metallic = static_cast<float>(mf);
                if ((*pbr)->TryGetNumberField(TEXT("roughnessFactor"), rf)) roughness = static_cast<float>(rf);
            }

            const TArray<TSharedPtr<FJsonValue>>* ef = nullptr;
            if (jm->TryGetArrayField(TEXT("emissiveFactor"), ef) && ef && ef->Num() >= 3) {
                FLinearColor em(
                    static_cast<float>((*ef)[0]->AsNumber()),
                    static_cast<float>((*ef)[1]->AsNumber()),
                    static_cast<float>((*ef)[2]->AsNumber()),
                    1.0f);
                mat->VectorParameters.Add(FName(TEXT("EmissiveColor")), em);
            }

            FString alpha_mode;
            if (jm->TryGetStringField(TEXT("alphaMode"), alpha_mode)) {
                const std::string am = alpha_mode.Std();
                if (am == "BLEND") {
                    mat->BlendMode = BLEND_Translucent;
                } else if (am == "MASK") {
                    mat->BlendMode = BLEND_Masked;
                    double cutoff = 0.5;
                    jm->TryGetNumberField(TEXT("alphaCutoff"), cutoff);
                    mat->ScalarParameters.Add(FName(TEXT("AlphaCutoff")), static_cast<float>(cutoff));
                }
            }
        }

        mat->VectorParameters.Add(FName(TEXT("BaseColor")), base_color);
        mat->ScalarParameters.Add(FName(TEXT("Metallic")), metallic);
        mat->ScalarParameters.Add(FName(TEXT("Roughness")), roughness);
        out.materials.push_back(mat);
    }

    // 5. Parse nodes hierarchy
    std::vector<GltfNode> nodes;
    const auto& j_nodes = root->GetArrayField(TEXT("nodes"));
    nodes.resize(static_cast<size_t>(j_nodes.Num()));
    for (int32 i = 0; i < j_nodes.Num(); ++i) {
        auto& nd = nodes[static_cast<size_t>(i)];
        nd.name = "Node_" + std::to_string(i);
        const auto& jn = j_nodes[i]->AsObject();
        if (!jn.IsValid()) continue;

        FString n;
        if (jn->TryGetStringField(TEXT("name"), n) && !n.IsEmpty()) nd.name = n.Std();
        int32 m_idx = -1, s_idx = -1;
        if (jn->TryGetNumberField(TEXT("mesh"), m_idx)) nd.mesh = m_idx;
        if (jn->TryGetNumberField(TEXT("skin"), s_idx)) nd.skin = s_idx;

        const TArray<TSharedPtr<FJsonValue>>* mat_arr = nullptr;
        if (jn->TryGetArrayField(TEXT("matrix"), mat_arr) && mat_arr && mat_arr->Num() == 16) {
            for (int k = 0; k < 16; ++k) nd.local_matrix[k] = (*mat_arr)[k]->AsNumber();
            nd.local_transform = DecomposeGltfColumnMajorMat4(nd.local_matrix);
        } else {
            FVector trans = FVector::ZeroVector;
            FQuat rot = FQuat::Identity;
            FVector scale = FVector::OneVector;

            const TArray<TSharedPtr<FJsonValue>>* t_arr = nullptr;
            if (jn->TryGetArrayField(TEXT("translation"), t_arr) && t_arr && t_arr->Num() >= 3) {
                trans = FVector((*t_arr)[0]->AsNumber(), (*t_arr)[1]->AsNumber(), (*t_arr)[2]->AsNumber());
            }
            const TArray<TSharedPtr<FJsonValue>>* r_arr = nullptr;
            if (jn->TryGetArrayField(TEXT("rotation"), r_arr) && r_arr && r_arr->Num() >= 4) {
                rot = FQuat((*r_arr)[0]->AsNumber(), (*r_arr)[1]->AsNumber(),
                            (*r_arr)[2]->AsNumber(), (*r_arr)[3]->AsNumber()).GetNormalized();
            }
            const TArray<TSharedPtr<FJsonValue>>* s_arr = nullptr;
            if (jn->TryGetArrayField(TEXT("scale"), s_arr) && s_arr && s_arr->Num() >= 3) {
                scale = FVector((*s_arr)[0]->AsNumber(), (*s_arr)[1]->AsNumber(), (*s_arr)[2]->AsNumber());
            }
            nd.local_transform = FTransform(rot, trans, scale);
            BuildGltfColumnMajorMat4(nd.local_transform, nd.local_matrix);
        }

        const TArray<TSharedPtr<FJsonValue>>* ch_arr = nullptr;
        if (jn->TryGetArrayField(TEXT("children"), ch_arr) && ch_arr) {
            for (int32 c = 0; c < ch_arr->Num(); ++c) {
                int32 child_idx = static_cast<int32>((*ch_arr)[c]->AsNumber());
                nd.children.push_back(child_idx);
            }
        }
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (int32 child_idx : nodes[i].children) {
            if (child_idx >= 0 && static_cast<size_t>(child_idx) < nodes.size()) {
                nodes[static_cast<size_t>(child_idx)].parent = static_cast<int32_t>(i);
            }
        }
    }

    // 6. Parse skins & map mesh index -> skin index
    std::vector<GltfSkin> skins;
    const auto& j_skins = root->GetArrayField(TEXT("skins"));
    skins.reserve(static_cast<size_t>(j_skins.Num()));
    for (int32 i = 0; i < j_skins.Num(); ++i) {
        GltfSkin sk;
        sk.name = "Skin_" + std::to_string(i);
        const auto& js = j_skins[i]->AsObject();
        if (js.IsValid()) {
            FString n;
            if (js->TryGetStringField(TEXT("name"), n) && !n.IsEmpty()) sk.name = n.Std();
            int32 sr = -1, ibm = -1;
            if (js->TryGetNumberField(TEXT("skeleton"), sr)) sk.skeleton_root = sr;
            if (js->TryGetNumberField(TEXT("inverseBindMatrices"), ibm)) sk.inverse_bind_matrices = ibm;
            const auto& j_joints = js->GetArrayField(TEXT("joints"));
            for (int32 j = 0; j < j_joints.Num(); ++j) {
                sk.joints.push_back(static_cast<int32_t>(j_joints[j]->AsNumber()));
            }
        }
        skins.push_back(std::move(sk));
    }

    std::unordered_map<int32_t, int32_t> mesh_to_skin;
    for (const auto& nd : nodes) {
        if (nd.mesh >= 0 && nd.skin >= 0 && static_cast<size_t>(nd.skin) < skins.size()) {
            mesh_to_skin[nd.mesh] = nd.skin;
        }
    }

    // 7. Parse meshes -> UStaticMesh or USkeletalMesh
    const auto& j_meshes = root->GetArrayField(TEXT("meshes"));
    std::vector<int32_t> mesh_to_static_idx(static_cast<size_t>(j_meshes.Num()), -1);
    std::vector<int32_t> mesh_to_skeletal_idx(static_cast<size_t>(j_meshes.Num()), -1);
    for (int32 m_idx = 0; m_idx < j_meshes.Num(); ++m_idx) {
        const auto& jm = j_meshes[m_idx]->AsObject();
        if (!jm.IsValid()) continue;

        std::string mesh_name = fs::path(path).stem().string();
        if (j_meshes.Num() > 1) mesh_name += "_" + std::to_string(m_idx);
        FString n;
        if (jm->TryGetStringField(TEXT("name"), n) && !n.IsEmpty()) mesh_name = n.Std();

        const auto& j_prims = jm->GetArrayField(TEXT("primitives"));
        if (j_prims.IsEmpty()) continue;

        bool has_skin_attribs = false;
        for (int32 p = 0; p < j_prims.Num(); ++p) {
            const auto& jp = j_prims[p]->AsObject();
            if (!jp.IsValid()) continue;
            const auto& attrs = jp->GetObjectField(TEXT("attributes"));
            if (attrs.IsValid() && attrs->HasField(TEXT("JOINTS_0")) && attrs->HasField(TEXT("WEIGHTS_0"))) {
                has_skin_attribs = true;
                break;
            }
        }

        int32_t skin_idx = -1;
        auto m2s = mesh_to_skin.find(m_idx);
        if (m2s != mesh_to_skin.end()) {
            skin_idx = m2s->second;
        } else if (has_skin_attribs && !skins.empty()) {
            skin_idx = 0;
        }
        const bool is_skeletal = has_skin_attribs && (skin_idx >= 0) && (static_cast<size_t>(skin_idx) < skins.size());

        struct PrimitiveGeom {
            std::vector<FVector3f> positions;
            std::vector<FVector3f> normals;
            std::vector<FVector3f> tangents;
            std::vector<FVector2f> uvs;
            std::vector<FColor> colors;
            std::vector<FSkinVertexInfluence> influences;
            std::vector<uint32_t> indices;
            int32_t material_idx = -1;
        };

        std::vector<PrimitiveGeom> decoded_prims;
        decoded_prims.reserve(static_cast<size_t>(j_prims.Num()));

        for (int32 p = 0; p < j_prims.Num(); ++p) {
            const auto& jp = j_prims[p]->AsObject();
            if (!jp.IsValid()) continue;
            const auto& attrs = jp->GetObjectField(TEXT("attributes"));
            if (!attrs.IsValid()) continue;

            int32 pos_acc = -1;
            if (!attrs->TryGetNumberField(TEXT("POSITION"), pos_acc)) continue;

            std::vector<float> pos_f;
            int pos_comps = 0;
            if (!ReadGltfAccessorAsFloats(buffers, buffer_views, accessors, pos_acc, pos_f, pos_comps) || pos_comps < 3) {
                out.error = "Failed to decode glTF POSITION accessor";
                return false;
            }
            const size_t nv = pos_f.size() / static_cast<size_t>(pos_comps);
            if (nv == 0) continue;

            PrimitiveGeom pg;
            pg.positions.resize(nv);
            for (size_t v = 0; v < nv; ++v) {
                pg.positions[v] = FVector3f(
                    pos_f[v * static_cast<size_t>(pos_comps) + 0],
                    pos_f[v * static_cast<size_t>(pos_comps) + 1],
                    pos_f[v * static_cast<size_t>(pos_comps) + 2]);
            }

            // Indices (optional; if omitted, sequential 0..nv-1)
            int32 idx_acc = -1;
            if (jp->TryGetNumberField(TEXT("indices"), idx_acc)) {
                int idx_comps = 0;
                if (!ReadGltfAccessorAsUInts(buffers, buffer_views, accessors, idx_acc, pg.indices, idx_comps)) {
                    out.error = "Failed to decode glTF indices accessor";
                    return false;
                }
            } else {
                pg.indices.resize(nv);
                for (size_t v = 0; v < nv; ++v) pg.indices[v] = static_cast<uint32_t>(v);
            }

            // Normals
            int32 norm_acc = -1;
            if (attrs->TryGetNumberField(TEXT("NORMAL"), norm_acc)) {
                std::vector<float> nf;
                int n_comps = 0;
                if (ReadGltfAccessorAsFloats(buffers, buffer_views, accessors, norm_acc, nf, n_comps) &&
                    n_comps >= 3 && nf.size() >= nv * static_cast<size_t>(n_comps)) {
                    pg.normals.resize(nv);
                    for (size_t v = 0; v < nv; ++v) {
                        pg.normals[v] = Normalize3f(FVector3f(
                            nf[v * static_cast<size_t>(n_comps) + 0],
                            nf[v * static_cast<size_t>(n_comps) + 1],
                            nf[v * static_cast<size_t>(n_comps) + 2]));
                    }
                }
            }
            if (pg.normals.size() != nv) {
                pg.normals = ComputeSmoothNormalsForIndexedMesh(pg.positions, pg.indices);
            }

            // Tangents
            int32 tan_acc = -1;
            if (attrs->TryGetNumberField(TEXT("TANGENT"), tan_acc)) {
                std::vector<float> tf;
                int t_comps = 0;
                if (ReadGltfAccessorAsFloats(buffers, buffer_views, accessors, tan_acc, tf, t_comps) &&
                    t_comps >= 3 && tf.size() >= nv * static_cast<size_t>(t_comps)) {
                    pg.tangents.resize(nv);
                    for (size_t v = 0; v < nv; ++v) {
                        pg.tangents[v] = Normalize3f(FVector3f(
                            tf[v * static_cast<size_t>(t_comps) + 0],
                            tf[v * static_cast<size_t>(t_comps) + 1],
                            tf[v * static_cast<size_t>(t_comps) + 2]),
                            FVector3f(1.f, 0.f, 0.f));
                    }
                }
            }
            if (pg.tangents.size() != nv) {
                pg.tangents.resize(nv);
                for (size_t v = 0; v < nv; ++v) {
                    pg.tangents[v] = ComputeOrthoTangent(pg.normals[v]);
                }
            }

            // TEXCOORD_0
            int32 uv_acc = -1;
            pg.uvs.assign(nv, FVector2f(0.f, 0.f));
            if (attrs->TryGetNumberField(TEXT("TEXCOORD_0"), uv_acc)) {
                std::vector<float> uf;
                int u_comps = 0;
                if (ReadGltfAccessorAsFloats(buffers, buffer_views, accessors, uv_acc, uf, u_comps) &&
                    u_comps >= 2 && uf.size() >= nv * static_cast<size_t>(u_comps)) {
                    for (size_t v = 0; v < nv; ++v) {
                        pg.uvs[v] = FVector2f(
                            uf[v * static_cast<size_t>(u_comps) + 0],
                            uf[v * static_cast<size_t>(u_comps) + 1]);
                    }
                }
            }

            // COLOR_0
            int32 col_acc = -1;
            pg.colors.assign(nv, FColor::White);
            if (attrs->TryGetNumberField(TEXT("COLOR_0"), col_acc)) {
                std::vector<float> cf;
                int c_comps = 0;
                if (ReadGltfAccessorAsFloats(buffers, buffer_views, accessors, col_acc, cf, c_comps) &&
                    c_comps >= 3 && cf.size() >= nv * static_cast<size_t>(c_comps)) {
                    for (size_t v = 0; v < nv; ++v) {
                        const float r = FMath::Clamp(cf[v * static_cast<size_t>(c_comps) + 0], 0.f, 1.f);
                        const float g = FMath::Clamp(cf[v * static_cast<size_t>(c_comps) + 1], 0.f, 1.f);
                        const float b = FMath::Clamp(cf[v * static_cast<size_t>(c_comps) + 2], 0.f, 1.f);
                        const float a = (c_comps >= 4)
                            ? FMath::Clamp(cf[v * static_cast<size_t>(c_comps) + 3], 0.f, 1.f)
                            : 1.0f;
                        pg.colors[v] = FColor(
                            static_cast<uint8>(std::lrint(r * 255.f)),
                            static_cast<uint8>(std::lrint(g * 255.f)),
                            static_cast<uint8>(std::lrint(b * 255.f)),
                            static_cast<uint8>(std::lrint(a * 255.f)));
                    }
                }
            }

            // Skinning weights & joints
            if (is_skeletal) {
                pg.influences.resize(nv);
                std::vector<uint32_t> joints_u;
                std::vector<float> weights_f;
                int j_comps = 0, w_comps = 0;
                int32 j_acc = -1, w_acc = -1;
                bool has_j = attrs->TryGetNumberField(TEXT("JOINTS_0"), j_acc) &&
                             ReadGltfAccessorAsUInts(buffers, buffer_views, accessors, j_acc, joints_u, j_comps) &&
                             j_comps >= 4;
                bool has_w = attrs->TryGetNumberField(TEXT("WEIGHTS_0"), w_acc) &&
                             ReadGltfAccessorAsFloats(buffers, buffer_views, accessors, w_acc, weights_f, w_comps) &&
                             w_comps >= 4;

                for (size_t v = 0; v < nv; ++v) {
                    FSkinVertexInfluence inf{};
                    if (has_j && has_w &&
                        joints_u.size() >= (v + 1) * static_cast<size_t>(j_comps) &&
                        weights_f.size() >= (v + 1) * static_cast<size_t>(w_comps)) {
                        float wsum = 0.0f;
                        float raw_w[4]{};
                        for (int k = 0; k < 4; ++k) {
                            inf.BoneIndices[k] = static_cast<uint16>(joints_u[v * static_cast<size_t>(j_comps) + static_cast<size_t>(k)]);
                            raw_w[k] = std::max(0.0f, weights_f[v * static_cast<size_t>(w_comps) + static_cast<size_t>(k)]);
                            wsum += raw_w[k];
                        }
                        if (wsum > 1e-6f) {
                            uint32_t byte_sum = 0;
                            int max_k = 0;
                            for (int k = 0; k < 4; ++k) {
                                const float norm_w = raw_w[k] / wsum;
                                inf.BoneWeights[k] = static_cast<uint8>(FMath::Clamp<long>(std::lrint(norm_w * 255.0f), 0L, 255L));
                                byte_sum += inf.BoneWeights[k];
                                if (raw_w[k] > raw_w[max_k]) max_k = k;
                            }
                            // Guarantee exact UNORM8 sum == 255
                            if (byte_sum != 255u) {
                                int diff = 255 - static_cast<int>(byte_sum);
                                int adjusted = static_cast<int>(inf.BoneWeights[max_k]) + diff;
                                inf.BoneWeights[max_k] = static_cast<uint8>(FMath::Clamp(adjusted, 0, 255));
                            }
                        } else {
                            inf.BoneIndices[0] = 0;
                            inf.BoneWeights[0] = 255u;
                        }
                    } else {
                        inf.BoneIndices[0] = 0;
                        inf.BoneWeights[0] = 255u;
                    }
                    pg.influences[v] = inf;
                }
            }

            int32 mat_i = -1;
            if (jp->TryGetNumberField(TEXT("material"), mat_i)) pg.material_idx = mat_i;

            decoded_prims.push_back(std::move(pg));
        }

        if (decoded_prims.empty()) continue;

        if (is_skeletal) {
            auto* sk = NewObject<USkeletalMesh>(nullptr, FName(mesh_name.c_str()));
            auto* skel = NewObject<USkeleton>(sk, FName((mesh_name + "_Skeleton").c_str()));
            sk->Skeleton = skel;

            const auto& gskin = skins[static_cast<size_t>(skin_idx)];
            std::unordered_map<int32_t, int32> node_to_bone;
            for (size_t b = 0; b < gskin.joints.size(); ++b) {
                node_to_bone[gskin.joints[b]] = static_cast<int32>(b);
            }
            for (size_t b = 0; b < gskin.joints.size(); ++b) {
                const int32_t node_idx = gskin.joints[b];
                std::string bname = "Bone_" + std::to_string(b);
                int32 parent_bone = INDEX_NONE;
                FTransform ref_pose = FTransform::Identity;
                if (node_idx >= 0 && static_cast<size_t>(node_idx) < nodes.size()) {
                    const auto& nd = nodes[static_cast<size_t>(node_idx)];
                    bname = nd.name;
                    ref_pose = nd.local_transform;
                    auto pit = node_to_bone.find(nd.parent);
                    if (pit != node_to_bone.end()) parent_bone = pit->second;
                }
                sk->RefSkeleton.RefBoneInfo.Add(FMeshBoneInfo{FName(bname.c_str()), parent_bone});
                sk->RefSkeleton.RefBonePose.Add(ref_pose);
            }
            skel->ReferenceSkeleton = sk->RefSkeleton;

            FBox bounds;
            for (size_t p = 0; p < decoded_prims.size(); ++p) {
                const auto& pg = decoded_prims[p];
                const uint32_t base_v = static_cast<uint32_t>(sk->BasePositions.Num());
                const uint32_t first_idx = static_cast<uint32_t>(sk->Indices.Num());

                for (size_t v = 0; v < pg.positions.size(); ++v) {
                    sk->BasePositions.Add(pg.positions[v]);
                    sk->BaseNormals.Add(pg.normals[v]);
                    sk->BaseTangents.Add(pg.tangents[v]);
                    sk->BaseUVs.Add(pg.uvs[v]);
                    sk->BaseColors.Add(pg.colors[v]);
                    sk->SourceVertexIds.Add(base_v + static_cast<uint32_t>(v));
                    sk->SkinInfluences.Add(pg.influences[v]);
                    bounds += FVector(pg.positions[v].X, pg.positions[v].Y, pg.positions[v].Z);
                }
                for (uint32_t idx : pg.indices) {
                    sk->Indices.Add(base_v + idx);
                }

                UMaterialInterface* mat = (pg.material_idx >= 0 && static_cast<size_t>(pg.material_idx) < out.materials.size())
                    ? out.materials[static_cast<size_t>(pg.material_idx)]
                    : nullptr;
                const uint32_t mat_slot = static_cast<uint32_t>(sk->Materials.Num());
                sk->Materials.Add(mat);
                sk->Sections.Add(FMeshSectionRange{mat_slot, first_idx, static_cast<uint32_t>(pg.indices.size())});
            }

            sk->Bounds = bounds;
            sk->RawVertexCount = static_cast<uint32>(sk->BasePositions.Num());
            sk->CachedVertexCount = static_cast<uint32>(sk->BasePositions.Num());
            sk->CachedIndexCount = static_cast<uint32>(sk->Indices.Num());
            mesh_to_skeletal_idx[static_cast<size_t>(m_idx)] = static_cast<int32_t>(out.skeletal_meshes.size());
            out.skeletal_meshes.push_back(sk);
        } else {
            auto* sm = NewObject<UStaticMesh>(nullptr, FName(mesh_name.c_str()));
            sm->RenderData->LODResources.SetNum(1);
            auto& lod = sm->RenderData->LODResources[0];

            FBox bounds;
            for (size_t p = 0; p < decoded_prims.size(); ++p) {
                const auto& pg = decoded_prims[p];
                const uint32_t base_v = static_cast<uint32_t>(lod.Positions.Num());
                const uint32_t first_idx = static_cast<uint32_t>(lod.Indices.Num());

                for (size_t v = 0; v < pg.positions.size(); ++v) {
                    lod.Positions.Add(pg.positions[v]);
                    lod.Normals.Add(pg.normals[v]);
                    lod.Tangents.Add(pg.tangents[v]);
                    lod.UVs.Add(pg.uvs[v]);
                    lod.VertexBuffers.ColorVertexBuffer.Colors.Add(pg.colors[v]);
                    bounds += FVector(pg.positions[v].X, pg.positions[v].Y, pg.positions[v].Z);
                }
                for (uint32_t idx : pg.indices) {
                    lod.Indices.Add(base_v + idx);
                }

                UMaterialInterface* mat = (pg.material_idx >= 0 && static_cast<size_t>(pg.material_idx) < out.materials.size())
                    ? out.materials[static_cast<size_t>(pg.material_idx)]
                    : nullptr;
                FName slot_name = mat ? mat->GetFName() : FName(("Slot_" + std::to_string(p)).c_str());
                const uint32_t mat_slot = static_cast<uint32_t>(sm->StaticMaterials.Num());
                sm->StaticMaterials.Add(FStaticMaterial(mat, slot_name));
                sm->MaterialSlotNames.Add(slot_name);
                lod.Sections.Add(FMeshSectionRange{mat_slot, first_idx, static_cast<uint32_t>(pg.indices.size())});
                const size_t tri_cnt = pg.indices.size() / 3u;
                for (size_t t = 0; t < tri_cnt; ++t) {
                    lod.TriangleMaterialSlots.Add(static_cast<int32>(mat_slot));
                }
            }

            lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
            lod.CachedIndexCount = static_cast<uint32>(lod.Indices.Num());
            sm->RenderData->Bounds = bounds;
            mesh_to_static_idx[static_cast<size_t>(m_idx)] = static_cast<int32_t>(out.static_meshes.size());
            out.static_meshes.push_back(sm);
        }
    }

    // 7b. Traverse active glTF scene graph to preserve repeated mesh nodes and composed transforms
    const auto& j_scenes = root->GetArrayField(TEXT("scenes"));
    if (!j_scenes.IsEmpty()) {
        int32 active_scene = 0;
        root->TryGetNumberField(TEXT("scene"), active_scene);
        if (active_scene >= 0 && active_scene < j_scenes.Num() &&
            j_scenes[active_scene].IsValid() && j_scenes[active_scene]->Type == EJson::Object) {
            out.active_scene_index = active_scene;
            out.has_scene_nodes = true;
            const auto& js = j_scenes[active_scene]->AsObject();
            const TArray<TSharedPtr<FJsonValue>>* root_nodes = nullptr;
            if (js->TryGetArrayField(TEXT("nodes"), root_nodes) && root_nodes) {
                std::vector<uint8_t> visiting(nodes.size(), 0u);
                const double kIdentityM[16] = {
                    1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, 0.0, 0.0, 1.0
                };
                auto walkNode = [&](auto&& self, int32_t node_idx, const double parent_m[16]) -> void {
                    if (node_idx < 0 || static_cast<size_t>(node_idx) >= nodes.size()) return;
                    if (visiting[static_cast<size_t>(node_idx)]) return;
                    visiting[static_cast<size_t>(node_idx)] = 1u;

                    const auto& nd = nodes[static_cast<size_t>(node_idx)];
                    double world_m[16]{};
                    MulGltfColumnMajorMat4(parent_m, nd.local_matrix, world_m);

                    if (nd.mesh >= 0 && static_cast<size_t>(nd.mesh) < mesh_to_static_idx.size()) {
                        const int32_t sm_i = mesh_to_static_idx[static_cast<size_t>(nd.mesh)];
                        const int32_t sk_i = mesh_to_skeletal_idx[static_cast<size_t>(nd.mesh)];
                        if (sm_i >= 0 || sk_i >= 0) {
                            FImportedSceneNode placed;
                            placed.name = nd.name;
                            placed.node_index = node_idx;
                            placed.static_mesh_index = sm_i;
                            placed.skeletal_mesh_index = sk_i;
                            placed.world_transform = DecomposeGltfColumnMajorMat4(world_m);
                            out.scene_nodes.push_back(std::move(placed));
                        }
                    }

                    for (int32_t ch : nd.children) {
                        self(self, ch, world_m);
                    }
                    visiting[static_cast<size_t>(node_idx)] = 0u;
                };
                for (int32 ri = 0; ri < root_nodes->Num(); ++ri) {
                    if ((*root_nodes)[ri].IsValid()) {
                        walkNode(walkNode, static_cast<int32_t>((*root_nodes)[ri]->AsNumber()), kIdentityM);
                    }
                }
            }
        }
    }

    // 8. Parse animations -> UAnimSequence
    const auto& j_anims = root->GetArrayField(TEXT("animations"));
    for (int32 a_idx = 0; a_idx < j_anims.Num(); ++a_idx) {
        const auto& ja = j_anims[a_idx]->AsObject();
        if (!ja.IsValid()) continue;

        std::string anim_name = "Anim_" + std::to_string(a_idx);
        FString n;
        if (ja->TryGetStringField(TEXT("name"), n) && !n.IsEmpty()) anim_name = n.Std();

        auto* anim = NewObject<UAnimSequence>(nullptr, FName(anim_name.c_str()));

        struct SamplerData {
            std::vector<float> times;
            std::vector<float> values;
            int value_comps = 0;
            bool cubic = false;
        };
        const auto& j_samplers = ja->GetArrayField(TEXT("samplers"));
        std::vector<SamplerData> samplers(static_cast<size_t>(j_samplers.Num()));
        float max_time = 0.0f;

        for (int32 s = 0; s < j_samplers.Num(); ++s) {
            const auto& js = j_samplers[s]->AsObject();
            if (!js.IsValid()) continue;
            auto& sd = samplers[static_cast<size_t>(s)];
            int32 in_acc = js->GetIntegerField(TEXT("input"));
            int32 out_acc = js->GetIntegerField(TEXT("output"));
            sd.cubic = (js->GetStringField(TEXT("interpolation")).Std() == "CUBICSPLINE");

            int t_comps = 0;
            if (ReadGltfAccessorAsFloats(buffers, buffer_views, accessors, in_acc, sd.times, t_comps)) {
                for (float t : sd.times) {
                    if (t > max_time) max_time = t;
                }
            }
            ReadGltfAccessorAsFloats(buffers, buffer_views, accessors, out_acc, sd.values, sd.value_comps);
        }

        std::unordered_map<int32_t, int32> node_to_track_idx;
        const auto& j_channels = ja->GetArrayField(TEXT("channels"));
        for (int32 c = 0; c < j_channels.Num(); ++c) {
            const auto& jc = j_channels[c]->AsObject();
            if (!jc.IsValid()) continue;
            int32 sampler_idx = jc->GetIntegerField(TEXT("sampler"));
            if (sampler_idx < 0 || static_cast<size_t>(sampler_idx) >= samplers.size()) continue;
            const auto& sd = samplers[static_cast<size_t>(sampler_idx)];
            if (sd.times.empty() || sd.values.empty()) continue;

            const auto& target = jc->GetObjectField(TEXT("target"));
            if (!target.IsValid()) continue;
            int32 target_node = -1;
            if (!target->TryGetNumberField(TEXT("node"), target_node)) continue;
            const std::string target_path = target->GetStringField(TEXT("path")).Std();

            std::string bone_name = (target_node >= 0 && static_cast<size_t>(target_node) < nodes.size())
                ? nodes[static_cast<size_t>(target_node)].name
                : ("Bone_" + std::to_string(target_node));

            const size_t key_count = sd.times.size();
            const size_t elem_stride = sd.cubic ? 3u : 1u;
            const size_t elem_offset = sd.cubic ? 1u : 0u;

            if (target_path == "weights") {
                if (sd.value_comps == 1 && key_count > 0) {
                    const size_t num_targets = sd.values.size() / (key_count * elem_stride);
                    for (size_t mt = 0; mt < num_targets; ++mt) {
                        FFloatCurveTrack curve;
                        curve.CurveName = FName((bone_name + "_Morph_" + std::to_string(mt)).c_str());
                        for (size_t k = 0; k < key_count; ++k) {
                            const size_t val_idx = (k * elem_stride + elem_offset) * num_targets + mt;
                            if (val_idx < sd.values.size()) {
                                curve.Times.Add(sd.times[k]);
                                curve.Values.Add(sd.values[val_idx]);
                            }
                        }
                        anim->MorphCurves.Add(std::move(curve));
                    }
                }
                continue;
            }

            int32 track_idx = -1;
            auto tit = node_to_track_idx.find(target_node);
            if (tit != node_to_track_idx.end()) {
                track_idx = tit->second;
            } else {
                FRawAnimSequenceTrack tr;
                tr.BoneName = FName(bone_name.c_str());
                track_idx = anim->BoneTracks.Add(std::move(tr));
                node_to_track_idx[target_node] = track_idx;
            }

            auto& track = anim->BoneTracks[track_idx];
            if (target_path == "translation" && sd.value_comps >= 3) {
                for (size_t k = 0; k < key_count; ++k) {
                    const size_t base = (k * elem_stride + elem_offset) * static_cast<size_t>(sd.value_comps);
                    if (base + 2 < sd.values.size()) {
                        track.PosKeys.Add(FVector(sd.values[base + 0], sd.values[base + 1], sd.values[base + 2]));
                    }
                }
            } else if (target_path == "rotation" && sd.value_comps >= 4) {
                for (size_t k = 0; k < key_count; ++k) {
                    const size_t base = (k * elem_stride + elem_offset) * static_cast<size_t>(sd.value_comps);
                    if (base + 3 < sd.values.size()) {
                        track.RotKeys.Add(FQuat(sd.values[base + 0], sd.values[base + 1],
                                                sd.values[base + 2], sd.values[base + 3]).GetNormalized());
                    }
                }
            } else if (target_path == "scale" && sd.value_comps >= 3) {
                for (size_t k = 0; k < key_count; ++k) {
                    const size_t base = (k * elem_stride + elem_offset) * static_cast<size_t>(sd.value_comps);
                    if (base + 2 < sd.values.size()) {
                        track.ScaleKeys.Add(FVector(sd.values[base + 0], sd.values[base + 1], sd.values[base + 2]));
                    }
                }
            }
        }

        anim->SequenceLength = (max_time > 1e-5f) ? max_time : 1.0f;
        out.animations.push_back(anim);
    }

    if (out.static_meshes.empty() && out.skeletal_meshes.empty() && out.animations.empty()) {
        out.error = "glTF file contained no meshes or animations: " + path;
        return false;
    }

    out.ok = true;
    return true;
}

// ============================================================================
// Extension Dispatcher
// ============================================================================
bool ImportMeshFile(const std::string& path, FImportedSceneResult& out) {
    const std::string ext = ToLowerAscii(fs::path(path).extension().string());
    bool ok = false;
    if (ext == ".obj") {
        ok = ImportObjFile(path, out);
    } else if (ext == ".gltf" || ext == ".glb") {
        ok = ImportGltfFile(path, out);
    } else if (ext == ".usdc") {
        ok = ImportUsdCrateFile(path, out, nullptr, nullptr);
    } else if (ext == ".usda" || ext == ".usd") {
        if (IsUsdCrateFile(path)) {
            ok = ImportUsdCrateFile(path, out, nullptr, nullptr);
        } else {
            ok = ImportUsdAsciiFile(path, out, nullptr);
        }
    } else {
        out = FImportedSceneResult{};
        out.import_id = Uuid7::New();
        out.error = "Unsupported mesh file format: " + ext;
        return false;
    }
    if (ok && PakVFS::Get().MountedFileCount() > 0u) {
        for (UStaticMesh* sm : out.static_meshes) {
            TryAttachCookedMeshletFromPakVfs(sm);
        }
    }
    return ok;
}

// ============================================================================
// .pak v11 Asset Cooker (compatible with ooo::PakVFS::MountPak)
// ============================================================================
bool CookDirectoryToPak(const std::string& src_dir,
                        const std::string& out_pak_path,
                        FCookPakStats* out_stats,
                        std::string* out_error) {
    FCookPakStats stats;
    stats.cook_id = Uuid7::New();

    std::error_code ec;
    const fs::path root(src_dir);
    if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) {
        if (out_error) *out_error = "Source directory does not exist: " + src_dir;
        return false;
    }

    struct PendingFile {
        std::string virtual_path;
        fs::path disk_path;
    };
    std::vector<PendingFile> entries;

    for (auto it = fs::recursive_directory_iterator(root, ec);
         !ec && it != fs::recursive_directory_iterator();
         it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        std::string rel = fs::relative(it->path(), root, ec).generic_string();
        if (ec || rel.empty()) continue;
        while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());
        entries.push_back({std::move(rel), it->path()});
    }
    if (ec) {
        if (out_error) *out_error = "Error scanning source directory: " + ec.message();
        return false;
    }

    std::sort(entries.begin(), entries.end(),
              [](const PendingFile& a, const PendingFile& b) { return a.virtual_path < b.virtual_path; });

    const fs::path out_path(out_pak_path);
    if (out_path.has_parent_path()) {
        fs::create_directories(out_path.parent_path(), ec);
    }

    std::ofstream pak(out_pak_path, std::ios::binary | std::ios::trunc);
    if (!pak) {
        if (out_error) *out_error = "Failed to open output pak file: " + out_pak_path;
        return false;
    }

    struct PakIndexRecord {
        std::string name;
        uint64_t offset = 0;
        uint64_t comp_size = 0;
        uint64_t raw_size = 0;
        uint32_t method = 0; // 0 = raw, 1 = zlib
    };
    std::vector<PakIndexRecord> index;
    index.reserve(entries.size());

    for (const auto& item : entries) {
        std::vector<uint8_t> raw;
        if (!ReadFileBytes(item.disk_path.string(), raw, out_error)) {
            return false;
        }

        const uint64_t data_offset = static_cast<uint64_t>(pak.tellp());
        uint32_t method = 0;
        std::vector<uint8_t> payload = raw;

        if (!raw.empty()) {
            uLongf dest_len = compressBound(static_cast<uLong>(raw.size()));
            std::vector<uint8_t> compressed(static_cast<size_t>(dest_len));
            if (compress2(compressed.data(), &dest_len, raw.data(),
                          static_cast<uLong>(raw.size()), Z_BEST_SPEED) == Z_OK &&
                dest_len < raw.size()) {
                compressed.resize(static_cast<size_t>(dest_len));
                payload = std::move(compressed);
                method = 1;
                stats.compressed_files++;
            }
        }

        if (!payload.empty()) {
            pak.write(reinterpret_cast<const char*>(payload.data()),
                      static_cast<std::streamsize>(payload.size()));
        }

        stats.files_cooked++;
        stats.total_raw_bytes += static_cast<uint64_t>(raw.size());
        stats.total_compressed_bytes += static_cast<uint64_t>(payload.size());

        index.push_back(PakIndexRecord{
            item.virtual_path,
            data_offset,
            static_cast<uint64_t>(payload.size()),
            static_cast<uint64_t>(raw.size()),
            method
        });
    }

    // Write .pak v11 index
    const uint64_t index_offset = static_cast<uint64_t>(pak.tellp());
    const uint32_t entry_count = static_cast<uint32_t>(index.size());
    WritePod(pak, entry_count);
    for (const auto& rec : index) {
        const uint32_t name_len = static_cast<uint32_t>(rec.name.size());
        WritePod(pak, name_len);
        if (name_len > 0) {
            pak.write(rec.name.data(), static_cast<std::streamsize>(name_len));
        }
        WritePod(pak, rec.offset);
        WritePod(pak, rec.comp_size);
        WritePod(pak, rec.raw_size);
        WritePod(pak, rec.method);
    }
    const uint64_t index_end = static_cast<uint64_t>(pak.tellp());
    const uint64_t index_size = index_end - index_offset;

    // Write .pak v11 footer: magic (0x5A6F12E1), version (11), index_offset, index_size
    WritePod(pak, kPakMagicV11);
    WritePod(pak, kPakVersionV11);
    WritePod(pak, index_offset);
    WritePod(pak, index_size);

    pak.flush();
    if (!pak) {
        if (out_error) *out_error = "I/O error writing pak file: " + out_pak_path;
        return false;
    }

    stats.output_pak_bytes = static_cast<uint64_t>(pak.tellp());
    if (out_stats) *out_stats = stats;
    return true;
}

bool TryAttachCookedMeshletFromPakVfs(UStaticMesh* sm) {
    if (!sm || sm->MeshletData || PakVFS::Get().MountedFileCount() == 0u) return false;
    if (!sm->GetRenderData() || sm->GetRenderData()->LODResources.IsEmpty()) return false;
    const auto& lod = sm->GetRenderData()->LODResources[0];
    if (!lod.HasCompleteRenderCpuBuffers()) return false;

    uint32_t min_tris = 4096u;
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioMeshlet.AutoThresholdTris"))) {
        min_tris = static_cast<uint32_t>(std::max(1024, cv->GetInt()));
    }
    if (static_cast<uint32_t>(lod.GetNumTriangles()) < min_tris) return false;

    const uint32_t nv = static_cast<uint32_t>(lod.Positions.Num());
    const uint32_t ni = static_cast<uint32_t>(lod.Indices.Num());
    std::vector<FColor> cols;
    const auto& cbuf = lod.VertexBuffers.ColorVertexBuffer;
    if (static_cast<uint32_t>(cbuf.GetNumVertices()) >= nv) {
        cols.resize(nv);
        for (uint32_t i = 0u; i < nv; ++i) cols[i] = cbuf.VertexColor(i);
    }

    const bool is_multi = (lod.Sections.Num() > 1);
    std::vector<VioMeshletMaterialSection> sections;
    if (is_multi) {
        sections.reserve(static_cast<size_t>(lod.Sections.Num()));
        for (int32 si = 0; si < lod.Sections.Num(); ++si) {
            const auto& s = lod.Sections[si];
            if (s.IndexCount >= 3u) {
                sections.push_back({static_cast<uint32_t>(si), s.FirstIndex, s.IndexCount});
            }
        }
    }

    const char* domain = is_multi ? "meshlet_multi_dag_v3" : "meshlet_dag_v3";
    const std::string ml_key = ComputeMeshletDdcKey(
        domain,
        lod.Positions.GetData(), nv,
        lod.Normals.IsEmpty() ? nullptr : lod.Normals.GetData(), static_cast<uint32_t>(lod.Normals.Num()),
        lod.UVs.IsEmpty() ? nullptr : lod.UVs.GetData(), static_cast<uint32_t>(lod.UVs.Num()),
        cols.empty() ? nullptr : cols.data(), static_cast<uint32_t>(cols.size()),
        lod.Indices.GetData(), ni,
        sections.empty() ? nullptr : sections.data(), static_cast<uint32_t>(sections.size()),
        FVioMeshletBuildSettings{});

    std::vector<uint8_t> blob;
    const std::string vp = "/Game/__DerivedMeshlets__/" + ml_key + ".mlt4";
    if (!PakVFS::Get().ReadFile(vp, blob) || blob.empty()) return false;

    auto mm = std::make_shared<FVioMeshletMesh>();
    if (!DeserializeMeshletMesh(blob.data(), blob.size(), *mm) || mm->meshlets.empty()) {
        return false;
    }
    sm->MeshletData = std::move(mm);
    sm->MeshletDdcKey = ml_key;
    return true;
}

size_t CookDerivedMeshletsForContentFiles(
    const std::vector<std::pair<std::string, std::string>>& content_virtual_and_disk_paths,
    const std::string& temp_stage_dir,
    std::vector<FCookedMeshletSidecar>& out_sidecars,
    uint32_t min_triangles) {
    out_sidecars.clear();
    if (content_virtual_and_disk_paths.empty()) return 0u;

    const bool write_staged_files = !temp_stage_dir.empty();
    fs::path stage_root(temp_stage_dir);
    if (write_staged_files) {
        std::error_code ec;
        fs::create_directories(stage_root, ec);
        if (ec) return 0u;
    }

    const bool ddc_on = DerivedDataCache::Get().IsEnabled();
    const FVioMeshletBuildSettings settings{};

    auto makeFileMetaIndexKey = [&](const std::string& dpath, std::string& out_idx_key) -> bool {
        if (!ddc_on) return false;
        std::error_code ec;
        const uint64_t fsz = fs::file_size(dpath, ec);
        if (ec) return false;
        const auto ft = fs::last_write_time(dpath, ec);
        if (ec) return false;
        const int64_t mtime_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count();
        std::string meta = dpath + "|" + std::to_string(fsz) + "|" + std::to_string(mtime_ns) +
                           "|" + std::to_string(min_triangles);
        out_idx_key = DerivedDataCache::ComputeKey("meshlet_file_index_v1", meta.data(), meta.size(), fsz,
                                                   static_cast<uint64_t>(mtime_ns));
        return !out_idx_key.empty();
    };

    struct WorkItem {
        std::string dpath;
        std::string ext;
        std::string idx_key;
    };

    std::mutex out_mu;
    std::unordered_set<std::string> seen_keys;

    auto emitSidecar = [&](const std::string& ml_key, std::vector<uint8_t>&& blob) {
        if (ml_key.empty() || blob.empty()) return;
        std::string staged_str;
        if (write_staged_files) {
            fs::path staged_file = stage_root / (ml_key + ".mlt4");
            std::ofstream ofs(staged_file, std::ios::binary | std::ios::trunc);
            if (!ofs) return;
            ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
            ofs.flush();
            if (!ofs.good()) return;
            staged_str = staged_file.string();
            blob.clear();
            blob.shrink_to_fit();
        }
        std::lock_guard<std::mutex> lk(out_mu);
        out_sidecars.push_back(FCookedMeshletSidecar{
            "/Game/__DerivedMeshlets__/" + ml_key + ".mlt4",
            std::move(staged_str),
            ml_key,
            std::move(blob)});
    };

    // Pass 1: Fast warm DDC (path,size,mtime) index lookup + header-only .uasset StaticMesh pre-filter
    // Skips all non-StaticMesh .uasset files (Texture2Ds, Materials, Maps) with zero VioLZ payload decode!
    std::vector<WorkItem> cold_items;
    cold_items.reserve(content_virtual_and_disk_paths.size());

    struct CandidateFile {
        std::string dpath;
        std::string ext;
    };
    std::vector<CandidateFile> candidates;
    candidates.reserve(content_virtual_and_disk_paths.size());
    for (const auto& [vpath, dpath] : content_virtual_and_disk_paths) {
        (void)vpath;
        const std::string ext = ToLowerAscii(fs::path(dpath).extension().string());
        if (ext == ".uasset" || ext == ".gltf" || ext == ".glb" || ext == ".obj") {
            candidates.push_back({dpath, ext});
        }
    }
    if (candidates.empty()) return 0u;

    // Parallel pre-filter & warm DDC hit resolution across hardware threads
    std::mutex cold_mu;
    const size_t n_cand = candidates.size();
    const size_t pre_threads = std::min<size_t>(
        std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency())),
        std::min<size_t>(n_cand, 16u));
    std::atomic<size_t> pre_next{0u};

    auto prefilterWorker = [&]() {
        std::vector<WorkItem> local_cold;
        while (true) {
            const size_t idx = pre_next.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= n_cand) break;
            const auto& cf = candidates[idx];
            std::string idx_key;
            if (makeFileMetaIndexKey(cf.dpath, idx_key)) {
                std::vector<uint8_t> idx_val;
                if (DerivedDataCache::Get().Get(idx_key, idx_val)) {
                    std::string s(reinterpret_cast<const char*>(idx_val.data()), idx_val.size());
                    if (s == "NONE") continue; // Fast warm skip!
                    // Parse newline-separated 64-hex ml_keys and verify each MLT4 header without full deserialization
                    std::vector<std::string> keys;
                    size_t pos = 0;
                    while (pos < s.size()) {
                        size_t nl = s.find('\n', pos);
                        std::string k = (nl == std::string::npos) ? s.substr(pos) : s.substr(pos, nl - pos);
                        if (k.size() == 64u) keys.push_back(std::move(k));
                        if (nl == std::string::npos) break;
                        pos = nl + 1;
                    }
                    if (!keys.empty()) {
                        bool all_ok = true;
                        std::vector<std::pair<std::string, std::vector<uint8_t>>> ready;
                        ready.reserve(keys.size());
                        for (const auto& ml_key : keys) {
                            bool already_seen = false;
                            {
                                std::lock_guard<std::mutex> lk(out_mu);
                                already_seen = (seen_keys.find(ml_key) != seen_keys.end());
                            }
                            if (already_seen) continue;
                            std::vector<uint8_t> blob;
                            if (DerivedDataCache::Get().Get(ml_key, blob) &&
                                ValidateMeshletBlobHeader(blob.data(), blob.size())) {
                                ready.emplace_back(ml_key, std::move(blob));
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if (all_ok) {
                            for (auto& [mk, bl] : ready) {
                                bool claimed = false;
                                {
                                    std::lock_guard<std::mutex> lk(out_mu);
                                    claimed = seen_keys.insert(mk).second;
                                }
                                if (claimed) emitSidecar(mk, std::move(bl));
                            }
                            continue;
                        }
                    }
                }
            }

            if (cf.ext == ".uasset") {
                ParsedUAsset hdr_only;
                if (!LoadUAssetFile(cf.dpath, hdr_only, /*decode_payloads=*/false)) continue;
                bool has_sm_export = false;
                for (const auto& exp : hdr_only.exports) {
                    if (exp.class_name == "StaticMesh") {
                        has_sm_export = true;
                        break;
                    }
                }
                if (!has_sm_export) {
                    if (!idx_key.empty()) {
                        static constexpr char kNone[4] = {'N', 'O', 'N', 'E'};
                        DerivedDataCache::Get().Put(idx_key, kNone, 4u);
                    }
                    continue;
                }
            }
            local_cold.push_back({cf.dpath, cf.ext, std::move(idx_key)});
        }
        if (!local_cold.empty()) {
            std::lock_guard<std::mutex> lk(cold_mu);
            cold_items.insert(cold_items.end(),
                              std::make_move_iterator(local_cold.begin()),
                              std::make_move_iterator(local_cold.end()));
        }
    };

    if (pre_threads <= 1u) {
        prefilterWorker();
    } else {
        std::vector<std::thread> workers;
        workers.reserve(pre_threads);
        for (size_t t = 0; t < pre_threads; ++t) workers.emplace_back(prefilterWorker);
        for (auto& w : workers) w.join();
    }

    // Pass 2: Parallel StaticMesh decode + meshlet LOD DAG build across hardware threads
    std::mutex import_mu; // Guards UObject registration inside ImportObjFile / ImportGltfFile
    auto cookMeshStreams = [&](const FVector3f* pos, uint32_t nv,
                               const FVector3f* nrm, uint32_t nrm_cnt,
                               const FVector2f* uv, uint32_t uv_cnt,
                               const FColor* col, uint32_t col_cnt,
                               const uint32_t* idx, uint32_t ni,
                               const std::vector<VioMeshletMaterialSection>& sections,
                               std::vector<std::string>& produced_keys) {
        if (!pos || !idx || nv == 0u || (ni / 3u) < min_triangles) return;
        const bool is_multi = (sections.size() > 1u);
        const char* domain = is_multi ? "meshlet_multi_dag_v3" : "meshlet_dag_v3";
        const std::string ml_key = ComputeMeshletDdcKey(
            domain, pos, nv,
            nrm, nrm_cnt, uv, uv_cnt, col, col_cnt,
            idx, ni,
            is_multi ? sections.data() : nullptr,
            is_multi ? static_cast<uint32_t>(sections.size()) : 0u,
            settings);
        if (ml_key.empty()) return;
        produced_keys.push_back(ml_key);
        {
            std::lock_guard<std::mutex> lk(out_mu);
            if (!seen_keys.insert(ml_key).second) return;
        }

        std::vector<uint8_t> blob;
        bool have_blob = false;
        if (ddc_on && DerivedDataCache::Get().Get(ml_key, blob)) {
            if (ValidateMeshletBlobHeader(blob.data(), blob.size())) {
                have_blob = true;
            } else {
                blob.clear();
            }
        }
        if (!have_blob) {
            FVioMeshletMesh built;
            if (is_multi) {
                std::vector<GpuVertex> gverts(nv);
                for (uint32_t i = 0u; i < nv; ++i) {
                    auto& g = gverts[i];
                    g.pos[0] = pos[i].X; g.pos[1] = pos[i].Y; g.pos[2] = pos[i].Z;
                    g.u = (uv && i < uv_cnt) ? uv[i].X : 0.f;
                    g.v = (uv && i < uv_cnt) ? uv[i].Y : 0.f;
                    FVector3f n = (nrm && i < nrm_cnt) ? nrm[i] : FVector3f(0.f, 0.f, 1.f);
                    g.normal[0] = PackSNorm16(n.X); g.normal[1] = PackSNorm16(n.Y); g.normal[2] = PackSNorm16(n.Z);
                    g.normal[3] = 0;
                    FColor c = (col && i < col_cnt) ? col[i] : FColor::White;
                    g.color[0] = c.R; g.color[1] = c.G; g.color[2] = c.B; g.color[3] = c.A;
                }
                std::vector<uint32_t> gidx(idx, idx + ni);
                VioMeshletHierarchy hier = BuildMultiMaterialMeshletLodHierarchy(gverts, gidx, sections, settings.max_lods);
                built = std::move(hier.gpu_mesh);
            } else {
                BuildMeshletLodHierarchy(pos, (nrm && nrm_cnt >= nv) ? nrm : nullptr,
                                         (uv && uv_cnt >= nv) ? uv : nullptr,
                                         nv, idx, ni, built, settings.max_lods,
                                         (col && col_cnt >= nv) ? col : nullptr);
            }
            if (built.meshlets.empty()) return;
            if (!SerializeMeshletMesh(built, blob) || blob.empty()) return;
            if (ddc_on) {
                DerivedDataCache::Get().Put(ml_key, blob.data(), blob.size());
            }
        }
        emitSidecar(ml_key, std::move(blob));
    };

    if (!cold_items.empty()) {
        const size_t n_cold = cold_items.size();
        const size_t cook_threads = std::min<size_t>(
            std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency())),
            std::min<size_t>(n_cold, 16u));
        std::atomic<size_t> cold_next{0u};

        auto cookWorker = [&]() {
            while (true) {
                const size_t idx = cold_next.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n_cold) break;
                const auto& item = cold_items[idx];
                std::vector<std::string> produced_keys;
                if (item.ext == ".uasset") {
                    ParsedUAsset parsed;
                    if (LoadUAssetFile(item.dpath, parsed, true) && parsed.has_static_mesh &&
                        !parsed.mesh.positions.empty() && (parsed.mesh.indices.size() / 3u) >= min_triangles) {
                        std::vector<VioMeshletMaterialSection> sections;
                        if (parsed.mesh.sections.size() > 1u) {
                            for (size_t si = 0; si < parsed.mesh.sections.size(); ++si) {
                                const auto& s = parsed.mesh.sections[si];
                                if (s.index_count >= 3u) {
                                    sections.push_back({static_cast<uint32_t>(si), s.first_index, s.index_count});
                                }
                            }
                        }
                        cookMeshStreams(
                            parsed.mesh.positions.data(), static_cast<uint32_t>(parsed.mesh.positions.size()),
                            parsed.mesh.normals.empty() ? nullptr : parsed.mesh.normals.data(), static_cast<uint32_t>(parsed.mesh.normals.size()),
                            parsed.mesh.uvs.empty() ? nullptr : parsed.mesh.uvs.data(), static_cast<uint32_t>(parsed.mesh.uvs.size()),
                            parsed.mesh.colors.empty() ? nullptr : parsed.mesh.colors.data(), static_cast<uint32_t>(parsed.mesh.colors.size()),
                            parsed.mesh.indices.data(), static_cast<uint32_t>(parsed.mesh.indices.size()),
                            sections, produced_keys);
                    }
                } else {
                    struct ExtractedMesh {
                        std::vector<FVector3f> pos, nrm;
                        std::vector<FVector2f> uv;
                        std::vector<FColor> col;
                        std::vector<uint32_t> idx;
                        std::vector<VioMeshletMaterialSection> sections;
                    };
                    std::vector<ExtractedMesh> extracted;
                    {
                        std::lock_guard<std::mutex> lk(import_mu);
                        FImportedSceneResult imported;
                        bool ok = (item.ext == ".obj") ? ImportObjFile(item.dpath, imported) : ImportGltfFile(item.dpath, imported);
                        if (ok) {
                            for (UStaticMesh* sm : imported.static_meshes) {
                                if (!sm || !sm->GetRenderData() || sm->GetRenderData()->LODResources.IsEmpty()) continue;
                                const auto& lod = sm->GetRenderData()->LODResources[0];
                                if (!lod.HasCompleteRenderCpuBuffers() || static_cast<uint32_t>(lod.GetNumTriangles()) < min_triangles) continue;
                                ExtractedMesh em;
                                const uint32_t nv = static_cast<uint32_t>(lod.Positions.Num());
                                em.pos.assign(lod.Positions.GetData(), lod.Positions.GetData() + nv);
                                if (!lod.Normals.IsEmpty()) em.nrm.assign(lod.Normals.GetData(), lod.Normals.GetData() + lod.Normals.Num());
                                if (!lod.UVs.IsEmpty()) em.uv.assign(lod.UVs.GetData(), lod.UVs.GetData() + lod.UVs.Num());
                                const auto& cbuf = lod.VertexBuffers.ColorVertexBuffer;
                                if (static_cast<uint32_t>(cbuf.GetNumVertices()) >= nv) {
                                    em.col.resize(nv);
                                    for (uint32_t ci = 0u; ci < nv; ++ci) em.col[ci] = cbuf.VertexColor(ci);
                                }
                                em.idx.assign(lod.Indices.GetData(), lod.Indices.GetData() + lod.Indices.Num());
                                if (lod.Sections.Num() > 1) {
                                    for (int32 si = 0; si < lod.Sections.Num(); ++si) {
                                        const auto& s = lod.Sections[si];
                                        if (s.IndexCount >= 3u) em.sections.push_back({static_cast<uint32_t>(si), s.FirstIndex, s.IndexCount});
                                    }
                                }
                                extracted.push_back(std::move(em));
                            }
                        }
                    }
                    for (const auto& em : extracted) {
                        cookMeshStreams(
                            em.pos.data(), static_cast<uint32_t>(em.pos.size()),
                            em.nrm.empty() ? nullptr : em.nrm.data(), static_cast<uint32_t>(em.nrm.size()),
                            em.uv.empty() ? nullptr : em.uv.data(), static_cast<uint32_t>(em.uv.size()),
                            em.col.empty() ? nullptr : em.col.data(), static_cast<uint32_t>(em.col.size()),
                            em.idx.data(), static_cast<uint32_t>(em.idx.size()),
                            em.sections, produced_keys);
                    }
                }
                if (!item.idx_key.empty()) {
                    if (produced_keys.empty()) {
                        static constexpr char kNone[4] = {'N', 'O', 'N', 'E'};
                        DerivedDataCache::Get().Put(item.idx_key, kNone, 4u);
                    } else {
                        std::string joined;
                        for (size_t ki = 0; ki < produced_keys.size(); ++ki) {
                            if (ki > 0) joined.push_back('\n');
                            joined += produced_keys[ki];
                        }
                        DerivedDataCache::Get().Put(item.idx_key, joined.data(), joined.size());
                    }
                }
            }
        };

        if (cook_threads <= 1u) {
            cookWorker();
        } else {
            std::vector<std::thread> workers;
            workers.reserve(cook_threads);
            for (size_t t = 0; t < cook_threads; ++t) workers.emplace_back(cookWorker);
            for (auto& w : workers) w.join();
        }
    }

    std::sort(out_sidecars.begin(), out_sidecars.end(),
              [](const FCookedMeshletSidecar& a, const FCookedMeshletSidecar& b) {
                  return a.virtual_path < b.virtual_path;
              });
    return out_sidecars.size();
}

} // namespace ooo
