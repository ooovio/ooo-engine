#include "test_framework.h"
#include "ooovio/asset_importer.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/uasset_bytecode.h"
#include "ooovio/vio_script_vm.h"
#include "ue/Engine/World.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct ScopedTempDir {
    fs::path dir;
    explicit ScopedTempDir(const std::string& prefix) {
        dir = fs::temp_directory_path() / (prefix + "_" + ooovio::Uuid7::New().ToString());
        fs::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

void AppendBytes(std::vector<uint8_t>& dst, const void* src, size_t n) {
    const auto* p = static_cast<const uint8_t*>(src);
    dst.insert(dst.end(), p, p + n);
}

template <typename T>
void AppendPod(std::vector<uint8_t>& dst, const T& v) {
    AppendBytes(dst, &v, sizeof(T));
}

void PadTo4(std::vector<uint8_t>& dst, uint8_t pad_byte) {
    while ((dst.size() & 3u) != 0u) dst.push_back(pad_byte);
}

std::string Base64Encode(const std::vector<uint8_t>& data) {
    static const char kTable[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2u) / 3u) * 4u);
    size_t i = 0;
    while (i < data.size()) {
        const uint32_t a = data[i++];
        const bool has_b = i < data.size();
        const uint32_t b = has_b ? data[i++] : 0u;
        const bool has_c = i < data.size();
        const uint32_t c = has_c ? data[i++] : 0u;
        const uint32_t triple = (a << 16) | (b << 8) | c;
        out.push_back(kTable[(triple >> 18) & 0x3Fu]);
        out.push_back(kTable[(triple >> 12) & 0x3Fu]);
        out.push_back(has_b ? kTable[(triple >> 6) & 0x3Fu] : '=');
        out.push_back(has_c ? kTable[triple & 0x3Fu] : '=');
    }
    return out;
}

bool WriteTextFile(const fs::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(f);
}

bool WriteBinaryFile(const fs::path& p, const std::vector<uint8_t>& data) {
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (!data.empty()) {
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    return static_cast<bool>(f);
}

// Builds a complete, valid glTF 2.0 .glb file containing:
// - 8-vertex unit cube (12 triangles / 36 indices)
// - positions, normals, UVs, JOINTS_0 (UNSIGNED_BYTE), WEIGHTS_0 (FLOAT)
// - 2 PBR materials (opaque + BLEND translucent)
// - 2-bone skeleton hierarchy (Root -> Tip)
// - 1 animation clip (WaveClip, 1.5s, translation + rotation tracks)
std::vector<uint8_t> BuildTestSkinnedGlb() {
    std::vector<uint8_t> bin;

    // 0: Positions (8 * VEC3 float = 96 bytes)
    const size_t pos_off = bin.size();
    const float positions[8][3] = {
        {-1.f, -1.f,  0.f}, { 1.f, -1.f,  0.f}, { 1.f,  1.f,  0.f}, {-1.f,  1.f,  0.f},
        {-1.f, -1.f,  2.f}, { 1.f, -1.f,  2.f}, { 1.f,  1.f,  2.f}, {-1.f,  1.f,  2.f}
    };
    AppendBytes(bin, positions, sizeof(positions));
    const size_t pos_len = bin.size() - pos_off;

    // 1: Normals (8 * VEC3 float = 96 bytes)
    const size_t norm_off = bin.size();
    const float normals[8][3] = {
        {-0.577f, -0.577f, -0.577f}, { 0.577f, -0.577f, -0.577f},
        { 0.577f,  0.577f, -0.577f}, {-0.577f,  0.577f, -0.577f},
        {-0.577f, -0.577f,  0.577f}, { 0.577f, -0.577f,  0.577f},
        { 0.577f,  0.577f,  0.577f}, {-0.577f,  0.577f,  0.577f}
    };
    AppendBytes(bin, normals, sizeof(normals));
    const size_t norm_len = bin.size() - norm_off;

    // 2: UVs (8 * VEC2 float = 64 bytes)
    const size_t uv_off = bin.size();
    const float uvs[8][2] = {
        {0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f},
        {0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f}
    };
    AppendBytes(bin, uvs, sizeof(uvs));
    const size_t uv_len = bin.size() - uv_off;

    // 3: JOINTS_0 (8 * VEC4 uint8 = 32 bytes)
    const size_t joints_off = bin.size();
    const uint8_t joints[8][4] = {
        {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
        {0, 1, 0, 0}, {0, 1, 0, 0}, {0, 1, 0, 0}, {0, 1, 0, 0}
    };
    AppendBytes(bin, joints, sizeof(joints));
    const size_t joints_len = bin.size() - joints_off;

    // 4: WEIGHTS_0 (8 * VEC4 float = 128 bytes)
    const size_t weights_off = bin.size();
    const float weights[8][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f},
        {0.25f, 0.75f, 0.0f, 0.0f}, {0.25f, 0.75f, 0.0f, 0.0f},
        {0.25f, 0.75f, 0.0f, 0.0f}, {0.25f, 0.75f, 0.0f, 0.0f}
    };
    AppendBytes(bin, weights, sizeof(weights));
    const size_t weights_len = bin.size() - weights_off;

    // 5: Indices (36 * uint16 = 72 bytes)
    const size_t idx_off = bin.size();
    const uint16_t indices[36] = {
        0, 2, 1,  0, 3, 2, // bottom
        4, 5, 6,  4, 6, 7, // top
        0, 1, 5,  0, 5, 4, // front
        2, 3, 7,  2, 7, 6, // back
        1, 2, 6,  1, 6, 5, // right
        3, 0, 4,  3, 4, 7  // left
    };
    AppendBytes(bin, indices, sizeof(indices));
    const size_t idx_len = bin.size() - idx_off;

    // 6: Animation times (2 * float = 8 bytes)
    const size_t anim_t_off = bin.size();
    const float anim_times[2] = {0.0f, 1.5f};
    AppendBytes(bin, anim_times, sizeof(anim_times));
    const size_t anim_t_len = bin.size() - anim_t_off;

    // 7: Animation translations (2 * VEC3 float = 24 bytes)
    const size_t anim_p_off = bin.size();
    const float anim_pos[2][3] = {{0.f, 0.f, 100.f}, {0.f, 25.f, 120.f}};
    AppendBytes(bin, anim_pos, sizeof(anim_pos));
    const size_t anim_p_len = bin.size() - anim_p_off;

    // 8: Animation rotations (2 * VEC4 float = 32 bytes)
    const size_t anim_r_off = bin.size();
    const float anim_rot[2][4] = {{0.f, 0.f, 0.f, 1.f}, {0.f, 0.f, 0.70710678f, 0.70710678f}};
    AppendBytes(bin, anim_rot, sizeof(anim_rot));
    const size_t anim_r_len = bin.size() - anim_r_off;

    PadTo4(bin, 0x00);

    std::string json =
        "{"
        "\"asset\":{\"version\":\"2.0\"},"
        "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],"
        "\"bufferViews\":["
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(pos_off) + ",\"byteLength\":" + std::to_string(pos_len) + "},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(norm_off) + ",\"byteLength\":" + std::to_string(norm_len) + "},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(uv_off) + ",\"byteLength\":" + std::to_string(uv_len) + "},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(joints_off) + ",\"byteLength\":" + std::to_string(joints_len) + "},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(weights_off) + ",\"byteLength\":" + std::to_string(weights_len) + "},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(idx_off) + ",\"byteLength\":" + std::to_string(idx_len) + "},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(anim_t_off) + ",\"byteLength\":" + std::to_string(anim_t_len) + "},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(anim_p_off) + ",\"byteLength\":" + std::to_string(anim_p_len) + "},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(anim_r_off) + ",\"byteLength\":" + std::to_string(anim_r_len) + "}"
        "],"
        "\"accessors\":["
            "{\"bufferView\":0,\"componentType\":5126,\"count\":8,\"type\":\"VEC3\"},"
            "{\"bufferView\":1,\"componentType\":5126,\"count\":8,\"type\":\"VEC3\"},"
            "{\"bufferView\":2,\"componentType\":5126,\"count\":8,\"type\":\"VEC2\"},"
            "{\"bufferView\":3,\"componentType\":5121,\"count\":8,\"type\":\"VEC4\"},"
            "{\"bufferView\":4,\"componentType\":5126,\"count\":8,\"type\":\"VEC4\"},"
            "{\"bufferView\":5,\"componentType\":5123,\"count\":36,\"type\":\"SCALAR\"},"
            "{\"bufferView\":6,\"componentType\":5126,\"count\":2,\"type\":\"SCALAR\"},"
            "{\"bufferView\":7,\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"},"
            "{\"bufferView\":8,\"componentType\":5126,\"count\":2,\"type\":\"VEC4\"}"
        "],"
        "\"materials\":["
            "{\"name\":\"BodyMetal\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.8,0.2,0.1,1.0],\"metallicFactor\":0.9,\"roughnessFactor\":0.25}},"
            "{\"name\":\"VisorGlass\",\"alphaMode\":\"BLEND\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.4,0.8,1.0,0.5],\"metallicFactor\":0.0,\"roughnessFactor\":0.1}}"
        "],"
        "\"nodes\":["
            "{\"name\":\"Root\",\"children\":[1],\"translation\":[0,0,0]},"
            "{\"name\":\"Tip\",\"translation\":[0,0,100]},"
            "{\"name\":\"PrismMeshNode\",\"mesh\":0,\"skin\":0}"
        "],"
        "\"skins\":["
            "{\"name\":\"PrismRig\",\"joints\":[0,1]}"
        "],"
        "\"meshes\":["
            "{\"name\":\"SkinnedPrism\",\"primitives\":[{"
                "\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2,\"JOINTS_0\":3,\"WEIGHTS_0\":4},"
                "\"indices\":5,\"material\":0"
            "}]}"
        "],"
        "\"animations\":["
            "{\"name\":\"WaveClip\","
             "\"samplers\":["
                "{\"input\":6,\"output\":7,\"interpolation\":\"LINEAR\"},"
                "{\"input\":6,\"output\":8,\"interpolation\":\"LINEAR\"}"
             "],"
             "\"channels\":["
                "{\"sampler\":0,\"target\":{\"node\":1,\"path\":\"translation\"}},"
                "{\"sampler\":1,\"target\":{\"node\":1,\"path\":\"rotation\"}}"
             "]}"
        "]"
        "}";

    std::vector<uint8_t> json_bytes(json.begin(), json.end());
    PadTo4(json_bytes, 0x20); // JSON chunk padded with spaces per glTF 2.0 spec

    const uint32_t total_len = 12u + 8u + static_cast<uint32_t>(json_bytes.size()) +
                               8u + static_cast<uint32_t>(bin.size());

    std::vector<uint8_t> glb;
    glb.reserve(total_len);
    AppendPod(glb, static_cast<uint32_t>(0x46546C67u)); // "glTF"
    AppendPod(glb, static_cast<uint32_t>(2u));
    AppendPod(glb, total_len);
    AppendPod(glb, static_cast<uint32_t>(json_bytes.size()));
    AppendPod(glb, static_cast<uint32_t>(0x4E4F534Au)); // "JSON"
    AppendBytes(glb, json_bytes.data(), json_bytes.size());
    AppendPod(glb, static_cast<uint32_t>(bin.size()));
    AppendPod(glb, static_cast<uint32_t>(0x004E4942u)); // "BIN\0"
    AppendBytes(glb, bin.data(), bin.size());
    return glb;
}

// Builds a minimal valid 16-bit mono WAV byte buffer with a sine tone.
std::vector<uint8_t> BuildTestWav(int sample_rate, int num_frames, float freq_hz) {
    const uint16_t channels = 1;
    const uint16_t bits_per_sample = 16;
    const uint32_t data_bytes = static_cast<uint32_t>(num_frames * channels * (bits_per_sample / 8));
    const uint32_t riff_size = 36u + data_bytes;

    std::vector<uint8_t> wav;
    wav.reserve(44u + data_bytes);
    AppendBytes(wav, "RIFF", 4);
    AppendPod(wav, riff_size);
    AppendBytes(wav, "WAVE", 4);
    AppendBytes(wav, "fmt ", 4);
    AppendPod(wav, static_cast<uint32_t>(16u));
    AppendPod(wav, static_cast<uint16_t>(1u)); // PCM
    AppendPod(wav, channels);
    AppendPod(wav, static_cast<uint32_t>(sample_rate));
    AppendPod(wav, static_cast<uint32_t>(sample_rate * channels * (bits_per_sample / 8)));
    AppendPod(wav, static_cast<uint16_t>(channels * (bits_per_sample / 8)));
    AppendPod(wav, bits_per_sample);
    AppendBytes(wav, "data", 4);
    AppendPod(wav, data_bytes);

    for (int i = 0; i < num_frames; ++i) {
        const double s = std::sin(2.0 * PI * static_cast<double>(freq_hz) * static_cast<double>(i) / static_cast<double>(sample_rate));
        const int16_t pcm = static_cast<int16_t>(std::lrint(s * 16384.0));
        AppendPod(wav, pcm);
    }
    return wav;
}

// Builds a minimal valid v1018 .uasset file with one import (class) and one export containing `export_payload`.
std::vector<uint8_t> BuildMinimalUAsset(const std::string& package_name,
                                        const std::string& class_name,
                                        const std::string& object_name,
                                        const std::vector<uint8_t>& export_payload) {
    auto append_fstring = [](std::vector<uint8_t>& buf, const std::string& s) {
        const int32_t len = static_cast<int32_t>(s.size() + 1);
        AppendPod(buf, len);
        AppendBytes(buf, s.data(), s.size());
        buf.push_back(0);
    };

    const std::vector<std::string> names = {
        "/Script/CoreUObject",
        "Class",
        "/Script/Engine",
        class_name,
        object_name,
        "None"
    };

    std::vector<uint8_t> buf;
    // Package summary header (v1018, legacy_file_version = -9 with 20B SavedHash)
    AppendPod(buf, static_cast<uint32_t>(0x9E2A83C1u)); // tag
    AppendPod(buf, static_cast<int32_t>(-9));           // legacy_file_version
    AppendPod(buf, static_cast<int32_t>(864));          // legacy_v3
    AppendPod(buf, static_cast<int32_t>(522));          // legacy_package_version
    AppendPod(buf, static_cast<int32_t>(1018));         // package_format_version
    AppendPod(buf, static_cast<int32_t>(0));            // licensee
    for (int i = 0; i < 20; ++i) buf.push_back(0u);     // SavedHash (20B)
    const size_t total_hdr_patch = buf.size();
    AppendPod(buf, static_cast<int32_t>(0));            // total_header_size (patched)
    AppendPod(buf, static_cast<int32_t>(0));            // custom_versions_count
    append_fstring(buf, package_name);                  // package_name
    AppendPod(buf, static_cast<uint32_t>(0u));          // package_flags
    AppendPod(buf, static_cast<int32_t>(names.size())); // name_count
    const size_t name_off_patch = buf.size();
    AppendPod(buf, static_cast<int32_t>(0));            // name_offset (patched)
    AppendPod(buf, static_cast<int32_t>(0));            // soft_obj_count
    AppendPod(buf, static_cast<int32_t>(0));            // soft_obj_off
    append_fstring(buf, "");                            // localization_id
    AppendPod(buf, static_cast<int32_t>(0));            // gather_count
    AppendPod(buf, static_cast<int32_t>(0));            // gather_off
    AppendPod(buf, static_cast<int32_t>(1));            // export_count
    const size_t exp_off_patch = buf.size();
    AppendPod(buf, static_cast<int32_t>(0));            // export_offset (patched)
    AppendPod(buf, static_cast<int32_t>(1));            // import_count
    const size_t imp_off_patch = buf.size();
    AppendPod(buf, static_cast<int32_t>(0));            // import_offset (patched)

    // NameMap
    const int32_t name_off = static_cast<int32_t>(buf.size());
    for (const auto& n : names) {
        append_fstring(buf, n);
        AppendPod(buf, static_cast<uint32_t>(0u)); // 2x uint16 hashes
    }

    // ImportMap (1 entry = 40 bytes: class_pkg(8), class_name(8), outer(4), obj_name(8), pkg_name(8), opt(4))
    const int32_t imp_off = static_cast<int32_t>(buf.size());
    AppendPod(buf, static_cast<int32_t>(0)); AppendPod(buf, static_cast<int32_t>(0)); // "/Script/CoreUObject"
    AppendPod(buf, static_cast<int32_t>(1)); AppendPod(buf, static_cast<int32_t>(0)); // "Class"
    AppendPod(buf, static_cast<int32_t>(0));                                          // outer_index
    AppendPod(buf, static_cast<int32_t>(3)); AppendPod(buf, static_cast<int32_t>(0)); // class_name
    AppendPod(buf, static_cast<int32_t>(2)); AppendPod(buf, static_cast<int32_t>(0)); // "/Script/Engine"
    AppendPod(buf, static_cast<int32_t>(0));                                          // optional

    // ExportMap (1 entry = 112 bytes)
    const int32_t exp_off = static_cast<int32_t>(buf.size());
    const int32_t serial_offset = exp_off + 112;
    AppendPod(buf, static_cast<int32_t>(-1));                                         // class_index -> import 0
    AppendPod(buf, static_cast<int32_t>(0));                                          // super_index
    AppendPod(buf, static_cast<int32_t>(0));                                          // template_index
    AppendPod(buf, static_cast<int32_t>(0));                                          // outer_index
    AppendPod(buf, static_cast<int32_t>(4)); AppendPod(buf, static_cast<int32_t>(0)); // object_name
    AppendPod(buf, static_cast<uint32_t>(0u));                                        // object_flags
    AppendPod(buf, static_cast<int64_t>(export_payload.size()));                      // serial_size
    AppendPod(buf, static_cast<int64_t>(serial_offset));                              // serial_offset
    while (static_cast<int32_t>(buf.size()) < serial_offset) buf.push_back(0);

    // Patch header offsets
    auto patch_i32 = [&](size_t pos, int32_t val) {
        std::memcpy(buf.data() + pos, &val, 4);
    };
    patch_i32(total_hdr_patch, serial_offset);
    patch_i32(name_off_patch, name_off);
    patch_i32(exp_off_patch, exp_off);
    patch_i32(imp_off_patch, imp_off);

    // Export payload + trailing package tag
    AppendBytes(buf, export_payload.data(), export_payload.size());
    AppendPod(buf, static_cast<uint32_t>(0x9E2A83C1u));
    return buf;
}

class ABytecodeTestActor : public AActor {
    OOOVIO_DECLARE_CLASS(ABytecodeTestActor, AActor, Test)
public:
    int32 Score = 0;
    FString Tag;
    bool bDone = false;

    static void RegisterReflectionOnce(ABytecodeTestActor* sample) {
        static bool registered = false;
        if (registered) return;
        registered = true;

        UClass* cls = StaticClass();
        auto offset_of = [sample](const void* member) -> size_t {
            return static_cast<size_t>(
                reinterpret_cast<const uint8*>(member) - reinterpret_cast<const uint8*>(sample));
        };

        cls->AddProperty(FName(TEXT("Score")), EPropertyType::Int32, offset_of(&sample->Score), sizeof(int32), "int32");
        cls->AddProperty(FName(TEXT("Tag")), EPropertyType::FString, offset_of(&sample->Tag), sizeof(FString), "FString");
        cls->AddProperty(FName(TEXT("bDone")), EPropertyType::Bool, offset_of(&sample->bDone), sizeof(bool), "bool");

        cls->AddFunction(FName(TEXT("BonusScale")), [](UObject*, void* raw_params) {
            auto* params = static_cast<ooovio::FVioScriptNativeParams*>(raw_params);
            if (!params) return;
            const int64_t a = params->Args.size() > 0 ? params->Args[0].AsInt() : 0;
            const int64_t b = params->Args.size() > 1 ? params->Args[1].AsInt() : 1;
            params->ReturnValue = ooovio::FVioScriptValue::MakeInt(a * b);
        });
    }
};

} // namespace

OOOVIO_TEST(asset_importer_glb_obj_and_pak_v11_cooker) {
    using namespace ooovio;

    ScopedTempDir tmp("ooovio_imp_test");

    // 1. Write & import binary .glb with positions, normals, UVs, indices, PBR materials, 2-bone skin, & animation
    const fs::path glb_path = tmp.dir / "skinned_prism.glb";
    const std::vector<uint8_t> glb_bytes = BuildTestSkinnedGlb();
    CHECK(WriteBinaryFile(glb_path, glb_bytes));

    FImportedSceneResult glb_res;
    CHECK(ImportMeshFile(glb_path.string(), glb_res));
    CHECK(glb_res.ok);
    CHECK(glb_res.import_id.IsValid());
    CHECK_EQ(glb_res.materials.size(), 2u);
    CHECK_EQ(glb_res.skeletal_meshes.size(), 1u);
    CHECK_EQ(glb_res.animations.size(), 1u);

    if (glb_res.materials.size() == 2u) {
        auto* m0 = glb_res.materials[0];
        auto* m1 = glb_res.materials[1];
        CHECK_EQ(m0->BlendMode, BLEND_Opaque);
        CHECK_NEAR(m0->GetEffectiveScalar(FName(TEXT("Metallic")), -1.f), 0.9f, 1e-4);
        CHECK_NEAR(m0->GetEffectiveScalar(FName(TEXT("Roughness")), -1.f), 0.25f, 1e-4);
        const FLinearColor c0 = m0->GetEffectiveBaseColorTint();
        CHECK_NEAR(c0.R, 0.8f, 1e-4);
        CHECK_NEAR(c0.G, 0.2f, 1e-4);
        CHECK_NEAR(c0.B, 0.1f, 1e-4);

        CHECK_EQ(m1->BlendMode, BLEND_Translucent);
        CHECK_NEAR(m1->GetEffectiveBaseColorTint().A, 0.5f, 1e-4);
    }

    if (!glb_res.skeletal_meshes.empty()) {
        USkeletalMesh* sk = glb_res.skeletal_meshes[0];
        CHECK_EQ(sk->BasePositions.Num(), 8);
        CHECK_EQ(sk->BaseNormals.Num(), 8);
        CHECK_EQ(sk->BaseUVs.Num(), 8);
        CHECK_EQ(sk->Indices.Num(), 36);
        CHECK_EQ(sk->Sections.Num(), 1);
        CHECK_EQ(sk->RefSkeleton.GetNum(), 2);
        CHECK_EQ(sk->RefSkeleton.GetParentIndex(0), INDEX_NONE);
        CHECK_EQ(sk->RefSkeleton.GetParentIndex(1), 0);
        CHECK_NEAR(sk->RefSkeleton.GetRefBonePose()[1].Translation.Z, 100.0, 1e-4);
        CHECK_EQ(sk->SkinInfluences.Num(), 8);
        // Bottom vertex: 100% bone 0
        CHECK_EQ(sk->SkinInfluences[0].BoneIndices[0], 0u);
        CHECK_EQ(sk->SkinInfluences[0].BoneWeights[0], 255u);
        // Top vertex: 25% bone 0 (64), 75% bone 1 (191) -> exact sum 255
        CHECK_EQ(sk->SkinInfluences[4].BoneIndices[0], 0u);
        CHECK_EQ(sk->SkinInfluences[4].BoneIndices[1], 1u);
        CHECK_EQ(static_cast<int>(sk->SkinInfluences[4].BoneWeights[0]) +
                 static_cast<int>(sk->SkinInfluences[4].BoneWeights[1]), 255);
        CHECK(sk->Bounds.IsValid != 0);
    }

    if (!glb_res.animations.empty()) {
        UAnimSequence* anim = glb_res.animations[0];
        CHECK_NEAR(anim->GetPlayLength(), 1.5f, 1e-4);
        CHECK_EQ(anim->BoneTracks.Num(), 1);
        CHECK_EQ(anim->BoneTracks[0].BoneName, FName(TEXT("Tip")));
        CHECK_EQ(anim->BoneTracks[0].PosKeys.Num(), 2);
        CHECK_EQ(anim->BoneTracks[0].RotKeys.Num(), 2);
        CHECK_NEAR(anim->BoneTracks[0].PosKeys[1].Y, 25.0, 1e-4);
    }

    // 1b. Also test .gltf JSON with base64 data-URI buffer and multi-primitive UStaticMesh
    {
        std::vector<uint8_t> bin;
        const float tri_pos[6][3] = {
            {0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f},
            {1.f, 0.f, 0.f}, {1.f, 1.f, 0.f}, {0.f, 1.f, 0.f}
        };
        AppendBytes(bin, tri_pos, sizeof(tri_pos));
        const std::string b64 = Base64Encode(bin);
        const std::string gltf_json =
            "{"
            "\"asset\":{\"version\":\"2.0\"},"
            "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) +
                ",\"uri\":\"data:application/octet-stream;base64," + b64 + "\"}],"
            "\"bufferViews\":["
                "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
                "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":36}"
            "],"
            "\"accessors\":["
                "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
                "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}"
            "],"
            "\"materials\":[{\"name\":\"MatA\"},{\"name\":\"MatB\"}],"
            "\"meshes\":[{\"name\":\"QuadTwoPrim\",\"primitives\":["
                "{\"attributes\":{\"POSITION\":0},\"material\":0},"
                "{\"attributes\":{\"POSITION\":1},\"material\":1}"
            "]}]"
            "}";
        const fs::path gltf_path = tmp.dir / "quad_b64.gltf";
        CHECK(WriteTextFile(gltf_path, gltf_json));

        FImportedSceneResult gltf_res;
        CHECK(ImportMeshFile(gltf_path.string(), gltf_res));
        CHECK(gltf_res.ok);
        CHECK_EQ(gltf_res.static_meshes.size(), 1u);
        if (!gltf_res.static_meshes.empty()) {
            const auto& lod = gltf_res.static_meshes[0]->GetRenderData()->LODResources[0];
            CHECK_EQ(lod.GetNumVertices(), 6);
            CHECK_EQ(lod.GetNumTriangles(), 2);
            CHECK_EQ(lod.Sections.Num(), 2);
            CHECK_EQ(gltf_res.static_meshes[0]->StaticMaterials.Num(), 2);
        }
    }

    // 2. Write & import multi-material .obj + .mtl (quads + tris, v/vt, negative indices, smooth normal synthesis)
    const fs::path mtl_path = tmp.dir / "crate.mtl";
    CHECK(WriteTextFile(mtl_path,
        "newmtl MatWood\n"
        "Kd 0.6 0.4 0.2\n"
        "Pr 0.8\n"
        "newmtl MatGlass\n"
        "Kd 0.7 0.9 1.0\n"
        "d 0.35\n"));

    const fs::path obj_path = tmp.dir / "crate.obj";
    CHECK(WriteTextFile(obj_path,
        "mtllib crate.mtl\n"
        "o DualMatCrate\n"
        "v 0 0 0\n"
        "v 10 0 0\n"
        "v 10 10 0\n"
        "v 0 10 0\n"
        "v 0 0 10\n"
        "v 10 0 10\n"
        "v 10 10 10\n"
        "v 0 10 10\n"
        "vt 0 0\n"
        "vt 1 0\n"
        "vt 1 1\n"
        "vt 0 1\n"
        "usemtl MatWood\n"
        "f 1/1 4/4 3/3 2/2\n"       // quad -> 2 tris (bottom)
        "f 1/1 2/2 6/3 5/4\n"       // quad -> 2 tris (front)
        "f 2/1 3/2 7/3 6/4\n"       // quad -> 2 tris (right)
        "usemtl MatGlass\n"
        "f -4/1 -3/2 -2/3 -1/4\n"   // negative indices quad -> 2 tris (top: verts 5,6,7,8)
        "f 3/1 4/2 8/3\n"           // triangle
        "f 3/1 8/3 7/4\n"           // triangle
        "f 4/1 1/2 5/3 8/4\n"));    // quad -> 2 tris (left)

    FImportedSceneResult obj_res;
    CHECK(ImportMeshFile(obj_path.string(), obj_res));
    CHECK(obj_res.ok);
    CHECK(obj_res.import_id.IsValid());
    CHECK_EQ(obj_res.static_meshes.size(), 1u);
    CHECK_EQ(obj_res.materials.size(), 2u);

    if (!obj_res.static_meshes.empty()) {
        UStaticMesh* sm = obj_res.static_meshes[0];
        const auto& lod = sm->GetRenderData()->LODResources[0];
        CHECK_EQ(lod.GetNumTriangles(), 12);
        CHECK_EQ(lod.Indices.Num(), 36);
        CHECK_EQ(lod.Sections.Num(), 2);
        CHECK_EQ(lod.Sections[0].IndexCount, 18u); // 3 quads = 6 tris = 18 indices
        CHECK_EQ(lod.Sections[1].IndexCount, 18u); // 2 quads + 2 tris = 6 tris = 18 indices
        CHECK_EQ(sm->StaticMaterials.Num(), 2);
        CHECK(sm->RenderData->Bounds.IsValid != 0);
        CHECK_NEAR(sm->RenderData->Bounds.Min.X, 0.0, 1e-5);
        CHECK_NEAR(sm->RenderData->Bounds.Max.Z, 10.0, 1e-5);
        // Verify smooth normals synthesized with unit length
        CHECK_EQ(lod.Normals.Num(), lod.Positions.Num());
        for (int32 i = 0; i < lod.Normals.Num(); ++i) {
            const auto& n = lod.Normals[i];
            const float len = std::sqrt(n.X * n.X + n.Y * n.Y + n.Z * n.Z);
            CHECK_NEAR(len, 1.0f, 1e-3);
        }
        CHECK_EQ(sm->GetMaterial(0)->BlendMode, BLEND_Opaque);
        CHECK_EQ(sm->GetMaterial(1)->BlendMode, BLEND_Translucent);
    }

    // 3. Cook directory to .pak v11 -> Mount via PakVFS -> verify bit-exact readback
    const fs::path cook_root = tmp.dir / "cook_src";
    const std::string compressible_text(2048, 'A');
    const std::vector<uint8_t> small_bin = {0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x7F, 0xA5, 0x5A};
    CHECK(WriteBinaryFile(cook_root / "Meshes/skinned_prism.glb", glb_bytes));
    CHECK(WriteBinaryFile(cook_root / "Config/settings.txt",
                          std::vector<uint8_t>(compressible_text.begin(), compressible_text.end())));
    CHECK(WriteBinaryFile(cook_root / "Data/raw.bin", small_bin));

    const fs::path pak_path = tmp.dir / "cooked_content.pak";
    FCookPakStats cook_stats;
    std::string cook_err;
    CHECK(CookDirectoryToPak(cook_root.string(), pak_path.string(), &cook_stats, &cook_err));
    CHECK(cook_stats.cook_id.IsValid());
    CHECK_EQ(cook_stats.files_cooked, 3u);
    CHECK(cook_stats.compressed_files >= 1u);
    CHECK_EQ(cook_stats.total_raw_bytes,
             static_cast<uint64_t>(glb_bytes.size() + compressible_text.size() + small_bin.size()));
    CHECK(cook_stats.total_compressed_bytes < cook_stats.total_raw_bytes);
    CHECK(cook_stats.output_pak_bytes > 24u);

    PakVFS::Get().UnmountAll();
    std::string mount_err;
    CHECK(PakVFS::Get().MountPak(pak_path.string(), "Game", &mount_err));
    CHECK_EQ(PakVFS::Get().MountedFileCount(), 3u);

    std::vector<uint8_t> read_glb, read_txt, read_raw;
    CHECK(PakVFS::Get().FileExists("Game/Meshes/skinned_prism.glb"));
    CHECK(PakVFS::Get().ReadFile("Game/Meshes/skinned_prism.glb", read_glb));
    CHECK(read_glb == glb_bytes);

    CHECK(PakVFS::Get().ReadFile("Game/Config/settings.txt", read_txt));
    CHECK_EQ(read_txt.size(), compressible_text.size());
    CHECK(std::memcmp(read_txt.data(), compressible_text.data(), compressible_text.size()) == 0);

    CHECK(PakVFS::Get().ReadFile("Game/Data/raw.bin", read_raw));
    CHECK(read_raw == small_bin);

    PakVFS::Get().UnmountAll();
}

OOOVIO_TEST(uasset_binary_bytecode_to_vioscript_vm) {
    using namespace ooovio;

    UWorld* world = NewObject<UWorld>();
    auto* actor = world->SpawnActor<ABytecodeTestActor>();
    ABytecodeTestActor::RegisterReflectionOnce(actor);
    actor->Score = 0;
    actor->Tag = TEXT("Initial");
    actor->bDone = false;

    // Name table indices:
    // 0: "sum", 1: "i", 2: "LessEqual_IntInt", 3: "Add_IntInt",
    // 4: "Score", 5: "Tag", 6: "bDone", 7: "BonusScale"
    const std::vector<std::string> names = {
        "sum",
        "i",
        "LessEqual_IntInt",
        "Add_IntInt",
        "Score",
        "Tag",
        "bDone",
        "BonusScale"
    };

    // Build real binary graph script bytecode stream:
    //   sum = 0
    //   i = 1
    // loop_start:
    //   if !(i <= 10) goto loop_end
    //   sum = sum + i
    //   i = i + 1
    //   goto loop_start
    // loop_end:
    //   this->Score = sum
    //   this->Tag = "LoopDone"
    //   this->bDone = true
    //   return BonusScale(sum, 2)
    //   EndOfScript
    std::vector<uint8_t> code;
    auto emit_op = [&](EVioBinaryOp op) { code.push_back(static_cast<uint8_t>(op)); };
    auto emit_i32 = [&](int32_t v) { AppendPod(code, v); };
    auto emit_u32 = [&](uint32_t v) { AppendPod(code, v); };
    auto emit_cstr = [&](const char* s) { AppendBytes(code, s, std::strlen(s) + 1); };

    // sum = 0
    emit_op(EVioBinaryOp::EX_Let);
    emit_op(EVioBinaryOp::EX_LocalVariable); emit_i32(0);
    emit_op(EVioBinaryOp::EX_IntConst); emit_i32(0);

    // i = 1
    emit_op(EVioBinaryOp::EX_Let);
    emit_op(EVioBinaryOp::EX_LocalVariable); emit_i32(1);
    emit_op(EVioBinaryOp::EX_IntConst); emit_i32(1);

    // loop_start:
    const uint32_t loop_start_off = static_cast<uint32_t>(code.size());
    emit_op(EVioBinaryOp::EX_JumpIfNot);
    const size_t jump_out_patch = code.size();
    emit_u32(0u); // patched to loop_end_off
    emit_op(EVioBinaryOp::EX_CallMath); emit_i32(2); // LessEqual_IntInt
    emit_op(EVioBinaryOp::EX_LocalVariable); emit_i32(1);
    emit_op(EVioBinaryOp::EX_IntConst); emit_i32(10);
    emit_op(EVioBinaryOp::EX_EndFunctionParms);

    // sum = Add_IntInt(sum, i)
    emit_op(EVioBinaryOp::EX_Let);
    emit_op(EVioBinaryOp::EX_LocalVariable); emit_i32(0);
    emit_op(EVioBinaryOp::EX_CallMath); emit_i32(3); // Add_IntInt
    emit_op(EVioBinaryOp::EX_LocalVariable); emit_i32(0);
    emit_op(EVioBinaryOp::EX_LocalVariable); emit_i32(1);
    emit_op(EVioBinaryOp::EX_EndFunctionParms);

    // i = Add_IntInt(i, 1)
    emit_op(EVioBinaryOp::EX_Let);
    emit_op(EVioBinaryOp::EX_LocalVariable); emit_i32(1);
    emit_op(EVioBinaryOp::EX_CallMath); emit_i32(3); // Add_IntInt
    emit_op(EVioBinaryOp::EX_LocalVariable); emit_i32(1);
    emit_op(EVioBinaryOp::EX_IntOne);
    emit_op(EVioBinaryOp::EX_EndFunctionParms);

    // goto loop_start
    emit_op(EVioBinaryOp::EX_Jump);
    emit_u32(loop_start_off);

    // loop_end:
    const uint32_t loop_end_off = static_cast<uint32_t>(code.size());
    std::memcpy(code.data() + jump_out_patch, &loop_end_off, 4);

    // this->Score = sum
    emit_op(EVioBinaryOp::EX_Let);
    emit_op(EVioBinaryOp::EX_InstanceVariable); emit_i32(4);
    emit_op(EVioBinaryOp::EX_LocalVariable); emit_i32(0);

    // this->Tag = "LoopDone"
    emit_op(EVioBinaryOp::EX_Let);
    emit_op(EVioBinaryOp::EX_InstanceVariable); emit_i32(5);
    emit_op(EVioBinaryOp::EX_StringConst); emit_cstr("LoopDone");

    // this->bDone = true
    emit_op(EVioBinaryOp::EX_LetBool);
    emit_op(EVioBinaryOp::EX_InstanceVariable); emit_i32(6);
    emit_op(EVioBinaryOp::EX_True);

    // return BonusScale(sum, 2)
    emit_op(EVioBinaryOp::EX_Return);
    emit_op(EVioBinaryOp::EX_FinalFunction); emit_i32(7);
    emit_op(EVioBinaryOp::EX_LocalVariable); emit_i32(0);
    emit_op(EVioBinaryOp::EX_IntConst); emit_i32(2);
    emit_op(EVioBinaryOp::EX_EndFunctionParms);

    emit_op(EVioBinaryOp::EX_EndOfScript);

    // Decode & translate
    FDecodedBytecodeResult decoded;
    CHECK(DecodeAndTranslateGraphBytecode(code.data(), code.size(), names, decoded));
    CHECK(decoded.ok);
    CHECK(decoded.decode_id.IsValid());
    CHECK(decoded.program.program_id.IsValid());
    CHECK(decoded.op_count >= 25u);
    CHECK(!decoded.program.instructions.empty());
    CHECK(!decoded.program.bytecode.IsEmpty());

    // Verify jump instructions resolved to valid instruction indices
    int jump_count = 0;
    for (const auto& ins : decoded.program.instructions) {
        if (ins.op == EExprToken::EX_Jump || ins.op == EExprToken::EX_JumpIfNot) {
            CHECK(ins.jump_target_index < decoded.program.instructions.size());
            jump_count++;
        }
    }
    CHECK_EQ(jump_count, 2);

    // Execute translated program directly on VioScriptVM
    FVioScriptValue ret;
    UFunction fn = decoded.program.BuildFunction(FName(TEXT("TranslatedSumLoop")));
    CHECK(fn.FunctionId.IsValid());
    CHECK(VioScriptVM::Get().ExecuteFunction(actor, &fn, &ret));

    // Sum(1..10) = 55; BonusScale(55, 2) = 110
    CHECK(ret.IsInt());
    CHECK_EQ(ret.AsInt(), 110);
    CHECK_EQ(actor->Score, 55);
    CHECK_EQ(actor->Tag.Std(), std::string("LoopDone"));
    CHECK_EQ(actor->bDone, true);

    // Also verify ExtractUAssetAnimSequence and ExtractUAssetSoundWave
    ScopedTempDir tmp("ooovio_uasset_ext");

    // SoundWave .uasset with embedded WAV payload
    {
        std::vector<uint8_t> sw_export;
        sw_export.push_back(0); // overridable flag
        // "None" FName terminator (index 5 in BuildMinimalUAsset name table)
        AppendPod(sw_export, static_cast<int32_t>(5));
        AppendPod(sw_export, static_cast<int32_t>(0));
        const std::vector<uint8_t> wav = BuildTestWav(48000, 480, 440.0f);
        AppendBytes(sw_export, wav.data(), wav.size());

        const fs::path sw_path = tmp.dir / "SW_TestTone.uasset";
        CHECK(WriteBinaryFile(sw_path, BuildMinimalUAsset("/Game/Audio/SW_TestTone", "SoundWave", "SW_TestTone", sw_export)));

        std::vector<float> pcm;
        int sr = 0, ch = 0;
        std::string err;
        CHECK(ExtractUAssetSoundWave(sw_path.string(), pcm, sr, ch, &err));
        CHECK_EQ(sr, 48000);
        CHECK_EQ(ch, 1);
        CHECK_EQ(pcm.size(), 480u);
        // Peak amplitude ~0.5
        float max_abs = 0.0f;
        for (float s : pcm) max_abs = std::max(max_abs, std::fabs(s));
        CHECK_NEAR(max_abs, 0.5f, 0.02);
    }

    // AnimSequence .uasset with embedded VANI bone track payload
    {
        std::vector<uint8_t> anim_export;
        anim_export.push_back(0);
        AppendPod(anim_export, static_cast<int32_t>(5)); // "None"
        AppendPod(anim_export, static_cast<int32_t>(0));
        AppendBytes(anim_export, "VANI", 4);
        AppendPod(anim_export, 2.0f);               // sequence length
        AppendPod(anim_export, static_cast<uint32_t>(1u)); // 1 bone track
        const std::string bname = "Spine";
        AppendPod(anim_export, static_cast<uint32_t>(bname.size()));
        AppendBytes(anim_export, bname.data(), bname.size());
        AppendPod(anim_export, static_cast<uint32_t>(2u)); // 2 pos keys
        const float pkeys[6] = {0.f, 0.f, 10.f,  0.f, 5.f, 15.f};
        AppendBytes(anim_export, pkeys, sizeof(pkeys));
        AppendPod(anim_export, static_cast<uint32_t>(1u)); // 1 rot key
        const float rkey[4] = {0.f, 0.f, 0.f, 1.f};
        AppendBytes(anim_export, rkey, sizeof(rkey));
        AppendPod(anim_export, static_cast<uint32_t>(1u)); // 1 scale key
        const float skey[3] = {1.f, 1.f, 1.f};
        AppendBytes(anim_export, skey, sizeof(skey));

        const fs::path anim_path = tmp.dir / "AS_Walk.uasset";
        CHECK(WriteBinaryFile(anim_path, BuildMinimalUAsset("/Game/Anim/AS_Walk", "AnimSequence", "AS_Walk", anim_export)));

        UAnimSequence* extracted_anim = nullptr;
        std::string err;
        CHECK(ExtractUAssetAnimSequence(anim_path.string(), extracted_anim, &err));
        CHECK(extracted_anim != nullptr);
        if (extracted_anim) {
            CHECK_NEAR(extracted_anim->GetPlayLength(), 2.0f, 1e-4);
            CHECK_EQ(extracted_anim->BoneTracks.Num(), 1);
            CHECK_EQ(extracted_anim->BoneTracks[0].BoneName, FName(TEXT("Spine")));
            CHECK_EQ(extracted_anim->BoneTracks[0].PosKeys.Num(), 2);
            CHECK_NEAR(extracted_anim->BoneTracks[0].PosKeys[1].Z, 15.0, 1e-4);
        }
    }
}
