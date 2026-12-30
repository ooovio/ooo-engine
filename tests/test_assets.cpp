#include "test_framework.h"
#include "ooovio/vio_lz.h"
#include "ooovio/uasset_reader.h"
#include "ue/CoreMinimal.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Misc/Paths.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Materials/MaterialInterface.h"

#include <cstring>
#include <filesystem>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

static bool ExtractFirstTrailerPayload(const TArray<uint8>& file_bytes, const uint8*& out_ptr, size_t& out_size) {
    static const uint8 kTrailerTag[8] = {0x97, 0xF6, 0xA5, 0x80, 0x2E, 0x3B, 0xC4, 0xD1};
    const uint8* d = file_bytes.GetData();
    size_t n = static_cast<size_t>(file_bytes.Num());
    for (size_t i = 0; i + 24 <= n; ++i) {
        if (std::memcmp(d + i, kTrailerTag, 8) == 0) {
            uint32 hlen = 0;
            int64 plen = 0;
            std::memcpy(&hlen, d + i + 12, 4);
            std::memcpy(&plen, d + i + 16, 8);
            if (plen > 0 && i + hlen + static_cast<size_t>(plen) <= n) {
                out_ptr = d + i + hlen;
                out_size = static_cast<size_t>(plen);
                return true;
            }
        }
    }
    return false;
}

static fs::path DiscoverSampleProjectDir() {
    std::error_code ec;
    fs::path parent = fs::current_path(ec).parent_path();
    if (!fs::is_directory(parent, ec)) return {};
    for (const auto& e : fs::directory_iterator(parent, ec)) {
        if (!e.is_directory(ec)) continue;
        std::string name = e.path().filename().string();
        if (name.rfind("voxzoo", 0) != 0) continue;
        for (const auto& sub : fs::directory_iterator(e.path(), ec)) {
            if (sub.is_directory(ec) && fs::is_directory(sub.path() / "Content" / "Generated", ec)) {
                return sub.path();
            }
        }
    }
    return {};
}

OOOVIO_TEST(vio_lz_blake3_verified_voxzoo_assets) {
    fs::path proj_dir = DiscoverSampleProjectDir();
    if (proj_dir.empty()) return;
    fs::path gen_dir = proj_dir / "Content" / "Generated";
    std::string samples[] = {
        (gen_dir / "Fidelity_v44/Habitat/GuestWalk.uasset").string(),
        (gen_dir / "Fidelity_v44/Image/SerowVelvet_Albedo.uasset").string(),
    };

    int tested = 0;
    for (const std::string& path : samples) {
        TArray<uint8> raw_file;
        if (!FFileHelper::LoadFileToArray(raw_file, path.c_str())) continue;
        const uint8* pay = nullptr;
        size_t pay_sz = 0;
        CHECK(ExtractFirstTrailerPayload(raw_file, pay, pay_sz));
        if (!pay) continue;
        std::vector<uint8_t> decomp;
        ooovio::CompressedBufferInfo info{};
        std::string err;
        bool ok = ooovio::DecompressCompressedBuffer(pay, pay_sz, decomp, &info, true, &err);
        if (!ok) {
            std::fprintf(stderr, "  VioLZ error on %s: %s\n", path.c_str(), err.c_str());
        }
        CHECK(ok);
        CHECK_EQ(decomp.size(), info.raw_size);
        tested++;
    }

    // Sweep 20 additional real sample .uasset files with VioLZ payloads if accessible
    std::error_code ec;
    if (fs::is_directory(gen_dir, ec)) {
        int extra = 0;
        for (auto it = fs::recursive_directory_iterator(gen_dir, ec); it != fs::recursive_directory_iterator() && extra < 25; ++it) {
            if (!it->is_regular_file() || it->path().extension() != ".uasset") continue;
            TArray<uint8> raw_file;
            if (!FFileHelper::LoadFileToArray(raw_file, it->path().c_str())) continue;
            const uint8* pay = nullptr;
            size_t pay_sz = 0;
            if (!ExtractFirstTrailerPayload(raw_file, pay, pay_sz)) continue;
            if (pay_sz < 4 || pay[0] != 0xB7 || pay[1] != 0x75 || pay[2] != 0x63 || pay[3] != 0x62) continue;
            std::vector<uint8_t> decomp;
            std::string err;
            bool ok = ooovio::DecompressCompressedBuffer(pay, pay_sz, decomp, nullptr, true, &err);
            if (!ok) {
                std::fprintf(stderr, "  VioLZ sweep error on %s: %s\n", it->path().c_str(), err.c_str());
            }
            CHECK(ok);
            extra++;
            tested++;
        }
        CHECK(extra >= 20);
    }
    std::printf("  [vio_lz] verified %d real v1018 VioLZ payloads via BLAKE3\n", tested);
}

OOOVIO_TEST(uasset_reader_real_voxzoo_assets) {
    fs::path proj_dir = DiscoverSampleProjectDir();
    if (proj_dir.empty()) return;
    const std::string base = (proj_dir / "Content" / "Generated").string();
    std::error_code ec;
    if (!fs::is_directory(base, ec)) return;

    // 1. StaticMesh (GuestWalk)
    {
        ooovio::ParsedUAsset a;
        std::string err;
        CHECK(ooovio::LoadUAssetFile(base + "/Fidelity_v44/Habitat/GuestWalk.uasset", a, true, &err));
        CHECK(a.asset_id.IsValid());
        CHECK_EQ(a.package_format_version, 1018);
        CHECK_EQ(a.primary_class, std::string("StaticMesh"));
        CHECK(a.has_static_mesh);
        CHECK_EQ(a.mesh.raw_vertex_count, 1640u);
        CHECK_EQ(a.mesh.triangle_count, 1856u);
        CHECK(a.mesh.positions.size() >= a.mesh.raw_vertex_count && a.mesh.positions.size() <= 5568u);
        CHECK_EQ(a.mesh.indices.size(), 5568u);
        CHECK_EQ(a.mesh.material_slots.size(), 3u);
        CHECK(a.mesh.bounds.IsValid != 0);
        std::printf("  [StaticMesh] %s\n", ooovio::FormatUAssetInspectJson(a).c_str());
    }

    // 2. SkeletalMesh (SK_Acorn)
    {
        ooovio::ParsedUAsset a;
        std::string err;
        CHECK(ooovio::LoadUAssetFile(base + "/Fidelity_v2/Acorn/SK_Acorn.uasset", a, true, &err));
        CHECK_EQ(a.primary_class, std::string("SkeletalMesh"));
        CHECK(a.has_skeletal_mesh);
        CHECK_EQ(a.mesh.raw_vertex_count, 63231u);
        CHECK_EQ(a.mesh.triangle_count, 115494u);
        CHECK(a.bones.size() >= 30u);
        CHECK(!a.mesh.skin_weights.empty());
        {
            std::unordered_set<uint16_t> uniq_bones;
            size_t multi_bone = 0;
            for (const auto& sw : a.mesh.skin_weights) {
                uniq_bones.insert(sw.bone_indices[0]);
                if (sw.bone_weights[1] > 0.01f) multi_bone++;
            }
            CHECK(uniq_bones.size() >= 20u);
            CHECK(multi_bone > 1000u);
        }
        std::printf("  [SkeletalMesh] %s\n", ooovio::FormatUAssetInspectJson(a).c_str());
    }

    // 2b. Verify multi-bone skin weights on multi-material SK_Mabel & material vertex-color / WarmBalance inheritance
    if (fs::is_regular_file(base + "/Fidelity_v29/Mabel/SK_Mabel.uasset", ec)) {
        ooovio::ParsedUAsset mabel;
        CHECK(ooovio::LoadUAssetFile(base + "/Fidelity_v29/Mabel/SK_Mabel.uasset", mabel, true));
        CHECK(mabel.has_skeletal_mesh);
        std::unordered_set<uint16_t> uniq_bones;
        size_t multi_bone = 0;
        for (const auto& sw : mabel.mesh.skin_weights) {
            uniq_bones.insert(sw.bone_indices[0]);
            if (sw.bone_weights[1] > 0.01f) multi_bone++;
            float wsum = 0.f;
            for (int k = 0; k < 8; ++k) wsum += sw.bone_weights[k];
            CHECK(wsum > 0.99f && wsum < 1.01f);
        }
        CHECK(uniq_bones.size() >= 40u);
        CHECK(multi_bone > 10000u);

        FPaths::SetProjectDir(FString(proj_dir.string()));
        auto* mabel_skin = LoadObject<UMaterialInterface>(nullptr,
            TEXT("/Game/Generated/Fidelity_v29/Finish/MI_M_ElephantTerrace_Mabel_CP1_Skin.MI_M_ElephantTerrace_Mabel_CP1_Skin"));
        CHECK(mabel_skin != nullptr);
        CHECK(!mabel_skin->GetEffectiveUseVertexColor());
        CHECK(mabel_skin->GetEffectiveBaseColorTexture() != nullptr);

        auto* pelage = LoadObject<UMaterialInterface>(nullptr,
            TEXT("/Game/Generated/Fidelity_v38/Finish/MI_Pelage.MI_Pelage"));
        CHECK(pelage != nullptr);
        CHECK(pelage->GetEffectiveUseVertexColor());
        CHECK(pelage->GetEffectiveScalar(FName(TEXT("WarmBalance")), 1.0f) > 2.0f);
    }

    // 3. Skeleton (SK_Acorn_Skeleton)
    {
        ooovio::ParsedUAsset a;
        CHECK(ooovio::LoadUAssetFile(base + "/Fidelity_v2/Acorn/SK_Acorn_Skeleton.uasset", a, true));
        CHECK(a.has_skeleton);
        CHECK_EQ(a.bones.size(), 45u);
        CHECK_EQ(a.bones[0].name, std::string("ARM_Acorn"));
        CHECK_EQ(a.bones[0].parent_index, -1);
    }

    // 4. SkeletalMesh with MorphTargets (SK_Maple)
    {
        ooovio::ParsedUAsset a;
        CHECK(ooovio::LoadUAssetFile(base + "/Fidelity_v46/Maple/SK_Maple.uasset", a, true));
        CHECK(a.has_skeletal_mesh);
        CHECK(a.morph_targets.size() >= 2u);
        CHECK(a.morph_targets[0].deltas.size() > 1000u);
        CHECK(a.bones.size() >= 20u);
        std::printf("  [SkeletalMesh+Morph] %s\n", ooovio::FormatUAssetInspectJson(a).c_str());
    }

    // 5. Texture2D (SerowVelvet_Albedo) — verify TSCF_UEDELTA row-delta decoding across multiple stripes
    {
        ooovio::ParsedUAsset a;
        CHECK(ooovio::LoadUAssetFile(base + "/Fidelity_v44/Image/SerowVelvet_Albedo.uasset", a, true));
        CHECK(a.has_texture);
        CHECK_EQ(a.texture.width, 2048);
        CHECK_EQ(a.texture.height, 2048);
        CHECK_EQ(a.texture.rgba8_pixels.size(), 2048u * 2048u * 4u);
        CHECK_EQ(a.texture.rgba8_pixels[0], 195u);
        for (int row : {0, 15, 32, 100, 1000}) {
            size_t idx = (static_cast<size_t>(row) * 2048u + 17u) * 4u;
            CHECK_EQ(a.texture.rgba8_pixels[idx + 3], 255u);
        }
        std::printf("  [Texture2D] %s\n", ooovio::FormatUAssetInspectJson(a).c_str());
    }

    // 5b. Multi-material slot-to-material binding (SK_Basil slot 0 must bind Skin, not alphabetical OrchidGold)
    if (fs::is_regular_file(base + "/Fidelity_v32/Basil/SK_Basil.uasset", ec)) {
        ooovio::ParsedUAsset basil;
        CHECK(ooovio::LoadUAssetFile(base + "/Fidelity_v32/Basil/SK_Basil.uasset", basil, true));
        CHECK(basil.has_skeletal_mesh);
        CHECK(basil.mesh_material_paths.size() >= 12u);
        CHECK(basil.mesh_material_paths[0].find("Skin") != std::string::npos);
        CHECK(basil.mesh.sections.size() >= 12u);
    }

    // 6. MaterialInstanceConstant & Material (MI_Leaves, M_Glasswing)
    {
        ooovio::ParsedUAsset mi, mat;
        CHECK(ooovio::LoadUAssetFile(base + "/Fidelity_v1/MI_Leaves.uasset", mi, true));
        CHECK(mi.has_material);
        CHECK(mi.material.is_instance);
        CHECK(!mi.material.parent_asset_path.empty());
        CHECK(mi.material.scalar_params.size() >= 3u);
        std::printf("  [MIC] %s\n", ooovio::FormatUAssetInspectJson(mi).c_str());

        CHECK(ooovio::LoadUAssetFile(base + "/Fidelity_v1/M_Glasswing.uasset", mat, true));
        CHECK(mat.has_material);
        CHECK(!mat.material.is_instance);
        CHECK_EQ(mat.material.blend_mode, std::string("BLEND_Translucent"));
        std::printf("  [Material] %s\n", ooovio::FormatUAssetInspectJson(mat).c_str());
    }

    // 7. LoadObject<> via UUIDv7 AssetRegistry (built-in /Engine/ + /Game/)
    {
        UStaticMesh* sphere = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Sphere.Sphere"));
        CHECK(sphere != nullptr);
        CHECK(sphere->GetRenderData()->LODResources[0].GetNumTriangles() > 100);
        UMaterialInterface* vcm = LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/EngineDebugMaterials/VertexColorMaterial.VertexColorMaterial"));
        CHECK(vcm != nullptr);

        FPaths::SetProjectDir(FString(proj_dir.string()));
        UStaticMesh* gw = LoadObject<UStaticMesh>(nullptr, TEXT("/Game/Generated/Fidelity_v44/Habitat/GuestWalk.GuestWalk"));
        CHECK(gw != nullptr);
        CHECK_EQ(gw->GetRenderData()->LODResources[0].GetNumTriangles(), 1856);
        // Second LoadObject returns same cached UUIDv7 instance
        UStaticMesh* gw2 = LoadObject<UStaticMesh>(nullptr, TEXT("/Game/Generated/Fidelity_v44/Habitat/GuestWalk.GuestWalk"));
        CHECK(gw2 == gw);
    }
}
