#include "test_framework.h"
#include "ooovio/umap_loader.h"
#include "ooovio/vio_streaming.h"
#include "ooovio/uuid7.h"
#include "ue/Engine/World.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SpotLightComponent.h"
#include "ue/Misc/Paths.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct OfpaBinWriter {
    std::vector<uint8_t> buf;

    template <typename T>
    void Write(const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }

    void WriteZeros(size_t n) { buf.insert(buf.end(), n, 0u); }

    void WriteFString(const std::string& s) {
        if (s.empty()) {
            Write<int32_t>(0);
            return;
        }
        Write<int32_t>(static_cast<int32_t>(s.size() + 1));
        buf.insert(buf.end(), s.begin(), s.end());
        buf.push_back(0);
    }

    void WriteFName(int32_t idx, int32_t num = 0) {
        Write<int32_t>(idx);
        Write<int32_t>(num);
    }

    void PatchI32(size_t pos, int32_t v) {
        std::memcpy(buf.data() + pos, &v, 4);
    }
};

struct OfpaImport {
    int32_t class_pkg = 0;
    int32_t class_name = 0;
    int32_t outer_index = 0;
    int32_t object_name = 0;
    int32_t package_name = 0;
};

struct OfpaExport {
    int32_t class_index = 0;
    int32_t super_index = 0;
    int32_t template_index = 0;
    int32_t outer_index = 0;
    int32_t object_name = 0;
    std::vector<uint8_t> payload;
};

static bool WriteOfpaPackage(const fs::path& path,
                             const std::vector<std::string>& names,
                             const std::vector<OfpaImport>& imports,
                             const std::vector<OfpaExport>& exports) {
    constexpr int32_t lfv = -8;
    constexpr int32_t v4 = 522;
    constexpr int32_t v5 = 1012;

    OfpaBinWriter w;
    w.Write<uint32_t>(0x9E2A83C1u);
    w.Write<int32_t>(lfv);
    w.Write<int32_t>(864);
    w.Write<int32_t>(v4);
    w.Write<int32_t>(v5);
    w.Write<int32_t>(0); // licensee
    w.Write<int32_t>(0); // custom_version_count
    size_t hdr_size_pos = w.buf.size();
    w.Write<int32_t>(0); // total_header_size

    w.WriteFString("/Game/TestOpenWorld");
    w.Write<uint32_t>(0u); // PackageFlags
    w.Write<int32_t>(static_cast<int32_t>(names.size()));
    size_t name_off_pos = w.buf.size();
    w.Write<int32_t>(0);
    w.Write<int32_t>(0); // soft_obj_paths_count (v5 >= 1008)
    w.Write<int32_t>(0); // soft_obj_paths_offset
    w.WriteFString("");  // localization_id (v4 >= 516)
    w.Write<int32_t>(0); // gatherable_text_data_count (v4 >= 459)
    w.Write<int32_t>(0); // gatherable_text_data_offset
    w.Write<int32_t>(static_cast<int32_t>(exports.size()));
    size_t exp_off_pos = w.buf.size();
    w.Write<int32_t>(0);
    w.Write<int32_t>(static_cast<int32_t>(imports.size()));
    size_t imp_off_pos = w.buf.size();
    w.Write<int32_t>(0);
    size_t dep_off_pos = w.buf.size();
    w.Write<int32_t>(0);

    w.PatchI32(name_off_pos, static_cast<int32_t>(w.buf.size()));
    for (const auto& s : names) {
        w.WriteFString(s);
        w.Write<uint32_t>(0u);
    }

    const size_t imp_stride = 40u;
    w.PatchI32(imp_off_pos, static_cast<int32_t>(w.buf.size()));
    for (const auto& im : imports) {
        size_t s0 = w.buf.size();
        w.WriteFName(im.class_pkg);
        w.WriteFName(im.class_name);
        w.Write<int32_t>(im.outer_index);
        w.WriteFName(im.object_name);
        w.WriteFName(im.package_name);
        w.Write<int32_t>(0);
        while (w.buf.size() < s0 + imp_stride) w.buf.push_back(0);
    }

    const size_t exp_stride = 112u;
    w.PatchI32(exp_off_pos, static_cast<int32_t>(w.buf.size()));
    std::vector<size_t> exp_entry_starts;
    for (const auto& ex : exports) {
        size_t s0 = w.buf.size();
        exp_entry_starts.push_back(s0);
        w.Write<int32_t>(ex.class_index);
        w.Write<int32_t>(ex.super_index);
        w.Write<int32_t>(ex.template_index);
        w.Write<int32_t>(ex.outer_index);
        w.WriteFName(ex.object_name);
        w.Write<uint32_t>(0u);
        w.Write<int64_t>(static_cast<int64_t>(ex.payload.size()));
        w.Write<int64_t>(0); // patched below
        while (w.buf.size() < s0 + exp_stride) w.buf.push_back(0);
    }

    w.PatchI32(dep_off_pos, static_cast<int32_t>(w.buf.size()));
    w.PatchI32(hdr_size_pos, static_cast<int32_t>(w.buf.size()));

    for (size_t i = 0; i < exports.size(); ++i) {
        int64_t off = static_cast<int64_t>(w.buf.size());
        std::memcpy(w.buf.data() + exp_entry_starts[i] + 36, &off, 8);
        w.buf.insert(w.buf.end(), exports[i].payload.begin(), exports[i].payload.end());
    }
    w.Write<uint32_t>(0x9E2A83C1u);

    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
    return static_cast<bool>(f);
}

static void AppendModernStructProp(OfpaBinWriter& pw, int32_t prop_name_idx,
                                   int32_t struct_prop_idx, int32_t inner_struct_idx,
                                   const void* val_bytes, int32_t val_size) {
    pw.WriteFName(prop_name_idx);
    pw.WriteFName(struct_prop_idx);
    pw.Write<int32_t>(1); // 1 inner type
    pw.WriteFName(inner_struct_idx);
    pw.Write<int32_t>(0);
    pw.Write<int32_t>(val_size);
    pw.Write<uint8_t>(0u); // flags
    const auto* p = static_cast<const uint8_t*>(val_bytes);
    pw.buf.insert(pw.buf.end(), p, p + val_size);
}

static void AppendModernSimpleProp(OfpaBinWriter& pw, int32_t prop_name_idx,
                                   int32_t type_idx, const void* val_bytes, int32_t val_size) {
    pw.WriteFName(prop_name_idx);
    pw.WriteFName(type_idx);
    pw.Write<int32_t>(0);
    pw.Write<int32_t>(val_size);
    pw.Write<uint8_t>(0u);
    const auto* p = static_cast<const uint8_t*>(val_bytes);
    pw.buf.insert(pw.buf.end(), p, p + val_size);
}

static bool WriteLightActorPackage(const fs::path& path,
                                   const std::string& comp_class,
                                   const std::string& actor_name,
                                   const FVector& loc,
                                   float intensity) {
    // Names:
    // 0: None
    // 1: /Script/CoreUObject
    // 2: Class
    // 3: /Script/Engine
    // 4: Actor
    // 5: <comp_class>
    // 6: <actor_name>
    // 7: LightComp
    // 8: RelativeLocation
    // 9: StructProperty
    // 10: Vector
    // 11: Intensity
    // 12: FloatProperty
    std::vector<std::string> names = {
        "None", "/Script/CoreUObject", "Class", "/Script/Engine",
        "Actor", comp_class, actor_name, "LightComp",
        "RelativeLocation", "StructProperty", "Vector", "Intensity", "FloatProperty"
    };
    std::vector<OfpaImport> imports = {
        {1, 2, 0, 4, 3}, // -1 -> Actor
        {1, 2, 0, 5, 3}, // -2 -> comp_class (DirectionalLightComponent / PointLightComponent / SpotLightComponent)
    };

    OfpaBinWriter actor_pw;
    actor_pw.Write<uint8_t>(0u); // UE5 v1012+ serialization control byte
    actor_pw.WriteFName(0); // None terminator

    OfpaBinWriter comp_pw;
    comp_pw.Write<uint8_t>(0u); // UE5 v1012+ serialization control byte
    double xyz[3] = {loc.X, loc.Y, loc.Z};
    AppendModernStructProp(comp_pw, 8, 9, 10, xyz, sizeof(xyz));
    AppendModernSimpleProp(comp_pw, 11, 12, &intensity, sizeof(intensity));
    comp_pw.WriteFName(0); // None terminator

    std::vector<OfpaExport> exports = {
        {-1, 0, 0, 0, 6, actor_pw.buf}, // export 1: Actor
        {-2, 0, 0, 1, 7, comp_pw.buf},  // export 2: Component owned by export 1
    };
    return WriteOfpaPackage(path, names, imports, exports);
}

} // namespace

OOOVIO_TEST(OFPA_ExternalActorsDiscoveryLoadAndStreamingGrid) {
    using namespace ooovio;

    const FString prev_proj_dir = FPaths::ProjectDir();
    fs::path tmp_proj = fs::temp_directory_path() / ("ooovio_ofpa_test_" + Uuid7::New().ToString());
    fs::path content_dir = tmp_proj / "Content";
    fs::path umap_path = content_dir / "Maps" / "TestOpenWorld.umap";
    fs::path ext_a = content_dir / "__ExternalActors__" / "Maps" / "TestOpenWorld" / "0" / "AA" / "ExtActorA.uasset";
    fs::path ext_b = content_dir / "__ExternalActors__" / "Maps" / "TestOpenWorld" / "1" / "BB" / "ExtActorB.uasset";

    CHECK(WriteLightActorPackage(umap_path, "DirectionalLightComponent", "SunActor", FVector(0.0, 0.0, 500.0), 3.0f));
    CHECK(WriteLightActorPackage(ext_a, "PointLightComponent", "ExtVillageLanternA", FVector(100.0, 200.0, 50.0), 4500.0f));
    CHECK(WriteLightActorPackage(ext_b, "SpotLightComponent", "ExtOutpostBeaconB", FVector(25000.0, -15000.0, 80.0), 8000.0f));

    FPaths::SetProjectDir(FString(tmp_proj.string()));
    auto world = std::make_unique<UWorld>();
    UMapLoadResult res = LoadLevelIntoWorld(world.get(), umap_path.string());

    CHECK(res.ok);
    CHECK_EQ(res.external_actors_found, 2);
    CHECK_EQ(res.external_actors_spawned, 2);
    CHECK_EQ(res.streamed_cells_registered, 2);
    CHECK(res.actors_spawned >= 3);
    CHECK(res.lights_spawned >= 3);
    CHECK(world->WorldStreamer != nullptr);
    CHECK_EQ(world->WorldStreamer->LoadedCellCount(), static_cast<size_t>(2));

    bool found_a = false, found_b = false;
    Uuid7 id_a = Uuid7::Nil(), id_b = Uuid7::Nil();
    for (AActor* a : world->Actors) {
        if (!a) continue;
        CHECK(a->ObjectId.IsValid());
        const FVector loc = a->GetActorLocation();
        if (std::fabs(loc.X - 100.0) < 1.0 && std::fabs(loc.Y - 200.0) < 1.0 && std::fabs(loc.Z - 50.0) < 1.0) {
            found_a = true;
            id_a = a->ObjectId;
        }
        if (std::fabs(loc.X - 25000.0) < 1.0 && std::fabs(loc.Y - (-15000.0)) < 1.0 && std::fabs(loc.Z - 80.0) < 1.0) {
            found_b = true;
            id_b = a->ObjectId;
        }
    }
    CHECK(found_a);
    CHECK(found_b);
    CHECK(id_a.IsValid());
    CHECK(id_b.IsValid());

    // Verify UVioWorldStreamer cells track the UUIDv7 actor IDs in their spatial grid coordinates
    const double cell_sz = world->WorldStreamer->CellSizeCm;
    Uuid7 cell_a_id = world->WorldStreamer->RegisterCell(
        static_cast<int32_t>(std::floor(100.0 / cell_sz)),
        static_cast<int32_t>(std::floor(200.0 / cell_sz)));
    Uuid7 cell_b_id = world->WorldStreamer->RegisterCell(
        static_cast<int32_t>(std::floor(25000.0 / cell_sz)),
        static_cast<int32_t>(std::floor(-15000.0 / cell_sz)));
    CHECK(cell_a_id != cell_b_id);

    const FVioStreamCell* cell_a = world->WorldStreamer->FindCellById(cell_a_id);
    const FVioStreamCell* cell_b = world->WorldStreamer->FindCellById(cell_b_id);
    CHECK(cell_a != nullptr);
    CHECK(cell_b != nullptr);
    bool cell_a_has_id = false;
    for (const Uuid7& uid : cell_a->actor_ids) {
        if (uid == id_a) cell_a_has_id = true;
    }
    bool cell_b_has_id = false;
    for (const Uuid7& uid : cell_b->actor_ids) {
        if (uid == id_b) cell_b_has_id = true;
    }
    CHECK(cell_a_has_id);
    CHECK(cell_b_has_id);

    FPaths::SetProjectDir(prev_proj_dir);
    std::error_code ec;
    fs::remove_all(tmp_proj, ec);
}

namespace {

static bool WriteStaticMeshActorPackage(const fs::path& path,
                                        const std::string& actor_name,
                                        const std::string& mesh_pkg_path,
                                        const std::string& mesh_obj_name,
                                        const FVector& loc,
                                        const FVector& scale = FVector(1.0, 1.0, 1.0)) {
    // Names:
    // 0: None
    // 1: /Script/CoreUObject
    // 2: Class
    // 3: /Script/Engine
    // 4: StaticMeshActor
    // 5: StaticMeshComponent
    // 6: StaticMesh
    // 7: Package
    // 8: <actor_name>
    // 9: StaticMeshComponent0
    // 10: <mesh_pkg_path>
    // 11: <mesh_obj_name>
    // 12: RelativeLocation
    // 13: RelativeScale3D
    // 14: StructProperty
    // 15: Vector
    // 16: ObjectProperty
    std::vector<std::string> names = {
        "None", "/Script/CoreUObject", "Class", "/Script/Engine",
        "StaticMeshActor", "StaticMeshComponent", "StaticMesh", "Package",
        actor_name, "StaticMeshComponent0", mesh_pkg_path, mesh_obj_name,
        "RelativeLocation", "RelativeScale3D", "StructProperty", "Vector", "ObjectProperty"
    };
    std::vector<OfpaImport> imports = {
        {1, 2, 0, 4, 3},   // -1 -> StaticMeshActor class
        {1, 2, 0, 5, 3},   // -2 -> StaticMeshComponent class
        {1, 7, 0, 10, 0},  // -3 -> Mesh package
        {3, 6, -3, 11, 10} // -4 -> StaticMesh asset
    };

    OfpaBinWriter actor_pw;
    actor_pw.Write<uint8_t>(0u);
    actor_pw.WriteFName(0);

    OfpaBinWriter comp_pw;
    comp_pw.Write<uint8_t>(0u);
    double xyz[3] = {loc.X, loc.Y, loc.Z};
    double scl[3] = {scale.X, scale.Y, scale.Z};
    AppendModernStructProp(comp_pw, 12, 14, 15, xyz, sizeof(xyz));
    AppendModernStructProp(comp_pw, 13, 14, 15, scl, sizeof(scl));
    int32_t mesh_imp = -4;
    AppendModernSimpleProp(comp_pw, 6, 16, &mesh_imp, sizeof(mesh_imp));
    comp_pw.WriteFName(0);

    std::vector<OfpaExport> exports = {
        {-1, 0, 0, 0, 8, actor_pw.buf},
        {-2, 0, 0, 1, 9, comp_pw.buf}
    };
    return WriteOfpaPackage(path, names, imports, exports);
}

} // namespace

OOOVIO_TEST(OFPA_LargeScale16Cell128ActorsStreamingHysteresis) {
    using namespace ooovio;

    const FString prev_proj_dir = FPaths::ProjectDir();
    fs::path tmp_proj = fs::temp_directory_path() / ("ooovio_ofpa_16cell_" + Uuid7::New().ToString());
    fs::path content_dir = tmp_proj / "Content";
    fs::path umap_path = content_dir / "Maps" / "OpenWorld16.umap";

    // Use real Cropout StaticMeshes when present on host, otherwise self-contained binary light actors
    const bool has_cropout = fs::is_directory(ooovio_test::CropoutRoot() + "/Content/Environment");
    bool use_cropout_meshes = false;
    if (has_cropout) {
        std::error_code ec;
        fs::create_directories(content_dir, ec);
        fs::create_directory_symlink(ooovio_test::CropoutRoot() + "/Content/Environment",
                                     content_dir / "Environment", ec);
        if (!ec) {
            use_cropout_meshes = true;
        }
    }

    CHECK(WriteLightActorPackage(umap_path, "DirectionalLightComponent", "WorldSun", FVector(0.0, 0.0, 1000.0), 3.5f));

    static const std::pair<const char*, const char*> kCropoutMeshes[4] = {
        {"/Game/Environment/Meshes/Crops/SM_Tree_01", "SM_Tree_01"},
        {"/Game/Environment/Meshes/Crops/SM_Stone_01", "SM_Stone_01"},
        {"/Game/Environment/Meshes/Crops/SM_Shrub_01", "SM_Shrub_01"},
        {"/Game/Environment/Meshes/Crops/SM_Crop_Pumpkin_01", "SM_Crop_Pumpkin_01"},
    };

    // 4x4 grid of 100m x 100m cells (400m x 400m total), 8 binary external actors per cell = 128 external actors
    const double cell_size = 10000.0;
    for (int gx = 0; gx < 4; ++gx) {
        for (int gy = 0; gy < 4; ++gy) {
            for (int k = 0; k < 8; ++k) {
                const double ax = (static_cast<double>(gx) + 0.15 + 0.18 * static_cast<double>(k % 4)) * cell_size;
                const double ay = (static_cast<double>(gy) + 0.25 + 0.45 * static_cast<double>(k / 4)) * cell_size;
                const std::string aname = "Cell_" + std::to_string(gx) + "_" + std::to_string(gy) + "_Actor_" + std::to_string(k);
                fs::path ext_file = content_dir / "__ExternalActors__" / "Maps" / "OpenWorld16" /
                    std::to_string(gx) / std::to_string(gy) / (aname + ".uasset");
                if (use_cropout_meshes) {
                    const auto& mp = kCropoutMeshes[(gx + gy + k) % 4];
                    CHECK(WriteStaticMeshActorPackage(ext_file, aname, mp.first, mp.second, FVector(ax, ay, 0.0)));
                } else {
                    CHECK(WriteLightActorPackage(ext_file, "PointLightComponent", aname, FVector(ax, ay, 150.0), 3000.0f));
                }
            }
        }
    }

    FPaths::SetProjectDir(FString(tmp_proj.string()));
    auto world = std::make_unique<UWorld>();
    UMapLoadResult res = LoadLevelIntoWorld(world.get(), umap_path.string());

    CHECK(res.ok);
    CHECK_EQ(res.external_actors_found, 128);
    CHECK_EQ(res.external_actors_spawned, 128);
    CHECK_EQ(res.streamed_cells_registered, 16);
    CHECK(world->WorldStreamer != nullptr);
    CHECK_EQ(world->WorldStreamer->LoadedCellCount(), static_cast<size_t>(16));

    // Configure streaming radius + hysteresis: load=125m, unload=175m
    world->WorldStreamer->LoadRadiusCm = 12500.0;
    world->WorldStreamer->UnloadRadiusCm = 17500.0;

    // Move viewer to corner cell (0,0) -> distant cells beyond 175m unload and hide their actors by UUIDv7
    FVioStreamingResult r0 = world->WorldStreamer->UpdateStreaming(FVector(0.0, 0.0, 200.0));
    CHECK(r0.newly_unloaded.size() >= 10u);
    CHECK(r0.total_loaded >= 2u && r0.total_loaded <= 6u);

    int hidden_at_corner = 0, visible_at_corner = 0;
    for (AActor* a : world->Actors) {
        if (!a) continue;
        if (a->IsHidden()) hidden_at_corner++;
        else visible_at_corner++;
    }
    CHECK(hidden_at_corner >= 80);
    CHECK(visible_at_corner >= 16);

    // Move viewer slightly inside hysteresis band (from 0 to 40m): no thrashing unload/reload of corner cell
    FVioStreamingResult r_hyst = world->WorldStreamer->UpdateStreaming(FVector(2000.0, 2000.0, 200.0));
    CHECK_EQ(r_hyst.newly_unloaded.size(), static_cast<size_t>(0));

    // Fly viewer across world to opposite corner cell (3,3) -> corner (0,0) unloads, corner (3,3) loads & becomes visible!
    FVioStreamingResult r_far = world->WorldStreamer->UpdateStreaming(FVector(30000.0, 30000.0, 200.0));
    CHECK(r_far.newly_loaded.size() >= 2u);
    CHECK(r_far.newly_unloaded.size() >= 2u);

    // Verify cell (3,3) actors are now visible and cell (0,0) actors are hidden
    Uuid7 cid_00 = world->WorldStreamer->RegisterCell(0, 0);
    Uuid7 cid_33 = world->WorldStreamer->RegisterCell(3, 3);
    const FVioStreamCell* c00 = world->WorldStreamer->FindCellById(cid_00);
    const FVioStreamCell* c33 = world->WorldStreamer->FindCellById(cid_33);
    CHECK(c00 != nullptr && c33 != nullptr);
    CHECK(c00->state == EVioCellState::Unloaded);
    CHECK(c33->state == EVioCellState::Loaded);
    for (const Uuid7& aid : c00->actor_ids) {
        auto* a = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
        CHECK(a != nullptr && a->IsHidden());
    }
    for (const Uuid7& aid : c33->actor_ids) {
        auto* a = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
        CHECK(a != nullptr && !a->IsHidden());
    }

    FPaths::SetProjectDir(prev_proj_dir);
    std::error_code ec;
    fs::remove_all(tmp_proj, ec);
}
