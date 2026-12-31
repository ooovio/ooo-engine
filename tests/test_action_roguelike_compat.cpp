#include "test_framework.h"
#include "ooovio/uht.h"
#include "ooovio/builder.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/uasset_bytecode.h"
#include "ooovio/texture_decode.h"
#include "ooovio/material_compiler.h"
#include "ooovio/umap_loader.h"
#include "ooovio/uuid7.h"
#include "ooovio/job_system.h"
#include "ooovio/engine_host.h"
#include "ue/Animation/AnimSequence.h"
#include "ue/Camera/CameraActor.h"
#include "ue/GameFramework/GameModeBase.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/LightPostExt.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Misc/Paths.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <vector>
#include <zlib.h>

namespace fs = std::filesystem;

namespace {

class BinWriter {
public:
    std::vector<uint8_t> buf;

    template <typename T>
    void Write(const T& v) {
        const size_t off = buf.size();
        buf.resize(off + sizeof(T));
        std::memcpy(buf.data() + off, &v, sizeof(T));
    }

    void WriteZeros(size_t n) {
        buf.resize(buf.size() + n, 0u);
    }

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

struct SynthImport {
    int32_t class_pkg = 0;
    int32_t class_name = 0;
    int32_t outer_index = 0;
    int32_t object_name = 0;
    int32_t package_name = 0;
};

struct SynthExport {
    int32_t class_index = 0;
    int32_t super_index = 0;
    int32_t template_index = 0;
    int32_t outer_index = 0;
    int32_t object_name = 0;
    std::vector<uint8_t> payload;
};

static bool WriteSyntheticPackage(const std::string& path,
                                  int32_t lfv, int32_t v4, int32_t v5,
                                  const std::vector<std::string>& names,
                                  const std::vector<SynthImport>& imports,
                                  const std::vector<SynthExport>& exports) {
    BinWriter w;
    w.Write<uint32_t>(0x9E2A83C1u);
    w.Write<int32_t>(lfv);
    w.Write<int32_t>(864);
    w.Write<int32_t>(v4);
    if (lfv <= -8) w.Write<int32_t>(v5);
    w.Write<int32_t>(0); // licensee

    size_t hdr_size_pos = 0;
    if (lfv <= -9) {
        w.WriteZeros(20); // SavedHash
        hdr_size_pos = w.buf.size();
        w.Write<int32_t>(0); // total_header_size
        w.Write<int32_t>(0); // cv_cnt
    } else {
        w.Write<int32_t>(0); // cv_cnt
        hdr_size_pos = w.buf.size();
        w.Write<int32_t>(0); // total_header_size
    }

    w.WriteFString("/Game/TestPkg");
    w.Write<uint32_t>(0u); // PackageFlags
    w.Write<int32_t>(static_cast<int32_t>(names.size()));
    size_t name_off_pos = w.buf.size();
    w.Write<int32_t>(0);
    if (v5 >= 1008) {
        w.Write<int32_t>(0);
        w.Write<int32_t>(0);
    }
    if (v4 >= 516) w.WriteFString("");
    if (v4 >= 459) {
        w.Write<int32_t>(0);
        w.Write<int32_t>(0);
    }
    w.Write<int32_t>(static_cast<int32_t>(exports.size()));
    size_t exp_off_pos = w.buf.size();
    w.Write<int32_t>(0);
    w.Write<int32_t>(static_cast<int32_t>(imports.size()));
    size_t imp_off_pos = w.buf.size();
    w.Write<int32_t>(0);
    size_t dep_off_pos = w.buf.size();
    w.Write<int32_t>(0);

    // NameMap
    w.PatchI32(name_off_pos, static_cast<int32_t>(w.buf.size()));
    for (const auto& s : names) {
        w.WriteFString(s);
        if (v4 >= 504) w.Write<uint32_t>(0u);
    }

    // ImportMap
    const size_t imp_stride = (v5 >= 1008) ? 40u : ((v4 >= 522) ? 36u : 28u);
    w.PatchI32(imp_off_pos, static_cast<int32_t>(w.buf.size()));
    for (const auto& im : imports) {
        size_t s0 = w.buf.size();
        w.WriteFName(im.class_pkg);
        w.WriteFName(im.class_name);
        w.Write<int32_t>(im.outer_index);
        w.WriteFName(im.object_name);
        if (imp_stride >= 36u) w.WriteFName(im.package_name);
        if (imp_stride >= 40u) w.Write<int32_t>(0);
        while (w.buf.size() < s0 + imp_stride) w.buf.push_back(0);
    }

    // ExportMap (placeholder offsets, patched below)
    const size_t exp_stride = (v5 >= 1012) ? 112u : ((v5 >= 1000) ? 96u : 104u);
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
        w.Write<uint32_t>(0u); // object_flags
        w.Write<int64_t>(static_cast<int64_t>(ex.payload.size()));
        w.Write<int64_t>(0); // serial_offset patched after table
        while (w.buf.size() < s0 + exp_stride) w.buf.push_back(0);
    }

    w.PatchI32(dep_off_pos, static_cast<int32_t>(w.buf.size()));
    w.PatchI32(hdr_size_pos, static_cast<int32_t>(w.buf.size()));

    // Write export payloads & patch serial_offset
    for (size_t i = 0; i < exports.size(); ++i) {
        int64_t off = static_cast<int64_t>(w.buf.size());
        std::memcpy(w.buf.data() + exp_entry_starts[i] + 36, &off, 8);
        w.buf.insert(w.buf.end(), exports[i].payload.begin(), exports[i].payload.end());
    }
    w.Write<uint32_t>(0x9E2A83C1u);

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
    return static_cast<bool>(f);
}

// Helper to append a v1012+ FPropertyTypeName property
static void AppendModernProp(BinWriter& pw, int32_t name_idx, int32_t type_idx,
                             const std::vector<int32_t>& inner_type_idxs,
                             const void* val_bytes, int32_t val_size, uint8_t flags = 0) {
    pw.WriteFName(name_idx);
    pw.WriteFName(type_idx);
    pw.Write<int32_t>(static_cast<int32_t>(inner_type_idxs.size()));
    for (int32_t it : inner_type_idxs) {
        pw.WriteFName(it);
        pw.Write<int32_t>(0);
    }
    pw.Write<int32_t>(val_size);
    pw.Write<uint8_t>(flags);
    if (val_bytes && val_size > 0) {
        const auto* p = static_cast<const uint8_t*>(val_bytes);
        pw.buf.insert(pw.buf.end(), p, p + val_size);
    }
}

// Helper to append a classic v5<1012 FPropertyTag property
static void AppendClassicProp(BinWriter& pw, int32_t name_idx, int32_t type_idx,
                              int32_t extra_name_idx, bool is_struct, bool is_bool, bool bool_val,
                              const void* val_bytes, int32_t val_size) {
    pw.WriteFName(name_idx);
    pw.WriteFName(type_idx);
    pw.Write<int32_t>(val_size);
    pw.Write<int32_t>(0); // ArrayIndex
    if (is_struct) {
        pw.WriteFName(extra_name_idx);
        pw.WriteZeros(16); // StructGuid
    } else if (is_bool) {
        pw.Write<uint8_t>(bool_val ? 1u : 0u);
    }
    pw.Write<uint8_t>(0u); // HasPropertyGuid = 0
    if (val_bytes && val_size > 0) {
        const auto* p = static_cast<const uint8_t*>(val_bytes);
        pw.buf.insert(pw.buf.end(), p, p + val_size);
    }
}

} // namespace

OOOVIO_TEST(uht_interface_rpc_struct_and_gen_cpp) {
    fs::path dir = fs::temp_directory_path() / ("ooovio_uht_ar_" + ooovio::Uuid7::New().ToString());
    fs::create_directories(dir);
    fs::path hdr = dir / "SampleCombat.h";
    fs::path gen = dir / "SampleCombat.generated.h";

    {
        std::ofstream f(hdr);
        f << "#pragma once\n"
          << "#include \"CoreMinimal.h\"\n"
          << "#include \"SampleCombat.generated.h\"\n\n"
          << "USTRUCT(BlueprintType)\n"
          << "struct FCombatPayload {\n"
          << "    GENERATED_USTRUCT_BODY()\n"
          << "    UPROPERTY()\n"
          << "    float Damage = 10.f;\n"
          << "};\n\n"
          << "UINTERFACE(MinimalAPI)\n"
          << "class UCombatInteractInterface : public UInterface {\n"
          << "    GENERATED_BODY()\n"
          << "};\n\n"
          << "class ICombatInteractInterface {\n"
          << "    GENERATED_BODY()\n"
          << "public:\n"
          << "    UFUNCTION(BlueprintCallable, BlueprintNativeEvent)\n"
          << "    void Interact(AActor* InstigatorActor);\n"
          << "};\n\n"
          << "UCLASS()\n"
          << "class ACombatPawn : public AActor {\n"
          << "    GENERATED_BODY()\n"
          << "public:\n"
          << "    explicit ACombatPawn(const FObjectInitializer& ObjectInitializer);\n"
          << "    UPROPERTY(Replicated)\n"
          << "    float Health = 100.f;\n"
          << "    UFUNCTION(Server, Reliable, WithValidation)\n"
          << "    void ServerApplyHit(float Amount);\n"
          << "    UFUNCTION(NetMulticast, Unreliable)\n"
          << "    void MulticastHitFx(const FVector& HitLoc);\n"
          << "    UFUNCTION(BlueprintImplementableEvent)\n"
          << "    void OnDiedEvent();\n"
          << "};\n";
    }

    auto res = ooovio::RunUhtOnHeader(hdr.string(), gen.string(), "SampleMod");
    CHECK(res.ok);
    CHECK(res.generated);
    CHECK(!res.gen_cpp_path.empty());
    CHECK(fs::is_regular_file(gen));
    CHECK(fs::is_regular_file(res.gen_cpp_path));

    std::ifstream gf(gen);
    std::ostringstream gss;
    gss << gf.rdbuf();
    std::string gtxt = gss.str();
    CHECK(gtxt.find("Execute_Interact") != std::string::npos);
    CHECK(gtxt.find("Interact_Implementation") != std::string::npos);
    CHECK(gtxt.find("GetLifetimeReplicatedProps") != std::string::npos);
    CHECK(gtxt.find("ServerApplyHit_Validate") != std::string::npos);
    CHECK(gtxt.find("ServerApplyHit_Implementation") != std::string::npos);
    CHECK(gtxt.find("MulticastHitFx_Implementation") != std::string::npos);
    CHECK(gtxt.find("OnDiedEvent") != std::string::npos);
    CHECK(gtxt.find("_ooovio_create_inst") != std::string::npos);

    std::error_code ec;
    fs::remove_all(dir, ec);
}
OOOVIO_TEST(build_skips_editor_modules) {
    fs::path dir = fs::temp_directory_path() / ("ooovio bld ed " + ooovio::Uuid7::New().ToString());
    fs::create_directories(dir / "Source" / "TestRuntimeMod");
    fs::create_directories(dir / "Source" / "TestEditorMod");
    fs::path uproj = dir / "EditorSkipTest.uproject";

    {
        std::ofstream f(uproj);
        f << "{\n"
          << "  \"FileVersion\": 3,\n"
          << "  \"EngineAssociation\": \"5.9\",\n"
          << "  \"Modules\": [\n"
          << "    { \"Name\": \"TestRuntimeMod\", \"Type\": \"Runtime\", \"LoadingPhase\": \"Default\" },\n"
          << "    { \"Name\": \"TestEditorMod\", \"Type\": \"Editor\", \"LoadingPhase\": \"Default\" }\n"
          << "  ]\n"
          << "}\n";
    }
    {
        std::ofstream f(dir / "Source" / "TestRuntimeMod" / "TestRuntimeMod.cpp");
        f << "#include \"Modules/ModuleManager.h\"\n"
          << "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, TestRuntimeMod, \"TestRuntimeMod\");\n";
    }
    {
        // Would fail compilation if Editor module were not skipped!
        std::ofstream f(dir / "Source" / "TestEditorMod" / "BrokenEditor.cpp");
        f << "#error Editor module must be skipped by ooovio build\n";
    }

    struct ScopedCwd {
        fs::path prev;
        explicit ScopedCwd(const fs::path& next) {
            std::error_code cwe;
            prev = fs::current_path(cwe);
            fs::current_path(next, cwe);
        }
        ~ScopedCwd() {
            if (!prev.empty()) {
                std::error_code cwe;
                fs::current_path(prev, cwe);
            }
        }
    } cwd_guard(fs::temp_directory_path());

    ooovio::BuildOptions bo;
    bo.uproject_path = uproj.string();
    bo.clean = true;
    auto br = ooovio::BuildProject(bo);
    CHECK(br.ok);
    CHECK_EQ(br.built_modules.size(), static_cast<size_t>(1));
    if (!br.built_modules.empty()) {
        CHECK_EQ(br.built_modules[0], std::string("TestRuntimeMod"));
    }

    std::error_code ec;
    fs::remove_all(dir, ec);
}
OOOVIO_TEST(uasset_multiversion_headers_and_properties) {
    fs::path dir = fs::temp_directory_path() / ("ooovio_mv_uasset_" + ooovio::Uuid7::New().ToString());
    fs::create_directories(dir);

    const std::vector<std::string> names = {
        "None", "Package", "/Script/Engine", "Class", "StaticMeshComponent",
        "StructProperty", "Vector", "FloatProperty", "ObjectProperty",
        "RelativeLocation", "Intensity", "StaticMesh",
        "/Engine/BasicShapes/Cube", "Cube", "MeshComp"
    };
    // Imports:
    // -1: Package /Script/Engine
    // -2: Class StaticMeshComponent (outer -1)
    // -3: Package /Engine/BasicShapes/Cube
    // -4: StaticMesh Cube (outer -3)
    const std::vector<SynthImport> imports = {
        {2, 1, 0, 2, 0},
        {2, 3, -1, 4, 0},
        {2, 1, 0, 12, 0},
        {2, 4, -3, 13, 0},
    };

    // 1. v1018 (lfv=-9, 20B SavedHash, 40B import, 112B export, modern FPropertyTypeName)
    {
        BinWriter pw;
        pw.Write<uint8_t>(0u); // bOverridableSerialization
        double loc[3] = {10.0, 20.0, 30.0};
        AppendModernProp(pw, 9, 5, {6}, loc, 24);
        int32_t mesh_ref = -4;
        AppendModernProp(pw, 11, 8, {}, &mesh_ref, 4);
        pw.WriteFName(0); // None

        fs::path p = dir / "pkg_v1018.uasset";
        CHECK(WriteSyntheticPackage(p.string(), -9, 522, 1018, names, imports, {{-2, 0, 0, 0, 14, pw.buf}}));
        ooovio::ParsedUAsset asset;
        std::vector<ooovio::ParsedExportProps> props;
        CHECK(ooovio::LoadLevelPackageProps(p.string(), asset, props));
        CHECK_EQ(asset.package_format_version, 1018);
        CHECK_EQ(props.size(), static_cast<size_t>(1));
        CHECK(props[0].has_location);
        CHECK_NEAR(props[0].location.X, 10.0, 1e-4);
        CHECK_NEAR(props[0].location.Y, 20.0, 1e-4);
        CHECK_NEAR(props[0].location.Z, 30.0, 1e-4);
        CHECK_EQ(props[0].static_mesh_path, std::string("/Engine/BasicShapes/Cube.Cube"));
    }

    // 2. v1009 (lfv=-8, no SavedHash, 40B import, 96B export, classic FPropertyTag + 24B LWC Vector)
    {
        BinWriter pw;
        double loc[3] = {111.0, 222.0, 333.0};
        AppendClassicProp(pw, 9, 5, 6, true, false, false, loc, 24);
        float inten = 4.25f;
        AppendClassicProp(pw, 10, 7, 0, false, false, false, &inten, 4);
        pw.WriteFName(0);

        fs::path p = dir / "pkg_v1009.uasset";
        CHECK(WriteSyntheticPackage(p.string(), -8, 522, 1009, names, imports, {{-2, 0, 0, 0, 14, pw.buf}}));
        ooovio::ParsedUAsset asset;
        std::vector<ooovio::ParsedExportProps> props;
        CHECK(ooovio::LoadLevelPackageProps(p.string(), asset, props));
        CHECK_EQ(asset.legacy_file_version, -8);
        CHECK_EQ(asset.package_format_version, 1009);
        CHECK_EQ(props.size(), static_cast<size_t>(1));
        CHECK(props[0].has_location);
        CHECK_NEAR(props[0].location.X, 111.0, 1e-4);
        CHECK_NEAR(props[0].location.Z, 333.0, 1e-4);
        CHECK_NEAR(props[0].intensity, 4.25, 1e-4);
    }

    // 3. v522 (lfv=-7, no v5 field, 36B import, 104B export, classic FPropertyTag + 12B float Vector)
    {
        BinWriter pw;
        float loc[3] = {-50.0f, 75.0f, 125.0f};
        AppendClassicProp(pw, 9, 5, 6, true, false, false, loc, 12);
        pw.WriteFName(0);

        fs::path p = dir / "pkg_v522.uasset";
        CHECK(WriteSyntheticPackage(p.string(), -7, 522, 0, names, imports, {{-2, 0, 0, 0, 14, pw.buf}}));
        ooovio::ParsedUAsset asset;
        std::vector<ooovio::ParsedExportProps> props;
        CHECK(ooovio::LoadLevelPackageProps(p.string(), asset, props));
        CHECK_EQ(asset.legacy_file_version, -7);
        CHECK_EQ(asset.package_format_version, 0);
        CHECK_EQ(props.size(), static_cast<size_t>(1));
        CHECK(props[0].has_location);
        CHECK_NEAR(props[0].location.X, -50.0, 1e-4);
        CHECK_NEAR(props[0].location.Y, 75.0, 1e-4);
        CHECK_NEAR(props[0].location.Z, 125.0, 1e-4);
    }

    std::error_code ec;
    fs::remove_all(dir, ec);
}
OOOVIO_TEST(umap_binary_loader_transforms_lights_and_player_start) {
    fs::path dir = fs::temp_directory_path() / ("ooovio_umap_bin_" + ooovio::Uuid7::New().ToString());
    fs::create_directories(dir);

    const std::vector<std::string> names = {
        "None", "Package", "/Script/Engine", "Class",
        "StaticMeshActor", "StaticMeshComponent", "DirectionalLightComponent",
        "SkyLightComponent", "ExponentialHeightFogComponent", "PlayerStart", "CapsuleComponent",
        "StructProperty", "Vector", "Rotator", "FloatProperty", "BoolProperty", "ObjectProperty",
        "RelativeLocation", "RelativeRotation", "RelativeScale3D", "AttachParent", "RootComponent",
        "StaticMesh", "Intensity", "Temperature", "bUseTemperature",
        "FogDensity", "StartDistance", "/Engine/BasicShapes/Cube", "Cube",
        "ParentComp", "ChildMeshComp", "SunComp", "SkyComp", "FogComp", "StartActor", "StartCap"
    };
    const std::vector<SynthImport> imports = {
        {2, 1, 0, 2, 0},    // -1: /Script/Engine
        {2, 3, -1, 4, 0},   // -2: StaticMeshActor
        {2, 3, -1, 5, 0},   // -3: StaticMeshComponent
        {2, 3, -1, 6, 0},   // -4: DirectionalLightComponent
        {2, 3, -1, 7, 0},   // -5: SkyLightComponent
        {2, 3, -1, 8, 0},   // -6: ExponentialHeightFogComponent
        {2, 3, -1, 9, 0},   // -7: PlayerStart
        {2, 3, -1, 10, 0},  // -8: CapsuleComponent
        {2, 1, 0, 28, 0},   // -9: /Engine/BasicShapes/Cube
        {2, 5, -9, 29, 0},  // -10: Cube
    };

    // Export 1: Parent StaticMeshComponent at (100, 200, 300), scale (2,2,2)
    BinWriter e1;
    e1.Write<uint8_t>(0u);
    {
        double loc[3] = {100.0, 200.0, 300.0};
        double scl[3] = {2.0, 2.0, 2.0};
        int32_t mesh_ref = -10;
        AppendModernProp(e1, 17, 11, {12}, loc, 24);
        AppendModernProp(e1, 19, 11, {12}, scl, 24);
        AppendModernProp(e1, 22, 16, {}, &mesh_ref, 4);
        e1.WriteFName(0);
    }

    // Export 2: Child StaticMeshComponent attached to Export 1 with local offset (10, 0, 50)
    // Expected world location = (100 + 2*10, 200, 300 + 2*50) = (120, 200, 400)
    BinWriter e2;
    e2.Write<uint8_t>(0u);
    {
        double loc[3] = {10.0, 0.0, 50.0};
        int32_t parent_ref = 1;
        int32_t mesh_ref = -10;
        AppendModernProp(e2, 17, 11, {12}, loc, 24);
        AppendModernProp(e2, 20, 16, {}, &parent_ref, 4);
        AppendModernProp(e2, 22, 16, {}, &mesh_ref, 4);
        e2.WriteFName(0);
    }

    // Export 3: DirectionalLightComponent (Intensity=4.0, bUseTemperature=true, Temp=5500, Rot=(-45,30,0))
    BinWriter e3;
    e3.Write<uint8_t>(0u);
    {
        float inten = 4.0f, temp = 5500.0f;
        double rot[3] = {-45.0, 30.0, 0.0};
        AppendModernProp(e3, 23, 14, {}, &inten, 4);
        AppendModernProp(e3, 24, 14, {}, &temp, 4);
        AppendModernProp(e3, 25, 15, {}, nullptr, 0, 0x10);
        AppendModernProp(e3, 18, 11, {13}, rot, 24);
        e3.WriteFName(0);
    }

    // Export 4: SkyLightComponent (Intensity=1.5)
    BinWriter e4;
    e4.Write<uint8_t>(0u);
    {
        float inten = 1.5f;
        AppendModernProp(e4, 23, 14, {}, &inten, 4);
        e4.WriteFName(0);
    }

    // Export 5: ExponentialHeightFogComponent (FogDensity=0.25, StartDistance=4000)
    BinWriter e5;
    e5.Write<uint8_t>(0u);
    {
        float dens = 0.25f, sd = 4000.0f;
        AppendModernProp(e5, 26, 14, {}, &dens, 4);
        AppendModernProp(e5, 27, 14, {}, &sd, 4);
        e5.WriteFName(0);
    }

    // Export 6: PlayerStart with RootComponent = Export 7
    BinWriter e6;
    e6.Write<uint8_t>(0u);
    {
        int32_t rc = 7;
        AppendModernProp(e6, 21, 16, {}, &rc, 4);
        e6.WriteFName(0);
    }

    // Export 7: CapsuleComponent for PlayerStart at (-25, 1410, 112), Yaw=-150
    BinWriter e7;
    e7.Write<uint8_t>(0u);
    {
        double loc[3] = {-25.0, 1410.0, 112.0};
        double rot[3] = {0.0, -150.0, 0.0};
        AppendModernProp(e7, 17, 11, {12}, loc, 24);
        AppendModernProp(e7, 18, 11, {13}, rot, 24);
        e7.WriteFName(0);
    }

    fs::path map_path = dir / "SynthLevel.umap";
    CHECK(WriteSyntheticPackage(map_path.string(), -9, 522, 1018, names, imports, {
        {-3, 0, 0, 0, 30, e1.buf},
        {-3, 0, 0, 0, 31, e2.buf},
        {-4, 0, 0, 0, 32, e3.buf},
        {-5, 0, 0, 0, 33, e4.buf},
        {-6, 0, 0, 0, 34, e5.buf},
        {-7, 0, 0, 0, 35, e6.buf},
        {-8, 0, 0, 6, 36, e7.buf},
    }));

    UWorld* world = NewObject<UWorld>(nullptr, TEXT("SynthUmapWorld"));
    auto lr = ooovio::LoadLevelIntoWorld(world, map_path.string());
    CHECK(lr.ok);
    CHECK_EQ(lr.meshes_bound, 2);
    CHECK_EQ(lr.lights_spawned, 2);
    CHECK(lr.has_player_start);
    CHECK_NEAR(lr.player_start_location.X, -25.0, 1e-3);
    CHECK_NEAR(lr.player_start_location.Y, 1410.0, 1e-3);
    CHECK_NEAR(lr.player_start_location.Z, 112.0, 1e-3);
    CHECK_NEAR(lr.player_start_rotation.Yaw, -150.0, 1e-3);

    bool found_child = false;
    bool found_sun = false;
    bool found_fog = false;
    for (USceneComponent* sc : world->SceneComponents) {
        if (auto* smc = Cast<UStaticMeshComponent>(sc)) {
            if (smc->GetName().Std() == "ChildMeshComp") {
                found_child = true;
                CHECK_NEAR(smc->GetComponentLocation().X, 120.0, 1e-3);
                CHECK_NEAR(smc->GetComponentLocation().Y, 200.0, 1e-3);
                CHECK_NEAR(smc->GetComponentLocation().Z, 400.0, 1e-3);
            }
        } else if (auto* dl = Cast<UDirectionalLightComponent>(sc)) {
            found_sun = true;
            CHECK_NEAR(dl->Intensity, 4.0, 1e-3);
            CHECK_NEAR(dl->GetComponentRotation().Pitch, -45.0, 1e-2);
        } else if (auto* fog = Cast<UExponentialHeightFogComponent>(sc)) {
            found_fog = true;
            CHECK_NEAR(fog->FogDensity, 0.25, 1e-3);
            CHECK_NEAR(fog->StartDistance, 4000.0, 1e-2);
        }
    }
    CHECK(found_child);
    CHECK(found_sun);
    CHECK(found_fog);

    std::error_code ec;
    fs::remove_all(dir, ec);
}
OOOVIO_TEST(blueprint_parent_resolution_and_material_tint) {
    fs::path dir = fs::temp_directory_path() / ("ooovio_bp_res_" + ooovio::Uuid7::New().ToString());
    fs::create_directories(dir);

    const std::vector<std::string> names = {
        "None", "Package", "/Script/Engine", "Class",
        "BlueprintGeneratedClass", "GameModeBase", "StaticMeshComponent",
        "ObjectProperty", "StaticMesh", "/Engine/BasicShapes/Sphere", "Sphere",
        "TestBP_C", "MeshComp_GEN_VARIABLE"
    };
    const std::vector<SynthImport> imports = {
        {2, 1, 0, 2, 0},    // -1: /Script/Engine
        {2, 3, -1, 4, 0},   // -2: BlueprintGeneratedClass
        {2, 3, -1, 5, 0},   // -3: /Script/Engine.GameModeBase
        {2, 3, -1, 6, 0},   // -4: StaticMeshComponent
        {2, 1, 0, 9, 0},    // -5: /Engine/BasicShapes/Sphere
        {2, 6, -5, 10, 0},  // -6: Sphere
    };

    BinWriter e1; // BlueprintGeneratedClass export (super_index = -3)
    e1.Write<uint8_t>(0u);
    e1.WriteFName(0);

    BinWriter e2; // StaticMeshComponent template with StaticMesh = -6
    e2.Write<uint8_t>(0u);
    int32_t mesh_ref = -6;
    AppendModernProp(e2, 8, 7, {}, &mesh_ref, 4);
    e2.WriteFName(0);

    fs::path bp_path = dir / "TestBP.uasset";
    CHECK(WriteSyntheticPackage(bp_path.string(), -9, 522, 1017, names, imports, {
        {-2, -3, 0, 0, 11, e1.buf},
        {-4, 0, 0, 0, 12, e2.buf},
    }));

    ooovio::ParsedBlueprintInfo info;
    CHECK(ooovio::InspectBlueprintAsset(bp_path.string(), info));
    CHECK_EQ(info.native_parent_script_path, std::string("/Script/Engine.GameModeBase"));
    auto it = info.component_templates.find("MeshComp");
    CHECK(it != info.component_templates.end());
    if (it != info.component_templates.end()) {
        CHECK_EQ(it->second.static_mesh_path, std::string("/Engine/BasicShapes/Sphere.Sphere"));
    }

    // Verify SurfaceColor / TopSurfaceColor tint lookup + inheritance
    auto* parent = NewObject<UMaterial>(nullptr, TEXT("ProtoParent"));
    parent->VectorParameters.Add(FName(TEXT("SurfaceColor")), FLinearColor(0.25f, 0.25f, 0.25f, 1.0f));
    auto* inst = NewObject<UMaterialInstanceConstant>(nullptr, TEXT("ProtoInst"));
    inst->ParentMaterial = parent;
    FLinearColor c1 = inst->GetEffectiveBaseColorTint();
    CHECK_NEAR(c1.R, 0.25, 1e-4);

    inst->VectorParameters.Add(FName(TEXT("TopSurfaceColor")), FLinearColor(0.12f, 0.14f, 0.16f, 1.0f));
    FLinearColor c2 = inst->GetEffectiveBaseColorTint();
    CHECK_NEAR(c2.R, 0.12, 1e-4);
    CHECK_NEAR(c2.B, 0.16, 1e-4);

    std::error_code ec;
    fs::remove_all(dir, ec);
}

OOOVIO_TEST(png_decoder_zlib_roundtrip) {
    // Build a 6x5 RGBA8 image exercising all 5 PNG scanline filters (0..4) and split IDAT chunks
    constexpr int W = 6, H = 5;
    std::vector<uint8_t> expected(W * H * 4);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y * W + x) * 4u;
            expected[i + 0] = static_cast<uint8_t>((x * 41 + y * 29 + 17) & 0xFF);
            expected[i + 1] = static_cast<uint8_t>((x * 19 + y * 53 + 71) & 0xFF);
            expected[i + 2] = static_cast<uint8_t>((x * 73 + y * 13 + 123) & 0xFF);
            expected[i + 3] = static_cast<uint8_t>((x == 0 && y == 0) ? 128 : 255);
        }
    }

    auto paeth = [](int a, int b, int c) -> uint8_t {
        int p = a + b - c;
        int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
        if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
        if (pb <= pc) return static_cast<uint8_t>(b);
        return static_cast<uint8_t>(c);
    };

    const size_t row_bytes = W * 4;
    std::vector<uint8_t> raw;
    raw.reserve((row_bytes + 1) * H);
    for (int y = 0; y < H; ++y) {
        uint8_t ftype = static_cast<uint8_t>(y % 5);
        raw.push_back(ftype);
        const uint8_t* cur = expected.data() + static_cast<size_t>(y) * row_bytes;
        const uint8_t* prev = (y > 0) ? (expected.data() + static_cast<size_t>(y - 1) * row_bytes) : nullptr;
        for (size_t x = 0; x < row_bytes; ++x) {
            int a = (x >= 4) ? cur[x - 4] : 0;
            int b = prev ? prev[x] : 0;
            int c = (prev && x >= 4) ? prev[x - 4] : 0;
            uint8_t v = cur[x];
            if (ftype == 1) v = static_cast<uint8_t>(v - a);
            else if (ftype == 2) v = static_cast<uint8_t>(v - b);
            else if (ftype == 3) v = static_cast<uint8_t>(v - ((a + b) >> 1));
            else if (ftype == 4) v = static_cast<uint8_t>(v - paeth(a, b, c));
            raw.push_back(v);
        }
    }

    uLongf zlen = compressBound(static_cast<uLong>(raw.size()));
    std::vector<uint8_t> zbuf(zlen);
    CHECK_EQ(compress(zbuf.data(), &zlen, raw.data(), static_cast<uLong>(raw.size())), Z_OK);
    zbuf.resize(zlen);

    auto appendBE32 = [](std::vector<uint8_t>& out, uint32_t v) {
        out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        out.push_back(static_cast<uint8_t>(v & 0xFF));
    };
    auto appendChunk = [&](std::vector<uint8_t>& out, const char type[4], const uint8_t* p, size_t len) {
        appendBE32(out, static_cast<uint32_t>(len));
        out.insert(out.end(), type, type + 4);
        if (len > 0) out.insert(out.end(), p, p + len);
        appendBE32(out, 0u);
    };

    std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    std::vector<uint8_t> ihdr;
    appendBE32(ihdr, W);
    appendBE32(ihdr, H);
    ihdr.insert(ihdr.end(), {8u, 6u, 0u, 0u, 0u});
    appendChunk(png, "IHDR", ihdr.data(), ihdr.size());
    size_t split = zbuf.size() / 2u;
    appendChunk(png, "IDAT", zbuf.data(), split);
    appendChunk(png, "IDAT", zbuf.data() + split, zbuf.size() - split);
    appendChunk(png, "IEND", nullptr, 0);

    int dw = 0, dh = 0;
    std::vector<uint8_t> decoded;
    CHECK(ooovio::DecodePngToRGBA8(png.data(), png.size(), dw, dh, decoded));
    CHECK_EQ(dw, W);
    CHECK_EQ(dh, H);
    CHECK_EQ(decoded.size(), expected.size());
    CHECK(decoded == expected);

    // Also verify UE4 chunked-zlib bulk-data Texture2D decoding via LoadUAssetFile
    fs::path dir = fs::temp_directory_path() / ("ooovio_png_uasset_" + ooovio::Uuid7::New().ToString());
    fs::create_directories(dir);
    uLongf csz = compressBound(static_cast<uLong>(png.size()));
    std::vector<uint8_t> cpng(csz);
    CHECK_EQ(compress(cpng.data(), &csz, png.data(), static_cast<uLong>(png.size())), Z_OK);
    cpng.resize(csz);

    BinWriter tex_exp;
    tex_exp.WriteFName(0); // None (classic v4 props)
    tex_exp.Write<uint8_t>(0xAAu); // unaligned prefix byte
    tex_exp.Write<uint64_t>(0x9E2A83C1ULL);
    tex_exp.Write<uint64_t>(131072ULL);
    tex_exp.Write<uint64_t>(static_cast<uint64_t>(cpng.size()));
    tex_exp.Write<uint64_t>(static_cast<uint64_t>(png.size()));
    tex_exp.Write<uint64_t>(static_cast<uint64_t>(cpng.size()));
    tex_exp.Write<uint64_t>(static_cast<uint64_t>(png.size()));
    tex_exp.buf.insert(tex_exp.buf.end(), cpng.begin(), cpng.end());

    const std::vector<std::string> names = {"None", "Package", "/Script/Engine", "Class", "Texture2D", "TestPngTex"};
    const std::vector<SynthImport> imports = {{2, 1, 0, 2, 0}, {2, 3, -1, 4, 0}};
    fs::path upath = dir / "TestPngTex.uasset";
    CHECK(WriteSyntheticPackage(upath.string(), -7, 522, 0, names, imports, {{-2, 0, 0, 0, 5, tex_exp.buf}}));

    ooovio::ParsedUAsset parsed;
    CHECK(ooovio::LoadUAssetFile(upath.string(), parsed, true));
    CHECK(parsed.has_texture);
    CHECK_EQ(parsed.texture.width, W);
    CHECK_EQ(parsed.texture.height, H);
    CHECK_EQ(parsed.texture.source_format, std::string("PNG"));
    CHECK(parsed.texture.rgba8_pixels == expected);

    std::error_code ec;
    fs::remove_all(dir, ec);
}

OOOVIO_TEST(material_triplanar_grid_and_editor_only_pins) {
    // 1. WorldTriplanarGrid MSL + HLSL compilation with per-instance parameter overrides
    ooovio::UMaterialGraph grid_graph;
    grid_graph.name = "M_PrototypeGrid_Test";
    ooovio::FMaterialExprNode grid_n;
    grid_n.kind = ooovio::EMaterialExprKind::WorldTriplanarGrid;
    grid_graph.BaseColor = grid_graph.AddNode(grid_n);

    ooovio::FMaterialExprNode rough_n;
    rough_n.kind = ooovio::EMaterialExprKind::ScalarParam;
    rough_n.param_name = "Roughness";
    rough_n.scalar_value = 0.8f;
    grid_graph.Roughness = grid_graph.AddNode(rough_n);

    std::unordered_map<std::string, float> scalar_ov = {{"Grid Size", 100.0f}, {"Sub Grid Number", 5.0f}, {"Roughness", 0.65f}};
    std::unordered_map<std::string, std::array<float, 4>> vec_ov = {
        {"SurfaceColor", {0.5781f, 0.5781f, 0.5781f, 1.0f}},
        {"TopSurfaceColor", {0.0998f, 0.1802f, 0.2823f, 1.0f}}
    };

    auto msl = ooovio::CompileMaterialGraphFullPbrMsl(grid_graph, &scalar_ov, &vec_ov);
    CHECK(msl.ok);
    CHECK(msl.source.find("kDefaultMatParams") != std::string::npos);
    CHECK(msl.source.find("0.5781f") != std::string::npos);
    CHECK(msl.source.find("0.2823f") != std::string::npos);
    CHECK(msl.source.find("fwidth(") != std::string::npos);
    CHECK(msl.source.find("CustomSampleCascadeShadow") != std::string::npos);

    auto hlsl = ooovio::CompileMaterialGraph(grid_graph, ooovio::EShaderTargetLang::DirectX12HLSL);
    CHECK(hlsl.ok);
    CHECK(hlsl.source.find("frac(") != std::string::npos);
    CHECK(hlsl.source.find("lerp(") != std::string::npos);

    // 2. Channel swizzle (TextureSample.g -> Lerp.Alpha) + unconnected Multiply B constant fallback
    ooovio::UMaterialGraph coin_graph;
    coin_graph.name = "M_Coin_Test";
    ooovio::FMaterialExprNode c_gold;
    c_gold.kind = ooovio::EMaterialExprKind::Constant3;
    c_gold.vec3_value[0] = 0.8f; c_gold.vec3_value[1] = 0.3f; c_gold.vec3_value[2] = 0.0f;
    auto id_gold = coin_graph.AddNode(c_gold);

    ooovio::FMaterialExprNode c_white;
    c_white.kind = ooovio::EMaterialExprKind::Constant3;
    c_white.vec3_value[0] = 0.847f; c_white.vec3_value[1] = 0.847f; c_white.vec3_value[2] = 0.847f;
    auto id_white = coin_graph.AddNode(c_white);

    ooovio::FMaterialExprNode tex_n;
    tex_n.kind = ooovio::EMaterialExprKind::TextureSample;
    auto id_tex = coin_graph.AddNode(tex_n);

    ooovio::FMaterialExprNode lerp_n;
    lerp_n.kind = ooovio::EMaterialExprKind::Lerp;
    lerp_n.input_a = id_gold;
    lerp_n.input_b = id_white;
    lerp_n.input_c = id_tex;
    lerp_n.input_c_channel = 2; // Green channel (.y)
    auto id_lerp = coin_graph.AddNode(lerp_n);

    ooovio::FMaterialExprNode mul_n;
    mul_n.kind = ooovio::EMaterialExprKind::Multiply;
    mul_n.input_a = id_lerp;
    mul_n.scalar_value = 1.0f; // unconnected B defaults to ConstB
    coin_graph.BaseColor = coin_graph.AddNode(mul_n);

    auto coin_msl = ooovio::CompileMaterialGraphFullPbrMsl(coin_graph);
    CHECK(coin_msl.ok);
    CHECK(coin_msl.source.find(".y)") != std::string::npos);
    CHECK(coin_msl.source.find("* float3(1.0f, 1.0f, 1.0f)") != std::string::npos);
}

OOOVIO_TEST(anim_sequence_control_rig_channel_extraction) {
    fs::path dir = fs::temp_directory_path() / ("ooovio_cr_anim_" + ooovio::Uuid7::New().ToString());
    fs::create_directories(dir);

    const std::vector<std::string> names = {
        "None", "Package", "/Script/Engine", "Class",
        "AnimSequence", "MovieSceneControlRigParameterSection",
        "FloatProperty", "ArrayProperty", "StructProperty", "NameProperty",
        "SequenceLength", "TransformParameterNamesAndCurves", "TransformParameterNameAndCurves",
        "ParameterName", "Translation", "Rotation", "Scale", "MovieSceneFloatChannel",
        "IdleTest", "CRSection", "pelvis_CONTROL"
    };
    const std::vector<SynthImport> imports = {
        {2, 1, 0, 2, 0},   // -1: /Script/Engine
        {2, 3, -1, 4, 0},  // -2: AnimSequence
        {2, 3, -1, 5, 0},  // -3: MovieSceneControlRigParameterSection
    };

    auto makeFloatChannel = [](const std::vector<float>& vals, float def_val) {
        BinWriter w;
        w.Write<uint8_t>(0u);
        w.Write<uint8_t>(0u);
        w.Write<int32_t>(4);
        w.Write<int32_t>(static_cast<int32_t>(vals.size()));
        for (size_t i = 0; i < vals.size(); ++i) w.Write<int32_t>(static_cast<int32_t>(i * 1000));
        w.Write<int32_t>(28);
        w.Write<int32_t>(static_cast<int32_t>(vals.size()));
        for (float v : vals) {
            w.Write<float>(v);
            w.WriteZeros(24);
        }
        w.Write<float>(def_val);
        return w.buf;
    };

    auto appendArrayIdxProp = [](BinWriter& pw, int32_t name_idx, int32_t type_idx, int32_t inner_idx,
                                 int32_t arr_idx, const std::vector<uint8_t>& val) {
        pw.WriteFName(name_idx);
        pw.WriteFName(type_idx);
        pw.Write<int32_t>(1);
        pw.WriteFName(inner_idx);
        pw.Write<int32_t>(0);
        pw.Write<int32_t>(static_cast<int32_t>(val.size()));
        pw.Write<uint8_t>(arr_idx > 0 ? 0x01u : 0x00u);
        if (arr_idx > 0) pw.Write<int32_t>(arr_idx);
        pw.buf.insert(pw.buf.end(), val.begin(), val.end());
    };

    // Export 1: AnimSequence (SequenceLength = 4.0f)
    BinWriter e1;
    e1.Write<uint8_t>(0u);
    float seq_len = 4.0f;
    AppendModernProp(e1, 10, 6, {}, &seq_len, 4);
    e1.WriteFName(0);

    // Export 2: MovieSceneControlRigParameterSection with 1 bone track ("pelvis_CONTROL")
    BinWriter elem;
    int32_t pname_fn[2] = {20, 0}; // "pelvis_CONTROL"
    AppendModernProp(elem, 13, 9, {}, pname_fn, 8);
    appendArrayIdxProp(elem, 14, 8, 17, 0, makeFloatChannel({1.f, 4.f}, 0.f));
    appendArrayIdxProp(elem, 14, 8, 17, 1, makeFloatChannel({2.f, 5.f}, 0.f));
    appendArrayIdxProp(elem, 14, 8, 17, 2, makeFloatChannel({3.f, 6.f}, 0.f));
    appendArrayIdxProp(elem, 15, 8, 17, 0, makeFloatChannel({0.f, 10.f}, 0.f)); // rx (Roll)
    appendArrayIdxProp(elem, 15, 8, 17, 1, makeFloatChannel({0.f, 20.f}, 0.f)); // ry (Pitch)
    appendArrayIdxProp(elem, 15, 8, 17, 2, makeFloatChannel({0.f, 30.f}, 0.f)); // rz (Yaw)
    appendArrayIdxProp(elem, 16, 8, 17, 0, makeFloatChannel({}, 1.f));
    appendArrayIdxProp(elem, 16, 8, 17, 1, makeFloatChannel({}, 1.f));
    appendArrayIdxProp(elem, 16, 8, 17, 2, makeFloatChannel({}, 1.f));
    elem.WriteFName(0);

    BinWriter arr_payload;
    arr_payload.Write<int32_t>(1);
    arr_payload.buf.insert(arr_payload.buf.end(), elem.buf.begin(), elem.buf.end());

    BinWriter e2;
    e2.Write<uint8_t>(0u);
    AppendModernProp(e2, 11, 7, {8}, arr_payload.buf.data(), static_cast<int32_t>(arr_payload.buf.size()));
    e2.WriteFName(0);

    fs::path anim_path = dir / "IdleTest.uasset";
    CHECK(WriteSyntheticPackage(anim_path.string(), -9, 522, 1013, names, imports, {
        {-2, 0, 0, 0, 18, e1.buf},
        {-3, 0, 0, 0, 19, e2.buf},
    }));

    UAnimSequence* anim = nullptr;
    std::string err;
    CHECK(ooovio::ExtractUAssetAnimSequence(anim_path.string(), anim, &err));
    CHECK(anim != nullptr);
    if (anim) {
        CHECK_NEAR(anim->SequenceLength, 4.0, 1e-4);
        CHECK_EQ(anim->BoneTracks.Num(), 1);
        if (anim->BoneTracks.Num() == 1) {
            const auto& tr = anim->BoneTracks[0];
            CHECK_EQ(tr.BoneName.ToString().Std(), std::string("pelvis"));
            CHECK_EQ(tr.PosKeys.Num(), 2);
            CHECK_NEAR(tr.PosKeys[0].X, 1.0, 1e-4);
            CHECK_NEAR(tr.PosKeys[1].Z, 6.0, 1e-4);
            FQuat expected_q = FRotator(20.0, 30.0, 10.0).Quaternion().GetNormalized();
            double dot_q = std::fabs(tr.RotKeys[1].X * expected_q.X + tr.RotKeys[1].Y * expected_q.Y +
                                     tr.RotKeys[1].Z * expected_q.Z + tr.RotKeys[1].W * expected_q.W);
            CHECK_NEAR(dot_q, 1.0, 1e-4);
        }
    }

    std::error_code ec;
    fs::remove_all(dir, ec);
}

OOOVIO_TEST(nested_parallel_for_deadlock_free) {
    std::atomic<int64_t> total_iters{0};
    std::atomic<int64_t> weighted_sum{0};
    constexpr size_t kOuter = 64;
    constexpr size_t kInner = 32;
    ooovio::JobSystem::Get().ParallelFor(kOuter, 1, [&](size_t b0, size_t e0) {
        for (size_t i = b0; i < e0; ++i) {
            ooovio::JobSystem::Get().ParallelFor(kInner, 1, [&](size_t b1, size_t e1) {
                for (size_t j = b1; j < e1; ++j) {
                    total_iters.fetch_add(1, std::memory_order_relaxed);
                    weighted_sum.fetch_add(static_cast<int64_t>(i * kInner + j), std::memory_order_relaxed);
                }
            });
        }
    });
    const int64_t expected_iters = static_cast<int64_t>(kOuter * kInner);
    const int64_t expected_sum = (expected_iters * (expected_iters - 1)) / 2;
    CHECK_EQ(total_iters.load(), expected_iters);
    CHECK_EQ(weighted_sum.load(), expected_sum);
}

OOOVIO_TEST(agame_mode_and_blueprint_only_bootstrap_fallback) {
    UClass* gm_cls = AGameMode::StaticClass();
    CHECK(gm_cls != nullptr);
    CHECK(gm_cls->IsChildOf(AGameModeBase::StaticClass()));

    fs::path dir = fs::temp_directory_path() / ("ooovio_bponly_" + ooovio::Uuid7::New().ToString());
    fs::create_directories(dir / "Config");
    fs::create_directories(dir / "Content");
    fs::path uproj = dir / "BpOnlySample.uproject";
    {
        std::ofstream f(uproj);
        f << "{\n  \"FileVersion\": 3,\n  \"EngineAssociation\": \"5.3\"\n}\n";
    }
    {
        std::ofstream f(dir / "Config" / "DefaultEngine.ini");
        f << "[/Script/EngineSettings.GameMapsSettings]\n"
          << "GlobalDefaultGameMode=/Game/Blueprints/BP_MissingGameMode.BP_MissingGameMode_C\n";
    }

    ooovio::ProjectBootstrapResult boot;
    CHECK(ooovio::BootstrapProjectWorld(uproj.string(), "", {}, 640, 360, boot));
    CHECK(boot.ok);
    CHECK(boot.world != nullptr);
    CHECK(boot.game_mode != nullptr);

    std::error_code ec;
    fs::remove_all(dir, ec);
}

OOOVIO_TEST(ue53_tscf_png_stored_deflate_and_rm_classification) {
    // Build a valid stored-deflate (zlib level 0) 4x2 RGBA PNG mirroring UE 5.3 TSCF_PNG payloads
    constexpr uint32_t kW = 4, kH = 2;
    std::vector<uint8_t> raw_scanlines;
    for (uint32_t y = 0; y < kH; ++y) {
        raw_scanlines.push_back(0u); // filter None
        for (uint32_t x = 0; x < kW; ++x) {
            // Store BGRA channels inside PNG (like UE 5.3 TSF_BGRA8 + TSCF_PNG)
            uint8_t b = static_cast<uint8_t>(20 + x * 10);
            uint8_t g = static_cast<uint8_t>(110 + y * 30);
            uint8_t r = static_cast<uint8_t>(210 + x * 5);
            raw_scanlines.push_back(b);
            raw_scanlines.push_back(g);
            raw_scanlines.push_back(r);
            raw_scanlines.push_back(255u);
        }
    }
    uLongf zlen = compressBound(static_cast<uLong>(raw_scanlines.size()));
    std::vector<uint8_t> zbuf(zlen);
    CHECK_EQ(compress2(zbuf.data(), &zlen, raw_scanlines.data(),
                       static_cast<uLong>(raw_scanlines.size()), Z_NO_COMPRESSION), Z_OK);
    zbuf.resize(zlen);

    auto appendChunk = [](std::vector<uint8_t>& out, const char tag[4], const std::vector<uint8_t>& payload) {
        auto pushBE32 = [&](uint32_t v) {
            out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
            out.push_back(static_cast<uint8_t>(v & 0xFF));
        };
        pushBE32(static_cast<uint32_t>(payload.size()));
        size_t crc_start = out.size();
        out.insert(out.end(), tag, tag + 4);
        out.insert(out.end(), payload.begin(), payload.end());
        uLong crc = crc32(0L, out.data() + crc_start, static_cast<uInt>(4 + payload.size()));
        pushBE32(static_cast<uint32_t>(crc));
    };

    std::vector<uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    std::vector<uint8_t> ihdr = {
        0, 0, 0, static_cast<uint8_t>(kW),
        0, 0, 0, static_cast<uint8_t>(kH),
        8, 6, 0, 0, 0
    };
    appendChunk(png, "IHDR", ihdr);
    appendChunk(png, "IDAT", zbuf);
    appendChunk(png, "IEND", {});

    int dw = 0, dh = 0;
    std::vector<uint8_t> decoded;
    CHECK(ooovio::DecodePngToRGBA8(png.data(), png.size(), dw, dh, decoded));
    CHECK_EQ(dw, static_cast<int>(kW));
    CHECK_EQ(dh, static_cast<int>(kH));
    CHECK_EQ(decoded.size(), static_cast<size_t>(kW * kH * 4));
    CHECK_EQ(decoded[0], static_cast<uint8_t>(20));
    CHECK_EQ(decoded[1], static_cast<uint8_t>(110));
    CHECK_EQ(decoded[2], static_cast<uint8_t>(210));
    CHECK_EQ(decoded[3], static_cast<uint8_t>(255));
}

OOOVIO_TEST(cropout_ue53_real_project_validation) {
    const fs::path proj_root = ooovio_test::CropoutRoot();
    const fs::path uproj = proj_root / "CropoutSampleProject.uproject";
    if (!fs::exists(uproj)) OOOVIO_SKIP_TEST("optional sample project not present");

    // 1. UE 5.3 inline 136-byte FSoftSkinVertex SkeletalMeshes
    {
        ooovio::ParsedUAsset sk_vil;
        CHECK(ooovio::LoadUAssetFile((proj_root / "Content/Characters/Meshes/SKM_Villager.uasset").string(), sk_vil, true));
        CHECK(sk_vil.has_skeletal_mesh);
        CHECK_EQ(sk_vil.mesh.positions.size(), static_cast<size_t>(7977));
        CHECK_EQ(sk_vil.mesh.triangle_count, 14140u);
        CHECK_EQ(sk_vil.bones.size(), static_cast<size_t>(35));
        CHECK_EQ(sk_vil.mesh.skin_weights.size(), static_cast<size_t>(7977));

        ooovio::ParsedUAsset sk_hat;
        CHECK(ooovio::LoadUAssetFile((proj_root / "Content/Characters/Meshes/Hats/SKM_Gatherer.uasset").string(), sk_hat, true));
        CHECK(sk_hat.has_skeletal_mesh);
        CHECK_EQ(sk_hat.mesh.positions.size(), static_cast<size_t>(5498));
        CHECK_EQ(sk_hat.mesh.triangle_count, 10176u);
        CHECK_EQ(sk_hat.bones.size(), static_cast<size_t>(10));
        CHECK_EQ(sk_hat.mesh.skin_weights.size(), static_cast<size_t>(5498));
    }

    // 2. UE 5.3 TSCF_PNG + TSF_BGRA8 Texture2D decoding
    {
        ooovio::ParsedUAsset tex;
        CHECK(ooovio::LoadUAssetFile((proj_root / "Content/Environment/Materials/Textures/House_01_A.uasset").string(), tex, true));
        CHECK(tex.has_texture);
        CHECK_EQ(tex.texture.width, 4096);
        CHECK_EQ(tex.texture.height, 4096);
        CHECK_EQ(tex.texture.rgba8_pixels.size(), static_cast<size_t>(4096u * 4096u * 4u));
        CHECK(!(tex.texture.rgba8_pixels[0] == 0x89u && tex.texture.rgba8_pixels[1] == 'P'));
        uint8_t min_r = 255, max_r = 0, min_b = 255, max_b = 0;
        for (size_t i = 0; i < tex.texture.rgba8_pixels.size(); i += 4096) {
            min_r = std::min(min_r, tex.texture.rgba8_pixels[i + 0]);
            max_r = std::max(max_r, tex.texture.rgba8_pixels[i + 0]);
            min_b = std::min(min_b, tex.texture.rgba8_pixels[i + 2]);
            max_b = std::max(max_b, tex.texture.rgba8_pixels[i + 2]);
        }
        CHECK(max_r > min_r + 30);
        CHECK(max_b > min_b + 30);
    }

    // 3. StaticMesh & Overview.umap full bootstrap + focused auto-camera framing
    {
        ooovio::ParsedUAsset sm;
        CHECK(ooovio::LoadUAssetFile((proj_root / "Content/Environment/Meshes/Building/SM_House_01.uasset").string(), sm, true));
        CHECK(sm.has_static_mesh);
        CHECK_EQ(sm.mesh.triangle_count, 18805u);

        ooovio::ProjectBootstrapResult boot;
        CHECK(ooovio::BootstrapProjectWorld(
            uproj.string(),
            (proj_root / "Content/PackIgnore/Overview.umap").string(),
            {}, 1280, 720, boot));
        CHECK(boot.ok);
        CHECK(boot.map_result.actors_spawned >= 50);
        CHECK(boot.main_camera != nullptr);
        if (boot.main_camera) {
            const FVector cam_loc = boot.main_camera->GetActorLocation();
            CHECK(cam_loc.Size() < 15000.0);
        }
    }
}
