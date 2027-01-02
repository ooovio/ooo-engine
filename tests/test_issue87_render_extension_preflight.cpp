#include "test_framework.h"
#include "ooo/builder.h"
#include "ooo/engine_host.h"
#include "ooo/engine_paths.h"
#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/telemetry.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

bool WriteText87(const fs::path& p, const std::string& content) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    return static_cast<bool>(f);
}

struct McpCallOut87 {
    bool has_envelope = false;
    bool is_error = false;
    std::string text;
    TSharedPtr<FJsonObject> json;
};

McpCallOut87 CallMcp87(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
    McpCallOut87 out;
    std::ostringstream req;
    req << R"({"jsonrpc":"2.0","id":)" << id
        << R"(,"method":"tools/call","params":{"name":")" << name
        << R"(","arguments":)" << args_json << "}}";
    const std::string reply = srv.HandleJsonRpcMessage(req.str());
    TSharedPtr<FJsonObject> env;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(reply)), env) || !env.IsValid()) {
        return out;
    }
    const TSharedPtr<FJsonObject>* res_obj = nullptr;
    if (!env->TryGetObjectField(TEXT("result"), res_obj) || !res_obj || !res_obj->IsValid()) {
        return out;
    }
    out.has_envelope = true;
    bool is_err = false;
    if ((*res_obj)->TryGetBoolField(TEXT("isError"), is_err)) {
        out.is_error = is_err;
    }
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if ((*res_obj)->TryGetArrayField(TEXT("content"), content) && content && !content->IsEmpty()) {
        FString txt;
        if ((*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) {
            out.text = txt.Std();
            FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), out.json);
        }
    }
    return out;
}

std::vector<std::string> ReadStrArray87(const TSharedPtr<FJsonObject>& obj, const TCHAR* field) {
    std::vector<std::string> out;
    if (!obj.IsValid()) return out;
    const TArray<TSharedPtr<FJsonValue>>* arr = nullptr;
    if (!obj->TryGetArrayField(field, arr) || !arr) return out;
    for (int32 i = 0; i < arr->Num(); ++i) {
        if ((*arr)[i].IsValid() && (*arr)[i]->Type == EJson::String) {
            out.push_back((*arr)[i]->AsString().Std());
        }
    }
    return out;
}

TSharedPtr<FJsonObject> FindModuleObj87(const TSharedPtr<FJsonObject>& report_obj, const std::string& name) {
    if (!report_obj.IsValid()) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* mods = nullptr;
    if (!report_obj->TryGetArrayField(TEXT("modules"), mods) || !mods) return nullptr;
    for (int32 i = 0; i < mods->Num(); ++i) {
        if (!(*mods)[i].IsValid() || (*mods)[i]->Type != EJson::Object) continue;
        auto mo = (*mods)[i]->AsObject();
        if (mo->GetStringField(TEXT("name")).Std() == name) return mo;
    }
    return nullptr;
}

bool ContainsStr87(const std::vector<std::string>& v, const std::string& needle) {
    for (const auto& s : v) {
        if (s == needle) return true;
    }
    return false;
}

GpuMat4 MakeTranslationMat87(float tx, float ty, float tz) {
    GpuMat4 m{};
    m.m[0] = 1.f; m.m[5] = 1.f; m.m[10] = 1.f; m.m[15] = 1.f;
    m.m[12] = tx; m.m[13] = ty; m.m[14] = tz;
    return m;
}

UStaticMesh* MakeSolidBoxMesh87(UWorld* world, float half_x, float half_y, float half_z, FColor col) {
    UStaticMesh* sm = NewObject<UStaticMesh>(world, TEXT("Issue87RefBox"));
    FStaticMeshRenderData* rd = sm->GetRenderData();
    rd->LODResources.SetNum(1);
    auto& lod = rd->LODResources[0];
    auto addQuad = [&](FVector3f a, FVector3f b, FVector3f c, FVector3f d, FVector3f n) {
        uint32 base = static_cast<uint32>(lod.Positions.Num());
        lod.Positions.Add(a); lod.Positions.Add(b); lod.Positions.Add(c); lod.Positions.Add(d);
        lod.Normals.Add(n); lod.Normals.Add(n); lod.Normals.Add(n); lod.Normals.Add(n);
        lod.UVs.Add(FVector2f(0.f, 0.f)); lod.UVs.Add(FVector2f(1.f, 0.f));
        lod.UVs.Add(FVector2f(1.f, 1.f)); lod.UVs.Add(FVector2f(0.f, 1.f));
        lod.Indices.Add(base + 0); lod.Indices.Add(base + 1); lod.Indices.Add(base + 2);
        lod.Indices.Add(base + 0); lod.Indices.Add(base + 2); lod.Indices.Add(base + 3);
    };
    addQuad({-half_x, -half_y,  half_z}, { half_x, -half_y,  half_z}, { half_x,  half_y,  half_z}, {-half_x,  half_y,  half_z}, { 0,  0,  1});
    addQuad({-half_x,  half_y, -half_z}, { half_x,  half_y, -half_z}, { half_x, -half_y, -half_z}, {-half_x, -half_y, -half_z}, { 0,  0, -1});
    addQuad({ half_x, -half_y, -half_z}, { half_x,  half_y, -half_z}, { half_x,  half_y,  half_z}, { half_x, -half_y,  half_z}, { 1,  0,  0});
    addQuad({-half_x,  half_y, -half_z}, {-half_x, -half_y, -half_z}, {-half_x, -half_y,  half_z}, {-half_x,  half_y,  half_z}, {-1,  0,  0});
    addQuad({-half_x,  half_y, -half_z}, {-half_x,  half_y,  half_z}, { half_x,  half_y,  half_z}, { half_x,  half_y, -half_z}, { 0,  1,  0});
    addQuad({ half_x, -half_y, -half_z}, { half_x, -half_y,  half_z}, {-half_x, -half_y,  half_z}, {-half_x, -half_y, -half_z}, { 0, -1,  0});
    rd->Bounds = FBox(FVector(-half_x, -half_y, -half_z), FVector(half_x, half_y, half_z));
    lod.VertexBuffers.ColorVertexBuffer.InitFromSingleColor(col, static_cast<uint32>(lod.Positions.Num()));
    lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
    lod.CachedIndexCount = static_cast<uint32>(lod.Indices.Num());
    return sm;
}

class FProbeViewExtension87 : public IVioViewExtension {
public:
    int pre_calls = 0;
    int post_calls = 0;
    bool matrices_valid = false;
    bool depth_read_ok = false;
    FVioViewHookContext last_ctx{};
    FVioSceneDepthSnapshot last_depth{};

    bool submit_custom_mesh = false;
    Uuid7 custom_asset_id = Uuid7::New();
    Uuid7 custom_instance_id = Uuid7::New();
    float bone1_shift_y_cm = -95.0f;
    float mesh_x_cm = 200.0f;
    float mesh_z_cm = 100.0f;

    void OnPreRenderView(const FVioViewHookContext& ctx) override {
        ++pre_calls;
        if (!submit_custom_mesh || !ctx.renderer) return;

        // Build a 2-triangle facing quad in the Y-Z plane (facing -X toward camera at origin),
        // weighted 100% to bone 1 so bone 1 translation visibly moves the rendered geometry.
        FVioCustomSkinnedGeometryInput inp{};
        inp.asset_id = custom_asset_id;
        inp.instance_id = custom_instance_id;
        inp.geometry_revision = 1u;
        inp.world_transform = FTransform(FVector(mesh_x_cm, 0.0, mesh_z_cm));
        inp.base_color = FLinearColor(1.0f, 0.06f, 0.06f, 1.0f);
        inp.roughness = 0.35f;
        inp.metallic = 0.0f;
        inp.use_vertex_color = true;
        inp.cast_shadow = false;
        inp.reset_motion_history = true;

        const float hy = 38.0f;
        const float hz = 38.0f;
        const float coords[4][3] = {
            {0.0f, -hy, -hz},
            {0.0f,  hy, -hz},
            {0.0f,  hy,  hz},
            {0.0f, -hy,  hz}
        };
        const float uvs[4][2] = {{0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f}};
        inp.vertices.resize(4u);
        for (size_t i = 0; i < 4u; ++i) {
            auto& v = inp.vertices[i];
            v.pos[0] = coords[i][0];
            v.pos[1] = coords[i][1];
            v.pos[2] = coords[i][2];
            v.source_vertex_id = static_cast<uint32_t>(i);
            v.normal[0] = -32767; v.normal[1] = 0; v.normal[2] = 0; v.normal[3] = 0;
            v.u = uvs[i][0]; v.v = uvs[i][1];
            v.color[0] = 255; v.color[1] = 255; v.color[2] = 255; v.color[3] = 255;
            v.pad = 0u;
            for (int k = 0; k < 8; ++k) { v.bone_indices[k] = 0u; v.bone_weights[k] = 0u; }
            v.bone_indices[0] = 1u;
            v.bone_weights[0] = 255u;
        }
        // Both windings (front + back) guarantee visibility regardless of culling state
        inp.indices = {0u, 1u, 2u, 0u, 2u, 3u, 0u, 2u, 1u, 0u, 3u, 2u};

        inp.bone_matrices.push_back(MakeTranslationMat87(0.f, 0.f, 0.f));
        inp.bone_matrices.push_back(MakeTranslationMat87(0.f, bone1_shift_y_cm, 0.f));
        inp.prev_bone_matrices = inp.bone_matrices;

        ctx.renderer->SubmitCustomSkinnedGeometry(std::move(inp));
    }

    void OnPostRenderView(const FVioViewHookContext& ctx) override {
        ++post_calls;
        last_ctx = ctx;
        bool all_finite = (ctx.viewport_width > 0 && ctx.viewport_height > 0 && ctx.near_clip_cm > 0.f && ctx.far_clip_cm > ctx.near_clip_cm);
        float vp_norm = 0.0f;
        for (int i = 0; i < 16; ++i) {
            if (!std::isfinite(ctx.view_matrix.m[i]) ||
                !std::isfinite(ctx.projection_matrix.m[i]) ||
                !std::isfinite(ctx.view_projection_matrix.m[i]) ||
                !std::isfinite(ctx.inv_view_projection_matrix.m[i])) {
                all_finite = false;
            }
            vp_norm += std::fabs(ctx.view_projection_matrix.m[i]);
        }
        matrices_valid = all_finite && (vp_norm > 0.1f);
        depth_read_ok = ctx.ReadSceneDepthBuffer(last_depth);
    }
};

} // namespace

// ============================================================================
// 1. Issue #87 Single-Header Probes + No Empty Stub Headers + Control Build
// ============================================================================
OOO_TEST(Issue87_SingleHeaderProbesAndNoStubHeaders) {
    // Acceptance rule: NEVER add empty stub headers for SceneViewExtension.h or LocalVertexFactory.h
    const fs::path eng_root = ResolveEngineRootPath();
    std::error_code ec;
    CHECK(!fs::exists(eng_root / "include" / "SceneViewExtension.h", ec));
    CHECK(!fs::exists(eng_root / "include" / "ue" / "SceneViewExtension.h", ec));
    CHECK(!fs::exists(eng_root / "include" / "LocalVertexFactory.h", ec));
    CHECK(!fs::exists(eng_root / "include" / "ue" / "LocalVertexFactory.h", ec));

    const fs::path tmp_root = fs::temp_directory_path() / ("ooo_issue87_probes_" + Uuid7::New().ToString());
    const std::string canary_uproj =
        R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[{"Name":"Canary","Type":"Runtime","LoadingPhase":"Default"}]})";

    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 120;
    cfg.require_initialize = false;
    CHECK(srv.Initialize(cfg));
    const std::string initial_world_id = srv.World()->ObjectId.ToString();

    // Probe 1: SceneViewExtension.h
    {
        const fs::path dir = tmp_root / "ProbeSceneViewExt";
        const fs::path uproj = dir / "Canary.uproject";
        CHECK(WriteText87(uproj, canary_uproj));
        CHECK(WriteText87(dir / "Source" / "Canary" / "Canary.cpp", "#include \"SceneViewExtension.h\"\n"));

        auto pf = CallMcp87(srv, 1, "project_preflight",
            R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"("})");
        CHECK(pf.has_envelope && !pf.is_error && pf.json.IsValid());
        CHECK(pf.json->GetBoolField(TEXT("ok")));
        CHECK(!pf.json->GetBoolField(TEXT("compiled")));
        CHECK(!pf.json->GetBoolField(TEXT("project_complete")));
        CHECK(ContainsStr87(ReadStrArray87(pf.json, TEXT("blocked_modules")), "Canary"));
        CHECK(ReadStrArray87(pf.json, TEXT("buildable_dependency_closure")).empty());
        CHECK(ContainsStr87(ReadStrArray87(pf.json, TEXT("missing_capabilities")), "scene_view_extension"));

        auto mod = FindModuleObj87(pf.json, "Canary");
        CHECK(mod.IsValid());
        CHECK_EQ(mod->GetStringField(TEXT("status")).Std(), std::string("blocked_direct"));
        CHECK(!mod->GetBoolField(TEXT("compatible")));
        const TArray<TSharedPtr<FJsonValue>>* uhs = nullptr;
        CHECK(mod->TryGetArrayField(TEXT("unavailable_headers"), uhs) && uhs && uhs->Num() == 1);
        if (uhs && uhs->Num() == 1) {
            auto h0 = (*uhs)[0]->AsObject();
            CHECK_EQ(h0->GetStringField(TEXT("header")).Std(), std::string("SceneViewExtension.h"));
            CHECK_EQ(h0->GetStringField(TEXT("file")).Std(), std::string("Source/Canary/Canary.cpp"));
            CHECK_EQ(static_cast<int>(h0->GetNumberField(TEXT("line"))), 1);
            CHECK_EQ(h0->GetStringField(TEXT("capability")).Std(), std::string("scene_view_extension"));
            CHECK(!h0->GetStringField(TEXT("native_alternative")).Std().empty());
        }

        // project_load(preflight_only: true) returns byte-identical preflight JSON with zero world mutation
        auto pf_load = CallMcp87(srv, 2, "project_load",
            R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"(","preflight_only":true})");
        CHECK(pf_load.has_envelope && !pf_load.is_error);
        CHECK_EQ(pf_load.text, pf.text);

        // Normal project_load MUST fail BEFORE compiler dispatch and MUST NOT replace or reset the live world
        auto ld = CallMcp87(srv, 3, "project_load",
            R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"("})");
        CHECK(ld.has_envelope && ld.is_error && ld.json.IsValid());
        CHECK(!ld.json->GetBoolField(TEXT("ok")));
        CHECK(!ld.json->GetBoolField(TEXT("compiled")));
        CHECK(!ld.json->GetBoolField(TEXT("project_complete")));
        CHECK_EQ(srv.World()->ObjectId.ToString(), initial_world_id);

        // McpServer::Initialize with a blocked project MUST return false (ZERO silent fallback to default world)
        McpServer blocked_srv;
        McpServerConfig bcfg = cfg;
        bcfg.uproject_path = uproj.string();
        CHECK(!blocked_srv.Initialize(bcfg));
        CHECK(blocked_srv.World() == nullptr);
    }

    // Probe 2: LocalVertexFactory.h
    {
        const fs::path dir = tmp_root / "ProbeLocalVF";
        const fs::path uproj = dir / "Canary.uproject";
        CHECK(WriteText87(uproj, canary_uproj));
        CHECK(WriteText87(dir / "Source" / "Canary" / "Canary.cpp", "#include \"LocalVertexFactory.h\"\n"));

        auto pf = CallMcp87(srv, 4, "project_preflight",
            R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"("})");
        CHECK(pf.has_envelope && !pf.is_error && pf.json.IsValid());
        CHECK(!pf.json->GetBoolField(TEXT("compiled")));
        CHECK(!pf.json->GetBoolField(TEXT("project_complete")));
        CHECK(ContainsStr87(ReadStrArray87(pf.json, TEXT("missing_capabilities")), "custom_vertex_factory"));
        auto mod = FindModuleObj87(pf.json, "Canary");
        CHECK(mod.IsValid());
        const TArray<TSharedPtr<FJsonValue>>* uhs = nullptr;
        CHECK(mod->TryGetArrayField(TEXT("unavailable_headers"), uhs) && uhs && uhs->Num() == 1);
        if (uhs && uhs->Num() == 1) {
            auto h0 = (*uhs)[0]->AsObject();
            CHECK_EQ(h0->GetStringField(TEXT("header")).Std(), std::string("LocalVertexFactory.h"));
            CHECK_EQ(h0->GetStringField(TEXT("capability")).Std(), std::string("custom_vertex_factory"));
        }

        auto ld = CallMcp87(srv, 5, "project_load",
            R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"("})");
        CHECK(ld.has_envelope && ld.is_error && ld.json.IsValid());
        CHECK(!ld.json->GetBoolField(TEXT("compiled")));
        CHECK(!ld.json->GetBoolField(TEXT("project_complete")));
        CHECK_EQ(srv.World()->ObjectId.ToString(), initial_world_id);
    }

    // Probe 3: Control using Modules/ModuleManager.h builds and starts cleanly
    {
        const fs::path dir = tmp_root / "ProbeControl";
        const fs::path uproj = dir / "Canary.uproject";
        CHECK(WriteText87(uproj, canary_uproj));
        CHECK(WriteText87(dir / "Source" / "Canary" / "Canary.cpp",
            "#include \"Modules/ModuleManager.h\"\n"
            "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, Canary, \"Canary\");\n"));

        auto pf = CallMcp87(srv, 6, "project_preflight",
            R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"("})");
        CHECK(pf.has_envelope && !pf.is_error && pf.json.IsValid());
        CHECK(!pf.json->GetBoolField(TEXT("compiled")));
        CHECK(pf.json->GetBoolField(TEXT("project_complete")));
        CHECK(ContainsStr87(ReadStrArray87(pf.json, TEXT("buildable_dependency_closure")), "Canary"));
        CHECK(ReadStrArray87(pf.json, TEXT("blocked_modules")).empty());

        auto ld = CallMcp87(srv, 7, "project_load",
            R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"("})");
        CHECK(ld.has_envelope && !ld.is_error && ld.json.IsValid());
        CHECK(ld.json->GetBoolField(TEXT("ok")));
        CHECK(ld.json->GetBoolField(TEXT("project_complete")));
        CHECK(!ld.json->GetBoolField(TEXT("partial_load")));
        CHECK(ContainsStr87(ReadStrArray87(ld.json, TEXT("loaded_modules")), "Canary"));
        CHECK(ReadStrArray87(ld.json, TEXT("excluded_modules")).empty());
        CHECK(ReadStrArray87(ld.json, TEXT("missing_capabilities")).empty());
    }

    srv.Shutdown();
    fs::remove_all(tmp_root, ec);
}

// ============================================================================
// 2. Multi-Module Transitive Include Chains, Cycles, Public Providers,
//    Private Header Isolation, Editor Guards, Non-Runtime Skipping & Determinism
// ============================================================================
OOO_TEST(Issue87_MultiModuleIncludeChainsCyclesGuardsAndProviders) {
    const fs::path tmp_root = fs::temp_directory_path() / ("ooo_issue87_graph_" + Uuid7::New().ToString());
    const fs::path uproj = tmp_root / "MultiGraph.uproject";
    const std::string uproj_json = R"({
        "FileVersion": 3,
        "EngineAssociation": "5.9",
        "Modules": [
            {"Name": "Mount", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "Observe", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "MountUser", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "MountPrivateLeak", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "Swim", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "EditorOnlyTools", "Type": "Editor", "LoadingPhase": "PostEngineInit"}
        ]
    })";
    CHECK(WriteText87(uproj, uproj_json));

    // Mount: valid Public/Contact.h, same-named Private/Contact.h, and Private/SecretOnly.h
    CHECK(WriteText87(tmp_root / "Source" / "Mount" / "Public" / "Contact.h",
        "#pragma once\nstruct FContactData { int Value = 7; };\n"));
    CHECK(WriteText87(tmp_root / "Source" / "Mount" / "Private" / "Contact.h",
        "#pragma once\nstruct FPrivateContactShadow { int PrivateVal = 99; };\n"));
    CHECK(WriteText87(tmp_root / "Source" / "Mount" / "Private" / "SecretOnly.h",
        "#pragma once\nstruct FSecretOnly {};\n"));
    CHECK(WriteText87(tmp_root / "Source" / "Mount" / "Private" / "Mount.cpp",
        "#include \"Contact.h\"\n#include \"Modules/ModuleManager.h\"\n"
        "IMPLEMENT_MODULE(FDefaultModuleImpl, Mount);\n"));

    // Observe: NO declared dependency on Mount.
    // Camera.cpp & Film.cpp both include ReefView.h -> Surface.h -> SceneViewExtension.h (line 3) + cycle back to ReefView.h!
    // Film.cpp alone includes LocalVertexFactory.h; Camera.cpp alone includes Contact.h without dep!
    CHECK(WriteText87(tmp_root / "Source" / "Observe" / "Observe.Build.cs",
        "public class Observe : ModuleRules {\n"
        "  public Observe(ReadOnlyTargetRules Target) : base(Target) {\n"
        "    PublicDependencyModuleNames.AddRange(new string[] { \"Core\", \"CoreUObject\", \"Engine\" });\n"
        "    // PrivateDependencyModuleNames.Add(\"Mount\"); // commented out on purpose!\n"
        "  }\n"
        "}\n"));
    CHECK(WriteText87(tmp_root / "Source" / "Observe" / "Private" / "ReefView.h",
        "#pragma once\n#include \"Surface.h\"\n"));
    CHECK(WriteText87(tmp_root / "Source" / "Observe" / "Private" / "Surface.h",
        "#pragma once\n"
        "#include \"ReefView.h\"\n"
        "#include \"SceneViewExtension.h\"\n"));
    CHECK(WriteText87(tmp_root / "Source" / "Observe" / "Private" / "Camera.cpp",
        "#include \"ReefView.h\"\n"
        "#include \"Contact.h\"\n"));
    CHECK(WriteText87(tmp_root / "Source" / "Observe" / "Private" / "Film.cpp",
        "#include \"ReefView.h\"\n"
        "#include \"LocalVertexFactory.h\"\n"));

    // MountUser: declares dependency on Mount -> resolves Public/Contact.h cleanly!
    CHECK(WriteText87(tmp_root / "Source" / "MountUser" / "MountUser.Build.cs",
        "public class MountUser : ModuleRules {\n"
        "  public MountUser(ReadOnlyTargetRules Target) : base(Target) {\n"
        "    PublicDependencyModuleNames.AddRange(new string[] { \"Core\", \"Mount\" });\n"
        "  }\n"
        "}\n"));
    CHECK(WriteText87(tmp_root / "Source" / "MountUser" / "Private" / "MountUser.cpp",
        "#include \"Contact.h\"\n#include \"Modules/ModuleManager.h\"\n"
        "IMPLEMENT_MODULE(FDefaultModuleImpl, MountUser);\n"));

    // MountPrivateLeak: declares dependency on Mount, tries to include Private/SecretOnly.h -> MUST fail!
    CHECK(WriteText87(tmp_root / "Source" / "MountPrivateLeak" / "MountPrivateLeak.Build.cs",
        "public class MountPrivateLeak : ModuleRules {\n"
        "  public MountPrivateLeak(ReadOnlyTargetRules Target) : base(Target) {\n"
        "    PrivateDependencyModuleNames.Add(\"Mount\");\n"
        "  }\n"
        "}\n"));
    CHECK(WriteText87(tmp_root / "Source" / "MountPrivateLeak" / "Private" / "Leak.cpp",
        "#include \"SecretOnly.h\"\n"));

    // Swim: CoreMinimal.h + generated header + WITH_EDITOR guarded OptionalPicture.h -> compatible with 1 guarded warning!
    CHECK(WriteText87(tmp_root / "Source" / "Swim" / "Private" / "Swim.cpp",
        "#include \"CoreMinimal.h\"\n"
        "#include \"SwimActor.generated.h\"\n"
        "#if WITH_EDITOR\n"
        "#include \"OptionalPicture.h\"\n"
        "#endif\n"
        "#include \"Modules/ModuleManager.h\"\n"
        "IMPLEMENT_MODULE(FDefaultModuleImpl, Swim);\n"));

    // EditorOnlyTools: Editor module with missing header -> skipped_non_runtime, NOT a runtime blocker!
    CHECK(WriteText87(tmp_root / "Source" / "EditorOnlyTools" / "Private" / "EdTool.cpp",
        "#include \"UnrealEdMissingEditorHeader.h\"\n"));

    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 120;
    cfg.require_initialize = false;
    CHECK(srv.Initialize(cfg));
    const std::string before_wid = srv.World()->ObjectId.ToString();
    const double before_time = srv.World()->GetTimeSeconds();

    const std::string pf_args = R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"("})";
    auto r1 = CallMcp87(srv, 1, "project_preflight", pf_args);
    auto r2 = CallMcp87(srv, 2, "project_preflight", pf_args);
    CHECK(r1.has_envelope && !r1.is_error && r1.json.IsValid());
    CHECK(r2.has_envelope && !r2.is_error && r2.json.IsValid());
    // Byte-identical deterministic output & zero side-effects on world/time
    CHECK_EQ(r1.text, r2.text);
    CHECK_EQ(srv.World()->ObjectId.ToString(), before_wid);
    CHECK_NEAR(srv.World()->GetTimeSeconds(), before_time, 1e-9);

    CHECK(r1.json->GetBoolField(TEXT("ok")));
    CHECK(!r1.json->GetBoolField(TEXT("compiled")));
    CHECK(!r1.json->GetBoolField(TEXT("project_complete")));
    CHECK_EQ(static_cast<int>(r1.json->GetNumberField(TEXT("runtime_module_count"))), 5);
    CHECK_EQ(static_cast<int>(r1.json->GetNumberField(TEXT("runtime_unit_count"))), 6);
    CHECK_EQ(static_cast<int>(r1.json->GetNumberField(TEXT("blocked_unit_count"))), 3);

    // Observe checks: cycle handled without false blocker, Surface.h line 3 + both consumers, Contact.h provider=Mount
    auto obs = FindModuleObj87(r1.json, "Observe");
    CHECK(obs.IsValid());
    CHECK_EQ(obs->GetStringField(TEXT("status")).Std(), std::string("blocked_direct"));
    CHECK_EQ(static_cast<int>(obs->GetNumberField(TEXT("translation_unit_count"))), 2);
    CHECK_EQ(static_cast<int>(obs->GetNumberField(TEXT("blocked_unit_count"))), 2);
    const TArray<TSharedPtr<FJsonValue>>* obs_uh = nullptr;
    CHECK(obs->TryGetArrayField(TEXT("unavailable_headers"), obs_uh) && obs_uh && obs_uh->Num() == 3);
    if (obs_uh && obs_uh->Num() == 3) {
        bool saw_sve = false, saw_lvf = false, saw_contact = false;
        for (int32 i = 0; i < obs_uh->Num(); ++i) {
            auto ho = (*obs_uh)[i]->AsObject();
            const std::string hdr = ho->GetStringField(TEXT("header")).Std();
            if (hdr == "SceneViewExtension.h") {
                saw_sve = true;
                CHECK_EQ(ho->GetStringField(TEXT("file")).Std(), std::string("Source/Observe/Private/Surface.h"));
                CHECK_EQ(static_cast<int>(ho->GetNumberField(TEXT("line"))), 3);
                CHECK_EQ(ho->GetStringField(TEXT("capability")).Std(), std::string("scene_view_extension"));
                auto chain = ReadStrArray87(ho, TEXT("include_chain"));
                CHECK_EQ(chain.size(), 3u);
                if (chain.size() == 3u) {
                    CHECK_EQ(chain[0], std::string("Source/Observe/Private/Camera.cpp"));
                    CHECK_EQ(chain[1], std::string("Source/Observe/Private/ReefView.h"));
                    CHECK_EQ(chain[2], std::string("Source/Observe/Private/Surface.h"));
                }
                auto units = ReadStrArray87(ho, TEXT("affected_units"));
                CHECK_EQ(units.size(), 2u);
                CHECK(ContainsStr87(units, "Source/Observe/Private/Camera.cpp"));
                CHECK(ContainsStr87(units, "Source/Observe/Private/Film.cpp"));
            } else if (hdr == "LocalVertexFactory.h") {
                saw_lvf = true;
                CHECK_EQ(ho->GetStringField(TEXT("file")).Std(), std::string("Source/Observe/Private/Film.cpp"));
                CHECK_EQ(static_cast<int>(ho->GetNumberField(TEXT("line"))), 2);
                CHECK_EQ(ho->GetStringField(TEXT("capability")).Std(), std::string("custom_vertex_factory"));
                auto units = ReadStrArray87(ho, TEXT("affected_units"));
                CHECK_EQ(units.size(), 1u);
                CHECK(ContainsStr87(units, "Source/Observe/Private/Film.cpp"));
            } else if (hdr == "Contact.h") {
                saw_contact = true;
                CHECK_EQ(ho->GetStringField(TEXT("public_header_provider")).Std(), std::string("Mount"));
                CHECK_EQ(ho->GetStringField(TEXT("capability")).Std(), std::string("missing_module_dependency"));
                auto units = ReadStrArray87(ho, TEXT("affected_units"));
                CHECK_EQ(units.size(), 1u);
                CHECK(ContainsStr87(units, "Source/Observe/Private/Camera.cpp"));
            }
        }
        CHECK(saw_sve && saw_lvf && saw_contact);
    }

    // MountUser resolved Public/Contact.h cleanly via declared dependency
    auto muser = FindModuleObj87(r1.json, "MountUser");
    CHECK(muser.IsValid());
    CHECK(muser->GetBoolField(TEXT("compatible")));
    CHECK_EQ(muser->GetStringField(TEXT("status")).Std(), std::string("compatible"));

    // MountPrivateLeak CANNOT see Mount/Private/SecretOnly.h
    auto mleak = FindModuleObj87(r1.json, "MountPrivateLeak");
    CHECK(mleak.IsValid());
    CHECK(!mleak->GetBoolField(TEXT("compatible")));
    CHECK_EQ(mleak->GetStringField(TEXT("status")).Std(), std::string("blocked_direct"));
    const TArray<TSharedPtr<FJsonValue>>* leak_uh = nullptr;
    CHECK(mleak->TryGetArrayField(TEXT("unavailable_headers"), leak_uh) && leak_uh && leak_uh->Num() == 1);
    if (leak_uh && leak_uh->Num() == 1) {
        CHECK_EQ((*leak_uh)[0]->AsObject()->GetStringField(TEXT("public_header_provider")).Std(), std::string(""));
    }

    // Swim is compatible with 1 WITH_EDITOR guarded warning and 0 hard blockers
    auto swim = FindModuleObj87(r1.json, "Swim");
    CHECK(swim.IsValid());
    CHECK(swim->GetBoolField(TEXT("compatible")));
    CHECK_EQ(swim->GetStringField(TEXT("status")).Std(), std::string("compatible"));
    const TArray<TSharedPtr<FJsonValue>>* swim_gw = nullptr;
    CHECK(swim->TryGetArrayField(TEXT("guarded_warnings"), swim_gw) && swim_gw && swim_gw->Num() == 1);
    if (swim_gw && swim_gw->Num() == 1) {
        auto gw0 = (*swim_gw)[0]->AsObject();
        CHECK_EQ(gw0->GetStringField(TEXT("header")).Std(), std::string("OptionalPicture.h"));
        CHECK(gw0->GetBoolField(TEXT("guarded")));
        CHECK_EQ(gw0->GetStringField(TEXT("guard_condition")).Std(), std::string("WITH_EDITOR"));
    }

    // EditorOnlyTools is skipped_non_runtime and excluded from blocked_modules & buildable_dependency_closure
    auto ed = FindModuleObj87(r1.json, "EditorOnlyTools");
    CHECK(ed.IsValid());
    CHECK_EQ(ed->GetStringField(TEXT("status")).Std(), std::string("skipped_non_runtime"));
    CHECK(!ed->GetBoolField(TEXT("is_runtime")));

    auto closure = ReadStrArray87(r1.json, TEXT("buildable_dependency_closure"));
    CHECK_EQ(closure.size(), 3u);
    CHECK(ContainsStr87(closure, "Mount"));
    CHECK(ContainsStr87(closure, "MountUser"));
    CHECK(ContainsStr87(closure, "Swim"));
    // Topological order: Mount MUST precede MountUser
    int pos_mount = -1, pos_user = -1;
    for (int i = 0; i < static_cast<int>(closure.size()); ++i) {
        if (closure[i] == "Mount") pos_mount = i;
        if (closure[i] == "MountUser") pos_user = i;
    }
    CHECK(pos_mount >= 0 && pos_user > pos_mount);

    auto blocked = ReadStrArray87(r1.json, TEXT("blocked_modules"));
    CHECK_EQ(blocked.size(), 2u);
    CHECK(ContainsStr87(blocked, "Observe"));
    CHECK(ContainsStr87(blocked, "MountPrivateLeak"));
    CHECK(!ContainsStr87(blocked, "EditorOnlyTools"));

    srv.Shutdown();
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
}

// ============================================================================
// 3. Multi-Module Transitive Blockers + Explicit Partial-Module Loading &
//    Completeness Reporting Across project_load / introspect_runtime / world_get_snapshot
// ============================================================================
OOO_TEST(Issue87_TwoModulePartialLoadAndCompletenessReporting) {
    const fs::path tmp_root = fs::temp_directory_path() / ("ooo_issue87_partial_" + Uuid7::New().ToString());
    const fs::path uproj = tmp_root / "HybridProject.uproject";
    CHECK(WriteText87(uproj, R"({
        "FileVersion": 3,
        "EngineAssociation": "5.9",
        "Modules": [
            {"Name": "RenderExt", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "DependentGameplay", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "GameplayMod", "Type": "Runtime", "LoadingPhase": "Default"}
        ]
    })"));
    CHECK(WriteText87(tmp_root / "Config" / "DefaultEngine.ini",
        "[/Script/EngineSettings.GameMapsSettings]\n"
        "GlobalDefaultGameMode=/Script/GameplayMod.Issue87PartialGameMode\n"));

    // Module 1: RenderExt directly blocked by BOTH SceneViewExtension.h and LocalVertexFactory.h
    CHECK(WriteText87(tmp_root / "Source" / "RenderExt" / "RenderExt.cpp",
        "#include \"SceneViewExtension.h\"\n"
        "#include \"LocalVertexFactory.h\"\n"));

    // Module 2: DependentGameplay has clean source, but depends on RenderExt in .Build.cs -> blocked_transitive!
    CHECK(WriteText87(tmp_root / "Source" / "DependentGameplay" / "DependentGameplay.Build.cs",
        "public class DependentGameplay : ModuleRules {\n"
        "  public DependentGameplay(ReadOnlyTargetRules Target) : base(Target) {\n"
        "    PrivateDependencyModuleNames.AddRange(new string[] { \"Core\", \"RenderExt\" });\n"
        "  }\n"
        "}\n"));
    CHECK(WriteText87(tmp_root / "Source" / "DependentGameplay" / "DependentGameplay.cpp",
        "#include \"Modules/ModuleManager.h\"\n"
        "IMPLEMENT_MODULE(FDefaultModuleImpl, DependentGameplay);\n"));

    // Module 3: Independent GameplayMod with real GameMode + ticking Actor to verify live partial execution!
    CHECK(WriteText87(tmp_root / "Source" / "GameplayMod" / "GameplayMod.Build.cs",
        "public class GameplayMod : ModuleRules {\n"
        "  public GameplayMod(ReadOnlyTargetRules Target) : base(Target) {\n"
        "    PublicDependencyModuleNames.AddRange(new string[] { \"Core\", \"CoreUObject\", \"Engine\" });\n"
        "  }\n"
        "}\n"));
    CHECK(WriteText87(tmp_root / "Source" / "GameplayMod" / "GameplayMod.h",
        "#pragma once\n"
        "#include \"CoreMinimal.h\"\n"
        "#include \"Engine/World.h\"\n"
        "#include \"GameFramework/GameModeBase.h\"\n"
        "#include \"GameplayMod.generated.h\"\n"
        "UCLASS()\n"
        "class AIssue87PartialGameMode : public AGameModeBase {\n"
        "    GENERATED_BODY()\n"
        "public:\n"
        "    virtual void StartPlay() override {\n"
        "        Super::StartPlay();\n"
        "        if (GetWorld()) {\n"
        "            AActor* marker = GetWorld()->SpawnActor<AActor>(FTransform(FVector(123.0, 45.0, 67.0)));\n"
        "            if (marker) marker->NamePrivate = FName(\"Issue87GameplayMarker\");\n"
        "        }\n"
        "    }\n"
        "};\n"));
    CHECK(WriteText87(tmp_root / "Source" / "GameplayMod" / "GameplayMod.cpp",
        "#include \"GameplayMod.h\"\n"
        "#include \"Modules/ModuleManager.h\"\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, GameplayMod, \"GameplayMod\");\n"));

    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 120;
    cfg.require_initialize = false;
    CHECK(srv.Initialize(cfg));
    const std::string initial_world_id = srv.World()->ObjectId.ToString();

    // 1. Preflight reports BOTH blockers in RenderExt, transitive blocker in DependentGameplay, and buildable GameplayMod
    auto pf = CallMcp87(srv, 1, "project_preflight",
        R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"("})");
    CHECK(pf.has_envelope && !pf.is_error && pf.json.IsValid());
    CHECK(!pf.json->GetBoolField(TEXT("compiled")));
    CHECK(!pf.json->GetBoolField(TEXT("project_complete")));

    auto m_re = FindModuleObj87(pf.json, "RenderExt");
    auto m_dg = FindModuleObj87(pf.json, "DependentGameplay");
    auto m_gm = FindModuleObj87(pf.json, "GameplayMod");
    CHECK(m_re.IsValid() && m_dg.IsValid() && m_gm.IsValid());
    CHECK_EQ(m_re->GetStringField(TEXT("status")).Std(), std::string("blocked_direct"));
    CHECK_EQ(m_dg->GetStringField(TEXT("status")).Std(), std::string("blocked_transitive"));
    CHECK(ContainsStr87(ReadStrArray87(m_dg, TEXT("transitive_blockers")), "RenderExt"));
    CHECK_EQ(m_gm->GetStringField(TEXT("status")).Std(), std::string("compatible"));
    auto closure = ReadStrArray87(pf.json, TEXT("buildable_dependency_closure"));
    CHECK_EQ(closure.size(), 1u);
    CHECK_EQ(closure[0], std::string("GameplayMod"));
    auto caps = ReadStrArray87(pf.json, TEXT("missing_capabilities"));
    CHECK(ContainsStr87(caps, "scene_view_extension"));
    CHECK(ContainsStr87(caps, "custom_vertex_factory"));

    // 2. Default project_load fails cleanly BEFORE compile, with ZERO silent fallback
    auto def_ld = CallMcp87(srv, 2, "project_load",
        R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"("})");
    CHECK(def_ld.has_envelope && def_ld.is_error && def_ld.json.IsValid());
    CHECK(!def_ld.json->GetBoolField(TEXT("compiled")));
    CHECK(!def_ld.json->GetBoolField(TEXT("project_complete")));
    CHECK_EQ(srv.World()->ObjectId.ToString(), initial_world_id);

    // 3. allow_partial_modules=true WITHOUT explicit selected_modules MUST fail
    auto implicit_partial = CallMcp87(srv, 3, "project_load",
        R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"(","allow_partial_modules":true})");
    CHECK(implicit_partial.has_envelope && implicit_partial.is_error);
    CHECK_EQ(srv.World()->ObjectId.ToString(), initial_world_id);

    // 4. Selecting a transitively blocked module MUST fail before compile
    auto bad_sel = CallMcp87(srv, 4, "project_load",
        R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"(","selected_modules":["DependentGameplay"]})");
    CHECK(bad_sel.has_envelope && bad_sel.is_error && bad_sel.json.IsValid());
    CHECK(!bad_sel.json->GetBoolField(TEXT("compiled")));
    CHECK_EQ(srv.World()->ObjectId.ToString(), initial_world_id);

    // 5. Explicit selected_modules with allow_partial_modules=false MUST fail
    auto disallowed_partial = CallMcp87(srv, 5, "project_load",
        R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) +
        R"(","selected_modules":["GameplayMod"],"allow_partial_modules":false})");
    CHECK(disallowed_partial.has_envelope && disallowed_partial.is_error);
    CHECK_EQ(srv.World()->ObjectId.ToString(), initial_world_id);

    // 6. Explicit selected_modules=["GameplayMod"] builds, loads, and runs GameplayMod while reporting incomplete project everywhere!
    auto part_ld = CallMcp87(srv, 6, "project_load",
        R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) +
        R"(","selected_modules":["GameplayMod"],"allow_partial_modules":true})");
    CHECK(part_ld.has_envelope && !part_ld.is_error && part_ld.json.IsValid());
    CHECK(part_ld.json->GetBoolField(TEXT("ok")));

    auto checkCompleteness = [&](const TSharedPtr<FJsonObject>& obj) {
        CHECK(obj.IsValid());
        CHECK(!obj->GetBoolField(TEXT("project_complete")));
        CHECK(obj->GetBoolField(TEXT("partial_load")));
        auto loaded = ReadStrArray87(obj, TEXT("loaded_modules"));
        auto excluded = ReadStrArray87(obj, TEXT("excluded_modules"));
        auto mcaps = ReadStrArray87(obj, TEXT("missing_capabilities"));
        CHECK_EQ(loaded.size(), 1u);
        CHECK(ContainsStr87(loaded, "GameplayMod"));
        CHECK_EQ(excluded.size(), 2u);
        CHECK(ContainsStr87(excluded, "RenderExt"));
        CHECK(ContainsStr87(excluded, "DependentGameplay"));
        CHECK(ContainsStr87(mcaps, "scene_view_extension"));
        CHECK(ContainsStr87(mcaps, "custom_vertex_factory"));
    };

    checkCompleteness(part_ld.json);

    // Verify GameplayMod's compiled GameMode actually executed and spawned Issue87GameplayMarker!
    auto snap = CallMcp87(srv, 7, "world_get_snapshot", "{}");
    CHECK(snap.has_envelope && !snap.is_error && snap.json.IsValid());
    checkCompleteness(snap.json);
    bool found_marker = false;
    const TArray<TSharedPtr<FJsonValue>>* actors = nullptr;
    if (snap.json->TryGetArrayField(TEXT("actors"), actors) && actors) {
        for (int32 i = 0; i < actors->Num(); ++i) {
            auto ao = (*actors)[i]->AsObject();
            if (ao && ao->GetStringField(TEXT("name")).Std() == "Issue87GameplayMarker") {
                found_marker = true;
                break;
            }
        }
    }
    CHECK(found_marker);

    // Verify introspect_runtime ALSO reports project_complete=false, partial_load=true, excluded_modules, missing_capabilities!
    auto intr = CallMcp87(srv, 8, "introspect_runtime", "{}");
    CHECK(intr.has_envelope && !intr.is_error && intr.json.IsValid());
    checkCompleteness(intr.json);

    // Tick the partially loaded world cleanly to prove simulation works on the independent module
    auto tk = CallMcp87(srv, 9, "world_tick", R"({"dt":0.016,"steps":5})");
    CHECK(tk.has_envelope && !tk.is_error);

    srv.Shutdown();
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
}

// ============================================================================
// 4. Live Metal 3 Native Per-View Hooks, Hardware Depth Readback, and
//    Custom Skinned Geometry Input (Validated with Pixel & Depth Readback!)
// ============================================================================
OOO_TEST(Issue87_LiveMetal3ViewExtensionDepthAndCustomSkinnedGeometry) {
#if !defined(__APPLE__)
    // Hardware Metal 3 live validation runs on macOS
    CHECK(true);
    return;
#else
    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 320;
    cfg.height = 240;
    cfg.rhi_backend = RHIBackendPreference::Metal3;
    cfg.require_initialize = false;
    CHECK(srv.Initialize(cfg));

    Renderer* ren = srv.GetRenderer();
    CHECK(ren != nullptr && ren->Device() != nullptr);
    CHECK(ren->SupportsSceneDepthReadback());
    CHECK(ren->SupportsCustomSkinnedGeometry());
    CHECK(ren->SupportsNativeViewExtensions());

    // Disable TAA so single-frame bone deformation readback has zero temporal ghosting
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioTAA"))) {
        cv->Set(0);
    }

    auto ext = std::make_shared<FProbeViewExtension87>();
    ren->RegisterViewExtension(ext);
    CHECK_EQ(ren->ViewExtensionCount(), 1u);

    // Verify introspect_runtime honestly surfaces native view-extension & depth readback capabilities on Metal 3
    {
        auto intr = CallMcp87(srv, 1, "introspect_runtime", "{}");
        CHECK(intr.has_envelope && !intr.is_error && intr.json.IsValid());
        const TSharedPtr<FJsonObject>* rhi_obj = nullptr;
        CHECK(intr.json->TryGetObjectField(TEXT("rhi"), rhi_obj) && rhi_obj && rhi_obj->IsValid());
        CHECK((*rhi_obj)->GetBoolField(TEXT("scene_depth_readback")));
        CHECK((*rhi_obj)->GetBoolField(TEXT("custom_skinned_geometry")));
        CHECK((*rhi_obj)->GetBoolField(TEXT("native_view_extensions")));
        CHECK_EQ(static_cast<int>((*rhi_obj)->GetNumberField(TEXT("registered_view_extensions"))), 1);
    }

    // Build a clean controlled Metal 3 test scene:
    // Camera at (0, 0, 100) looking directly down +X (Pitch=0, Yaw=0) with 60 deg HFOV.
    // Reference opaque box centered at (350, 0, 100) with half-extents (50, 45, 45) -> front face at X = 300 cm!
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("Issue87MetalScene"));
    ren->AttachWorld(world);
    APlayerController* pc = world->SpawnActor<APlayerController>();
    ACameraActor* cam = world->SpawnActor<ACameraActor>();
    cam->SetActorLocation(FVector(0.0, 0.0, 100.0));
    cam->SetActorRotation(FRotator(0.0, 0.0, 0.0));
    cam->CameraComponent->FieldOfView = 60.0f;
    pc->SetViewTarget(cam);
    world->FirstPlayerController = pc;

    AActor* sun_actor = world->SpawnActor<AActor>();
    auto* sun = NewObject<UDirectionalLightComponent>(sun_actor, TEXT("Sun"));
    sun->SetWorldRotation(FRotator(-35.0, -30.0, 0.0));
    sun->Intensity = 4.0f;
    sun->RegisterComponent();
    sun_actor->RootComponent = sun;

    auto* sky = NewObject<USkyLightComponent>(sun_actor, TEXT("Sky"));
    sky->Intensity = 1.2f;
    sky->RegisterComponent();

    AActor* box_actor = world->SpawnActor<AActor>(FTransform(FVector(350.0, 0.0, 100.0)));
    auto* box_mc = NewObject<UStaticMeshComponent>(box_actor, TEXT("RefBoxComp"));
    box_mc->SetStaticMesh(MakeSolidBoxMesh87(world, 50.f, 45.f, 45.f, FColor(70, 140, 220, 255)));
    box_mc->SetWorldLocation(FVector(350.0, 0.0, 100.0));
    box_mc->RegisterComponent();
    box_actor->RootComponent = box_mc;

    auto countRedPixelsInHalf = [](const std::vector<uint8_t>& rgba, int w, int h, bool right_half) -> int {
        int count = 0;
        const int x0 = right_half ? (w / 2) : 0;
        const int x1 = right_half ? w : (w / 2);
        for (int y = h / 4; y < (3 * h) / 4; ++y) {
            for (int x = x0; x < x1; ++x) {
                const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
                const int r = rgba[idx + 0];
                const int g = rgba[idx + 1];
                const int b = rgba[idx + 2];
                if (r > 120 && r > g + 55 && r > b + 55) ++count;
            }
        }
        return count;
    };

    auto minDepthInBand = [](const FVioSceneDepthSnapshot& d, bool right_half) -> float {
        float best = d.far_clip_cm;
        const int x0 = right_half ? ((d.width * 55) / 100) : ((d.width * 5) / 100);
        const int x1 = right_half ? ((d.width * 95) / 100) : ((d.width * 45) / 100);
        const int y0 = (d.height * 30) / 100;
        const int y1 = (d.height * 70) / 100;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                best = std::min(best, d.SampleLinearCm(x, y));
            }
        }
        return best;
    };

    // Pose A: custom skinned quad shifted to LEFT (-Y = -75 cm) at distance X = 200 cm
    ext->submit_custom_mesh = true;
    ext->bone1_shift_y_cm = -75.0f;
    ext->mesh_x_cm = 200.0f;
    ext->mesh_z_cm = 100.0f;

    FrameMetrics fm_a{};
    CHECK(ren->RenderWorld(world, nullptr, nullptr, fm_a));
    CHECK_EQ(ext->pre_calls, 1);
    CHECK_EQ(ext->post_calls, 1);
    CHECK(ext->matrices_valid);
    CHECK(ext->depth_read_ok);
    CHECK(ext->last_depth.IsValid());
    CHECK_EQ(ext->last_ctx.viewport_width, 320);
    CHECK_EQ(ext->last_ctx.viewport_height, 240);

    // Verify hardware depth buffer matches exact rendered scene geometry distances!
    const FVioSceneDepthSnapshot depth_a = ext->last_depth;
    const float sky_ndc = depth_a.SampleNdc(4, 4);
    const float center_ndc = depth_a.SampleNdc(depth_a.width / 2, depth_a.height / 2);
    const float center_cm = depth_a.SampleLinearCm(depth_a.width / 2, depth_a.height / 2);
    CHECK(sky_ndc >= 0.9999f);
    CHECK(center_ndc > 0.01f && center_ndc < 0.999f);
    CHECK_NEAR(center_cm, 300.0f, 15.0f);

    std::vector<uint8_t> rgba_a;
    int rw_a = 0, rh_a = 0;
    CHECK(ren->ReadbackRGBA8(rgba_a, rw_a, rh_a));
    const int red_left_a = countRedPixelsInHalf(rgba_a, rw_a, rh_a, false);
    const int red_right_a = countRedPixelsInHalf(rgba_a, rw_a, rh_a, true);
    const float min_depth_left_a = minDepthInBand(depth_a, false);
    const float min_depth_right_a = minDepthInBand(depth_a, true);
    CHECK(red_left_a > 200);
    CHECK_EQ(red_right_a, 0);
    CHECK_NEAR(min_depth_left_a, 200.0f, 15.0f);
    CHECK(min_depth_right_a > 260.0f);

    // Pose B: deform bone 1 to shift custom skinned quad to RIGHT (+Y = +75 cm) at distance X = 200 cm
    ext->bone1_shift_y_cm = +75.0f;
    FrameMetrics fm_b{};
    CHECK(ren->RenderWorld(world, nullptr, nullptr, fm_b));
    CHECK_EQ(ext->pre_calls, 2);
    CHECK_EQ(ext->post_calls, 2);
    CHECK(ext->depth_read_ok);

    const FVioSceneDepthSnapshot depth_b = ext->last_depth;
    std::vector<uint8_t> rgba_b;
    int rw_b = 0, rh_b = 0;
    CHECK(ren->ReadbackRGBA8(rgba_b, rw_b, rh_b));
    const int red_left_b = countRedPixelsInHalf(rgba_b, rw_b, rh_b, false);
    const int red_right_b = countRedPixelsInHalf(rgba_b, rw_b, rh_b, true);
    const float min_depth_left_b = minDepthInBand(depth_b, false);
    const float min_depth_right_b = minDepthInBand(depth_b, true);
    CHECK_EQ(red_left_b, 0);
    CHECK(red_right_b > 200);
    CHECK(min_depth_left_b > 260.0f);
    CHECK_NEAR(min_depth_right_b, 200.0f, 15.0f);

    // Robustness: invalid out-of-bounds / non-triangle custom skinned inputs are rejected cleanly,
    // and dynamic geometry_revision bump with changed vertex count (4 -> 8) renders cleanly under MTL_DEBUG_LAYER=1.
    {
        ext->submit_custom_mesh = false;
        FVioCustomSkinnedGeometryInput bad_oob{};
        bad_oob.vertices.resize(3u);
        bad_oob.indices = {0u, 1u, 99u};
        ren->SubmitCustomSkinnedGeometry(std::move(bad_oob));

        FVioCustomSkinnedGeometryInput bad_mod3{};
        bad_mod3.vertices.resize(4u);
        bad_mod3.indices = {0u, 1u, 2u, 3u};
        ren->SubmitCustomSkinnedGeometry(std::move(bad_mod3));

        // Same asset_id & instance_id as Pose A/B, bumped to geometry_revision=2 with 8 vertices (two quads)
        FVioCustomSkinnedGeometryInput rev2{};
        rev2.asset_id = ext->custom_asset_id;
        rev2.instance_id = ext->custom_instance_id;
        rev2.geometry_revision = 2u;
        rev2.world_transform = FTransform(FVector(200.0, 0.0, 100.0));
        rev2.base_color = FLinearColor(1.0f, 0.05f, 0.05f, 1.0f);
        rev2.roughness = 0.35f;
        rev2.use_vertex_color = true;
        rev2.cast_shadow = false;
        rev2.vertices.resize(8u);
        const float qcoords[8][3] = {
            {0.f, -38.f, -38.f}, {0.f, 38.f, -38.f}, {0.f, 38.f, 38.f}, {0.f, -38.f, 38.f},
            {0.f, -15.f, -15.f}, {0.f, 15.f, -15.f}, {0.f, 15.f, 15.f}, {0.f, -15.f, 15.f}
        };
        for (size_t i = 0; i < 8u; ++i) {
            auto& v = rev2.vertices[i];
            v.pos[0] = qcoords[i][0]; v.pos[1] = qcoords[i][1]; v.pos[2] = qcoords[i][2];
            v.source_vertex_id = static_cast<uint32_t>(i);
            v.normal[0] = -32767;
            v.color[0] = 255; v.color[1] = 255; v.color[2] = 255; v.color[3] = 255;
            v.bone_indices[0] = 1u; v.bone_weights[0] = 255u;
        }
        rev2.indices = {0u, 1u, 2u, 0u, 2u, 3u, 0u, 2u, 1u, 0u, 3u, 2u,
                        4u, 5u, 6u, 4u, 6u, 7u};
        rev2.bone_matrices.push_back(MakeTranslationMat87(0.f, 0.f, 0.f));
        rev2.bone_matrices.push_back(MakeTranslationMat87(0.f, -75.f, 0.f));
        ren->SubmitCustomSkinnedGeometry(std::move(rev2));

        FrameMetrics fm_rev2{};
        CHECK(ren->RenderWorld(world, nullptr, nullptr, fm_rev2));
        std::vector<uint8_t> rgba_rev2;
        int rw_r2 = 0, rh_r2 = 0;
        CHECK(ren->ReadbackRGBA8(rgba_rev2, rw_r2, rh_r2));
        CHECK(countRedPixelsInHalf(rgba_rev2, rw_r2, rh_r2, false) > 200);
        CHECK_EQ(countRedPixelsInHalf(rgba_rev2, rw_r2, rh_r2, true), 0);
    }

    // Verify ooo://rhi/info resource also reflects native view-extension capabilities consistently
    {
        const std::string res_reply = srv.HandleJsonRpcMessage(
            R"({"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri":"ooo://rhi/info"}})");
        TSharedPtr<FJsonObject> env;
        CHECK(FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(res_reply)), env) && env.IsValid());
        const TSharedPtr<FJsonObject>* res_obj = nullptr;
        const TArray<TSharedPtr<FJsonValue>>* contents = nullptr;
        CHECK(env->TryGetObjectField(TEXT("result"), res_obj) && res_obj && (*res_obj)->TryGetArrayField(TEXT("contents"), contents) &&
              contents && !contents->IsEmpty());
        if (contents && !contents->IsEmpty()) {
            FString rtxt = (*contents)[0]->AsObject()->GetStringField(TEXT("text"));
            TSharedPtr<FJsonObject> rjson;
            CHECK(FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(rtxt), rjson) && rjson.IsValid());
            CHECK(rjson->GetBoolField(TEXT("scene_depth_readback")));
            CHECK(rjson->GetBoolField(TEXT("custom_skinned_geometry")));
            CHECK(rjson->GetBoolField(TEXT("native_view_extensions")));
            CHECK_EQ(static_cast<int>(rjson->GetNumberField(TEXT("registered_view_extensions"))), 1);
        }
    }

    // Unregister cleanly and confirm introspect_runtime reflects 0 registered extensions
    ren->UnregisterViewExtension(ext.get());
    CHECK_EQ(ren->ViewExtensionCount(), 0u);
    {
        auto intr2 = CallMcp87(srv, 2, "introspect_runtime", "{}");
        CHECK(intr2.has_envelope && !intr2.is_error && intr2.json.IsValid());
        const TSharedPtr<FJsonObject>* rhi_obj = nullptr;
        CHECK(intr2.json->TryGetObjectField(TEXT("rhi"), rhi_obj) && rhi_obj && rhi_obj->IsValid());
        CHECK_EQ(static_cast<int>((*rhi_obj)->GetNumberField(TEXT("registered_view_extensions"))), 0);
    }

    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.VioTAA"))) {
        cv->Set(1);
    }
    srv.Shutdown();
#endif
}

// ============================================================================
// 5. Edge Cases: Transitive Compatible Dependency Partial-Load Closure,
//    Preprocessor #if/#else/Comments, Error Inputs, and Session Reset
// ============================================================================
OOO_TEST(Issue87_EdgeCasesClosuresPreprocessorAndReset) {
    const fs::path tmp_root = fs::temp_directory_path() / ("ooo_issue87_edges_" + Uuid7::New().ToString());

    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 120;
    cfg.require_initialize = false;
    CHECK(srv.Initialize(cfg));

    // A. Missing / malformed .uproject returns clean error with compiled=false
    {
        auto missing = CallMcp87(srv, 1, "project_preflight",
            R"({"uproject_path":")" + Telemetry::EscapeJson((tmp_root / "DoesNotExist.uproject").string()) + R"("})");
        CHECK(missing.has_envelope && missing.is_error && missing.json.IsValid());
        CHECK(!missing.json->GetBoolField(TEXT("ok")));
        CHECK(!missing.json->GetBoolField(TEXT("compiled")));

        const fs::path bad_json = tmp_root / "Malformed.uproject";
        CHECK(WriteText87(bad_json, "{ not valid json"));
        auto mal = CallMcp87(srv, 2, "project_preflight",
            R"({"uproject_path":")" + Telemetry::EscapeJson(bad_json.string()) + R"("})");
        CHECK(mal.has_envelope && mal.is_error && mal.json.IsValid());
        CHECK(!mal.json->GetBoolField(TEXT("ok")));
        CHECK(!mal.json->GetBoolField(TEXT("compiled")));
    }

    // B. Preprocessor #if WITH_EDITOR / #else / #if 0 / comments
    {
        const fs::path pp_dir = tmp_root / "PpEdge";
        const fs::path pp_uproj = pp_dir / "PpEdge.uproject";
        CHECK(WriteText87(pp_uproj, R"({
            "FileVersion": 3,
            "EngineAssociation": "5.9",
            "Modules": [
                {"Name": "ElseBlocked", "Type": "Runtime", "LoadingPhase": "Default"},
                {"Name": "CommentClean", "Type": "Runtime", "LoadingPhase": "Default"}
            ]
        })"));
        // Inside #if WITH_EDITOR -> guarded; inside #else -> ACTIVE runtime blocker!
        CHECK(WriteText87(pp_dir / "Source" / "ElseBlocked" / "ElseBlocked.cpp",
            "#if WITH_EDITOR\n"
            "#include \"EditorOnlyTool.h\"\n"
            "#else\n"
            "#include \"SceneViewExtension.h\"\n"
            "#endif\n"));
        // Commented-out includes and #if 0 includes must NOT block!
        CHECK(WriteText87(pp_dir / "Source" / "CommentClean" / "CommentClean.cpp",
            "// #include \"SceneViewExtension.h\"\n"
            "/* #include \"LocalVertexFactory.h\" */\n"
            "#if 0\n"
            "#include \"DisabledBranchHeader.h\"\n"
            "#endif\n"
            "#include \"Modules/ModuleManager.h\"\n"
            "IMPLEMENT_MODULE(FDefaultModuleImpl, CommentClean);\n"));

        auto pf = CallMcp87(srv, 3, "project_preflight",
            R"({"uproject_path":")" + Telemetry::EscapeJson(pp_uproj.string()) + R"("})");
        CHECK(pf.has_envelope && !pf.is_error && pf.json.IsValid());
        auto eb = FindModuleObj87(pf.json, "ElseBlocked");
        auto cc = FindModuleObj87(pf.json, "CommentClean");
        CHECK(eb.IsValid() && cc.IsValid());
        CHECK(!eb->GetBoolField(TEXT("compatible")));
        CHECK_EQ(eb->GetStringField(TEXT("status")).Std(), std::string("blocked_direct"));
        const TArray<TSharedPtr<FJsonValue>>* eb_uh = nullptr;
        CHECK(eb->TryGetArrayField(TEXT("unavailable_headers"), eb_uh) && eb_uh && eb_uh->Num() == 1);
        if (eb_uh && eb_uh->Num() == 1) {
            CHECK_EQ((*eb_uh)[0]->AsObject()->GetStringField(TEXT("header")).Std(), std::string("SceneViewExtension.h"));
            CHECK_EQ(static_cast<int>((*eb_uh)[0]->AsObject()->GetNumberField(TEXT("line"))), 4);
        }
        const TArray<TSharedPtr<FJsonValue>>* eb_gw = nullptr;
        CHECK(eb->TryGetArrayField(TEXT("guarded_warnings"), eb_gw) && eb_gw && eb_gw->Num() == 1);

        CHECK(cc->GetBoolField(TEXT("compatible")));
        CHECK_EQ(cc->GetStringField(TEXT("status")).Std(), std::string("compatible"));
        const TArray<TSharedPtr<FJsonValue>>* cc_gw = nullptr;
        CHECK(cc->TryGetArrayField(TEXT("guarded_warnings"), cc_gw) && cc_gw && cc_gw->Num() == 1);
        if (cc_gw && cc_gw->Num() == 1) {
            CHECK_EQ((*cc_gw)[0]->AsObject()->GetStringField(TEXT("header")).Std(), std::string("DisabledBranchHeader.h"));
            CHECK_EQ((*cc_gw)[0]->AsObject()->GetStringField(TEXT("guard_condition")).Std(), std::string("0"));
        }
    }

    // C. Selecting a compatible module automatically expands and builds its compatible project dependency closure
    //    (Mount -> MountConsumer) while excluding blocked RenderExt, and world_reset clears partial state!
    {
        const fs::path cl_dir = tmp_root / "ClosurePartial";
        const fs::path cl_uproj = cl_dir / "ClosurePartial.uproject";
        CHECK(WriteText87(cl_uproj, R"({
            "FileVersion": 3,
            "EngineAssociation": "5.9",
            "Modules": [
                {"Name": "RenderExt", "Type": "Runtime", "LoadingPhase": "Default"},
                {"Name": "MountConsumer", "Type": "Runtime", "LoadingPhase": "Default"},
                {"Name": "Mount", "Type": "Runtime", "LoadingPhase": "Default"},
                {"Name": "EdTool", "Type": "Editor", "LoadingPhase": "PostEngineInit"}
            ]
        })"));
        CHECK(WriteText87(cl_dir / "Source" / "RenderExt" / "RenderExt.cpp",
            "#include \"SceneViewExtension.h\"\n"));
        CHECK(WriteText87(cl_dir / "Source" / "Mount" / "Public" / "Contact.h",
            "#pragma once\ninline int GetMountContactMagic() { return 42; }\n"));
        CHECK(WriteText87(cl_dir / "Source" / "Mount" / "Private" / "Mount.cpp",
            "#include \"Contact.h\"\n#include \"Modules/ModuleManager.h\"\n"
            "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, Mount, \"Mount\");\n"));
        CHECK(WriteText87(cl_dir / "Source" / "MountConsumer" / "MountConsumer.Build.cs",
            "public class MountConsumer : ModuleRules {\n"
            "  public MountConsumer(ReadOnlyTargetRules Target) : base(Target) {\n"
            "    PublicDependencyModuleNames.AddRange(new string[] { \"Core\", \"Mount\" });\n"
            "  }\n"
            "}\n"));
        CHECK(WriteText87(cl_dir / "Source" / "MountConsumer" / "Private" / "MountConsumer.cpp",
            "#include \"Contact.h\"\n#include \"Modules/ModuleManager.h\"\n"
            "static int g_magic_check = GetMountContactMagic();\n"
            "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, MountConsumer, \"MountConsumer\");\n"));
        CHECK(WriteText87(cl_dir / "Source" / "EdTool" / "EdTool.cpp",
            "#include \"UnavailableEditorHeader.h\"\n"));

        // Selecting non-existent or non-runtime module MUST fail cleanly before compile
        auto unk = CallMcp87(srv, 4, "project_load",
            R"({"uproject_path":")" + Telemetry::EscapeJson(cl_uproj.string()) + R"(","selected_modules":["NoSuchMod"]})");
        CHECK(unk.has_envelope && unk.is_error && unk.json.IsValid() && !unk.json->GetBoolField(TEXT("compiled")));

        auto ed_sel = CallMcp87(srv, 5, "project_load",
            R"({"uproject_path":")" + Telemetry::EscapeJson(cl_uproj.string()) + R"(","selected_modules":["EdTool"]})");
        CHECK(ed_sel.has_envelope && ed_sel.is_error && ed_sel.json.IsValid() && !ed_sel.json->GetBoolField(TEXT("compiled")));

        // Selecting ["MountConsumer"] expands closure to ["Mount", "MountConsumer"] in topological order and compiles cleanly!
        auto ld = CallMcp87(srv, 6, "project_load",
            R"({"uproject_path":")" + Telemetry::EscapeJson(cl_uproj.string()) + R"(","selected_modules":["MountConsumer"]})");
        CHECK(ld.has_envelope && !ld.is_error && ld.json.IsValid());
        CHECK(ld.json->GetBoolField(TEXT("ok")));
        CHECK(!ld.json->GetBoolField(TEXT("project_complete")));
        CHECK(ld.json->GetBoolField(TEXT("partial_load")));
        auto loaded = ReadStrArray87(ld.json, TEXT("loaded_modules"));
        CHECK_EQ(loaded.size(), 2u);
        if (loaded.size() == 2u) {
            CHECK_EQ(loaded[0], std::string("Mount"));
            CHECK_EQ(loaded[1], std::string("MountConsumer"));
        }
        auto excluded = ReadStrArray87(ld.json, TEXT("excluded_modules"));
        CHECK_EQ(excluded.size(), 1u);
        CHECK(ContainsStr87(excluded, "RenderExt"));

        // world_reset MUST clear partial-load state back to clean sandbox
        auto rst = CallMcp87(srv, 7, "world_reset", "{}");
        CHECK(rst.has_envelope && !rst.is_error);
        auto intr = CallMcp87(srv, 8, "introspect_runtime", "{}");
        CHECK(intr.has_envelope && !intr.is_error && intr.json.IsValid());
        CHECK(intr.json->GetBoolField(TEXT("project_complete")));
        CHECK(!intr.json->GetBoolField(TEXT("partial_load")));
        CHECK(ReadStrArray87(intr.json, TEXT("loaded_modules")).empty());
        CHECK(ReadStrArray87(intr.json, TEXT("excluded_modules")).empty());
    }

    // D. Uninitialized Renderer honestly reports no depth readback / no native view extensions
    {
        Renderer uninit_ren;
        CHECK(!uninit_ren.SupportsSceneDepthReadback());
        CHECK(!uninit_ren.SupportsCustomSkinnedGeometry());
        CHECK(!uninit_ren.SupportsNativeViewExtensions());
        FVioSceneDepthSnapshot snap;
        CHECK(!uninit_ren.ReadSceneDepthBuffer(snap));
        CHECK(!snap.IsValid());
    }

    srv.Shutdown();
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
}

// ============================================================================
// 6. Cross-Dylib Exported *_API Symbols, Single Shadow Image Static State,
//    Every-Tool Partial Completeness Injection, and Prebuilt Partial Guard
// ============================================================================
OOO_TEST(Issue87_CrossDylibApiExportSharedStateAndEveryToolCompleteness) {
    const fs::path tmp_root = fs::temp_directory_path() / ("ooo_issue87_xmod_" + Uuid7::New().ToString());
    const fs::path uproj = tmp_root / "CrossMod.uproject";
    CHECK(WriteText87(uproj, R"({
        "FileVersion": 3,
        "EngineAssociation": "5.9",
        "Modules": [
            {"Name": "RenderExt", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "MountApi", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "MountApiConsumer", "Type": "Runtime", "LoadingPhase": "Default"}
        ]
    })"));
    CHECK(WriteText87(tmp_root / "Config" / "DefaultEngine.ini",
        "[/Script/EngineSettings.GameMapsSettings]\n"
        "GlobalDefaultGameMode=/Script/MountApiConsumer.AMountApiCheckGameMode\n"));

    CHECK(WriteText87(tmp_root / "Source" / "RenderExt" / "RenderExt.cpp",
        "#include \"SceneViewExtension.h\"\n"));

    // MountApi exports non-inline MOUNTAPI_API symbols AND sets static state inside StartupModule()!
    CHECK(WriteText87(tmp_root / "Source" / "MountApi" / "Public" / "MountApiExport.h",
        "#pragma once\n"
        "#include \"CoreMinimal.h\"\n"
        "MOUNTAPI_API int GetMountApiMagic();\n"
        "MOUNTAPI_API int GetMountApiStartupFlag();\n"));
    CHECK(WriteText87(tmp_root / "Source" / "MountApi" / "Private" / "MountApi.cpp",
        "#include \"MountApiExport.h\"\n"
        "#include \"Modules/ModuleManager.h\"\n"
        "static int g_mount_api_started = 0;\n"
        "int GetMountApiMagic() { return 4242; }\n"
        "int GetMountApiStartupFlag() { return g_mount_api_started; }\n"
        "class FMountApiModule : public FDefaultGameModuleImpl {\n"
        "public:\n"
        "    void StartupModule() override { g_mount_api_started = 8787; }\n"
        "};\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FMountApiModule, MountApi, \"MountApi\");\n"));

    // MountApiConsumer imports MOUNTAPI_API symbols from libMountApi and verifies shared static state!
    CHECK(WriteText87(tmp_root / "Source" / "MountApiConsumer" / "MountApiConsumer.Build.cs",
        "public class MountApiConsumer : ModuleRules {\n"
        "  public MountApiConsumer(ReadOnlyTargetRules Target) : base(Target) {\n"
        "    PublicDependencyModuleNames.AddRange(new string[] { \"Core\", \"MountApi\" });\n"
        "  }\n"
        "}\n"));
    CHECK(WriteText87(tmp_root / "Source" / "MountApiConsumer" / "MountApiConsumer.h",
        "#pragma once\n"
        "#include \"CoreMinimal.h\"\n"
        "#include \"Engine/World.h\"\n"
        "#include \"GameFramework/GameModeBase.h\"\n"
        "#include \"MountApiExport.h\"\n"
        "#include \"MountApiConsumer.generated.h\"\n"
        "#include <string>\n"
        "UCLASS()\n"
        "class AMountApiCheckGameMode : public AGameModeBase {\n"
        "    GENERATED_BODY()\n"
        "public:\n"
        "    void StartPlay() override {\n"
        "        Super::StartPlay();\n"
        "        if (GetWorld()) {\n"
        "            AActor* a = GetWorld()->SpawnActor<AActor>(FTransform::Identity);\n"
        "            if (a) {\n"
        "                std::string tag = \"CrossMod_\" + std::to_string(GetMountApiStartupFlag()) + \"_\" + std::to_string(GetMountApiMagic());\n"
        "                a->NamePrivate = FName(tag.c_str());\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "};\n"));
    CHECK(WriteText87(tmp_root / "Source" / "MountApiConsumer" / "Private" / "MountApiConsumer.cpp",
        "#include \"MountApiConsumer.h\"\n"
        "#include \"Modules/ModuleManager.h\"\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, MountApiConsumer, \"MountApiConsumer\");\n"));

    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 120;
    cfg.require_initialize = false;
    CHECK(srv.Initialize(cfg));

    // Partial load of MountApiConsumer pulls in MountApi, defines MOUNTAPI_API import macro,
    // stages both dylibs in one shared session shadow dir, and shares static state (8787 + 4242)!
    auto ld = CallMcp87(srv, 1, "project_load",
        R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) +
        R"(","selected_modules":["MountApiConsumer"],"allow_partial_modules":true})");
    CHECK(ld.has_envelope && !ld.is_error && ld.json.IsValid());
    CHECK(ld.json->GetBoolField(TEXT("ok")));
    CHECK(!ld.json->GetBoolField(TEXT("project_complete")));
    CHECK(ld.json->GetBoolField(TEXT("partial_load")));

    auto snap = CallMcp87(srv, 2, "world_get_snapshot", "{}");
    CHECK(snap.has_envelope && !snap.is_error && snap.json.IsValid());
    bool found_shared_state_actor = false;
    const TArray<TSharedPtr<FJsonValue>>* actors = nullptr;
    if (snap.json->TryGetArrayField(TEXT("actors"), actors) && actors) {
        for (int32 i = 0; i < actors->Num(); ++i) {
            auto ao = (*actors)[i]->AsObject();
            if (ao && ao->GetStringField(TEXT("name")).Std() == "CrossMod_8787_4242") {
                found_shared_state_actor = true;
                break;
            }
        }
    }
    CHECK(found_shared_state_actor);

    // Every simulation/inspection result during a partial session reports excluded modules & capabilities
    auto tk = CallMcp87(srv, 3, "world_tick", R"({"dt":0.016,"steps":2})");
    CHECK(tk.has_envelope && !tk.is_error && tk.json.IsValid());
    CHECK(!tk.json->GetBoolField(TEXT("project_complete")));
    CHECK(tk.json->GetBoolField(TEXT("partial_load")));
    CHECK(ContainsStr87(ReadStrArray87(tk.json, TEXT("excluded_modules")), "RenderExt"));
    CHECK(ContainsStr87(ReadStrArray87(tk.json, TEXT("missing_capabilities")), "scene_view_extension"));

    // project_preflight on an unrelated complete project MUST NOT be polluted by the active partial session
    const fs::path clean_uproj = tmp_root / "CleanOther" / "CleanOther.uproject";
    CHECK(WriteText87(clean_uproj,
        R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[{"Name":"Solo","Type":"Runtime"}]})"));
    CHECK(WriteText87(tmp_root / "CleanOther" / "Source" / "Solo" / "Solo.cpp",
        "#include \"Modules/ModuleManager.h\"\nIMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, Solo, \"Solo\");\n"));
    auto pf_clean = CallMcp87(srv, 4, "project_preflight",
        R"({"uproject_path":")" + Telemetry::EscapeJson(clean_uproj.string()) + R"("})");
    CHECK(pf_clean.has_envelope && !pf_clean.is_error && pf_clean.json.IsValid());
    CHECK(pf_clean.json->GetBoolField(TEXT("project_complete")));

    // Prebuilt-only project (no Source/ dir) with selected_modules + allow_partial_modules=false MUST be rejected
    const fs::path prebuilt_uproj = tmp_root / "PrebuiltOnly" / "PrebuiltOnly.uproject";
    CHECK(WriteText87(prebuilt_uproj, R"({
        "FileVersion": 3,
        "EngineAssociation": "5.9",
        "Modules": [
            {"Name": "ModA", "Type": "Runtime"},
            {"Name": "ModB", "Type": "Runtime"}
        ]
    })"));
    auto prebuilt_rej = CallMcp87(srv, 5, "project_load",
        R"({"uproject_path":")" + Telemetry::EscapeJson(prebuilt_uproj.string()) +
        R"(","selected_modules":["ModA"],"allow_partial_modules":false})");
    CHECK(prebuilt_rej.has_envelope && prebuilt_rej.is_error);

    srv.Shutdown();
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
}

// ============================================================================
// 7. Build.cs Editor Conditionals, 3-State Preprocessor, Line Continuations,
//    Raw Strings, Normalized Public Providers, and Orphan Reflected Headers
// ============================================================================
OOO_TEST(Issue87_BuildCsEditorConditionalsPreprocessorAndOrphanUhtHeaders) {
    const fs::path tmp_root = fs::temp_directory_path() / ("ooo_issue87_pp_bcs_" + Uuid7::New().ToString());
    const fs::path uproj = tmp_root / "AdvancedPreflight.uproject";
    CHECK(WriteText87(uproj, R"({
        "FileVersion": 3,
        "EngineAssociation": "5.9",
        "Modules": [
            {"Name": "RenderExt", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "EditorOnlyTools", "Type": "Editor", "LoadingPhase": "PostEngineInit"},
            {"Name": "MountBase", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "GameplayClean", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "NormProviderProbe", "Type": "Runtime", "LoadingPhase": "Default"},
            {"Name": "OrphanReflected", "Type": "Runtime", "LoadingPhase": "Default"}
        ]
    })"));

    CHECK(WriteText87(tmp_root / "Source" / "RenderExt" / "RenderExt.cpp",
        "#include \"SceneViewExtension.h\"\n"));
    CHECK(WriteText87(tmp_root / "Source" / "EditorOnlyTools" / "EditorOnlyTools.Build.cs",
        "public class EditorOnlyTools : ModuleRules {\n"
        "  public EditorOnlyTools(ReadOnlyTargetRules Target) : base(Target) {\n"
        "    PrivateDependencyModuleNames.Add(\"RenderExt\");\n"
        "  }\n"
        "}\n"));
    CHECK(WriteText87(tmp_root / "Source" / "EditorOnlyTools" / "EditorOnlyTools.cpp",
        "#include \"UnrealEdMissing.h\"\n"));
    CHECK(WriteText87(tmp_root / "Source" / "MountBase" / "Public" / "BaseHeader.h",
        "#pragma once\nstruct FMountBaseData { int X = 1; };\n"));
    CHECK(WriteText87(tmp_root / "Source" / "MountBase" / "Private" / "MountBase.cpp",
        "#include \"BaseHeader.h\"\n#include \"Modules/ModuleManager.h\"\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, MountBase, \"MountBase\");\n"));

    // GameplayClean: char literal '"', if (Target.bBuildEditor) referencing RenderExt & EditorOnlyTools,
    // if (!Target.bBuildEditor) ... else referencing RenderExt, AddUnique("MountBase"),
    // plus active-platform #if/#else, #if 1/#elif/#else, backslash line continuations, and raw string literals!
    CHECK(WriteText87(tmp_root / "Source" / "GameplayClean" / "GameplayClean.Build.cs",
        "public class GameplayClean : ModuleRules {\n"
        "  public GameplayClean(ReadOnlyTargetRules Target) : base(Target) {\n"
        "    char q = '\"';\n"
        "    PublicDependencyModuleNames.AddUnique(\"MountBase\");\n"
        "    if (Target.bBuildEditor)\n"
        "    {\n"
        "        PrivateDependencyModuleNames.Add(\"EditorOnlyTools\");\n"
        "        PrivateDependencyModuleNames.Add(\"RenderExt\");\n"
        "    }\n"
        "    if (!Target.bBuildEditor) {\n"
        "        PublicDependencyModuleNames.Add(\"Core\");\n"
        "    } else {\n"
        "        PrivateDependencyModuleNames.Add(\"RenderExt\");\n"
        "    }\n"
        "  }\n"
        "}\n"));
    CHECK(WriteText87(tmp_root / "Source" / "GameplayClean" / "GameplayClean.cpp",
        "#include \"BaseHeader.h\"\n"
        "#if defined(__APPLE__) || defined(_WIN32) || defined(__linux__)\n"
        "#include \"CoreMinimal.h\"\n"
        "#else\n"
        "#include \"OtherPlatformMissing.h\"\n"
        "#endif\n"
        "#if 1\n"
        "#include \"Modules/ModuleManager.h\"\n"
        "#elif UNKNOWN_FEATURE_MACRO\n"
        "#include \"DeadElifHeader.h\"\n"
        "#else\n"
        "#include \"DeadElseHeader.h\"\n"
        "#endif\n"
        "#if WITH_EDITOR || \\\n"
        "    UE_EDITOR\n"
        "#include \"LineContinuedEditorHeader.h\"\n"
        "#endif\n"
        "static const char* kRaw = R\"(\n"
        "#include \"FakeInsideRawString.h\"\n"
        ")\";\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, GameplayClean, \"GameplayClean\");\n"));

    // NormProviderProbe: includes "./BaseHeader.h" without declaring dep on MountBase -> must detect MountBase!
    CHECK(WriteText87(tmp_root / "Source" / "NormProviderProbe" / "NormProviderProbe.cpp",
        "#include \"./BaseHeader.h\"\n"));

    // OrphanReflected: UCLASS header with SceneViewExtension.h NOT included by any .cpp -> caught before UHT/compile!
    CHECK(WriteText87(tmp_root / "Source" / "OrphanReflected" / "Public" / "OrphanExt.h",
        "#pragma once\n"
        "#include \"CoreMinimal.h\"\n"
        "#include \"SceneViewExtension.h\"\n"
        "#include \"OrphanExt.generated.h\"\n"
        "UCLASS()\n"
        "class UOrphanExt : public UObject {\n"
        "    GENERATED_BODY()\n"
        "public:\n"
        "    UPROPERTY() int32 Value = 0;\n"
        "    UFUNCTION() void Ping() {}\n"
        "};\n"));
    CHECK(WriteText87(tmp_root / "Source" / "OrphanReflected" / "Private" / "OrphanReflected.cpp",
        "#include \"Modules/ModuleManager.h\"\n"
        "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, OrphanReflected, \"OrphanReflected\");\n"));

    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 120;
    cfg.require_initialize = false;
    CHECK(srv.Initialize(cfg));

    auto pf = CallMcp87(srv, 1, "project_preflight",
        R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"("})");
    CHECK(pf.has_envelope && !pf.is_error && pf.json.IsValid());
    CHECK(!pf.json->GetBoolField(TEXT("compiled")));
    CHECK(!pf.json->GetBoolField(TEXT("project_complete")));

    // GameplayClean MUST be 100% compatible (zero false blockers from Build.cs conditionals, #elif/#else, continuations, raw strings)
    auto gc = FindModuleObj87(pf.json, "GameplayClean");
    CHECK(gc.IsValid());
    CHECK(gc->GetBoolField(TEXT("compatible")));
    CHECK_EQ(gc->GetStringField(TEXT("status")).Std(), std::string("compatible"));
    CHECK(ReadStrArray87(gc, TEXT("transitive_blockers")).empty());
    CHECK(ContainsStr87(ReadStrArray87(gc, TEXT("project_dependencies")), "MountBase"));
    CHECK(!ContainsStr87(ReadStrArray87(gc, TEXT("project_dependencies")), "RenderExt"));
    const TArray<TSharedPtr<FJsonValue>>* gc_uh = nullptr;
    CHECK(gc->TryGetArrayField(TEXT("unavailable_headers"), gc_uh) && gc_uh && gc_uh->Num() == 0);
    const TArray<TSharedPtr<FJsonValue>>* gc_gw = nullptr;
    CHECK(gc->TryGetArrayField(TEXT("guarded_warnings"), gc_gw) && gc_gw && gc_gw->Num() == 4);

    // NormProviderProbe detects public_header_provider="MountBase" for "./BaseHeader.h"
    auto np = FindModuleObj87(pf.json, "NormProviderProbe");
    CHECK(np.IsValid());
    CHECK(!np->GetBoolField(TEXT("compatible")));
    const TArray<TSharedPtr<FJsonValue>>* np_uh = nullptr;
    CHECK(np->TryGetArrayField(TEXT("unavailable_headers"), np_uh) && np_uh && np_uh->Num() == 1);
    if (np_uh && np_uh->Num() == 1) {
        CHECK_EQ((*np_uh)[0]->AsObject()->GetStringField(TEXT("public_header_provider")).Std(), std::string("MountBase"));
        CHECK_EQ((*np_uh)[0]->AsObject()->GetStringField(TEXT("capability")).Std(), std::string("missing_module_dependency"));
    }

    // OrphanReflected catches SceneViewExtension.h in Public/OrphanExt.h line 3 BEFORE compile!
    auto orph = FindModuleObj87(pf.json, "OrphanReflected");
    CHECK(orph.IsValid());
    CHECK(!orph->GetBoolField(TEXT("compatible")));
    CHECK_EQ(orph->GetStringField(TEXT("status")).Std(), std::string("blocked_direct"));
    const TArray<TSharedPtr<FJsonValue>>* orph_uh = nullptr;
    CHECK(orph->TryGetArrayField(TEXT("unavailable_headers"), orph_uh) && orph_uh && orph_uh->Num() == 1);
    if (orph_uh && orph_uh->Num() == 1) {
        auto h0 = (*orph_uh)[0]->AsObject();
        CHECK_EQ(h0->GetStringField(TEXT("header")).Std(), std::string("SceneViewExtension.h"));
        CHECK_EQ(h0->GetStringField(TEXT("file")).Std(), std::string("Source/OrphanReflected/Public/OrphanExt.h"));
        CHECK_EQ(static_cast<int>(h0->GetNumberField(TEXT("line"))), 3);
        CHECK_EQ(h0->GetStringField(TEXT("capability")).Std(), std::string("scene_view_extension"));
    }

    // Attempting to load OrphanReflected MUST fail at preflight with compiled=false!
    auto orph_ld = CallMcp87(srv, 2, "project_load",
        R"({"uproject_path":")" + Telemetry::EscapeJson(uproj.string()) + R"(","selected_modules":["OrphanReflected"]})");
    CHECK(orph_ld.has_envelope && orph_ld.is_error && orph_ld.json.IsValid());
    CHECK(!orph_ld.json->GetBoolField(TEXT("compiled")));

    srv.Shutdown();
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
}
