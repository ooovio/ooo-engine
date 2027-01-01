#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/rhi.h"
#include "ooo/telemetry.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

constexpr const char* kPanelBufferBase64 =
    "AAAAAAAAoMIAAKDCAAAAAAAAoMIAAKBCAAAAAAAAoEIAAKBCAAAAAAAAoEIAAKDCAACAvwAAAAAAAAAAAACAvwAAAAAAAAAAAACAvwAAAAAAAAAAAACAvwAAAAAAAAAAAAABAAIAAAACAAMA";

std::string MakePanelGltfJson(const std::string& materials_json, int primitive_material_index) {
    std::ostringstream ss;
    ss << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2)";
    if (primitive_material_index >= 0) {
        ss << R"(,"material":)" << primitive_material_index;
    }
    ss << R"(}]}],"materials":[)" << materials_json
       << R"(],"buffers":[{"byteLength":108,"uri":"data:application/octet-stream;base64,)" << kPanelBufferBase64
       << R"("}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":48,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":96,"byteLength":12,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,-80,-80],"max":[0,80,80]},{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},{"bufferView":2,"componentType":5123,"count":6,"type":"SCALAR"}]})";
    return ss.str();
}

std::string MakeMaterialJson(const char* name, float r, float g, float b) {
    std::ostringstream ss;
    ss << R"({"name":")" << name << R"(","doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[)"
       << r << "," << g << "," << b << R"(,1.0],"metallicFactor":0.0,"roughnessFactor":0.74}})";
    return ss.str();
}

bool WriteTextFile(const fs::path& p, const std::string& txt) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(txt.data(), static_cast<std::streamsize>(txt.size()));
    return static_cast<bool>(f);
}

TSharedPtr<FJsonObject> CallMcpToolJson(McpServer& srv, int id, const std::string& tool_name, const std::string& args_json) {
    std::ostringstream req;
    req << R"({"jsonrpc":"2.0","id":)" << id
        << R"(,"method":"tools/call","params":{"name":")" << tool_name
        << R"(","arguments":)" << args_json << "}}";
    const std::string reply = srv.HandleJsonRpcMessage(req.str());
    TSharedPtr<FJsonObject> env;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(reply)), env) || !env.IsValid()) {
        return nullptr;
    }
    const TSharedPtr<FJsonObject>* res_obj = nullptr;
    if (!env->TryGetObjectField(TEXT("result"), res_obj) || !res_obj || !res_obj->IsValid()) {
        return nullptr;
    }
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*res_obj)->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) {
        return nullptr;
    }
    FString txt;
    if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) {
        return nullptr;
    }
    TSharedPtr<FJsonObject> parsed;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), parsed)) {
        return nullptr;
    }
    return parsed;
}

UStaticMeshComponent* FindSpawnedStaticMeshComponentById(const std::string& actor_id_str) {
    Uuid7 aid;
    if (!Uuid7::FromString(actor_id_str, aid)) return nullptr;
    auto* actor = Cast<AActor>(ObjectRegistry::Get().FindObjectById(aid));
    if (!actor || actor->IsGarbage()) return nullptr;
    return Cast<UStaticMeshComponent>(actor->RootComponent);
}

bool HasGreenBaseColor(UMaterialInterface* mat) {
    if (!mat) return false;
    const FLinearColor c = mat->GetEffectiveBaseColorTint();
    return c.G > 0.85f && c.R < 0.15f && c.B < 0.15f;
}

bool HasRedBaseColor(UMaterialInterface* mat) {
    if (!mat) return false;
    const FLinearColor c = mat->GetEffectiveBaseColorTint();
    return c.R > 0.85f && c.G < 0.15f && c.B < 0.15f;
}

bool HasBlueBaseColor(UMaterialInterface* mat) {
    if (!mat) return false;
    const FLinearColor c = mat->GetEffectiveBaseColorTint();
    return c.B > 0.85f && c.R < 0.15f && c.G < 0.15f;
}

} // namespace

OOO_TEST(Issue86_GltfUnusedFirstAndReorderedMaterialsAndRenderDominance) {
    const fs::path tmp_dir = fs::temp_directory_path() / ("ooo_issue86_panels_" + Uuid7::New().ToString());
    const fs::path panel_a_path = tmp_dir / "panel_green_red_idx0.gltf";
    const fs::path panel_b_path = tmp_dir / "panel_red_green_idx1.gltf";
    const fs::path panel_c_path = tmp_dir / "panel_red_green_idx0.gltf";

    const std::string red_mat = MakeMaterialJson("red", 1.0f, 0.0f, 0.0f);
    const std::string green_mat = MakeMaterialJson("green", 0.0f, 1.0f, 0.0f);

    CHECK(WriteTextFile(panel_a_path, MakePanelGltfJson(green_mat + "," + red_mat, 0)));
    CHECK(WriteTextFile(panel_b_path, MakePanelGltfJson(red_mat + "," + green_mat, 1)));
    CHECK(WriteTextFile(panel_c_path, MakePanelGltfJson(red_mat + "," + green_mat, 0)));

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 640;
    cfg.height = 360;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    auto spawnPanel = [&](int id, const fs::path& p, int y_pos) -> std::string {
        std::ostringstream args;
        args << R"({"path":")" << Telemetry::EscapeJson(p.string())
             << R"(","spawn_into_world":true,"location":[0,)" << y_pos << ",300]}";
        auto r = CallMcpToolJson(srv, id, "asset_import", args.str());
        CHECK(r.IsValid() && r->GetBoolField(TEXT("ok")));
        if (!r.IsValid()) return {};
        CHECK_EQ(static_cast<int>(r->GetNumberField(TEXT("materials"))), 2);
        const TArray<TSharedPtr<FJsonValue>>* ids = nullptr;
        CHECK(r->TryGetArrayField(TEXT("spawned_actor_ids"), ids) && ids && ids->Num() == 1);
        return (ids && ids->Num() == 1) ? (*ids)[0]->AsString().Std() : std::string();
    };

    const std::string actor_a_id = spawnPanel(1, panel_a_path, 1020);
    const std::string actor_b_id = spawnPanel(2, panel_b_path, 1200);
    const std::string actor_c_id = spawnPanel(3, panel_c_path, 1380);
    CHECK(!actor_a_id.empty() && !actor_b_id.empty() && !actor_c_id.empty());

    // Structural material-binding assertions (always verified on macOS, Linux, Windows)
    UStaticMeshComponent* smc_a = FindSpawnedStaticMeshComponentById(actor_a_id);
    UStaticMeshComponent* smc_b = FindSpawnedStaticMeshComponentById(actor_b_id);
    UStaticMeshComponent* smc_c = FindSpawnedStaticMeshComponentById(actor_c_id);
    CHECK(smc_a != nullptr && smc_b != nullptr && smc_c != nullptr);
    if (smc_a && smc_b && smc_c) {
        CHECK(HasGreenBaseColor(smc_a->GetMaterial(0)));
        CHECK(HasGreenBaseColor(smc_b->GetMaterial(0)));
        CHECK(HasRedBaseColor(smc_c->GetMaterial(0)));
    }

    // Visual render dominance check when a live GPU RHI device is available (e.g., Metal 3)
    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        auto cam = CallMcpToolJson(srv, 4, "camera_set_view",
            R"({"location":[-800,1200,300],"look_at":[0,1200,300],"fov":48,"bloom":0,"vignette":0})");
        CHECK(cam.IsValid() && cam->GetBoolField(TEXT("ok")));

        // Warm-up frames + measured capture
        const fs::path png_out = tmp_dir / "panels_render.png";
        for (int f = 0; f < 4; ++f) {
            auto cap = CallMcpToolJson(srv, 10 + f, "render_frame_and_capture",
                R"({"output_path":")" + Telemetry::EscapeJson(png_out.string()) + R"("})");
            CHECK(cap.IsValid() && cap->GetBoolField(TEXT("ok")));
        }

        // Locate each spawned panel's exact screen-space 2D bbox by Actor UUIDv7
        auto bboxes_res = CallMcpToolJson(srv, 20, "render_get_visible_actors_2d_bboxes",
            R"({"render_first":false})");
        CHECK(bboxes_res.IsValid() && bboxes_res->GetBoolField(TEXT("ok")));

        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(srv.GetRenderer()->ReadbackRGBA8(rgba, w, h));
        CHECK(w > 0 && h > 0 && rgba.size() == static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);

        struct BBox2D { int x0 = 0, y0 = 0, x1 = 0, y1 = 0; bool found = false; };
        std::unordered_map<std::string, BBox2D> actor_boxes;
        const TArray<TSharedPtr<FJsonValue>>* actors_arr = nullptr;
        if (bboxes_res.IsValid() && bboxes_res->TryGetArrayField(TEXT("actors"), actors_arr) && actors_arr) {
            for (const auto& av : *actors_arr) {
                if (!av.IsValid() || av->Type != EJson::Object) continue;
                auto ao = av->AsObject();
                const std::string aid = ao->GetStringField(TEXT("actor_id")).Std();
                const TArray<TSharedPtr<FJsonValue>>* bb = nullptr;
                if (ao->TryGetArrayField(TEXT("bbox"), bb) && bb && bb->Num() == 4) {
                    BBox2D b;
                    b.x0 = static_cast<int>((*bb)[0]->AsNumber());
                    b.y0 = static_cast<int>((*bb)[1]->AsNumber());
                    b.x1 = static_cast<int>((*bb)[2]->AsNumber());
                    b.y1 = static_cast<int>((*bb)[3]->AsNumber());
                    b.found = (b.x1 > b.x0 && b.y1 > b.y0);
                    actor_boxes[aid] = b;
                }
            }
        }

        auto measureMeanRgb = [&](const BBox2D& b, double& mr, double& mg, double& mb) -> bool {
            if (!b.found || w <= 0 || h <= 0) return false;
            const int cx = (b.x0 + b.x1) / 2;
            const int cy = (b.y0 + b.y1) / 2;
            const int rx = std::max(2, (b.x1 - b.x0) / 4);
            const int ry = std::max(2, (b.y1 - b.y0) / 4);
            const int x0 = std::clamp(cx - rx, 0, w - 1);
            const int x1 = std::clamp(cx + rx, 0, w - 1);
            const int y0 = std::clamp(cy - ry, 0, h - 1);
            const int y1 = std::clamp(cy + ry, 0, h - 1);
            double sr = 0.0, sg = 0.0, sb = 0.0;
            size_t cnt = 0;
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    const size_t off = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
                    sr += rgba[off + 0];
                    sg += rgba[off + 1];
                    sb += rgba[off + 2];
                    ++cnt;
                }
            }
            if (cnt == 0) return false;
            mr = sr / static_cast<double>(cnt);
            mg = sg / static_cast<double>(cnt);
            mb = sb / static_cast<double>(cnt);
            return true;
        };

        CHECK(actor_boxes[actor_a_id].found);
        CHECK(actor_boxes[actor_b_id].found);
        CHECK(actor_boxes[actor_c_id].found);

        double ra = 0, ga = 0, ba = 0;
        double rb = 0, gb = 0, bb = 0;
        double rc = 0, gc = 0, bc = 0;
        CHECK(measureMeanRgb(actor_boxes[actor_a_id], ra, ga, ba));
        CHECK(measureMeanRgb(actor_boxes[actor_b_id], rb, gb, bb));
        CHECK(measureMeanRgb(actor_boxes[actor_c_id], rc, gc, bc));

        // First two panels must be green-dominant; third panel must be red-dominant
        CHECK(ga > ra * 1.4 && ga > ba * 1.4);
        CHECK(gb > rb * 1.4 && gb > bb * 1.4);
        CHECK(rc > gc * 1.4 && rc > bc * 1.4);
    }

    srv.Shutdown();
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}

OOO_TEST(Issue86_GltfMultiPrimitiveSingleMeshAndTwoMeshesAndFallback) {
    const fs::path tmp_dir = fs::temp_directory_path() / ("ooo_issue86_multi_" + Uuid7::New().ToString());
    const std::string blue_mat = MakeMaterialJson("blue", 0.0f, 0.0f, 1.0f);
    const std::string red_mat = MakeMaterialJson("red", 1.0f, 0.0f, 0.0f);
    const std::string green_mat = MakeMaterialJson("green", 0.0f, 1.0f, 0.0f);

    // 1. Single mesh with two primitives referencing reordered materials (mat[0]=blue unused, prim0->mat[2]=green, prim1->mat[1]=red)
    const fs::path multi_prim_path = tmp_dir / "multi_prim.gltf";
    {
        std::ostringstream ss;
        ss << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"name":"MultiPrimMesh","primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":2},{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":1}]}],"materials":[)"
           << blue_mat << "," << red_mat << "," << green_mat
           << R"(],"buffers":[{"byteLength":108,"uri":"data:application/octet-stream;base64,)" << kPanelBufferBase64
           << R"("}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":48,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":96,"byteLength":12,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,-80,-80],"max":[0,80,80]},{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},{"bufferView":2,"componentType":5123,"count":6,"type":"SCALAR"}]})";
        CHECK(WriteTextFile(multi_prim_path, ss.str()));
    }

    // 2. Two meshes in one glTF file with different materials (mat[0]=blue unused, mesh0->mat[2]=green, mesh1->mat[1]=red)
    const fs::path two_meshes_path = tmp_dir / "two_meshes.gltf";
    {
        std::ostringstream ss;
        ss << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1]}],"nodes":[{"mesh":0},{"mesh":1}],"meshes":[{"name":"GreenMesh","primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":2}]},{"name":"RedMesh","primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":1}]}],"materials":[)"
           << blue_mat << "," << red_mat << "," << green_mat
           << R"(],"buffers":[{"byteLength":108,"uri":"data:application/octet-stream;base64,)" << kPanelBufferBase64
           << R"("}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":48,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":96,"byteLength":12,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,-80,-80],"max":[0,80,80]},{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},{"bufferView":2,"componentType":5123,"count":6,"type":"SCALAR"}]})";
        CHECK(WriteTextFile(two_meshes_path, ss.str()));
    }

    // 3. Fallback only for a section with no usable material (prim0->mat[1]=green, prim1 omits material -> fallback mat[0]=blue)
    const fs::path missing_mat_path = tmp_dir / "missing_mat_fallback.gltf";
    {
        std::ostringstream ss;
        ss << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"name":"PartialMatMesh","primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":1},{"attributes":{"POSITION":0,"NORMAL":1},"indices":2}]}],"materials":[)"
           << blue_mat << "," << green_mat
           << R"(],"buffers":[{"byteLength":108,"uri":"data:application/octet-stream;base64,)" << kPanelBufferBase64
           << R"("}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":48,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":96,"byteLength":12,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,-80,-80],"max":[0,80,80]},{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},{"bufferView":2,"componentType":5123,"count":6,"type":"SCALAR"}]})";
        CHECK(WriteTextFile(missing_mat_path, ss.str()));
    }

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 320;
    cfg.height = 180;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // Case 1: Multiple primitives in one mesh
    {
        auto r = CallMcpToolJson(srv, 1, "asset_import",
            R"({"path":")" + Telemetry::EscapeJson(multi_prim_path.string()) + R"(","spawn_into_world":true})");
        CHECK(r.IsValid() && r->GetBoolField(TEXT("ok")));
        const TArray<TSharedPtr<FJsonValue>>* ids = nullptr;
        CHECK(r.IsValid() && r->TryGetArrayField(TEXT("spawned_actor_ids"), ids) && ids && ids->Num() == 1);
        if (ids && ids->Num() == 1) {
            UStaticMeshComponent* smc = FindSpawnedStaticMeshComponentById((*ids)[0]->AsString().Std());
            CHECK(smc != nullptr && smc->GetStaticMesh() != nullptr);
            if (smc && smc->GetStaticMesh()) {
                CHECK_EQ(smc->GetStaticMesh()->GetRenderData()->LODResources[0].Sections.Num(), 2);
                CHECK(HasGreenBaseColor(smc->GetMaterial(0)));
                CHECK(HasRedBaseColor(smc->GetMaterial(1)));
            }
        }
    }

    // Case 2: Two meshes in one glTF with different materials
    {
        auto r = CallMcpToolJson(srv, 2, "asset_import",
            R"({"path":")" + Telemetry::EscapeJson(two_meshes_path.string()) + R"(","spawn_into_world":true})");
        CHECK(r.IsValid() && r->GetBoolField(TEXT("ok")));
        const TArray<TSharedPtr<FJsonValue>>* ids = nullptr;
        CHECK(r.IsValid() && r->TryGetArrayField(TEXT("spawned_actor_ids"), ids) && ids && ids->Num() == 2);
        if (ids && ids->Num() == 2) {
            UStaticMeshComponent* smc0 = FindSpawnedStaticMeshComponentById((*ids)[0]->AsString().Std());
            UStaticMeshComponent* smc1 = FindSpawnedStaticMeshComponentById((*ids)[1]->AsString().Std());
            CHECK(smc0 != nullptr && smc1 != nullptr);
            if (smc0 && smc1) {
                CHECK(HasGreenBaseColor(smc0->GetMaterial(0)));
                CHECK(HasRedBaseColor(smc1->GetMaterial(0)));
            }
        }
    }

    // Case 3: Missing material fallback applies only to unassigned section (slot 1), leaving slot 0 green
    {
        auto r = CallMcpToolJson(srv, 3, "asset_import",
            R"({"path":")" + Telemetry::EscapeJson(missing_mat_path.string()) + R"(","spawn_into_world":true})");
        CHECK(r.IsValid() && r->GetBoolField(TEXT("ok")));
        const TArray<TSharedPtr<FJsonValue>>* ids = nullptr;
        CHECK(r.IsValid() && r->TryGetArrayField(TEXT("spawned_actor_ids"), ids) && ids && ids->Num() == 1);
        if (ids && ids->Num() == 1) {
            UStaticMeshComponent* smc = FindSpawnedStaticMeshComponentById((*ids)[0]->AsString().Std());
            CHECK(smc != nullptr);
            if (smc) {
                CHECK(HasGreenBaseColor(smc->GetMaterial(0)));
                CHECK(HasBlueBaseColor(smc->GetMaterial(1)));
            }
        }
    }

    srv.Shutdown();
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}
