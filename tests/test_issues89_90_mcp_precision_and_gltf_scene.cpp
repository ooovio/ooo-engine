#include "test_framework.h"
#include "ooo/mcp_server.h"
#include "ooo/rhi.h"
#include "ooo/telemetry.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ooo;

namespace {

constexpr const char* kSingleQuadBufferBase64 =
    "AAAAAAAAoMIAAKDCAAAAAAAAoMIAAKBCAAAAAAAAoEIAAKBCAAAAAAAAoEIAAKDCAACAvwAAAAAAAAAAAACAvwAAAAAAAAAAAACAvwAAAAAAAAAAAACAvwAAAAAAAAAAAAABAAIAAAACAAMA";

std::string Base64EncodeBytes(const std::vector<uint8_t>& data) {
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

bool WriteTextFile89(const fs::path& p, const std::string& s) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
    return static_cast<bool>(f);
}

TSharedPtr<FJsonObject> CallMcpJson89(McpServer& srv, int id, const std::string& tool, const std::string& args_json) {
    std::ostringstream req;
    req << R"({"jsonrpc":"2.0","id":)" << id
        << R"(,"method":"tools/call","params":{"name":")" << tool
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

bool FindActorInSnapshot(const TSharedPtr<FJsonObject>& snap, const std::string& actor_id,
                         FVector& out_loc, FRotator& out_rot, FVector& out_scale) {
    if (!snap.IsValid()) return false;
    const TArray<TSharedPtr<FJsonValue>>* actors = nullptr;
    if (!snap->TryGetArrayField(TEXT("actors"), actors) || !actors) return false;
    for (int32 i = 0; i < actors->Num(); ++i) {
        if (!(*actors)[i].IsValid() || (*actors)[i]->Type != EJson::Object) continue;
        auto ao = (*actors)[i]->AsObject();
        if (ao->GetStringField(TEXT("actor_id")).Std() != actor_id) continue;
        const TArray<TSharedPtr<FJsonValue>>* loc = nullptr;
        const TArray<TSharedPtr<FJsonValue>>* rot = nullptr;
        const TArray<TSharedPtr<FJsonValue>>* scl = nullptr;
        if (ao->TryGetArrayField(TEXT("location"), loc) && loc && loc->Num() == 3) {
            out_loc = FVector((*loc)[0]->AsNumber(), (*loc)[1]->AsNumber(), (*loc)[2]->AsNumber());
        }
        if (ao->TryGetArrayField(TEXT("rotation"), rot) && rot && rot->Num() == 3) {
            out_rot = FRotator((*rot)[0]->AsNumber(), (*rot)[1]->AsNumber(), (*rot)[2]->AsNumber());
        }
        if (ao->TryGetArrayField(TEXT("scale"), scl) && scl && scl->Num() == 3) {
            out_scale = FVector((*scl)[0]->AsNumber(), (*scl)[1]->AsNumber(), (*scl)[2]->AsNumber());
        }
        return true;
    }
    return false;
}

// Build a self-contained baked glTF containing two green quads offset by Y=-108 and Y=+108 in one primitive
std::string MakeBakedDualQuadGltfJson() {
    const float ys[2] = {-108.0f, 108.0f};
    std::vector<float> pos;
    std::vector<float> nrm;
    std::vector<uint16_t> idx;
    for (int q = 0; q < 2; ++q) {
        const float dy = ys[q];
        const float corners[4][3] = {
            {0.0f, -80.0f + dy, -80.0f},
            {0.0f, -80.0f + dy,  80.0f},
            {0.0f,  80.0f + dy,  80.0f},
            {0.0f,  80.0f + dy, -80.0f},
        };
        const uint16_t base = static_cast<uint16_t>(q * 4);
        for (int v = 0; v < 4; ++v) {
            pos.push_back(corners[v][0]);
            pos.push_back(corners[v][1]);
            pos.push_back(corners[v][2]);
            nrm.push_back(-1.0f);
            nrm.push_back(0.0f);
            nrm.push_back(0.0f);
        }
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
    std::vector<uint8_t> bin;
    const size_t pos_bytes = pos.size() * sizeof(float);
    const size_t nrm_bytes = nrm.size() * sizeof(float);
    const size_t idx_bytes = idx.size() * sizeof(uint16_t);
    bin.resize(pos_bytes + nrm_bytes + idx_bytes);
    std::memcpy(bin.data(), pos.data(), pos_bytes);
    std::memcpy(bin.data() + pos_bytes, nrm.data(), nrm_bytes);
    std::memcpy(bin.data() + pos_bytes + nrm_bytes, idx.data(), idx_bytes);

    std::ostringstream ss;
    ss << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":0}]}],"materials":[{"name":"green","doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[0.0,1.0,0.0,1.0],"metallicFactor":0.0,"roughnessFactor":0.74}}],"buffers":[{"byteLength":)"
       << bin.size() << R"(,"uri":"data:application/octet-stream;base64,)" << Base64EncodeBytes(bin)
       << R"("}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" << pos_bytes
       << R"(,"target":34962},{"buffer":0,"byteOffset":)" << pos_bytes << R"(,"byteLength":)" << nrm_bytes
       << R"(,"target":34962},{"buffer":0,"byteOffset":)" << (pos_bytes + nrm_bytes) << R"(,"byteLength":)" << idx_bytes
       << R"(,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":8,"type":"VEC3","min":[0,-188,-80],"max":[0,188,80]},{"bufferView":1,"componentType":5126,"count":8,"type":"VEC3"},{"bufferView":2,"componentType":5123,"count":12,"type":"SCALAR"}]})";
    return ss.str();
}

} // namespace

// ============================================================================
// Issue #89: Full-Precision MCP Argument Dispatch, Camera Moves & Fixed-Step Tick
// ============================================================================
OOO_TEST(Issue89_McpJsonRpcPrecisionCameraAndFixedStepWorldTick) {
    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 90;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // 1. First sub-centimeter camera position at large world coordinates
    auto cam1 = CallMcpJson89(srv, 1, "camera_set_view",
        R"({"location":[123456.125,-65432.1875,250.125],"rotation":[3.125,27.432198,0],"fov":12.125})");
    CHECK(cam1.IsValid() && cam1->GetBoolField(TEXT("ok")));
    const std::string cam_id = cam1.IsValid() ? cam1->GetStringField(TEXT("camera_id")).Std() : std::string();
    CHECK(!cam_id.empty());

    auto snap1 = CallMcpJson89(srv, 2, "world_get_snapshot", "{}");
    CHECK(snap1.IsValid());
    FVector loc1{}, scl1{};
    FRotator rot1{};
    CHECK(FindActorInSnapshot(snap1, cam_id, loc1, rot1, scl1));
    CHECK(std::fabs(loc1.X - 123456.125) < 1e-6);
    CHECK(std::fabs(loc1.Y - (-65432.1875)) < 1e-6);
    CHECK(std::fabs(loc1.Z - 250.125) < 1e-6);
    CHECK(std::fabs(rot1.Pitch - 3.125) < 1e-4);
    CHECK(std::fabs(rot1.Yaw - 27.432198) < 1e-4);

    // 2. Second camera position 2.5 mm (0.25 cm) away: MUST remain distinct!
    auto cam2 = CallMcpJson89(srv, 3, "camera_set_view",
        R"({"location":[123456.375,-65432.1875,250.125],"rotation":[3.125,27.432198,0],"fov":12.125})");
    CHECK(cam2.IsValid() && cam2->GetBoolField(TEXT("ok")));

    auto snap2 = CallMcpJson89(srv, 4, "world_get_snapshot", "{}");
    CHECK(snap2.IsValid());
    FVector loc2{}, scl2{};
    FRotator rot2{};
    CHECK(FindActorInSnapshot(snap2, cam_id, loc2, rot2, scl2));
    CHECK(std::fabs(loc2.X - 123456.375) < 1e-6);
    CHECK(std::fabs(loc2.Y - (-65432.1875)) < 1e-6);
    CHECK(std::fabs(loc2.Z - 250.125) < 1e-6);
    CHECK(std::fabs((loc2.X - loc1.X) - 0.25) < 1e-6);

    // 3. Fixed-step 30 Hz world_tick (196 steps of 1/30 s) must match runtime float-step reference
    auto tick_res = CallMcpJson89(srv, 5, "world_tick", R"({"dt":0.03333333333333333,"steps":196})");
    CHECK(tick_res.IsValid() && tick_res->GetBoolField(TEXT("ok")));

    auto snap3 = CallMcpJson89(srv, 6, "world_get_snapshot", "{}");
    CHECK(snap3.IsValid());
    double ref_time = 0.0;
    const float step_f = static_cast<float>(0.03333333333333333);
    for (int i = 0; i < 196; ++i) ref_time += static_cast<double>(step_f);
    const double got_time = snap3.IsValid() ? snap3->GetNumberField(TEXT("time_seconds")) : 0.0;
    // Reference is ~6.533333674 s; the old 6-digit truncation bug produced ~6.5333271 s
    CHECK(std::fabs(got_time - ref_time) < 1e-6);
    CHECK(got_time > 6.533333);

    // 4. Nested playtest_run step also preserves sub-centimeter precision through direct object dispatch
    auto pt_res = CallMcpJson89(srv, 7, "playtest_run",
        R"({"steps":[{"op":"camera_set_view","location":[123456.625,-65432.1875,250.125],"rotation":[3.125,27.432198,0]}]})");
    CHECK(pt_res.IsValid() && pt_res->GetBoolField(TEXT("ok")));
    auto snap4 = CallMcpJson89(srv, 8, "world_get_snapshot", "{}");
    FVector loc4{}, scl4{};
    FRotator rot4{};
    CHECK(FindActorInSnapshot(snap4, cam_id, loc4, rot4, scl4));
    CHECK(std::fabs(loc4.X - 123456.625) < 1e-6);

    srv.Shutdown();
}

// ============================================================================
// Issue #90: glTF Active Scene, Repeated Mesh Nodes, Nested TRS/Matrix & Render Parity
// ============================================================================
OOO_TEST(Issue90_GltfRepeatedNodesNestedTrsMatrixNonDefaultSceneAndRenderParity) {
    const fs::path tmp_dir = fs::temp_directory_path() / ("ooo_issue90_" + Uuid7::New().ToString());
    const fs::path inst_gltf = tmp_dir / "instance.gltf";
    const fs::path baked_gltf = tmp_dir / "baked_control.gltf";
    const fs::path nested_gltf = tmp_dir / "nested_trs_matrix.gltf";
    const fs::path nondef_gltf = tmp_dir / "non_default_scene.gltf";

    // Exact Issue #90 fixture: parent node 0 -> child 1 [0,-108,0], child 2 [0,108,0], both referencing mesh 0
    {
        std::ostringstream ss;
        ss << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"children":[1,2]},{"name":"PanelLeft","mesh":0,"translation":[0,-108,0]},{"name":"PanelRight","mesh":0,"translation":[0,108,0]}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":0}]}],"materials":[{"name":"green","doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[0.0,1.0,0.0,1.0],"metallicFactor":0.0,"roughnessFactor":0.74}}],"buffers":[{"byteLength":108,"uri":"data:application/octet-stream;base64,)"
           << kSingleQuadBufferBase64
           << R"("}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":48,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":96,"byteLength":12,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,-80,-80],"max":[0,80,80]},{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},{"bufferView":2,"componentType":5123,"count":6,"type":"SCALAR"}]})";
        CHECK(WriteTextFile89(inst_gltf, ss.str()));
    }
    CHECK(WriteTextFile89(baked_gltf, MakeBakedDualQuadGltfJson()));

    // Nested TRS + column-major matrix fixture:
    // Node 0: T=(10,20,30), R=+90deg about Z [0,0,sin(45),cos(45)], S=(2,2,2)
    // Node 1: column-major matrix translating by (5,0,0)
    // Node 2: mesh 0 with T=(0,3,0)
    // Composed node local point (0,0,0) -> (5,3,0) -> scaled (10,6,0) -> R_90z (-6,10,0) -> + (10,20,30) = (4,30,30)
    // Plus import location (100,200,300) => expected world location (104,230,330), scale (2,2,2)
    {
        std::ostringstream ss;
        ss << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"translation":[10,20,30],"rotation":[0,0,0.7071067811865476,0.7071067811865476],"scale":[2,2,2],"children":[1]},{"matrix":[1,0,0,0, 0,1,0,0, 0,0,1,0, 5,0,0,1],"children":[2]},{"name":"NestedLeaf","mesh":0,"translation":[0,3,0]}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":0}]}],"materials":[{"name":"green","doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[0.0,1.0,0.0,1.0],"metallicFactor":0.0,"roughnessFactor":0.74}}],"buffers":[{"byteLength":108,"uri":"data:application/octet-stream;base64,)"
           << kSingleQuadBufferBase64
           << R"("}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":48,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":96,"byteLength":12,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,-80,-80],"max":[0,80,80]},{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},{"bufferView":2,"componentType":5123,"count":6,"type":"SCALAR"}]})";
        CHECK(WriteTextFile89(nested_gltf, ss.str()));
    }

    // Non-default active scene (scene=1) + mesh in inactive scene 0 + orphan mesh outside all scenes
    {
        std::ostringstream ss;
        ss << R"({"asset":{"version":"2.0"},"scene":1,"scenes":[{"name":"InactiveScene","nodes":[0]},{"name":"ActiveScene","nodes":[1,2]}],"nodes":[{"name":"Scene0Node","mesh":0,"translation":[999,0,0]},{"name":"Scene1A","mesh":1,"translation":[10,0,0]},{"name":"Scene1B","mesh":1,"translation":[-10,0,0]},{"name":"OrphanNode","mesh":2,"translation":[555,0,0]}],"meshes":[{"name":"Mesh0","primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":0}]},{"name":"Mesh1","primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":0}]},{"name":"Mesh2Orphan","primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,"material":0}]}],"materials":[{"name":"green","doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[0.0,1.0,0.0,1.0],"metallicFactor":0.0,"roughnessFactor":0.74}}],"buffers":[{"byteLength":108,"uri":"data:application/octet-stream;base64,)"
           << kSingleQuadBufferBase64
           << R"("}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":48,"byteLength":48,"target":34962},{"buffer":0,"byteOffset":96,"byteLength":12,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,-80,-80],"max":[0,80,80]},{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},{"bufferView":2,"componentType":5123,"count":6,"type":"SCALAR"}]})";
        CHECK(WriteTextFile89(nondef_gltf, ss.str()));
    }

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 640;
    cfg.height = 360;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // 1. Repeated mesh nodes at [0, 1200, 410] -> 1 mesh resource, 2 actors at [0,1092,410] and [0,1308,410]
    std::string inst_a_id, inst_b_id, shared_mesh_id;
    {
        auto r = CallMcpJson89(srv, 1, "asset_import",
            R"({"path":")" + Telemetry::EscapeJson(inst_gltf.string()) + R"(","spawn_into_world":true,"location":[0,1200,410]})");
        CHECK(r.IsValid() && r->GetBoolField(TEXT("ok")));
        const TArray<TSharedPtr<FJsonValue>>* meshes = nullptr;
        const TArray<TSharedPtr<FJsonValue>>* actors = nullptr;
        CHECK(r.IsValid() && r->TryGetArrayField(TEXT("static_mesh_ids"), meshes) && meshes && meshes->Num() == 1);
        CHECK(r.IsValid() && r->TryGetArrayField(TEXT("spawned_actor_ids"), actors) && actors && actors->Num() == 2);
        if (meshes && meshes->Num() == 1) shared_mesh_id = (*meshes)[0]->AsString().Std();
        if (actors && actors->Num() == 2) {
            inst_a_id = (*actors)[0]->AsString().Std();
            inst_b_id = (*actors)[1]->AsString().Std();
        }
        CHECK(inst_a_id != inst_b_id);

        // Both actors must share the exact same single UStaticMesh resource UUIDv7
        Uuid7 id_a, id_b, id_mesh;
        CHECK(Uuid7::FromString(inst_a_id, id_a) && Uuid7::FromString(inst_b_id, id_b) && Uuid7::FromString(shared_mesh_id, id_mesh));
        auto* aa = Cast<AActor>(ObjectRegistry::Get().FindObjectById(id_a));
        auto* ab = Cast<AActor>(ObjectRegistry::Get().FindObjectById(id_b));
        CHECK(aa && ab);
        if (aa && ab) {
            auto* smc_a = Cast<UStaticMeshComponent>(aa->RootComponent);
            auto* smc_b = Cast<UStaticMeshComponent>(ab->RootComponent);
            CHECK(smc_a && smc_b && smc_a->GetStaticMesh() && smc_b->GetStaticMesh());
            if (smc_a && smc_b && smc_a->GetStaticMesh() && smc_b->GetStaticMesh()) {
                CHECK_EQ(smc_a->GetStaticMesh()->ObjectId.ToString(), id_mesh.ToString());
                CHECK_EQ(smc_b->GetStaticMesh()->ObjectId.ToString(), id_mesh.ToString());
            }
        }

        auto snap = CallMcpJson89(srv, 2, "world_get_snapshot", "{}");
        FVector la{}, sa{}, lb{}, sb{};
        FRotator ra{}, rb{};
        CHECK(FindActorInSnapshot(snap, inst_a_id, la, ra, sa));
        CHECK(FindActorInSnapshot(snap, inst_b_id, lb, rb, sb));
        CHECK(std::fabs(la.X - 0.0) < 1e-4 && std::fabs(la.Y - 1092.0) < 1e-4 && std::fabs(la.Z - 410.0) < 1e-4);
        CHECK(std::fabs(lb.X - 0.0) < 1e-4 && std::fabs(lb.Y - 1308.0) < 1e-4 && std::fabs(lb.Z - 410.0) < 1e-4);
    }

    // 2. Baked control at [0, 1200, 190] + live Metal 3 render parity comparison (instanced upper vs baked lower)
    {
        auto r = CallMcpJson89(srv, 3, "asset_import",
            R"({"path":")" + Telemetry::EscapeJson(baked_gltf.string()) + R"(","spawn_into_world":true,"location":[0,1200,190]})");
        CHECK(r.IsValid() && r->GetBoolField(TEXT("ok")));
    }

    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        auto cam = CallMcpJson89(srv, 4, "camera_set_view",
            R"({"location":[-800,1200,300],"look_at":[0,1200,300],"fov":62,"bloom":0,"vignette":0})");
        CHECK(cam.IsValid() && cam->GetBoolField(TEXT("ok")));

        const fs::path png_out = tmp_dir / "instanced_vs_baked.png";
        for (int f = 0; f < 4; ++f) {
            auto cap = CallMcpJson89(srv, 10 + f, "render_frame_and_capture",
                R"({"output_path":")" + Telemetry::EscapeJson(png_out.string()) + R"("})");
            CHECK(cap.IsValid() && cap->GetBoolField(TEXT("ok")));
        }

        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        CHECK(srv.GetRenderer()->ReadbackRGBA8(rgba, w, h));
        CHECK(w == 640 && h == 360);

        auto measureGreenRowSpan = [&](int y0, int y1, int& out_min_x, int& out_max_x, int& out_center_green) {
            out_min_x = w;
            out_max_x = -1;
            out_center_green = 0;
            const int mid_x = w / 2;
            for (int y = y0; y <= y1; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t off = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
                    const int r8 = rgba[off + 0], g8 = rgba[off + 1], b8 = rgba[off + 2];
                    const bool is_green = (g8 > 100 && g8 > r8 + 40 && g8 > b8 + 40);
                    if (is_green) {
                        if (x < out_min_x) out_min_x = x;
                        if (x > out_max_x) out_max_x = x;
                        if (std::abs(x - mid_x) <= 4) ++out_center_green;
                    }
                }
            }
        };

        int top_min_x = 0, top_max_x = 0, top_mid_green = 0;
        int bot_min_x = 0, bot_max_x = 0, bot_mid_green = 0;
        // Upper band covers Z=410 instanced panels; lower band covers Z=190 baked control panels
        measureGreenRowSpan(40, h / 2 - 20, top_min_x, top_max_x, top_mid_green);
        measureGreenRowSpan(h / 2 + 20, h - 40, bot_min_x, bot_max_x, bot_mid_green);

        CHECK(top_max_x > top_min_x + 100);
        CHECK(bot_max_x > bot_min_x + 100);
        // Instanced horizontal X-span must match baked control closely, with a clean center gap on BOTH!
        CHECK(std::abs(top_min_x - bot_min_x) <= 6);
        CHECK(std::abs(top_max_x - bot_max_x) <= 6);
        CHECK_EQ(top_mid_green, 0);
        CHECK_EQ(bot_mid_green, 0);
    }

    // 3. Nested TRS + column-major matrix hierarchy
    {
        auto r = CallMcpJson89(srv, 20, "asset_import",
            R"({"path":")" + Telemetry::EscapeJson(nested_gltf.string()) + R"(","spawn_into_world":true,"location":[100,200,300]})");
        CHECK(r.IsValid() && r->GetBoolField(TEXT("ok")));
        const TArray<TSharedPtr<FJsonValue>>* actors = nullptr;
        CHECK(r.IsValid() && r->TryGetArrayField(TEXT("spawned_actor_ids"), actors) && actors && actors->Num() == 1);
        if (actors && actors->Num() == 1) {
            const std::string aid = (*actors)[0]->AsString().Std();
            auto snap = CallMcpJson89(srv, 21, "world_get_snapshot", "{}");
            FVector loc{}, scl{};
            FRotator rot{};
            CHECK(FindActorInSnapshot(snap, aid, loc, rot, scl));
            CHECK(std::fabs(loc.X - 104.0) < 1e-3);
            CHECK(std::fabs(loc.Y - 230.0) < 1e-3);
            CHECK(std::fabs(loc.Z - 330.0) < 1e-3);
            CHECK(std::fabs(scl.X - 2.0) < 1e-3 && std::fabs(scl.Y - 2.0) < 1e-3 && std::fabs(scl.Z - 2.0) < 1e-3);
        }
    }

    // 4. Non-default active scene (scene=1) & mesh outside active scene (scene 0 + orphan NOT spawned)
    {
        auto r = CallMcpJson89(srv, 22, "asset_import",
            R"({"path":")" + Telemetry::EscapeJson(nondef_gltf.string()) + R"(","spawn_into_world":true,"location":[0,0,0]})");
        CHECK(r.IsValid() && r->GetBoolField(TEXT("ok")));
        const TArray<TSharedPtr<FJsonValue>>* meshes = nullptr;
        const TArray<TSharedPtr<FJsonValue>>* actors = nullptr;
        CHECK(r.IsValid() && r->TryGetArrayField(TEXT("static_mesh_ids"), meshes) && meshes && meshes->Num() == 3);
        CHECK(r.IsValid() && r->TryGetArrayField(TEXT("spawned_actor_ids"), actors) && actors && actors->Num() == 2);
        CHECK_EQ(static_cast<int>(r->GetNumberField(TEXT("active_scene_index"))), 1);
        if (meshes && meshes->Num() == 3 && actors && actors->Num() == 2) {
            const std::string mesh1_id = (*meshes)[1]->AsString().Std();
            const std::string a0_id = (*actors)[0]->AsString().Std();
            const std::string a1_id = (*actors)[1]->AsString().Std();
            Uuid7 u0, u1;
            CHECK(Uuid7::FromString(a0_id, u0) && Uuid7::FromString(a1_id, u1));
            auto* act0 = Cast<AActor>(ObjectRegistry::Get().FindObjectById(u0));
            auto* act1 = Cast<AActor>(ObjectRegistry::Get().FindObjectById(u1));
            CHECK(act0 && act1);
            if (act0 && act1) {
                auto* c0 = Cast<UStaticMeshComponent>(act0->RootComponent);
                auto* c1 = Cast<UStaticMeshComponent>(act1->RootComponent);
                CHECK(c0 && c1 && c0->GetStaticMesh() && c1->GetStaticMesh());
                if (c0 && c1 && c0->GetStaticMesh() && c1->GetStaticMesh()) {
                    CHECK_EQ(c0->GetStaticMesh()->ObjectId.ToString(), mesh1_id);
                    CHECK_EQ(c1->GetStaticMesh()->ObjectId.ToString(), mesh1_id);
                }
            }
            auto snap = CallMcpJson89(srv, 23, "world_get_snapshot", "{}");
            FVector l0{}, s0{}, l1{}, s1{};
            FRotator r0{}, r1{};
            CHECK(FindActorInSnapshot(snap, a0_id, l0, r0, s0));
            CHECK(FindActorInSnapshot(snap, a1_id, l1, r1, s1));
            CHECK(std::fabs(l0.X - 10.0) < 1e-4 && std::fabs(l1.X - (-10.0)) < 1e-4);
        }
    }

    srv.Shutdown();
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}
