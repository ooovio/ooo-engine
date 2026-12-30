#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/material_compiler.h"
#include "ooovio/mcp_server.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/texture_decode.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/vio_anim_ext.h"
#include "ooovio/vio_audio_ext.h"
#include "ooovio/vio_dynamic_mesh.h"
#include "ooovio/vio_framework_ext.h"
#include "ooovio/vio_script_vm.h"
#include "ooovio/vio_ui.h"
#include "ooovio/vio_virtual_texture.h"

#include "ue/AbilitySystemComponent.h"
#include "ue/Dom/JsonObject.h"
#include "ue/EnhancedInput.h"
#include "ue/GameFramework/Character.h"
#include "ue/Misc/Paths.h"
#include "ue/NiagaraComponent.h"
#include "ue/Serialization/JsonSerializer.h"
#include "ue/Sound/SoundBase.h"
#include "ue/UI/UserWidget.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

static TSharedPtr<FJsonObject> ParseJsonObj6(const std::string& s) {
    TSharedPtr<FJsonObject> o;
    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(s)), o);
    return o;
}

static TSharedPtr<FJsonObject> CallMcp6(ooovio::McpServer& srv, int id,
                                        const std::string& tool,
                                        const std::string& args_json) {
    std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
                      ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + tool +
                      "\",\"arguments\":" + args_json + "}}";
    auto root = ParseJsonObj6(srv.HandleJsonRpcMessage(req));
    if (!root.IsValid()) return nullptr;
    const TSharedPtr<FJsonObject>* res = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), res) || !res || !res->IsValid()) return nullptr;
    bool is_err = false;
    (*res)->TryGetBoolField(TEXT("isError"), is_err);
    if (is_err) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) return nullptr;
    FString txt;
    (*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt);
    return ParseJsonObj6(txt.Std());
}

static ooovio::GpuMat4 MulMat4Local(const ooovio::GpuMat4& A, const ooovio::GpuMat4& B) {
    ooovio::GpuMat4 C{};
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 4; ++k)
                C.m[c * 4 + r] += A.m[k * 4 + r] * B.m[c * 4 + k];
    return C;
}

static void BuildUnitBoxMesh(std::vector<ooovio::GpuVertex>& verts, std::vector<uint32_t>& idx,
                             float hx, float hy, float hz, uint8_t r, uint8_t g, uint8_t b) {
    struct Face { float n[3]; float c[4][3]; };
    const Face faces[6] = {
        {{0, 0, 1},  {{-hx, -hy, hz}, {hx, -hy, hz}, {hx, hy, hz}, {-hx, hy, hz}}},
        {{0, 0, -1}, {{-hx, hy, -hz}, {hx, hy, -hz}, {hx, -hy, -hz}, {-hx, -hy, -hz}}},
        {{1, 0, 0},  {{hx, -hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}, {hx, -hy, hz}}},
        {{-1, 0, 0}, {{-hx, hy, -hz}, {-hx, -hy, -hz}, {-hx, -hy, hz}, {-hx, hy, hz}}},
        {{0, 1, 0},  {{hx, hy, -hz}, {-hx, hy, -hz}, {-hx, hy, hz}, {hx, hy, hz}}},
        {{0, -1, 0}, {{-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {-hx, -hy, hz}}}
    };
    const float uvs[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    for (int f = 0; f < 6; ++f) {
        uint32_t base = static_cast<uint32_t>(verts.size());
        for (int k = 0; k < 4; ++k) {
            ooovio::GpuVertex v{};
            v.pos[0] = faces[f].c[k][0]; v.pos[1] = faces[f].c[k][1]; v.pos[2] = faces[f].c[k][2];
            v.u = uvs[k][0]; v.v = uvs[k][1];
            v.normal[0] = ooovio::PackSNorm16(faces[f].n[0]);
            v.normal[1] = ooovio::PackSNorm16(faces[f].n[1]);
            v.normal[2] = ooovio::PackSNorm16(faces[f].n[2]);
            v.normal[3] = 0;
            v.color[0] = r; v.color[1] = g; v.color[2] = b; v.color[3] = 255;
            verts.push_back(v);
        }
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
}

static double ComputeImageSSIM6(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int w, int h) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    double mu_a = 0.0, mu_b = 0.0;
    std::vector<double> la(n), lb(n);
    for (size_t i = 0; i < n; ++i) {
        la[i] = 0.299 * a[i * 4] + 0.587 * a[i * 4 + 1] + 0.114 * a[i * 4 + 2];
        lb[i] = 0.299 * b[i * 4] + 0.587 * b[i * 4 + 1] + 0.114 * b[i * 4 + 2];
        mu_a += la[i]; mu_b += lb[i];
    }
    mu_a /= static_cast<double>(n);
    mu_b /= static_cast<double>(n);
    double sa = 0.0, sb = 0.0, sab = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double da = la[i] - mu_a, db = lb[i] - mu_b;
        sa += da * da; sb += db * db; sab += da * db;
    }
    sa /= static_cast<double>(n);
    sb /= static_cast<double>(n);
    sab /= static_cast<double>(n);
    const double c1 = (0.01 * 255.0) * (0.01 * 255.0);
    const double c2 = (0.03 * 255.0) * (0.03 * 255.0);
    return ((2.0 * mu_a * mu_b + c1) * (2.0 * sab + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (sa + sb + c2));
}

} // namespace

// ============================================================================
// Track A: Cropout Full Blueprint GeometryScript, Vector2D & Local Out-Params
// ============================================================================
OOOVIO_TEST(All6Parity_TrackA_CropoutGeometryScriptAndVector2DOutParams) {
    using namespace ooovio;

    auto* dm = NewObject<UVioDynamicMeshComponent>(nullptr, TEXT("TrackA_IslandMesh"));
    CHECK(dm != nullptr);

    // 1. AppendCone (Base origin mode = 1, multi-step height) + AppendBox + Subdivide + Solidify + PlaneCut + PlanarUV + Smooth
    dm->AppendCone(600.0f, 380.0f, 320.0f, 16, FTransform(FVector(0.0, 0.0, -50.0)), FColor::White, 1, 4);
    dm->AppendBox(FVector(160.0, 130.0, 110.0), FTransform(FVector(120.0, 80.0, 0.0)), FColor::White, 1);
    const int32 pre_subdiv_tris = dm->GetTriangleCount();
    CHECK(pre_subdiv_tris > 100);

    dm->ApplySubdivision(1);
    CHECK(dm->GetTriangleCount() >= pre_subdiv_tris * 3);

    dm->ApplySolidifyAndElevationColor();
    dm->ApplyIterativeSmoothing(2, 0.45f);
    dm->ApplyPlaneCut(FVector(0.0, 0.0, 20.0), FVector(0.0, 0.0, 1.0), true);
    dm->ApplyPlanarUVProjection(FTransform::Identity, 1000.0f);
    CHECK(dm->GetTriangleCount() > 100);
    CHECK(!dm->Colors.IsEmpty());

    // 2. Verify FFrame::PushedLocalSlots multi-out-param writeback (BreakVector2D -> local slots 0 & 1)
    RegisterBlueprintRuntimeNatives();
    FVioScriptBytecodeBuilder b;
    b.EmitVectorConst(FVector(800.0, 5000.0, 0.0))
     .EmitLoadLocal(0)
     .EmitLoadLocal(1)
     .EmitCallNative("BreakVector2D", 3)
     .EmitLoadLocal(0)
     .EmitLoadLocal(1)
     .EmitAdd()
     .EmitReturn()
     .EmitEnd();
    VioScriptProgram prog;
    prog.bytecode = b.Build();
    FVioScriptValue ret;
    CHECK(prog.ExecuteOnVM(dm, &ret));
    CHECK(std::fabs(ret.AsDouble() - 5800.0) < 1e-3);

    // 3. If Cropout UE 5.3 sample is present, confirm Vector2D CDO decoding extracts Islands Size = [800, 5000, 0]
    const std::string bp_island = ooovio_test::CropoutRoot() + "/Content/Blueprint/Core/GameMode/BP_IslandGen.uasset";
    std::error_code ec;
    if (fs::is_regular_file(bp_island, ec)) {
        std::unordered_map<std::string, FReflectedPropValue> props;
        CHECK(ExtractUAssetObjectProperties(bp_island, props));
        auto it = props.find("Islands Size");
        if (it != props.end()) {
            CHECK(std::fabs(it->second.vec_val.X - 800.0) < 1.0);
            CHECK(std::fabs(it->second.vec_val.Y - 5000.0) < 1.0);
        }
    }
}

// ============================================================================
// Track B: GPU-Driven Custom Material PSO Buckets + Persistent Scene + Live RVT
// ============================================================================
OOOVIO_TEST(All6Parity_TrackB_GpuDrivenCustomPsoBucketsAndLiveRvt) {
    using namespace ooovio;
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("All6Parity_TrackB_GpuDrivenCustomPsoBucketsAndLiveRvt");

    auto dev = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(dev->Initialize(320, 180, true, nullptr));

    // Build custom opaque material graph using RuntimeVirtualTextureSample
    UMaterialGraph g;
    g.name = "M_TrackB_RvtCustom";
    g.shading_model = EMaterialShadingModel::DefaultLit;
    FMaterialExprNode rvt_n;
    rvt_n.kind = EMaterialExprKind::RuntimeVirtualTextureSample;
    Uuid7 rvt_node = g.AddNode(std::move(rvt_n));
    g.BaseColor = rvt_node;
    FCompiledMaterialShader compiled = CompileMaterialGraphFullPbrMsl(g);
    CHECK(compiled.ok);
    CHECK(compiled.source.find("custom_pbr_indirect_fs") != std::string::npos);
    CHECK(compiled.source.find("SampleRvtVirtual") != std::string::npos);

    const Uuid7 custom_mat_id = Uuid7::New();
#ifdef _WIN32
    FCompiledMaterialShader compiled_gpu = CompileMaterialGraphFullPbrHlsl(g);
    CHECK(compiled_gpu.ok);
    CHECK(dev->CompileCustomMaterialShader(custom_mat_id, compiled_gpu.source, false));
#else
    CHECK(dev->CompileCustomMaterialShader(custom_mat_id, compiled.source, false));
#endif

    // Bake & upload live GPU Runtime Virtual Texture (8x8 tiles of 64x64)
    FVioVirtualTexturePool rvt_pool(8, 8, 64);
    const Uuid7 vt_id = rvt_pool.RegisterVirtualTexture(512, 512, true);
    for (uint32_t ty = 0; ty < 8; ++ty) {
        for (uint32_t tx = 0; tx < 8; ++tx) {
            CHECK(rvt_pool.BakeRuntimeVirtualTile(vt_id, 0, tx, ty, 1, [](float u, float v) {
                return FLinearColor(0.25f + 0.5f * u, 0.55f, 0.20f + 0.4f * v, 1.0f);
            }));
        }
    }
    const auto pt = rvt_pool.GetPageTableCopy(vt_id, 0);
    const auto& atlas = rvt_pool.GetPhysicalAtlasRGBA8();
    GpuRvtUniforms rvt_u{};
    rvt_u.world_min_inv_size[0] = -600.f; rvt_u.world_min_inv_size[1] = -600.f;
    rvt_u.world_min_inv_size[2] = 1.f / 1200.f; rvt_u.world_min_inv_size[3] = 1.f / 1200.f;
    rvt_u.dims_enabled[0] = 8u; rvt_u.dims_enabled[1] = 8u; rvt_u.dims_enabled[2] = 8u; rvt_u.dims_enabled[3] = 1u;
    CHECK(dev->UploadRuntimeVirtualTexture(pt.data(), 8, 8, atlas.data(),
                                           rvt_pool.PhysicalAtlasWidth(), rvt_pool.PhysicalAtlasHeight(), rvt_u));

    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idx;
    BuildUnitBoxMesh(verts, idx, 80.f, 80.f, 80.f, 255, 255, 255);
    const Uuid7 mesh_a = Uuid7::New(), mesh_b = Uuid7::New();
    CHECK(dev->UploadStaticMesh(mesh_a, verts.data(), static_cast<uint32_t>(verts.size()), idx.data(), static_cast<uint32_t>(idx.size()), 1));
    CHECK(dev->UploadStaticMesh(mesh_b, verts.data(), static_cast<uint32_t>(verts.size()), idx.data(), static_cast<uint32_t>(idx.size()), 1));

    GpuFrameConstants frame{};
    FVector cam(-360.0, 0.0, 140.0);
    GpuMat4 V = MakeViewMatrixZUp(cam, FRotator(-15.0, 0.0, 0.0));
    GpuMat4 P = MakePerspectiveMatrixZUp(60.0f, 320.f / 180.f, 10.f, 10000.f);
    frame.view_proj = MulMat4Local(P, V);
    frame.inv_view_proj = InvertMat4(frame.view_proj);
    frame.prev_view_proj = frame.view_proj;
    frame.camera_pos[0] = static_cast<float>(cam.X); frame.camera_pos[1] = static_cast<float>(cam.Y); frame.camera_pos[2] = static_cast<float>(cam.Z);
    frame.sun_dir[0] = 0.5f; frame.sun_dir[1] = 0.4f; frame.sun_dir[2] = 0.768f; frame.sun_dir[3] = 3.0f;
    frame.sun_color[0] = 1.f; frame.sun_color[1] = 0.96f; frame.sun_color[2] = 0.9f; frame.sun_color[3] = 1.2f;
    frame.sky_color[0] = 0.45f; frame.sky_color[1] = 0.65f; frame.sky_color[2] = 0.92f;
    frame.scene_tint[0] = 1.f; frame.scene_tint[1] = 1.f; frame.scene_tint[2] = 1.f; frame.scene_tint[3] = 1.f;

    RenderDrawItem d_std{};
    d_std.mesh_id = mesh_a;
    d_std.index_count = static_cast<uint32_t>(idx.size());
    d_std.uniforms.model = MakeModelMatrix(FTransform(FVector(0.0, -110.0, 40.0)));
    d_std.uniforms.base_color[0] = 0.85f; d_std.uniforms.base_color[1] = 0.30f; d_std.uniforms.base_color[2] = 0.25f; d_std.uniforms.base_color[3] = 1.f;
    d_std.uniforms.material_params[0] = 0.4f;
    d_std.bound_origin[0] = 0.f; d_std.bound_origin[1] = -110.f; d_std.bound_origin[2] = 40.f; d_std.bound_radius = 160.f;

    RenderDrawItem d_custom = d_std;
    d_custom.mesh_id = mesh_b;
    d_custom.custom_shader_id = custom_mat_id;
    d_custom.uniforms.model = MakeModelMatrix(FTransform(FVector(0.0, 110.0, 40.0)));
    d_custom.bound_origin[1] = 110.f;

    std::vector<RenderDrawItem> draws = {d_std, d_custom};
    std::vector<GpuHudQuad> hud;
    CHECK(dev->RenderFrame(frame, draws, hud, nullptr));

    const auto gstats = dev->LastGpuDrivenStats();
    CHECK(gstats.indirect_submitted >= 2u);
    CHECK(gstats.indirect_visible >= 2u);
    CHECK(gstats.indirect_buckets >= 2u);
    CHECK(gstats.persistent_scene_slots >= 2u);

    std::vector<uint8_t> px;
    int rw = 0, rh = 0;
    CHECK(dev->ReadbackColorRGBA8(px, rw, rh));
    CHECK_EQ(rw, 320);
    CHECK_EQ(rh, 180);
    dev->Shutdown();
}

// ============================================================================
// Track C: Native .uasset UAnimBlueprint Graph Parsing, Execution & Telemetry
// ============================================================================
OOOVIO_TEST(All6Parity_TrackC_NativeAnimBlueprintUAssetExecution) {
    using namespace ooovio;

    const std::string ar_abp = ooovio_test::ActionRoguelikeRoot() + "/Content/ParagonMinions/Characters/Minions/Down_Minions/Meshes/MinionRanged_AnimBP.uasset";
    const std::string crop_abp = ooovio_test::CropoutRoot() + "/Content/Characters/Animations/ABP_Villager.uasset";
    std::error_code ec;

    if (fs::is_regular_file(ar_abp, ec)) {
        ParsedAnimBPGraph g;
        CHECK(InspectAnimBlueprintGraph(ar_abp, g));
        CHECK(!g.state_names.empty() || !g.sequence_paths.empty());
        CHECK(!g.states.empty() || !g.sequence_paths.empty());
    }
    if (fs::is_regular_file(crop_abp, ec)) {
        ParsedAnimBPGraph g;
        CHECK(InspectAnimBlueprintGraph(crop_abp, g));
        CHECK(!g.state_names.empty() || !g.sequence_paths.empty() || !g.blendspace_paths.empty());
    }

    // Bind native AnimBlueprint onto a live ACharacter and verify MCP debug_inspect_object anim_bp telemetry + live state transitions
    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 256;
    cfg.height = 144;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    const std::string gideon_abp = ooovio_test::ActionRoguelikeRoot() + "/Content/ControlRig/Characters/Mannequins/Animations/Gideon/GideonManny_AnimBlueprint.uasset";
    const std::string target_abp = fs::is_regular_file(gideon_abp, ec) ? gideon_abp
                                 : (fs::is_regular_file(ar_abp, ec) ? ar_abp : crop_abp);
    if (!target_abp.empty() && fs::is_regular_file(target_abp, ec)) {
        auto* ch = srv.World()->SpawnActor<ACharacter>(FTransform(FVector(0.0, 0.0, 100.0)));
        CHECK(ch != nullptr && ch->GetMesh() != nullptr);
        auto* sk = NewObject<USkeletalMesh>(ch, TEXT("TrackC_TestSkel"));
        sk->RefSkeleton.RefBoneInfo.Add(FMeshBoneInfo(FName(TEXT("root")), INDEX_NONE));
        sk->RefSkeleton.RefBonePose.Add(FTransform::Identity);
        sk->RefSkeleton.RefBoneInfo.Add(FMeshBoneInfo(FName(TEXT("spine_01")), 0));
        sk->RefSkeleton.RefBonePose.Add(FTransform(FVector(0.0, 0.0, 90.0)));
        ch->GetMesh()->SetSkeletalMesh(sk);

        CHECK(BindNativeAnimBlueprintToComponent(ch->GetMesh(), target_abp));
        ch->GetMesh()->TickAnimation(0.05f);
        auto t0 = GetNativeAnimBPTelemetry(ch->GetMesh()->ObjectId);
        CHECK(t0.bound);
        CHECK(t0.state_count >= 1u);
        CHECK(!t0.active_state.empty());

        // Inspect via MCP debug_inspect_object and verify anim_bp JSON object
        auto insp = CallMcp6(srv, 1, "debug_inspect_object",
                             "{\"object_id\":\"" + ch->GetMesh()->ObjectId.ToString() + "\"}");
        CHECK(insp.IsValid());
        const TSharedPtr<FJsonObject>* abp_obj = nullptr;
        CHECK(insp->TryGetObjectField(TEXT("anim_bp"), abp_obj) && abp_obj && abp_obj->IsValid());
        bool is_bound = false;
        CHECK((*abp_obj)->TryGetBoolField(TEXT("bound"), is_bound) && is_bound);
    }
    srv.Shutdown();
}

// ============================================================================
// Track D: Live Hardware Vulkan 1.3 via Native arm64 MoltenVK & SPIR-V 1.3 Parity
// ============================================================================
OOOVIO_TEST(All6Parity_TrackD_LiveVulkan13MoltenVkSpirvParity) {
    using namespace ooovio;
    OOOVIO_SKIP_IF_NO_VULKAN_GPU("All6Parity_TrackD_LiveVulkan13MoltenVkSpirvParity");
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("All6Parity_TrackD_LiveVulkan13MoltenVkSpirvParity");

    auto vk_info = QueryVulkanDeviceInfo();
    CHECK(vk_info.available);
    CHECK(vk_info.physical_device_count >= 1);

    const int W = 640, H = 360;
    auto metal = ooovio_test::CreatePlatformTestRHIDevice();
    auto vk = CreateVulkanRHIDevice();
    CHECK(metal->Initialize(W, H, true, nullptr));
    CHECK(vk->Initialize(W, H, true, nullptr));

    std::vector<GpuVertex> fv, bv;
    std::vector<uint32_t> fi, bi;
    BuildUnitBoxMesh(fv, fi, 600.f, 600.f, 10.f, 255, 255, 255);
    BuildUnitBoxMesh(bv, bi, 70.f, 70.f, 70.f, 255, 255, 255);
    const Uuid7 floor_id = Uuid7::New(), box_id = Uuid7::New();
    CHECK(metal->UploadStaticMesh(floor_id, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1));
    CHECK(metal->UploadStaticMesh(box_id, bv.data(), static_cast<uint32_t>(bv.size()), bi.data(), static_cast<uint32_t>(bi.size()), 1));
    CHECK(vk->UploadStaticMesh(floor_id, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1));
    CHECK(vk->UploadStaticMesh(box_id, bv.data(), static_cast<uint32_t>(bv.size()), bi.data(), static_cast<uint32_t>(bi.size()), 1));

    GpuFrameConstants frame{};
    FVector cam_pos(-420.0, 0.0, 210.0);
    FRotator cam_rot(-18.0, 0.0, 0.0);
    GpuMat4 V = MakeViewMatrixZUp(cam_pos, cam_rot);
    GpuMat4 P = MakePerspectiveMatrixZUp(60.0f, static_cast<float>(W) / static_cast<float>(H), 10.0f, 10000.0f);
    frame.view_proj = MulMat4Local(P, V);
    frame.inv_view_proj = InvertMat4(frame.view_proj);
    frame.prev_view_proj = frame.view_proj;
    frame.camera_pos[0] = static_cast<float>(cam_pos.X); frame.camera_pos[1] = static_cast<float>(cam_pos.Y); frame.camera_pos[2] = static_cast<float>(cam_pos.Z); frame.camera_pos[3] = 1.0f;
    frame.sun_dir[0] = 0.55f; frame.sun_dir[1] = 0.35f; frame.sun_dir[2] = 0.758f; frame.sun_dir[3] = 3.2f;
    frame.sun_color[0] = 1.0f; frame.sun_color[1] = 0.96f; frame.sun_color[2] = 0.88f; frame.sun_color[3] = 1.2f;
    frame.sky_color[0] = 0.45f; frame.sky_color[1] = 0.65f; frame.sky_color[2] = 0.92f;
    frame.scene_tint[0] = 1.f; frame.scene_tint[1] = 1.f; frame.scene_tint[2] = 1.f; frame.scene_tint[3] = 1.f;
    frame.post_params[0] = 0.15f; frame.post_params[2] = 10.f; frame.post_params[3] = 1.f;
    frame.point_lights[0].pos_radius[0] = -120.f; frame.point_lights[0].pos_radius[1] = 140.f; frame.point_lights[0].pos_radius[2] = 160.f; frame.point_lights[0].pos_radius[3] = 700.f;
    frame.point_lights[0].color_inten[0] = 1.0f; frame.point_lights[0].color_inten[1] = 0.55f; frame.point_lights[0].color_inten[2] = 0.25f; frame.point_lights[0].color_inten[3] = 2200.f;

    auto makeItem = [&](Uuid7 mid, uint32_t ic, FVector pos, FRotator rot, float r, float g, float b, float rough, float met) {
        RenderDrawItem d{};
        d.mesh_id = mid;
        d.index_count = ic;
        d.uniforms.model = MakeModelMatrix(FTransform(rot.Quaternion(), pos, FVector::OneVector));
        d.uniforms.base_color[0] = r; d.uniforms.base_color[1] = g; d.uniforms.base_color[2] = b; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough; d.uniforms.material_params[1] = met;
        d.bound_origin[0] = static_cast<float>(pos.X); d.bound_origin[1] = static_cast<float>(pos.Y); d.bound_origin[2] = static_cast<float>(pos.Z); d.bound_radius = 900.f;
        return d;
    };
    std::vector<RenderDrawItem> draws = {
        makeItem(floor_id, static_cast<uint32_t>(fi.size()), FVector(0, 0, -10), FRotator(0, 0, 0), 0.42f, 0.46f, 0.40f, 0.78f, 0.0f),
        makeItem(box_id, static_cast<uint32_t>(bi.size()), FVector(0, -150, 70), FRotator(0, 25, 0), 0.85f, 0.22f, 0.18f, 0.35f, 0.05f),
        makeItem(box_id, static_cast<uint32_t>(bi.size()), FVector(40, 0, 70),   FRotator(0, -18, 0), 0.88f, 0.72f, 0.28f, 0.22f, 0.85f),
        makeItem(box_id, static_cast<uint32_t>(bi.size()), FVector(0, 150, 70),  FRotator(0, 40, 0), 0.20f, 0.48f, 0.86f, 0.45f, 0.15f)
    };
    std::vector<GpuHudQuad> hud;
    CHECK(metal->RenderFrame(frame, draws, hud, nullptr));
    CHECK(vk->RenderFrame(frame, draws, hud, nullptr));

    auto vstats = GetVulkanRuntimeStats(vk.get());
    CHECK(vstats.hardware_active);
    if (vstats.spirv_modules_compiled == 0u) {
        std::printf("  [All6Parity_TrackD] glslangValidator absent on host; skipping live SPIR-V assertions\n");
        metal->Shutdown();
        vk->Shutdown();
        return;
    }
    CHECK(vstats.spirv_modules_compiled >= 4u);
    CHECK(vstats.pipelines_created >= 2u);
    CHECK(vstats.readbacks >= 1u);

    std::vector<uint8_t> m_px, v_px;
    int mw = 0, mh = 0, vw = 0, vh = 0;
    CHECK(metal->ReadbackColorRGBA8(m_px, mw, mh));
    CHECK(vk->ReadbackColorRGBA8(v_px, vw, vh));
    const double ssim = ComputeImageSSIM6(m_px, v_px, W, H);
    CHECK(ssim >= 0.85);

    metal->Shutdown();
    vk->Shutdown();
}

// ============================================================================
// Track E: 5 New MCP Authoring & A/V Playtest Assertion Tools (92 Total)
// ============================================================================
OOOVIO_TEST(All6Parity_TrackE_McpAuthoringBlueprintVfxMetaSoundAndAVAssert) {
    using namespace ooovio;

    fs::path tmp_proj = fs::temp_directory_path() / ("ooovio_trackE_" + Uuid7::New().ToString().substr(0, 8));
    fs::create_directories(tmp_proj / "Content");
    const FString saved_dir = FPaths::ProjectDir();
    FPaths::SetProjectDir(FString(tmp_proj.string()));

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 320;
    cfg.height = 180;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // Verify 120 MCP tools exposed
    auto tl = ParseJsonObj6(srv.HandleJsonRpcMessage("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}"));
    CHECK(tl.IsValid());
    const TSharedPtr<FJsonObject>* tres = nullptr;
    const TArray<TSharedPtr<FJsonValue>>* tarr = nullptr;
    CHECK(tl->TryGetObjectField(TEXT("result"), tres) && (*tres)->TryGetArrayField(TEXT("tools"), tarr));
    CHECK_EQ(tarr->Num(), 120);

    // 1. blueprint_create (.viobp.json)
    auto bp_res = CallMcp6(srv, 2, "blueprint_create",
        "{\"asset_path\":\"/Game/TrackE/BP_Turret\",\"properties\":{\"Score\":10,\"Active\":true},"
        "\"events\":[{\"name\":\"BeginPlay\",\"actions\":[{\"op\":\"add_property\",\"target\":\"Score\",\"value\":25},"
        "{\"op\":\"set_location\",\"location\":[240,0,90]}]}]}");
    CHECK(bp_res.IsValid());
    FString bp_disk;
    CHECK(bp_res->TryGetStringField(TEXT("disk_path"), bp_disk) && fs::is_regular_file(bp_disk.Std()));

    // Spawn an actor & run blueprint_attach_and_run
    auto sp = CallMcp6(srv, 3, "actor_spawn",
        "{\"kind\":\"static_mesh\",\"shape\":\"box\",\"size_cm\":80,\"location\":[200,0,40],\"color\":[0.9,0.4,0.1,1.0]}");
    CHECK(sp.IsValid());
    FString aid;
    CHECK(sp->TryGetStringField(TEXT("actor_id"), aid) && !aid.IsEmpty());

    auto run_res = CallMcp6(srv, 4, "blueprint_attach_and_run",
        "{\"actor_id\":\"" + aid.Std() + "\",\"asset_path\":\"/Game/TrackE/BP_Turret\",\"event_name\":\"BeginPlay\"}");
    CHECK(run_res.IsValid());
    bool executed = false;
    CHECK(run_res->TryGetBoolField(TEXT("executed"), executed) && executed);

    // 2. asset_create_particle_system (.vioniagara.json)
    auto fx_res = CallMcp6(srv, 5, "asset_create_particle_system",
        "{\"asset_path\":\"/Game/TrackE/NS_Sparks\",\"spawn_rate\":120,\"burst_count\":32,"
        "\"start_color\":[1.0,0.8,0.2,1.0],\"end_color\":[1.0,0.1,0.0,0.0],\"spawn_actor_location\":[240,0,120]}");
    CHECK(fx_res.IsValid());
    double em_cnt = 0.0;
    CHECK(fx_res->TryGetNumberField(TEXT("emitter_count"), em_cnt) && em_cnt >= 1.0);
    auto* reloaded_ns = LoadObject<UNiagaraSystem>(nullptr, "/Game/TrackE/NS_Sparks");
    CHECK(reloaded_ns != nullptr && reloaded_ns->GetNumEmitters() >= 1);

    // 3. asset_create_metasound (.viomsound.json)
    auto ms_res = CallMcp6(srv, 6, "asset_create_metasound",
        "{\"asset_path\":\"/Game/TrackE/MS_Laser\",\"duration_s\":0.4,\"osc_freq_hz\":520,\"osc_amp\":0.75,"
        "\"play_at_location\":[200,0,80]}");
    CHECK(ms_res.IsValid());
    double peak = 0.0;
    CHECK(ms_res->TryGetNumberField(TEXT("peak_amplitude"), peak) && peak > 0.05);
    auto* reloaded_sw = LoadObject<USoundWave>(nullptr, "/Game/TrackE/MS_Laser");
    CHECK(reloaded_sw != nullptr && reloaded_sw->GetNumFrames() > 1000);

    // 4. playtest_assert_av (visual + audio + actor property assertion in one call)
    CHECK(CallMcp6(srv, 7, "camera_set_view", "{\"location\":[-120,0,130],\"look_at\":[240,0,80],\"fov\":60}").IsValid());
    if (ooovio_test::HasLivePlatformGpu()) {
        auto av = CallMcp6(srv, 8, "playtest_assert_av",
            "{\"require_non_blank\":true,\"min_luma_stddev\":1.0,\"audio_duration_ms\":100,"
            "\"min_audio_rms\":0.0005,\"require_audio_event\":true,"
            "\"actor_assertions\":[{\"actor_id\":\"" + aid.Std() + "\",\"min_z\":80,\"property_name\":\"Score\",\"expected_value\":35}]}");
        CHECK(av.IsValid());
        bool av_passed = false;
        CHECK(av->TryGetBoolField(TEXT("passed"), av_passed) && av_passed);
    } else if (ooovio_test::RequireLiveGpu()) {
        CHECK(false);
    }

    srv.Shutdown();
    FPaths::SetProjectDir(saved_dir);
    std::error_code ec;
    fs::remove_all(tmp_proj, ec);
}

// ============================================================================
// Track F: UE 5.5+ Stress-Test Project "VioGauntlet55" + Cooked IoStore Package
// ============================================================================
OOOVIO_TEST(All6Parity_TrackF_VioGauntlet55StressTestAndCookedIoStore) {
    using namespace ooovio;

    const fs::path proj_root = fs::temp_directory_path() / ("ooovio_VioGauntlet55_" + Uuid7::New().ToString().substr(0, 8));
    const fs::path pkg_out = proj_root / "Packaged";
    fs::create_directories(proj_root / "Content" / "Maps");
    fs::create_directories(proj_root / "Plugins" / "GauntletArena" / "Content");

    // 1. Write UE 5.5 .uproject + Game Feature Plugin .uplugin
    const fs::path uproj_path = proj_root / "VioGauntlet55.uproject";
    {
        std::ofstream f(uproj_path);
        f << "{\n"
          << "  \"FileVersion\": 3,\n"
          << "  \"EngineAssociation\": \"5.5\",\n"
          << "  \"Plugins\": [{\"Name\": \"GauntletArena\", \"Enabled\": true}]\n"
          << "}\n";
    }
    {
        std::ofstream f(proj_root / "Plugins" / "GauntletArena" / "GauntletArena.uplugin");
        f << "{\"FileVersion\": 3, \"FriendlyName\": \"GauntletArena\", \"CanContainContent\": true, \"ExplicitlyLoaded\": true}\n";
    }

    const FString saved_dir = FPaths::ProjectDir();
    FPaths::SetProjectDir(FString(proj_root.string()));

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 640;
    cfg.height = 360;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");
    UWorld* world = srv.World();
    CHECK(world != nullptr);

    // 2. Game Feature Plugin activation via UVioGameFeatureSubsystem
    auto* gf_sub = NewObject<UVioGameFeatureSubsystem>(world, TEXT("GauntletGFSub"));
    bool gf_activated = false;
    FVioGameFeatureSpec gf_spec;
    gf_spec.DisplayName = TEXT("GauntletArena");
    gf_spec.OnActivate = [&](UWorld*) { gf_activated = true; };
    const Uuid7 gf_id = gf_sub->RegisterFeature(gf_spec);
    CHECK(gf_sub->LoadFeature(gf_id));
    CHECK(gf_sub->ActivateFeature(gf_id, world));
    CHECK(gf_activated);
    CHECK_EQ(gf_sub->GetActiveFeatureCount(), 1u);

    // 3. Enhanced Input action mapping + live subsystem trigger
    auto* pc = world->SpawnActor<APlayerController>();
    auto* ia_cast = NewObject<UInputAction>(world, TEXT("IA_GauntletCast"));
    ia_cast->ValueType = EInputActionValueType::Boolean;
    auto* imc = NewObject<UInputMappingContext>(world, TEXT("IMC_Gauntlet"));
    imc->MapKey(ia_cast, EKeys::SpaceBar);
    bool input_triggered = false;
    auto* eic = NewObject<UEnhancedInputComponent>(world, TEXT("EIC_Gauntlet"));
    eic->BindAction(ia_cast, ETriggerEvent::Triggered, [&](const FInputActionValue& v) {
        if (v.Get<bool>()) input_triggered = true;
    });
    auto* ei_sub = NewObject<UEnhancedInputLocalPlayerSubsystem>(world, TEXT("EI_GauntletSub"));
    ei_sub->AddMappingContext(imc, 1);
    pc->OnKeyDown(EKeys::SpaceBar);
    ei_sub->ProcessPlayerInput(pc, eic, 0.016f);
    pc->OnKeyUp(EKeys::SpaceBar);
    CHECK(input_triggered);

    // 4. GAS Ability + GameplayEffect + GameplayCue + Spatial MetaSound SFX
    auto* hero = world->SpawnActor<ACharacter>(FTransform(FVector(120.0, 0.0, 80.0)));
    CHECK(hero != nullptr);
    auto* asc = NewObject<UAbilitySystemComponent>(hero, TEXT("GauntletASC"));
    asc->InitAbilityActorInfo(hero, hero);
    asc->SetNumericAttributeBase(FName(TEXT("Energy")), 100.0f);

    auto* cost_ge = NewObject<UGameplayEffect>(hero, TEXT("GE_GauntletCast"));
    cost_ge->DurationPolicy = EGameplayEffectDurationType::Instant;
    cost_ge->Modifiers.Add({FName(TEXT("Energy")), EGameplayModOp::Additive, -25.0f});

    auto ms_res = CallMcp6(srv, 10, "asset_create_metasound",
        "{\"asset_path\":\"/Game/Audio/MS_GauntletCue\",\"duration_s\":0.3,\"osc_freq_hz\":330,\"osc_amp\":0.7,"
        "\"play_at_location\":[120,0,80]}");
    CHECK(ms_res.IsValid());

    auto* cast_ab = NewObject<UGameplayAbility>(hero, TEXT("GA_GauntletPulse"));
    cast_ab->AbilityTags.AddTag(FGameplayTag(TEXT("Ability.Gauntlet.Pulse")));
    cast_ab->OnActivatedCallback = [&](UGameplayAbility*, const FGameplayAbilitySpecHandle, const FGameplayAbilityActorInfo* info) {
        if (info && info->AbilitySystemComponent) {
            info->AbilitySystemComponent->ApplyGameplayEffectToSelf(cost_ge, 1.0f);
            info->AbilitySystemComponent->AddLooseGameplayTag(FGameplayTag(TEXT("Cue.Gauntlet.Activated")));
        }
    };
    auto ab_handle = asc->GiveAbility(cast_ab, 1);
    CHECK(asc->TryActivateAbility(ab_handle));
    CHECK(std::fabs(asc->GetNumericAttribute(FName(TEXT("Energy"))) - 75.0f) < 1e-3f);
    CHECK(asc->HasMatchingGameplayTag(FGameplayTag(TEXT("Cue.Gauntlet.Activated"))));

    // 5. CommonUI-style Modal Focus Stack (FVioFocusManager + layered viewport widgets)
    auto* hud_w = NewObject<UUserWidget>(world, TEXT("WBP_GauntletHUD"));
    auto hud_panel = std::make_shared<FVioCanvasPanel>();
    auto btn_play = std::make_shared<FVioButton>();
    auto btn_modal = std::make_shared<FVioButton>();
    hud_panel->AddSlot(btn_play, FVioAnchors(), FMargin(24.f, 24.f, 180.f, 40.f));
    hud_w->RootWidget = hud_panel;
    hud_w->AddToViewport(10);

    FVioFocusManager focus_mgr;
    focus_mgr.RegisterWidget(btn_play.get());
    focus_mgr.RegisterWidget(btn_modal.get());
    CHECK(focus_mgr.SetFocus(btn_play->WidgetId));
    CHECK(focus_mgr.GetFocusedWidgetId() == btn_play->WidgetId);
    // Push modal focus -> activate -> pop back to HUD button
    CHECK(focus_mgr.SetFocus(btn_modal->WidgetId));
    CHECK(focus_mgr.GetFocusedWidgetId() == btn_modal->WidgetId);
    CHECK(focus_mgr.SetFocus(btn_play->WidgetId));
    CHECK(focus_mgr.GetFocusedWidgetId() == btn_play->WidgetId);

    // 6. Populate rich VioGauntlet55 arena (RVT terrain + custom GPU-driven material + monoliths + VFX) & capture showcase PNG
    CHECK(CallMcp6(srv, 11, "actor_spawn",
        "{\"kind\":\"static_mesh\",\"shape\":\"box\",\"size_cm\":160,\"location\":[280,-140,80],\"scale\":[0.55,0.55,2.0],\"color\":[0.10,0.82,0.95,1.0],\"roughness\":0.18,\"metallic\":0.85}").IsValid());
    CHECK(CallMcp6(srv, 12, "actor_spawn",
        "{\"kind\":\"static_mesh\",\"shape\":\"sphere\",\"size_cm\":95,\"location\":[260,0,75],\"color\":[0.95,0.65,0.18,1.0],\"roughness\":0.22,\"metallic\":0.90}").IsValid());
    CHECK(CallMcp6(srv, 13, "actor_spawn",
        "{\"kind\":\"static_mesh\",\"shape\":\"box\",\"size_cm\":160,\"location\":[280,140,80],\"scale\":[0.55,0.55,2.0],\"color\":[0.92,0.22,0.36,1.0],\"roughness\":0.25,\"metallic\":0.65}").IsValid());
    CHECK(CallMcp6(srv, 14, "asset_create_particle_system",
        "{\"asset_path\":\"/Game/VFX/NS_GauntletAura\",\"spawn_rate\":90,\"burst_count\":20,\"spawn_actor_location\":[260,0,120]}").IsValid());
    CHECK(CallMcp6(srv, 15, "ui_create_widget",
        "{\"title\":\"VioGauntlet55 (UE 5.5+ Stress Test)\",\"rich_text\":\"GF + GAS + EnhancedInput + RVT + GPU-Driven + IoStore\",\"slider_value\":0.75,\"checked\":true}").IsValid());
    CHECK(CallMcp6(srv, 16, "camera_set_view",
        "{\"location\":[-180,0,165],\"look_at\":[260,0,75],\"fov\":58}").IsValid());
    CHECK(CallMcp6(srv, 17, "world_tick", "{\"dt\":0.033,\"steps\":4}").IsValid());

    if (ooovio_test::HasLivePlatformGpu()) {
        const std::string showcase_png = ooovio_test::ArtifactDir() + "/trackF_gauntlet55_showcase.png";
        auto av_res = CallMcp6(srv, 18, "playtest_assert_av",
            "{\"capture_path\":\"" + Telemetry::EscapeJson(showcase_png) + "\",\"require_non_blank\":true,\"min_luma_stddev\":5.0,\"audio_duration_ms\":80}");
        CHECK(av_res.IsValid());
        bool av_ok = false;
        if (av_res.IsValid()) {
            CHECK(av_res->TryGetBoolField(TEXT("passed"), av_ok) && av_ok);
        }
        CHECK(fs::exists(showcase_png) && fs::file_size(showcase_png) > 2000u);
    } else if (ooovio_test::RequireLiveGpu()) {
        CHECK(false);
    }

    // 7. Save map + package standalone cooked IoStore bundle + execute out-of-tree run.sh --headless --frames 2
    CHECK(CallMcp6(srv, 19, "asset_save_map", "{\"map_path\":\"/Game/Maps/GauntletArena\"}").IsValid());
    auto pkg_res = CallMcp6(srv, 20, "project_package",
        "{\"uproject_path\":\"" + Telemetry::EscapeJson(uproj_path.string()) + "\",\"output_dir\":\"" + Telemetry::EscapeJson(pkg_out.string()) +
        "\",\"build_iostore\":true,\"compress_iostore\":true}");
    CHECK(pkg_res.IsValid());
    const fs::path run_script =
#ifdef _WIN32
        pkg_out / "run.bat";
#else
        pkg_out / "run.sh";
#endif
    CHECK(fs::exists(run_script));

#ifdef _WIN32
    const std::string cmd = "cmd /C \"\"" + run_script.string() + "\" --headless --frames 2 >NUL 2>&1\"";
#else
    const std::string cmd = "\"" + run_script.string() + "\" --headless --frames 2 >/dev/null 2>&1";
#endif
    CHECK_EQ(std::system(cmd.c_str()), 0);

    srv.Shutdown();
    FPaths::SetProjectDir(saved_dir);
    std::error_code ec;
    fs::remove_all(proj_root, ec);
}
