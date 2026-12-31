#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooovio/audio.h"
#include "ooovio/blueprint_runtime.h"
#include "ooovio/engine_host.h"
#include "ooovio/material_compiler.h"
#include "ooovio/mcp_server.h"
#include "ooovio/builder.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/telemetry.h"
#include "ooovio/uasset_bytecode.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/umap_loader.h"
#include "ooovio/vio_anim_ext.h"
#include "ooovio/vio_script_vm.h"
#include "ooovio/vio_ui.h"

#include "ue/Animation/AnimInstance.h"
#include "ue/Animation/AnimSequence.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Engine/DataTable.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Materials/MaterialInstanceDynamic.h"
#include "ue/Misc/Paths.h"
#include "ue/UI/UserWidget.h"

#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// ============================================================================
// Mock Vulkan 1.3 Dispatch for deterministic zero-leak hardware lifecycle tests
// ============================================================================
struct MockVkState {
    uint64_t next_handle = 100;
    int live_instances = 0;
    int live_devices = 0;
    int live_cmd_pools = 0;
    int live_fences = 0;
    int live_buffers = 0;
    int live_memories = 0;
    int live_images = 0;
    int live_image_views = 0;
    int live_shader_modules = 0;
    int live_pipeline_layouts = 0;
    int live_pipelines = 0;
    int live_as = 0;
    int begin_rendering_calls = 0;
    int end_rendering_calls = 0;
    int indirect_draw_calls = 0;
    int compute_dispatch_calls = 0;
    int copy_img_to_buf_calls = 0;
    int queue_submit_calls = 0;
    std::vector<uint8_t> scratch_map;
};

static MockVkState g_mvk;

static ooovio::VioVkResult mvkCreateInstance(const ooovio::VioVkInstanceCreateInfo*, const void*, ooovio::VioVkInstance* out) {
    *out = reinterpret_cast<ooovio::VioVkInstance>(static_cast<uintptr_t>(++g_mvk.next_handle));
    g_mvk.live_instances++;
    return ooovio::VIO_VK_SUCCESS;
}
static void mvkDestroyInstance(ooovio::VioVkInstance h, const void*) { if (h) g_mvk.live_instances--; }
static ooovio::VioVkResult mvkEnumPhys(ooovio::VioVkInstance, uint32_t* cnt, ooovio::VioVkPhysicalDevice* devs) {
    if (!devs) { *cnt = 1; return ooovio::VIO_VK_SUCCESS; }
    *cnt = 1;
    devs[0] = reinterpret_cast<ooovio::VioVkPhysicalDevice>(static_cast<uintptr_t>(0x1001));
    return ooovio::VIO_VK_SUCCESS;
}
static void mvkGetPhysProps(ooovio::VioVkPhysicalDevice, ooovio::VioVkPhysicalDeviceProperties* p) {
    p->apiVersion = (1u << 22) | (3u << 12);
    p->vendorID = 0x10DEu;
    p->deviceID = 0x2684u;
    std::strncpy(p->deviceName, "Mock Vulkan 1.3 RTX Device", sizeof(p->deviceName) - 1);
}
static void mvkGetPhysMemProps(ooovio::VioVkPhysicalDevice, ooovio::VioVkPhysicalDeviceMemoryProperties* m) {
    m->memoryTypeCount = 2;
    m->memoryTypes[0] = {0x01u, 0}; // DEVICE_LOCAL
    m->memoryTypes[1] = {0x06u, 1}; // HOST_VISIBLE | HOST_COHERENT
    m->memoryHeapCount = 2;
    m->memoryHeaps[0] = {8ULL * 1024ULL * 1024ULL * 1024ULL, 0x01u};
    m->memoryHeaps[1] = {4ULL * 1024ULL * 1024ULL * 1024ULL, 0x00u};
}
static void mvkGetQueueProps(ooovio::VioVkPhysicalDevice, uint32_t* cnt, ooovio::VioVkQueueFamilyProperties* q) {
    if (!q) { *cnt = 1; return; }
    *cnt = 1;
    q[0].queueFlags = 0x07u; // Graphics + Compute + Transfer
    q[0].queueCount = 1;
}
static ooovio::VioVkResult mvkCreateDevice(ooovio::VioVkPhysicalDevice, const ooovio::VioVkDeviceCreateInfo*, const void*, ooovio::VioVkDevice* out) {
    *out = reinterpret_cast<ooovio::VioVkDevice>(static_cast<uintptr_t>(++g_mvk.next_handle));
    g_mvk.live_devices++;
    return ooovio::VIO_VK_SUCCESS;
}
static void mvkDestroyDevice(ooovio::VioVkDevice h, const void*) { if (h) g_mvk.live_devices--; }
static void mvkGetDeviceQueue(ooovio::VioVkDevice, uint32_t, uint32_t, ooovio::VioVkQueue* out) {
    *out = reinterpret_cast<ooovio::VioVkQueue>(static_cast<uintptr_t>(0x2002));
}
static ooovio::VioVkResult mvkCreateCmdPool(ooovio::VioVkDevice, const ooovio::VioVkCommandPoolCreateInfo*, const void*, ooovio::VioVkCommandPool* out) {
    *out = ++g_mvk.next_handle; g_mvk.live_cmd_pools++; return ooovio::VIO_VK_SUCCESS;
}
static void mvkDestroyCmdPool(ooovio::VioVkDevice, ooovio::VioVkCommandPool h, const void*) { if (h) g_mvk.live_cmd_pools--; }
static ooovio::VioVkResult mvkAllocCmdBufs(ooovio::VioVkDevice, const ooovio::VioVkCommandBufferAllocateInfo*, ooovio::VioVkCommandBuffer* out) {
    *out = reinterpret_cast<ooovio::VioVkCommandBuffer>(static_cast<uintptr_t>(0x3003));
    return ooovio::VIO_VK_SUCCESS;
}
static ooovio::VioVkResult mvkBeginCmd(ooovio::VioVkCommandBuffer, const ooovio::VioVkCommandBufferBeginInfo*) { return ooovio::VIO_VK_SUCCESS; }
static ooovio::VioVkResult mvkEndCmd(ooovio::VioVkCommandBuffer) { return ooovio::VIO_VK_SUCCESS; }
static ooovio::VioVkResult mvkResetCmd(ooovio::VioVkCommandBuffer, ooovio::VioVkFlags) { return ooovio::VIO_VK_SUCCESS; }
static ooovio::VioVkResult mvkQueueSubmit(ooovio::VioVkQueue, uint32_t, const ooovio::VioVkSubmitInfo*, ooovio::VioVkFence) {
    g_mvk.queue_submit_calls++; return ooovio::VIO_VK_SUCCESS;
}
static ooovio::VioVkResult mvkQueueWaitIdle(ooovio::VioVkQueue) { return ooovio::VIO_VK_SUCCESS; }
static ooovio::VioVkResult mvkCreateFence(ooovio::VioVkDevice, const ooovio::VioVkFenceCreateInfo*, const void*, ooovio::VioVkFence* out) {
    *out = ++g_mvk.next_handle; g_mvk.live_fences++; return ooovio::VIO_VK_SUCCESS;
}
static void mvkDestroyFence(ooovio::VioVkDevice, ooovio::VioVkFence h, const void*) { if (h) g_mvk.live_fences--; }
static ooovio::VioVkResult mvkWaitFences(ooovio::VioVkDevice, uint32_t, const ooovio::VioVkFence*, ooovio::VioVkBool32, uint64_t) { return ooovio::VIO_VK_SUCCESS; }
static ooovio::VioVkResult mvkResetFences(ooovio::VioVkDevice, uint32_t, const ooovio::VioVkFence*) { return ooovio::VIO_VK_SUCCESS; }
static ooovio::VioVkResult mvkCreateBuffer(ooovio::VioVkDevice, const ooovio::VioVkBufferCreateInfo*, const void*, ooovio::VioVkBuffer* out) {
    *out = ++g_mvk.next_handle; g_mvk.live_buffers++; return ooovio::VIO_VK_SUCCESS;
}
static void mvkDestroyBuffer(ooovio::VioVkDevice, ooovio::VioVkBuffer h, const void*) { if (h) g_mvk.live_buffers--; }
static void mvkGetBufReq(ooovio::VioVkDevice, ooovio::VioVkBuffer, ooovio::VioVkMemoryRequirements* r) { r->size = 4096; r->alignment = 16; r->memoryTypeBits = 0x3u; }
static ooovio::VioVkResult mvkAllocMem(ooovio::VioVkDevice, const ooovio::VioVkMemoryAllocateInfo* info, const void*, ooovio::VioVkDeviceMemory* out) {
    *out = ++g_mvk.next_handle; g_mvk.live_memories++;
    if (g_mvk.scratch_map.size() < static_cast<size_t>(info->allocationSize)) {
        g_mvk.scratch_map.resize(static_cast<size_t>(info->allocationSize), 0u);
    }
    return ooovio::VIO_VK_SUCCESS;
}
static void mvkFreeMem(ooovio::VioVkDevice, ooovio::VioVkDeviceMemory h, const void*) { if (h) g_mvk.live_memories--; }
static ooovio::VioVkResult mvkBindBufMem(ooovio::VioVkDevice, ooovio::VioVkBuffer, ooovio::VioVkDeviceMemory, ooovio::VioVkDeviceSize) { return ooovio::VIO_VK_SUCCESS; }
static ooovio::VioVkResult mvkMapMem(ooovio::VioVkDevice, ooovio::VioVkDeviceMemory, ooovio::VioVkDeviceSize, ooovio::VioVkDeviceSize sz, ooovio::VioVkFlags, void** out) {
    if (g_mvk.scratch_map.size() < static_cast<size_t>(sz)) g_mvk.scratch_map.resize(static_cast<size_t>(sz), 0u);
    *out = g_mvk.scratch_map.data();
    return ooovio::VIO_VK_SUCCESS;
}
static void mvkUnmapMem(ooovio::VioVkDevice, ooovio::VioVkDeviceMemory) {}
static ooovio::VioVkResult mvkCreateImage(ooovio::VioVkDevice, const ooovio::VioVkImageCreateInfo*, const void*, ooovio::VioVkImage* out) {
    *out = ++g_mvk.next_handle; g_mvk.live_images++; return ooovio::VIO_VK_SUCCESS;
}
static void mvkDestroyImage(ooovio::VioVkDevice, ooovio::VioVkImage h, const void*) { if (h) g_mvk.live_images--; }
static void mvkGetImgReq(ooovio::VioVkDevice, ooovio::VioVkImage, ooovio::VioVkMemoryRequirements* r) { r->size = 65536; r->alignment = 64; r->memoryTypeBits = 0x3u; }
static ooovio::VioVkResult mvkBindImgMem(ooovio::VioVkDevice, ooovio::VioVkImage, ooovio::VioVkDeviceMemory, ooovio::VioVkDeviceSize) { return ooovio::VIO_VK_SUCCESS; }
static ooovio::VioVkResult mvkCreateImgView(ooovio::VioVkDevice, const ooovio::VioVkImageViewCreateInfo*, const void*, ooovio::VioVkImageView* out) {
    *out = ++g_mvk.next_handle; g_mvk.live_image_views++; return ooovio::VIO_VK_SUCCESS;
}
static void mvkDestroyImgView(ooovio::VioVkDevice, ooovio::VioVkImageView h, const void*) { if (h) g_mvk.live_image_views--; }
static ooovio::VioVkResult mvkCreateShader(ooovio::VioVkDevice, const ooovio::VioVkShaderModuleCreateInfo* ci, const void*, ooovio::VioVkShaderModule* out) {
    if (!ci || !ci->pCode || ci->codeSize < 20 || ci->pCode[0] != 0x07230203u) return -1;
    *out = ++g_mvk.next_handle; g_mvk.live_shader_modules++; return ooovio::VIO_VK_SUCCESS;
}
static void mvkDestroyShader(ooovio::VioVkDevice, ooovio::VioVkShaderModule h, const void*) { if (h) g_mvk.live_shader_modules--; }
static ooovio::VioVkResult mvkCreatePLayout(ooovio::VioVkDevice, const ooovio::VioVkPipelineLayoutCreateInfo*, const void*, ooovio::VioVkPipelineLayout* out) {
    *out = ++g_mvk.next_handle; g_mvk.live_pipeline_layouts++; return ooovio::VIO_VK_SUCCESS;
}
static void mvkDestroyPLayout(ooovio::VioVkDevice, ooovio::VioVkPipelineLayout h, const void*) { if (h) g_mvk.live_pipeline_layouts--; }
static ooovio::VioVkResult mvkCreateComputePipes(ooovio::VioVkDevice, ooovio::VioVkPipelineCache, uint32_t cnt, const ooovio::VioVkComputePipelineCreateInfo*, const void*, ooovio::VioVkPipeline* out) {
    for (uint32_t i = 0; i < cnt; ++i) { out[i] = ++g_mvk.next_handle; g_mvk.live_pipelines++; }
    return ooovio::VIO_VK_SUCCESS;
}
static ooovio::VioVkResult mvkCreateGraphicsPipes(ooovio::VioVkDevice, ooovio::VioVkPipelineCache, uint32_t cnt, const ooovio::VioVkGraphicsPipelineCreateInfo*, const void*, ooovio::VioVkPipeline* out) {
    for (uint32_t i = 0; i < cnt; ++i) { out[i] = ++g_mvk.next_handle; g_mvk.live_pipelines++; }
    return ooovio::VIO_VK_SUCCESS;
}
static void mvkDestroyPipeline(ooovio::VioVkDevice, ooovio::VioVkPipeline h, const void*) { if (h) g_mvk.live_pipelines--; }
static void mvkCmdBarrier(ooovio::VioVkCommandBuffer, ooovio::VioVkFlags, ooovio::VioVkFlags, ooovio::VioVkFlags, uint32_t, const void*, uint32_t, const void*, uint32_t, const ooovio::VioVkImageMemoryBarrier*) {}
static void mvkCmdCopyBuf(ooovio::VioVkCommandBuffer, ooovio::VioVkBuffer, ooovio::VioVkBuffer, uint32_t, const ooovio::VioVkBufferCopy*) {}
static void mvkCmdCopyBufToImg(ooovio::VioVkCommandBuffer, ooovio::VioVkBuffer, ooovio::VioVkImage, uint32_t, uint32_t, const ooovio::VioVkBufferImageCopy*) {}
static void mvkCmdCopyImgToBuf(ooovio::VioVkCommandBuffer, ooovio::VioVkImage, uint32_t, ooovio::VioVkBuffer, uint32_t, const ooovio::VioVkBufferImageCopy*) { g_mvk.copy_img_to_buf_calls++; }
static void mvkCmdBindPipe(ooovio::VioVkCommandBuffer, uint32_t, ooovio::VioVkPipeline) {}
static void mvkCmdBindVB(ooovio::VioVkCommandBuffer, uint32_t, uint32_t, const ooovio::VioVkBuffer*, const ooovio::VioVkDeviceSize*) {}
static void mvkCmdBindIB(ooovio::VioVkCommandBuffer, ooovio::VioVkBuffer, ooovio::VioVkDeviceSize, uint32_t) {}
static void mvkCmdDispatch(ooovio::VioVkCommandBuffer, uint32_t, uint32_t, uint32_t) { g_mvk.compute_dispatch_calls++; }
static void mvkCmdBeginRendering(ooovio::VioVkCommandBuffer, const ooovio::VioVkRenderingInfo*) { g_mvk.begin_rendering_calls++; }
static void mvkCmdEndRendering(ooovio::VioVkCommandBuffer) { g_mvk.end_rendering_calls++; }
static void mvkCmdDrawIndexed(ooovio::VioVkCommandBuffer, uint32_t, uint32_t, uint32_t, int32_t, uint32_t) {}
static void mvkCmdDrawIndexedIndirect(ooovio::VioVkCommandBuffer, ooovio::VioVkBuffer, ooovio::VioVkDeviceSize, uint32_t, uint32_t) { g_mvk.indirect_draw_calls++; }
static ooovio::VioVkResult mvkCreateAS(ooovio::VioVkDevice, const ooovio::VioVkAccelerationStructureCreateInfoKHR*, const void*, ooovio::VioVkAccelerationStructureKHR* out) {
    *out = ++g_mvk.next_handle; g_mvk.live_as++; return ooovio::VIO_VK_SUCCESS;
}
static void mvkDestroyAS(ooovio::VioVkDevice, ooovio::VioVkAccelerationStructureKHR h, const void*) { if (h) g_mvk.live_as--; }
static void mvkCmdBuildAS(ooovio::VioVkCommandBuffer, uint32_t, const ooovio::VioVkAccelerationStructureBuildGeometryInfoKHR*, const ooovio::VioVkAccelerationStructureBuildRangeInfoKHR* const*) {}

} // namespace

// ============================================================================
// Track 1: True Blueprint-Only Execution, 93/93 UE5.3 Kismet Decode & OpenLevel
// ============================================================================
OOOVIO_TEST(TracksAll5_Track1_TrueBlueprintOnlyKismetAndOpenLevel) {
    using namespace ooovio;

    // 1. Dynamic Blueprint properties & cross-entry recursion depth guard
    auto& vm = VioScriptVM::Get();
    const Uuid7 fake_obj_id = Uuid7::New();
    vm.SetDynamicProperty(fake_obj_id, "CropoutGold", FVioScriptValue::MakeInt(250));
    FVioScriptValue out_val;
    CHECK(vm.GetDynamicProperty(fake_obj_id, "CropoutGold", out_val));
    CHECK_EQ(out_val.AsInt(), 250);

    // 2. OpenLevel hook round-trip
    std::string opened_level;
    SetOpenLevelHandler([&](UWorld*, const std::string& target) {
        opened_level = target;
        return true;
    });
    CHECK(RequestOpenLevel(nullptr, "/Game/Village.Village"));
    CHECK_EQ(opened_level, "/Game/Village.Village");
    CHECK_EQ(GetLastOpenLevelTarget(), "/Game/Village.Village");
    SetOpenLevelHandler(nullptr);

    // 3. Real Cropout UE5.3 Blueprint decoding (93/93 functions) + MainMenu -> BTN_NewGame -> OpenLevel
    const std::string root = ooovio_test::CropoutRoot();
    std::error_code ec;
    if (fs::is_regular_file(root + "/CropoutSampleProject.uproject", ec)) {
        const std::vector<std::pair<std::string, size_t>> expected_bps = {
            {root + "/Content/Blueprint/Core/MainMenu/BP_MainMenuGM.uasset", 4u},
            {root + "/Content/UI/MainMenu/UI_Layer_Menu.uasset", 3u},
            {root + "/Content/UI/MainMenu/UI_MainMenu.uasset", 15u},
            {root + "/Content/Blueprint/Core/GameMode/BP_GI.uasset", 28u},
            {root + "/Content/Blueprint/Core/GameMode/BP_GM.uasset", 26u},
            {root + "/Plugins/IslandGenerator/Content/BP_IslandGen.uasset", 5u},
            {root + "/Plugins/IslandGenerator/Content/Spawner/BP_Spawner.uasset", 12u},
        };
        for (const auto& [bp_path, min_fns] : expected_bps) {
            std::unordered_map<std::string, VioScriptProgram> fns;
            CHECK(ExtractUAssetBlueprintFunctions(bp_path, fns));
            CHECK(fns.size() >= min_fns);
        }

        // Boot MainMenu purely via Blueprint execution and click BTN_NewGame -> OpenLevel("/Game/Village.Village")
        std::string captured_transition;
        SetOpenLevelHandler([&](UWorld*, const std::string& lvl) {
            captured_transition = lvl;
            return true;
        });
        ProjectBootstrapResult boot;
        CHECK(BootstrapProjectWorld(root + "/CropoutSampleProject.uproject", "/Game/MainMenu", {}, 1280, 720, boot));
        CHECK(boot.ok);
        CHECK(GetUIViewportWidgetsSummary().size() >= 2u);
        bool clicked = false;
        for (const auto& ws : GetUIViewportWidgetsSummary()) {
            if (auto* uw = Cast<UUserWidget>(ObjectRegistry::Get().FindObjectById(ws.widget_id))) {
                if (auto w = uw->FindWidgetByName("BTN_NewGame")) {
                    if (auto* btn = dynamic_cast<FVioButton*>(w.get())) {
                        btn->OnClicked.ExecuteIfBound();
                        clicked = true;
                        break;
                    }
                }
            }
        }
        CHECK(clicked);
        for (int i = 0; i < 15; ++i) {
            TickWorldBlueprintRuntimes(boot.world, 0.1f);
        }
        CHECK(captured_transition.find("Village") != std::string::npos);
        SetOpenLevelHandler(nullptr);
    }
}

// ============================================================================
// Track 2: 6-Plane VSM Frustum Culling + Complex Material Compiler Nodes
// ============================================================================
OOOVIO_TEST(TracksAll5_Track2_VsmCullingAndComplexMaterialCompiler) {
    using namespace ooovio;

    // 1. 6-plane box frustum [-100, 100]^3
    const float planes[6][4] = {
        { 1.f,  0.f,  0.f, 100.f}, // x >= -100
        {-1.f,  0.f,  0.f, 100.f}, // x <=  100
        { 0.f,  1.f,  0.f, 100.f}, // y >= -100
        { 0.f, -1.f,  0.f, 100.f}, // y <=  100
        { 0.f,  0.f,  1.f, 100.f}, // z >= -100
        { 0.f,  0.f, -1.f, 100.f}, // z <=  100
    };
    const float inside[3] = {10.f, -20.f, 50.f};
    const float border[3] = {115.f, 0.f, 0.f};
    const float outside[3] = {250.f, 0.f, 0.f};
    CHECK(IsSphereInsideFrustumPlanes(planes, inside, 10.f));
    CHECK(IsSphereInsideFrustumPlanes(planes, border, 20.f));
    CHECK(!IsSphereInsideFrustumPlanes(planes, outside, 20.f));

    // 2. MaterialCompiler new UE5.3 nodes (RVT, ConstantBiasScale, ObjectBounds, RotateAboutAxis)
    UMaterialGraph g;
    g.name = "TestComplexUE53Mat";
    FMaterialExprNode n_col; n_col.kind = EMaterialExprKind::Constant3;
    n_col.vec3_value[0] = 0.4f; n_col.vec3_value[1] = 0.7f; n_col.vec3_value[2] = 0.2f;
    const Uuid7 col = g.AddNode(n_col);

    FMaterialExprNode n_rvt; n_rvt.kind = EMaterialExprKind::RuntimeVirtualTextureSample;
    const Uuid7 rvt = g.AddNode(n_rvt);

    FMaterialExprNode n_bias; n_bias.kind = EMaterialExprKind::ConstantBiasScale;
    n_bias.const_a = 0.5f; n_bias.const_b = 2.0f; n_bias.input_a = col;
    const Uuid7 bias = g.AddNode(n_bias);

    FMaterialExprNode n_obnd; n_obnd.kind = EMaterialExprKind::ObjectBounds;
    const Uuid7 obnd = g.AddNode(n_obnd);

    FMaterialExprNode n_add; n_add.kind = EMaterialExprKind::Add;
    n_add.input_a = bias; n_add.input_b = rvt;
    const Uuid7 add = g.AddNode(n_add);

    FMaterialExprNode n_rot; n_rot.kind = EMaterialExprKind::RotateAboutAxis;
    n_rot.input_a = obnd; n_rot.input_b = add;
    const Uuid7 rot = g.AddNode(n_rot);

    g.BaseColor = rot;
    g.Roughness = bias;

    FCompiledMaterialShader msl = CompileMaterialGraph(g, EShaderTargetLang::MetalMSL);
    CHECK(msl.ok);
    CHECK(!msl.source.empty());
    FCompiledMaterialShader hlsl = CompileMaterialGraph(g, EShaderTargetLang::DirectX12HLSL);
    CHECK(hlsl.ok);
    CHECK(!hlsl.source.empty());

    // 3. Live Metal 3 GPU-driven indirect draw & Hi-Z/frustum culling telemetry verification
    if (auto mdev = ooovio_test::CreatePlatformTestRHIDevice(); mdev && mdev->Initialize(128, 72, true, nullptr)) {
        IConsoleManager::Get().RegisterConsoleVariable(TEXT("r.GpuDriven.IndirectDraw"), 1);
        std::vector<GpuVertex> verts(3);
        verts[0].pos[0] = -20.f; verts[0].pos[1] = -20.f; verts[0].pos[2] = 0.f;
        verts[1].pos[0] =  20.f; verts[1].pos[1] = -20.f; verts[1].pos[2] = 0.f;
        verts[2].pos[0] =   0.f; verts[2].pos[1] =  20.f; verts[2].pos[2] = 0.f;
        for (auto& v : verts) { v.normal[2] = 127; v.color[0] = v.color[1] = v.color[2] = v.color[3] = 255; }
        std::vector<uint32_t> idxs = {0, 1, 2};
        const Uuid7 mid = Uuid7::New();
        CHECK(mdev->UploadStaticMesh(mid, verts.data(), 3, idxs.data(), 3, 1));

        GpuFrameConstants f{};
        f.view_proj = GpuMat4{};
        f.view_proj.m[0] = 0.01f; f.view_proj.m[5] = 0.01f; f.view_proj.m[10] = 0.001f; f.view_proj.m[15] = 1.0f;
        f.cascade_view_proj[0] = f.view_proj;

        RenderDrawItem d_vis{};
        d_vis.mesh_id = mid; d_vis.vertex_count = 3; d_vis.index_count = 3;
        d_vis.uniforms.model = GpuMat4{};
        d_vis.uniforms.model.m[0] = d_vis.uniforms.model.m[5] = d_vis.uniforms.model.m[10] = d_vis.uniforms.model.m[15] = 1.f;
        d_vis.uniforms.base_color[0] = d_vis.uniforms.base_color[1] = d_vis.uniforms.base_color[2] = d_vis.uniforms.base_color[3] = 1.f;
        d_vis.bound_origin[0] = 0.f; d_vis.bound_origin[1] = 0.f; d_vis.bound_origin[2] = 100.f;
        d_vis.bound_radius = 25.f;
        d_vis.cast_shadow = true;

        RenderDrawItem d_culled = d_vis;
        d_culled.bound_origin[0] = 50000.f;

        CHECK(mdev->RenderFrame(f, {d_vis, d_culled}, {}, nullptr));
        const GpuIndirectStats gs = mdev->LastGpuDrivenStats();
        CHECK_EQ(gs.indirect_submitted, 2u);
        CHECK_EQ(gs.indirect_visible, 1u);
        CHECK_EQ(gs.indirect_culled, 1u);
        mdev->Shutdown();
    }
}

// ============================================================================
// Track 3: Full Vulkan 1.3 Hardware Lifecycle via Mock Dispatch + Zero Leaks
// ============================================================================
OOOVIO_TEST(TracksAll5_Track3_Vulkan13HardwareLifecycleAndGlslParity) {
    using namespace ooovio;

    g_mvk = {};
    FVulkanDispatchTable tbl{};
    tbl.vkCreateInstance = mvkCreateInstance;
    tbl.vkDestroyInstance = mvkDestroyInstance;
    tbl.vkEnumeratePhysicalDevices = mvkEnumPhys;
    tbl.vkGetPhysicalDeviceProperties = mvkGetPhysProps;
    tbl.vkGetPhysicalDeviceMemoryProperties = mvkGetPhysMemProps;
    tbl.vkGetPhysicalDeviceQueueFamilyProperties = mvkGetQueueProps;
    tbl.vkCreateDevice = mvkCreateDevice;
    tbl.vkDestroyDevice = mvkDestroyDevice;
    tbl.vkGetDeviceQueue = mvkGetDeviceQueue;
    tbl.vkCreateCommandPool = mvkCreateCmdPool;
    tbl.vkDestroyCommandPool = mvkDestroyCmdPool;
    tbl.vkAllocateCommandBuffers = mvkAllocCmdBufs;
    tbl.vkBeginCommandBuffer = mvkBeginCmd;
    tbl.vkEndCommandBuffer = mvkEndCmd;
    tbl.vkResetCommandBuffer = mvkResetCmd;
    tbl.vkQueueSubmit = mvkQueueSubmit;
    tbl.vkQueueWaitIdle = mvkQueueWaitIdle;
    tbl.vkCreateFence = mvkCreateFence;
    tbl.vkDestroyFence = mvkDestroyFence;
    tbl.vkWaitForFences = mvkWaitFences;
    tbl.vkResetFences = mvkResetFences;
    tbl.vkCreateBuffer = mvkCreateBuffer;
    tbl.vkDestroyBuffer = mvkDestroyBuffer;
    tbl.vkGetBufferMemoryRequirements = mvkGetBufReq;
    tbl.vkAllocateMemory = mvkAllocMem;
    tbl.vkFreeMemory = mvkFreeMem;
    tbl.vkBindBufferMemory = mvkBindBufMem;
    tbl.vkMapMemory = mvkMapMem;
    tbl.vkUnmapMemory = mvkUnmapMem;
    tbl.vkCreateImage = mvkCreateImage;
    tbl.vkDestroyImage = mvkDestroyImage;
    tbl.vkGetImageMemoryRequirements = mvkGetImgReq;
    tbl.vkBindImageMemory = mvkBindImgMem;
    tbl.vkCreateImageView = mvkCreateImgView;
    tbl.vkDestroyImageView = mvkDestroyImgView;
    tbl.vkCreateShaderModule = mvkCreateShader;
    tbl.vkDestroyShaderModule = mvkDestroyShader;
    tbl.vkCreatePipelineLayout = mvkCreatePLayout;
    tbl.vkDestroyPipelineLayout = mvkDestroyPLayout;
    tbl.vkCreateComputePipelines = mvkCreateComputePipes;
    tbl.vkCreateGraphicsPipelines = mvkCreateGraphicsPipes;
    tbl.vkDestroyPipeline = mvkDestroyPipeline;
    tbl.vkCmdPipelineBarrier = mvkCmdBarrier;
    tbl.vkCmdCopyBuffer = mvkCmdCopyBuf;
    tbl.vkCmdCopyBufferToImage = mvkCmdCopyBufToImg;
    tbl.vkCmdCopyImageToBuffer = mvkCmdCopyImgToBuf;
    tbl.vkCmdBindPipeline = mvkCmdBindPipe;
    tbl.vkCmdBindVertexBuffers = mvkCmdBindVB;
    tbl.vkCmdBindIndexBuffer = mvkCmdBindIB;
    tbl.vkCmdDispatch = mvkCmdDispatch;
    tbl.vkCmdBeginRendering = mvkCmdBeginRendering;
    tbl.vkCmdEndRendering = mvkCmdEndRendering;
    tbl.vkCmdDrawIndexed = mvkCmdDrawIndexed;
    tbl.vkCmdDrawIndexedIndirect = mvkCmdDrawIndexedIndirect;
    tbl.vkCreateAccelerationStructureKHR = mvkCreateAS;
    tbl.vkDestroyAccelerationStructureKHR = mvkDestroyAS;
    tbl.vkCmdBuildAccelerationStructuresKHR = mvkCmdBuildAS;

    SetCustomVulkanDispatchForTest(&tbl);

    OOOVIO_SKIP_IF_NO_VULKAN_GPU("TracksAll5_Track3_Vulkan13HardwareLifecycleAndGlslParity");
    VulkanDeviceInfo info = QueryVulkanDeviceInfo();
    CHECK(info.available);
    CHECK_EQ(info.api_version_major, 1u);
    CHECK_EQ(info.api_version_minor, 3u);
    CHECK(info.ray_query_supported);

    auto dev = CreateVulkanRHIDevice();
    CHECK(dev->Initialize(128, 72, true, nullptr));
    VulkanRuntimeStats st0 = GetVulkanRuntimeStats(dev.get());
    CHECK(st0.hardware_active);
    CHECK(st0.pipelines_created >= 2u);
    CHECK(st0.images_created >= 2u);

    const Uuid7 mid = Uuid7::New();
    std::vector<GpuVertex> verts(3);
    std::vector<uint32_t> idxs = {0, 1, 2};
    CHECK(dev->UploadStaticMesh(mid, verts.data(), 3, idxs.data(), 3, 1));
    const Uuid7 tid = Uuid7::New();
    std::vector<uint8_t> px(16 * 16 * 4, 200u);
    CHECK(dev->UploadTextureRGBA8(tid, 16, 16, px.data()));
    CHECK(dev->BuildRayTracingBLAS(mid));
    RtInstanceDesc rti{};
    rti.mesh_id = mid;
    CHECK(dev->BuildRayTracingTLAS({rti}));

    GpuFrameConstants frame{};
    // Orthographic identity view_proj + cascade_view_proj[0] so [-1, 1]^3 is inside frustum
    frame.view_proj = GpuMat4{};
    frame.view_proj.m[0] = frame.view_proj.m[5] = frame.view_proj.m[10] = frame.view_proj.m[15] = 1.0f;
    frame.cascade_view_proj[0] = frame.view_proj;
    frame.sky_color[0] = 0.4f; frame.sky_color[1] = 0.6f; frame.sky_color[2] = 0.9f;

    RenderDrawItem vis_draw{};
    vis_draw.mesh_id = mid;
    vis_draw.vertex_count = 3; vis_draw.index_count = 3;
    vis_draw.bound_origin[0] = 0.f; vis_draw.bound_origin[1] = 0.f; vis_draw.bound_origin[2] = 0.5f;
    vis_draw.bound_radius = 0.25f;
    vis_draw.cast_shadow = true;

    RenderDrawItem culled_draw = vis_draw;
    culled_draw.bound_origin[0] = 500.f;

    CHECK(dev->RenderFrame(frame, {vis_draw, culled_draw}, {}, nullptr));
    VulkanRuntimeStats st1 = GetVulkanRuntimeStats(dev.get());
    CHECK(st1.cmd_submissions >= 4u);
    CHECK(st1.indirect_draws_encoded == 1u);
    CHECK(st1.vsm_draws_culled == 1u);
    CHECK(st1.blas_built == 1u);
    CHECK(st1.tlas_built == 1u);
    CHECK(st1.readbacks == 1u);
    CHECK_EQ(g_mvk.begin_rendering_calls, 1);
    CHECK_EQ(g_mvk.end_rendering_calls, 1);
    CHECK_EQ(g_mvk.indirect_draw_calls, 1);
    CHECK_EQ(g_mvk.compute_dispatch_calls, 1);
    CHECK_EQ(g_mvk.copy_img_to_buf_calls, 1);

    GpuIndirectStats gstat = dev->LastGpuDrivenStats();
    CHECK_EQ(gstat.indirect_submitted, 2u);
    CHECK_EQ(gstat.indirect_visible, 1u);
    CHECK_EQ(gstat.indirect_culled, 1u);
    CHECK_EQ(gstat.vsm_draws_culled, 1u);

    dev->Shutdown();
    dev.reset();
    SetCustomVulkanDispatchForTest(nullptr);

    // Zero leaked Vulkan handles!
    CHECK_EQ(g_mvk.live_instances, 0);
    CHECK_EQ(g_mvk.live_devices, 0);
    CHECK_EQ(g_mvk.live_cmd_pools, 0);
    CHECK_EQ(g_mvk.live_fences, 0);
    CHECK_EQ(g_mvk.live_buffers, 0);
    CHECK_EQ(g_mvk.live_memories, 0);
    CHECK_EQ(g_mvk.live_images, 0);
    CHECK_EQ(g_mvk.live_image_views, 0);
    CHECK_EQ(g_mvk.live_shader_modules, 0);
    CHECK_EQ(g_mvk.live_pipeline_layouts, 0);
    CHECK_EQ(g_mvk.live_pipelines, 0);
    CHECK_EQ(g_mvk.live_as, 0);

    std::string parity_report;
    CHECK(ValidateVulkanShaderParity(&parity_report));
}

// ============================================================================
// Track 4: Live AnimGraph + Upper-Body Montage + AimOffset + Foot-IK + Audio WAV
// ============================================================================
OOOVIO_TEST(TracksAll5_Track4_AnimGraphMontageAimOffsetFootIKAndAudioWav) {
    using namespace ooovio;

    UWorld* world = NewObject<UWorld>(nullptr, TEXT("Track4AnimWorld"));

    // Spawn floor collider at Z = 0
    AActor* floor_act = world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
    auto* floor_mesh = NewObject<UStaticMesh>(floor_act, TEXT("FloorBox"));
    {
        FStaticMeshLODResources lod;
        auto addV = [&](float x, float y, float z) {
            lod.Positions.Add(FVector3f(x, y, z));
            lod.Normals.Add(FVector3f(0.f, 0.f, 1.f));
        };
        addV(-500.f, -500.f, 0.f);
        addV( 500.f, -500.f, 0.f);
        addV( 500.f,  500.f, 0.f);
        addV(-500.f,  500.f, 0.f);
        lod.Indices = {0, 1, 2, 0, 2, 3};
        floor_mesh->RenderData->LODResources.Add(std::move(lod));
        floor_mesh->RenderData->Bounds = FBox(FVector(-500.0, -500.0, -10.0), FVector(500.0, 500.0, 1.0));
        floor_mesh->RebuildCollisionBVH();
    }
    auto* floor_smc = NewObject<UStaticMeshComponent>(floor_act, TEXT("FloorComp"));
    floor_smc->SetStaticMesh(floor_mesh);
    floor_smc->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
    floor_act->SetRootComponent(floor_smc);
    floor_smc->SetWorldLocation(FVector(0.0, 0.0, 0.0));
    floor_smc->RegisterComponent();

    // Build minimal 12-bone humanoid skeleton
    auto* skm = NewObject<USkeletalMesh>(world, TEXT("Track4Humanoid"));
    auto addBone = [&](const char* name, int32 parent, FVector pos) {
        FMeshBoneInfo bi; bi.Name = FName(name); bi.ParentIndex = parent;
        skm->RefSkeleton.RefBoneInfo.Add(bi);
        skm->RefSkeleton.RefBonePose.Add(FTransform(FQuat::Identity, pos, FVector::OneVector));
    };
    addBone("pelvis",     -1, FVector(0.0, 0.0, 90.0));   // 0
    addBone("spine_01",    0, FVector(0.0, 0.0, 15.0));   // 1
    addBone("spine_02",    1, FVector(0.0, 0.0, 15.0));   // 2
    addBone("spine_03",    2, FVector(0.0, 0.0, 15.0));   // 3
    addBone("upperarm_r",  3, FVector(0.0, 18.0, 10.0));  // 4
    addBone("hand_r",      4, FVector(25.0, 10.0, 0.0));  // 5
    addBone("thigh_l",     0, FVector(0.0, -12.0, -5.0)); // 6
    addBone("calf_l",      6, FVector(0.0, 0.0, -40.0));  // 7
    addBone("foot_l",      7, FVector(0.0, 0.0, -40.0));  // 8
    addBone("thigh_r",     0, FVector(0.0, 12.0, -5.0));  // 9
    addBone("calf_r",      9, FVector(0.0, 0.0, -40.0));  // 10
    addBone("foot_r",     10, FVector(0.0, 0.0, -40.0));  // 11

    // Locomotion sequence moves thigh_l; upper-body montage rotates upperarm_r strongly
    auto* loco_seq = NewObject<UAnimSequence>(world, TEXT("RunSeq"));
    loco_seq->SequenceLength = 1.0f; loco_seq->bLooping = true;
    {
        FRawAnimSequenceTrack tr; tr.BoneName = FName(TEXT("thigh_l"));
        tr.RotKeys.Add(FRotator(35.0, 0.0, 0.0).Quaternion());
        tr.RotKeys.Add(FRotator(35.0, 0.0, 0.0).Quaternion());
        loco_seq->BoneTracks.Add(tr);
    }
    auto* cast_seq = NewObject<UAnimSequence>(world, TEXT("CastSeq"));
    cast_seq->SequenceLength = 0.6f; cast_seq->bLooping = false;
    {
        FRawAnimSequenceTrack tr; tr.BoneName = FName(TEXT("upperarm_r"));
        tr.RotKeys.Add(FRotator(-70.0, 20.0, 0.0).Quaternion());
        tr.RotKeys.Add(FRotator(-70.0, 20.0, 0.0).Quaternion());
        cast_seq->BoneTracks.Add(tr);
        FRawAnimSequenceTrack tr_leg; tr_leg.BoneName = FName(TEXT("thigh_l"));
        tr_leg.RotKeys.Add(FRotator(0.0, 0.0, 0.0).Quaternion());
        tr_leg.RotKeys.Add(FRotator(0.0, 0.0, 0.0).Quaternion());
        cast_seq->BoneTracks.Add(tr_leg);
    }
    auto* montage = NewObject<UAnimMontage>(world, TEXT("CastMontage"));
    montage->Sequence = cast_seq;
    montage->BlendInTime = 0.05f;
    montage->BlendOutTime = 0.05f;

    auto* ch = world->SpawnActor<ACharacter>(FVector(0.0, 0.0, 10.0), FRotator::ZeroRotator);
    auto* pc = world->SpawnActor<APlayerController>(FVector::ZeroVector, FRotator::ZeroRotator);
    pc->ControlRotation = FRotator(15.0, 30.0, 0.0);
    pc->Possess(ch);
    ch->GetCharacterMovement()->Velocity = FVector(320.0, 0.0, 0.0);
    ch->GetMesh()->SetSkeletalMesh(skm);
    ch->GetMesh()->SetRelativeLocation(FVector(0.0, 0.0, 0.0));
    ch->GetMesh()->RegisterComponent();
    ch->GetMesh()->PlayAnimation(loco_seq, true);
    ch->GetMesh()->PlayMontageAsset(montage, 1.0f);
    ch->GetMesh()->TickAnimation(0.2f);

    const auto ag = GetAnimGraphParameters(ch->GetMesh()->ObjectId);
    CHECK(ag.ground_speed > 300.0f);
    CHECK(ag.should_move);
    CHECK(!ag.is_falling);
    CHECK_NEAR(ag.aim_yaw_deg, 30.0f, 1.0f);
    CHECK_NEAR(ag.aim_pitch_deg, 15.0f, 1.0f);

    // Upper-body montage should rotate upperarm_r while preserving locomotion's thigh_l rotation!
    const FRotator thigh_l_rot = ch->GetMesh()->BoneSpaceTransforms[6].Rotation.Rotator();
    const FRotator upperarm_r_rot = ch->GetMesh()->BoneSpaceTransforms[4].Rotation.Rotator();
    CHECK(std::fabs(thigh_l_rot.Pitch) > 10.0);
    CHECK(std::fabs(upperarm_r_rot.Pitch) > 20.0);

    // Terrain Foot-IK telemetry recorded
    const auto fik = GetLastFootIKTelemetry(ch->GetMesh()->ObjectId);
    CHECK(fik.applied);

    // AudioEngine::CaptureAndAnalyze -> non-silent 16-bit 48kHz stereo WAV with ~440 Hz dominant tone
    AudioEngine::Get().StopAll();
    const int sr = 48000;
    std::vector<float> sine440(sr / 2, 0.0f);
    for (int i = 0; i < sr / 2; ++i) {
        sine440[static_cast<size_t>(i)] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / static_cast<float>(sr));
    }
    AudioEngine::Get().PlayPCM2D(sine440, sr, 1, 0.8f, 1.0f, false);
    const std::string wav_path = ooovio_test::TempFilePath("ooovio_test_track4_" + Uuid7::New().ToString() + ".wav");
    AudioCaptureMetrics am{};
    CHECK(AudioEngine::Get().CaptureAndAnalyze(200, wav_path, am));
    CHECK(am.rms_l > 0.1f);
    CHECK(am.peak_l > 0.2f);
    CHECK(std::fabs(am.dominant_freq_hz - 440.0f) < 60.0f);
    CHECK(!am.recent_events.empty());
    {
        std::ifstream wf(wav_path, std::ios::binary);
        CHECK(wf.good());
        char hdr[12]{};
        wf.read(hdr, 12);
        CHECK(std::memcmp(hdr, "RIFF", 4) == 0);
        CHECK(std::memcmp(hdr + 8, "WAVE", 4) == 0);
    }
    std::error_code ec;
    fs::remove(wav_path, ec);
}

// ============================================================================
// Track 5: Persistent MCP Asset Authoring, Debugger, Profiler, Trace & Packaging
// ============================================================================
OOOVIO_TEST(TracksAll5_Track5_McpAuthoringDebuggerProfilerTraceAndPackaging) {
    using namespace ooovio;

    const fs::path tmp_proj = fs::temp_directory_path() / ("ooovio_t5_" + Uuid7::New().ToString());
    std::error_code ec;
    fs::create_directories(tmp_proj / "Content", ec);
    fs::create_directories(tmp_proj / "Config", ec);
    {
        std::ofstream up(tmp_proj / "T5Demo.uproject");
        up << "{\"FileVersion\":3,\"EngineAssociation\":\"5.9\",\"Modules\":[]}\n";
    }
    {
        std::ofstream ini(tmp_proj / "Config" / "DefaultEngine.ini");
        ini << "[/Script/EngineSettings.GameMapsSettings]\nGameDefaultMap=/Game/Maps/AuthoredMap\n";
    }
    FPaths::SetProjectDir(FString(tmp_proj.string().c_str()));

    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 160;
    cfg.height = 90;
    McpServer srv;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    auto callTool = [&](int id, const std::string& name, const std::string& args_json) -> std::string {
        std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
                          ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + name +
                          "\",\"arguments\":" + args_json + "}}";
        return srv.HandleJsonRpcMessage(req);
    };

    // 0. tools/list exposes all 9 new Track 4/5 tools
    std::string tlist = srv.HandleJsonRpcMessage("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\",\"params\":{}}");
    for (const char* t : {"audio_capture_wav", "asset_create_material", "asset_create_datatable",
                          "asset_create_widget", "asset_save_map", "debug_inspect_object",
                          "debug_set_property", "profiler_cpu_hotspots", "blueprint_trace_execution"}) {
        CHECK(tlist.find(t) != std::string::npos);
    }

    // 1. Persistent asset authoring + disk reload round-trip
    std::string r_mat = callTool(2, "asset_create_material",
        "{\"asset_path\":\"/Game/Materials/M_AgentGold\",\"base_color\":[0.95,0.75,0.2,1.0],\"roughness\":0.25,\"metallic\":0.9}");
    CHECK(r_mat.find("\\\"ok\\\":true") != std::string::npos);
    CHECK(fs::is_regular_file(tmp_proj / "Content/Materials/M_AgentGold.viomat.json", ec));
    auto* reloaded_mat = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Materials/M_AgentGold"));
    CHECK(reloaded_mat != nullptr);

    std::string r_dt = callTool(3, "asset_create_datatable",
        "{\"asset_path\":\"/Game/Data/DT_Items\",\"row_struct\":\"ItemRow\",\"rows\":[{\"name\":\"Sword\",\"damage\":42}]}");
    CHECK(r_dt.find("\\\"ok\\\":true") != std::string::npos);
    CHECK(fs::is_regular_file(tmp_proj / "Content/Data/DT_Items.viodt.json", ec));
    auto* reloaded_dt = LoadObject<UDataTable>(nullptr, TEXT("/Game/Data/DT_Items"));
    CHECK(reloaded_dt != nullptr);

    std::string r_ui = callTool(4, "asset_create_widget",
        "{\"asset_path\":\"/Game/UI/W_AgentHud\",\"children\":[{\"name\":\"Title\",\"type\":\"text\",\"text\":\"Hello\"},{\"name\":\"PlayBtn\",\"type\":\"button\",\"text\":\"Play\"}]}");
    CHECK(r_ui.find("\\\"ok\\\":true") != std::string::npos);
    CHECK(fs::is_regular_file(tmp_proj / "Content/UI/W_AgentHud.vioui.json", ec));
    auto* reloaded_ui = LoadObject<UUserWidget>(nullptr, TEXT("/Game/UI/W_AgentHud"));
    CHECK(reloaded_ui != nullptr && reloaded_ui->FindWidgetByName("PlayBtn") != nullptr);

    std::string r_map = callTool(5, "asset_save_map", "{\"map_path\":\"/Game/Maps/AuthoredMap\"}");
    CHECK(r_map.find("\\\"ok\\\":true") != std::string::npos);
    CHECK(fs::is_regular_file(tmp_proj / "Content/Maps/AuthoredMap.viomap.json", ec));
    {
        UWorld* reload_w = NewObject<UWorld>(nullptr, TEXT("ReloadMapWorld"));
        UMapLoadResult ml = LoadLevelIntoWorld(reload_w, "/Game/Maps/AuthoredMap");
        CHECK(ml.ok);
        CHECK(ml.actors_spawned >= 1);
    }

    // 2. UUIDv7 debug_set_property & debug_inspect_object + profiler_cpu_hotspots + blueprint_trace_execution + profiler_pass_breakdown
    AActor* test_act = srv.World()->SpawnActor<AActor>(FVector(10.0, 20.0, 30.0), FRotator::ZeroRotator);
    auto bp = std::make_shared<FVioBlueprintAsset>();
    VioScriptProgram prog;
    prog.program_id = Uuid7::New();
    VioScriptInstruction i1; i1.op = EExprToken::EX_IntConst; i1.int_val = 77;
    VioScriptInstruction i2; i2.op = EExprToken::EX_Return;
    prog.instructions = {i1, i2};
    CHECK(prog.CompileToBytecode());
    bp->functions["ComputeAnswer"] = std::move(prog);
    auto* rt = NewObject<UVioBlueprintRuntimeComponent>(test_act, TEXT("TraceRT"));
    rt->BlueprintAsset = bp;
    rt->RegisterComponent();
    // Register runtime for actor lookup via CallFunction
    rt->CallFunction("ComputeAnswer");

    const std::string aid = test_act->ObjectId.ToString();
    std::string r_set = callTool(6, "debug_set_property",
        "{\"object_id\":\"" + aid + "\",\"property_name\":\"Score\",\"value\":999}");
    CHECK(r_set.find("\\\"ok\\\":true") != std::string::npos);

    std::string r_ins = callTool(7, "debug_inspect_object", "{\"object_id\":\"" + aid + "\"}");
    CHECK(r_ins.find("\\\"ok\\\":true") != std::string::npos);
    CHECK(r_ins.find("999") != std::string::npos);

    callTool(8, "world_tick", "{\"dt\":0.016,\"steps\":2}");
    std::string r_hot = callTool(9, "profiler_cpu_hotspots", "{\"top_n\":10}");
    CHECK(r_hot.find("\\\"ok\\\":true") != std::string::npos);
    CHECK(r_hot.find("UWorld::Tick") != std::string::npos);

    std::string r_tr = callTool(10, "blueprint_trace_execution",
        "{\"actor_id\":\"" + aid + "\",\"function_name\":\"ComputeAnswer\",\"max_steps\":32}");
    CHECK(r_tr.find("\\\"ok\\\":true") != std::string::npos);
    CHECK(r_tr.find("\\\"return_value\\\":\\\"77\\\"") != std::string::npos);

    std::string r_pb = callTool(11, "profiler_pass_breakdown", "{\"render_fresh_frame\":true}");
    CHECK(r_pb.find("gpu_driven") != std::string::npos);

    // 3. Standalone packaging hardening (Config/*.ini, ooovio_vulkan.glsl, run.sh env vars, Content.utoc mount)
    const fs::path pkg_out = fs::temp_directory_path() / ("ooovio_t5_pkg_" + Uuid7::New().ToString());
    FPackageOptions po{};
    po.uproject_path = (tmp_proj / "T5Demo.uproject").string();
    po.output_dir = pkg_out.string();
    po.build_iostore = true;
    po.create_app_bundle = true;
    FPackageResult pr = PackageProject(po);
    CHECK(pr.ok);
    CHECK(fs::is_regular_file(pkg_out / "Config/DefaultEngine.ini", ec));
    CHECK(fs::is_regular_file(pkg_out / "Shaders/ooovio_vulkan.glsl", ec));
    CHECK(fs::is_regular_file(pkg_out / "Content/Content.utoc", ec));
    {
        std::ifstream rf(pkg_out / "run.sh");
        std::string rtxt((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
        CHECK(rtxt.find("DYLD_LIBRARY_PATH") != std::string::npos);
        CHECK(rtxt.find("OOOVIO_SHADER_DIR") != std::string::npos);
    }

    fs::remove_all(tmp_proj, ec);
    fs::remove_all(pkg_out, ec);
}
