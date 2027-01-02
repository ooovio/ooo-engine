#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooo/rhi_vulkan.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace ooo;

namespace {

struct MockVkTsState {
    uint32_t valid_bits = 64u;
    float period_ns = 10.0f;
    bool fail_readback = false;
    bool wraparound_36bit = false;
    bool negative_skew_1tick = false;

    int live_query_pools = 0;
    int create_query_pool_calls = 0;
    int destroy_query_pool_calls = 0;
    int reset_query_pool_calls = 0;
    int write_ts_calls = 0;
    int get_results_calls = 0;

    bool in_render_pass = false;
    bool reset_inside_rp = false;
    bool write_inside_rp = false;
    uint32_t last_query_count_requested = 0u;
    uint32_t last_result_flags = 0u;
    uint32_t max_written_slot = 0u;
    uint32_t written_slot_count = 0u;
    std::vector<std::pair<uint32_t, VioVkFlags>> writes;

    void ResetFrameCounters() {
        reset_query_pool_calls = 0;
        write_ts_calls = 0;
        get_results_calls = 0;
        reset_inside_rp = false;
        write_inside_rp = false;
        last_query_count_requested = 0u;
        last_result_flags = 0u;
        max_written_slot = 0u;
        written_slot_count = 0u;
        writes.clear();
    }
};

MockVkTsState g_ts_vk{};
uint64_t g_ts_next_h = 100u;

VioVkResult tsCreateInstance(const VioVkInstanceCreateInfo*, const void*, VioVkInstance* out) { *out = reinterpret_cast<void*>(0x101); return VIO_VK_SUCCESS; }
void        tsDestroyInstance(VioVkInstance, const void*) {}
VioVkResult tsEnumPhys(VioVkInstance, uint32_t* cnt, VioVkPhysicalDevice* out) {
    if (!out) { *cnt = 1u; return VIO_VK_SUCCESS; }
    *cnt = 1u; out[0] = reinterpret_cast<void*>(0x201); return VIO_VK_SUCCESS;
}
void tsGetPhysProps(VioVkPhysicalDevice, VioVkPhysicalDeviceProperties* p) {
    *p = {};
    p->apiVersion = (1u << 22) | (3u << 12);
    p->vendorID = 0x10DEu;
    p->deviceID = 0x2783u;
    p->deviceType = 2u; // DISCRETE_GPU
    std::strcpy(p->deviceName, "Mock Vulkan 1.3 Timestamp GPU");
    p->limits.timestampComputeAndGraphics = (g_ts_vk.valid_bits > 0u) ? 1u : 0u;
    p->limits.timestampPeriod = g_ts_vk.period_ns;
}
void tsGetPhysMemProps(VioVkPhysicalDevice, VioVkPhysicalDeviceMemoryProperties* m) {
    *m = {};
    m->memoryTypeCount = 2u;
    m->memoryTypes[0].propertyFlags = 0x01u;
    m->memoryTypes[1].propertyFlags = 0x06u;
    m->memoryHeapCount = 1u;
    m->memoryHeaps[0].size = 12ULL << 30;
    m->memoryHeaps[0].flags = 1u;
}
void tsGetQueueProps(VioVkPhysicalDevice, uint32_t* cnt, VioVkQueueFamilyProperties* out) {
    if (!out) { *cnt = 1u; return; }
    *cnt = 1u;
    out[0] = {};
    out[0].queueFlags = 0x03u;
    out[0].queueCount = 1u;
    out[0].timestampValidBits = g_ts_vk.valid_bits;
}
VioVkResult tsCreateDevice(VioVkPhysicalDevice, const VioVkDeviceCreateInfo*, const void*, VioVkDevice* out) { *out = reinterpret_cast<void*>(0x301); return VIO_VK_SUCCESS; }
void        tsDestroyDevice(VioVkDevice, const void*) {}
void        tsGetDeviceQueue(VioVkDevice, uint32_t, uint32_t, VioVkQueue* out) { *out = reinterpret_cast<void*>(0x401); }
VioVkResult tsCreateCmdPool(VioVkDevice, const VioVkCommandPoolCreateInfo*, const void*, VioVkCommandPool* out) { *out = ++g_ts_next_h; return VIO_VK_SUCCESS; }
void        tsDestroyCmdPool(VioVkDevice, VioVkCommandPool, const void*) {}
VioVkResult tsAllocCmdBufs(VioVkDevice, const VioVkCommandBufferAllocateInfo*, VioVkCommandBuffer* out) { *out = reinterpret_cast<void*>(0x501); return VIO_VK_SUCCESS; }
VioVkResult tsBeginCmd(VioVkCommandBuffer, const VioVkCommandBufferBeginInfo*) { return VIO_VK_SUCCESS; }
VioVkResult tsEndCmd(VioVkCommandBuffer) { return VIO_VK_SUCCESS; }
VioVkResult tsResetCmd(VioVkCommandBuffer, VioVkFlags) { return VIO_VK_SUCCESS; }
VioVkResult tsQueueSubmit(VioVkQueue, uint32_t, const VioVkSubmitInfo*, VioVkFence) { return VIO_VK_SUCCESS; }
VioVkResult tsQueueWaitIdle(VioVkQueue) { return VIO_VK_SUCCESS; }
VioVkResult tsCreateFence(VioVkDevice, const VioVkFenceCreateInfo*, const void*, VioVkFence* out) { *out = ++g_ts_next_h; return VIO_VK_SUCCESS; }
void        tsDestroyFence(VioVkDevice, VioVkFence, const void*) {}
VioVkResult tsWaitFences(VioVkDevice, uint32_t, const VioVkFence*, VioVkBool32, uint64_t) { return VIO_VK_SUCCESS; }
VioVkResult tsResetFences(VioVkDevice, uint32_t, const VioVkFence*) { return VIO_VK_SUCCESS; }
VioVkResult tsCreateBuffer(VioVkDevice, const VioVkBufferCreateInfo*, const void*, VioVkBuffer* out) { *out = ++g_ts_next_h; return VIO_VK_SUCCESS; }
void        tsDestroyBuffer(VioVkDevice, VioVkBuffer, const void*) {}
void        tsGetBufReq(VioVkDevice, VioVkBuffer, VioVkMemoryRequirements* r) { r->size = 4096u; r->alignment = 16u; r->memoryTypeBits = 0x3u; }
VioVkResult tsAllocMem(VioVkDevice, const VioVkMemoryAllocateInfo*, const void*, VioVkDeviceMemory* out) { *out = ++g_ts_next_h; return VIO_VK_SUCCESS; }
void        tsFreeMem(VioVkDevice, VioVkDeviceMemory, const void*) {}
VioVkResult tsBindBufMem(VioVkDevice, VioVkBuffer, VioVkDeviceMemory, VioVkDeviceSize) { return VIO_VK_SUCCESS; }
VioVkResult tsMapMem(VioVkDevice, VioVkDeviceMemory, VioVkDeviceSize, VioVkDeviceSize, VioVkFlags, void** out) {
    static std::vector<uint8_t> scratch(1024 * 1024, 0u);
    *out = scratch.data();
    return VIO_VK_SUCCESS;
}
void        tsUnmapMem(VioVkDevice, VioVkDeviceMemory) {}
VioVkResult tsCreateImage(VioVkDevice, const VioVkImageCreateInfo*, const void*, VioVkImage* out) { *out = ++g_ts_next_h; return VIO_VK_SUCCESS; }
void        tsDestroyImage(VioVkDevice, VioVkImage, const void*) {}
void        tsGetImgReq(VioVkDevice, VioVkImage, VioVkMemoryRequirements* r) { r->size = 65536u; r->alignment = 16u; r->memoryTypeBits = 0x1u; }
VioVkResult tsBindImgMem(VioVkDevice, VioVkImage, VioVkDeviceMemory, VioVkDeviceSize) { return VIO_VK_SUCCESS; }
VioVkResult tsCreateImgView(VioVkDevice, const VioVkImageViewCreateInfo*, const void*, VioVkImageView* out) { *out = ++g_ts_next_h; return VIO_VK_SUCCESS; }
void        tsDestroyImgView(VioVkDevice, VioVkImageView, const void*) {}
VioVkResult tsCreateShader(VioVkDevice, const VioVkShaderModuleCreateInfo*, const void*, VioVkShaderModule* out) { *out = ++g_ts_next_h; return VIO_VK_SUCCESS; }
void        tsDestroyShader(VioVkDevice, VioVkShaderModule, const void*) {}
VioVkResult tsCreatePLayout(VioVkDevice, const VioVkPipelineLayoutCreateInfo*, const void*, VioVkPipelineLayout* out) { *out = ++g_ts_next_h; return VIO_VK_SUCCESS; }
void        tsDestroyPLayout(VioVkDevice, VioVkPipelineLayout, const void*) {}
VioVkResult tsCreateComputePipes(VioVkDevice, VioVkPipelineCache, uint32_t, const VioVkComputePipelineCreateInfo*, const void*, VioVkPipeline* out) { *out = ++g_ts_next_h; return VIO_VK_SUCCESS; }
VioVkResult tsCreateGraphicsPipes(VioVkDevice, VioVkPipelineCache, uint32_t, const VioVkGraphicsPipelineCreateInfo*, const void*, VioVkPipeline* out) { *out = ++g_ts_next_h; return VIO_VK_SUCCESS; }
void        tsDestroyPipeline(VioVkDevice, VioVkPipeline, const void*) {}
void        tsCmdBarrier(VioVkCommandBuffer, VioVkFlags, VioVkFlags, VioVkFlags, uint32_t, const void*, uint32_t, const void*, uint32_t, const VioVkImageMemoryBarrier*) {}
void        tsCmdCopyBuf(VioVkCommandBuffer, VioVkBuffer, VioVkBuffer, uint32_t, const VioVkBufferCopy*) {}
void        tsCmdCopyImgToBuf(VioVkCommandBuffer, VioVkImage, uint32_t, VioVkBuffer, uint32_t, const VioVkBufferImageCopy*) {}
void        tsCmdBindPipe(VioVkCommandBuffer, uint32_t, VioVkPipeline) {}
void        tsCmdBindVB(VioVkCommandBuffer, uint32_t, uint32_t, const VioVkBuffer*, const VioVkDeviceSize*) {}
void        tsCmdBindIB(VioVkCommandBuffer, VioVkBuffer, VioVkDeviceSize, uint32_t) {}
void        tsCmdDispatch(VioVkCommandBuffer, uint32_t, uint32_t, uint32_t) {}
void        tsCmdBeginRendering(VioVkCommandBuffer, const VioVkRenderingInfo*) { g_ts_vk.in_render_pass = true; }
void        tsCmdEndRendering(VioVkCommandBuffer) { g_ts_vk.in_render_pass = false; }
void        tsCmdDrawIndexed(VioVkCommandBuffer, uint32_t, uint32_t, uint32_t, int32_t, uint32_t) {}
void        tsCmdDrawIndexedIndirect(VioVkCommandBuffer, VioVkBuffer, VioVkDeviceSize, uint32_t, uint32_t) {}

VioVkResult tsCreateQueryPool(VioVkDevice, const VioVkQueryPoolCreateInfo* ci, const void*, VioVkQueryPool* out) {
    if (!ci || ci->sType != 11u || ci->queryType != 2u || ci->queryCount == 0u) return -1;
    g_ts_vk.create_query_pool_calls++;
    g_ts_vk.live_query_pools++;
    *out = ++g_ts_next_h;
    return VIO_VK_SUCCESS;
}
void tsDestroyQueryPool(VioVkDevice, VioVkQueryPool qp, const void*) {
    if (qp != VIO_VK_NULL_HANDLE) {
        g_ts_vk.destroy_query_pool_calls++;
        g_ts_vk.live_query_pools--;
    }
}
void tsCmdResetQueryPool(VioVkCommandBuffer, VioVkQueryPool, uint32_t, uint32_t) {
    g_ts_vk.reset_query_pool_calls++;
    if (g_ts_vk.in_render_pass) g_ts_vk.reset_inside_rp = true;
}
void tsCmdWriteTimestamp(VioVkCommandBuffer, VioVkFlags stage, VioVkQueryPool, uint32_t slot) {
    g_ts_vk.write_ts_calls++;
    if (g_ts_vk.in_render_pass) g_ts_vk.write_inside_rp = true;
    g_ts_vk.writes.push_back({slot, stage});
    if (slot + 1u > g_ts_vk.max_written_slot) g_ts_vk.max_written_slot = slot + 1u;
    g_ts_vk.written_slot_count++;
}
VioVkResult tsGetQueryPoolResults(VioVkDevice, VioVkQueryPool, uint32_t first, uint32_t count,
                                  size_t data_size, void* p_data, VioVkDeviceSize stride, VioVkFlags flags) {
    g_ts_vk.get_results_calls++;
    g_ts_vk.last_query_count_requested = count;
    g_ts_vk.last_result_flags = flags;
    if (g_ts_vk.fail_readback) return -1;
    if (!p_data || stride < sizeof(uint64_t) || data_size < static_cast<size_t>(count) * sizeof(uint64_t)) return -1;
    auto* out = static_cast<uint64_t*>(p_data);
    const uint64_t mask = (g_ts_vk.valid_bits >= 64u) ? ~0ULL : ((1ULL << g_ts_vk.valid_bits) - 1ULL);
    if (g_ts_vk.negative_skew_1tick) {
        // Simulate 1-tick negative clock jitter on pass0 (end = start - 1) while frame & pass1 remain normal.
        const uint64_t vals[16] = {
            1000ULL, 101000ULL, // frame: 1.0 ms
            5000ULL, 4999ULL,   // pass0: -1 tick jitter -> must clamp to 0.0 ms, NOT 584 years!
            25000ULL, 85000ULL, // pass1: 0.6 ms
            86000ULL, 96000ULL, // pass2: 0.1 ms
            96000ULL, 97000ULL, 97000ULL, 98000ULL, 98000ULL, 99000ULL, 99000ULL, 100000ULL
        };
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t s = first + i;
            out[i] = vals[s < 16u ? s : 15u] & mask;
        }
    } else if (g_ts_vk.wraparound_36bit) {
        // Frame start near 2^36 boundary: 0xFFFFFFFF0 -> wraps cleanly across 36-bit counter!
        // Total frame delta = 40,000 ticks @ 25ns/tick = 1.000 ms!
        const uint64_t base = 0xFFFFFFFF0ULL;
        const uint64_t offsets[16] = {
            0ULL,     // 0: frame start
            40000ULL, // 1: frame end (1.0 ms)
            1000ULL,  // 2: pass0 start
            11000ULL, // 3: pass0 end (0.25 ms)
            12000ULL, // 4: pass1 start
            32000ULL, // 5: pass1 end (0.50 ms)
            33000ULL, // 6: pass2 start
            37000ULL, // 7: pass2 end (0.10 ms)
            37000ULL, 38000ULL, 38000ULL, 39000ULL, 39000ULL, 39500ULL, 39500ULL, 40000ULL
        };
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t s = first + i;
            out[i] = (base + offsets[s < 16u ? s : 15u]) & mask;
        }
    } else {
        // Normal 64-bit timestamps @ 10ns/tick:
        // Frame [1000, 101000] = 100,000 ticks = 1.000 ms
        // Pass0 [2000, 22000]  =  20,000 ticks = 0.200 ms
        // Pass1 [25000, 85000] =  60,000 ticks = 0.600 ms
        // Pass2 [86000, 96000] =  10,000 ticks = 0.100 ms
        const uint64_t vals[16] = {
            1000ULL, 101000ULL,
            2000ULL, 22000ULL,
            25000ULL, 85000ULL,
            86000ULL, 96000ULL,
            96000ULL, 97000ULL, 97000ULL, 98000ULL, 98000ULL, 99000ULL, 99000ULL, 100000ULL
        };
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t s = first + i;
            out[i] = vals[s < 16u ? s : 15u] & mask;
        }
    }
    return VIO_VK_SUCCESS;
}

FVulkanDispatchTable MakeMockTimestampTable() {
    FVulkanDispatchTable t{};
    t.vkCreateInstance = tsCreateInstance;
    t.vkDestroyInstance = tsDestroyInstance;
    t.vkEnumeratePhysicalDevices = tsEnumPhys;
    t.vkGetPhysicalDeviceProperties = tsGetPhysProps;
    t.vkGetPhysicalDeviceMemoryProperties = tsGetPhysMemProps;
    t.vkGetPhysicalDeviceQueueFamilyProperties = tsGetQueueProps;
    t.vkCreateDevice = tsCreateDevice;
    t.vkDestroyDevice = tsDestroyDevice;
    t.vkGetDeviceQueue = tsGetDeviceQueue;
    t.vkCreateCommandPool = tsCreateCmdPool;
    t.vkDestroyCommandPool = tsDestroyCmdPool;
    t.vkAllocateCommandBuffers = tsAllocCmdBufs;
    t.vkBeginCommandBuffer = tsBeginCmd;
    t.vkEndCommandBuffer = tsEndCmd;
    t.vkResetCommandBuffer = tsResetCmd;
    t.vkQueueSubmit = tsQueueSubmit;
    t.vkQueueWaitIdle = tsQueueWaitIdle;
    t.vkCreateFence = tsCreateFence;
    t.vkDestroyFence = tsDestroyFence;
    t.vkWaitForFences = tsWaitFences;
    t.vkResetFences = tsResetFences;
    t.vkCreateBuffer = tsCreateBuffer;
    t.vkDestroyBuffer = tsDestroyBuffer;
    t.vkGetBufferMemoryRequirements = tsGetBufReq;
    t.vkAllocateMemory = tsAllocMem;
    t.vkFreeMemory = tsFreeMem;
    t.vkBindBufferMemory = tsBindBufMem;
    t.vkMapMemory = tsMapMem;
    t.vkUnmapMemory = tsUnmapMem;
    t.vkCreateImage = tsCreateImage;
    t.vkDestroyImage = tsDestroyImage;
    t.vkGetImageMemoryRequirements = tsGetImgReq;
    t.vkBindImageMemory = tsBindImgMem;
    t.vkCreateImageView = tsCreateImgView;
    t.vkDestroyImageView = tsDestroyImgView;
    t.vkCreateShaderModule = tsCreateShader;
    t.vkDestroyShaderModule = tsDestroyShader;
    t.vkCreatePipelineLayout = tsCreatePLayout;
    t.vkDestroyPipelineLayout = tsDestroyPLayout;
    t.vkCreateComputePipelines = tsCreateComputePipes;
    t.vkCreateGraphicsPipelines = tsCreateGraphicsPipes;
    t.vkDestroyPipeline = tsDestroyPipeline;
    t.vkCmdPipelineBarrier = tsCmdBarrier;
    t.vkCmdCopyBuffer = tsCmdCopyBuf;
    t.vkCmdCopyImageToBuffer = tsCmdCopyImgToBuf;
    t.vkCmdBindPipeline = tsCmdBindPipe;
    t.vkCmdBindVertexBuffers = tsCmdBindVB;
    t.vkCmdBindIndexBuffer = tsCmdBindIB;
    t.vkCmdDispatch = tsCmdDispatch;
    t.vkCmdBeginRendering = tsCmdBeginRendering;
    t.vkCmdEndRendering = tsCmdEndRendering;
    t.vkCmdDrawIndexed = tsCmdDrawIndexed;
    t.vkCmdDrawIndexedIndirect = tsCmdDrawIndexedIndirect;
    t.vkCreateQueryPool = tsCreateQueryPool;
    t.vkDestroyQueryPool = tsDestroyQueryPool;
    t.vkCmdResetQueryPool = tsCmdResetQueryPool;
    t.vkCmdWriteTimestamp = tsCmdWriteTimestamp;
    t.vkGetQueryPoolResults = tsGetQueryPoolResults;
    return t;
}

} // namespace

// ============================================================================
// Issue #150 (Cross-OS Deterministic Mock):
//  - Normal 64-bit timestamps + ABI layout + outside-render-pass + exact queryCount
//  - 36-bit counter wraparound delta accuracy
//  - Disabled (r.GpuTimestampCounters=0) -> Unavailable + LastFrameGpuMs()==0
//  - timestampValidBits==0 -> no VkQueryPool + Unavailable
//  - Failed vkGetQueryPoolResults -> Unavailable + LastFrameGpuMs()==0
// ============================================================================
OOO_TEST(Issue150_VulkanGpuTimestampsMockContract) {
    FVulkanDispatchTable tbl = MakeMockTimestampTable();

    // --- Case 1: Normal 64-bit timestamps + Disable toggle + Failed readback ---
    g_ts_vk = {};
    g_ts_vk.valid_bits = 64u;
    g_ts_vk.period_ns = 10.0f;
    SetCustomVulkanDispatchForTest(&tbl);
    {
        auto dev = CreateVulkanRHIDevice();
        CHECK(dev->Initialize(128, 72, true, nullptr));
        CHECK_EQ(g_ts_vk.create_query_pool_calls, 1);
        CHECK_EQ(g_ts_vk.live_query_pools, 1);
        CHECK(dev->AreGpuTimestampCountersEnabled());

        GpuFrameConstants frame{};
        frame.view_proj.m[0] = frame.view_proj.m[5] = frame.view_proj.m[10] = frame.view_proj.m[15] = 1.0f;
        frame.cascade_view_proj[0] = frame.view_proj;

        g_ts_vk.ResetFrameCounters();
        CHECK(dev->RenderFrame(frame, {}, {}, nullptr));
        dev->WaitForGpuPassTimings();

        CHECK_EQ(g_ts_vk.reset_query_pool_calls, 1);
        CHECK(!g_ts_vk.reset_inside_rp);
        CHECK(!g_ts_vk.write_inside_rp);
        CHECK_EQ(g_ts_vk.get_results_calls, 1);
        // MUST request ONLY written slots (NEVER kMaxTsQueries=64 which deadlocks WAIT_BIT!)
        CHECK_EQ(g_ts_vk.last_query_count_requested, g_ts_vk.max_written_slot);
        CHECK(g_ts_vk.last_query_count_requested >= 6u && g_ts_vk.last_query_count_requested < 64u);
        CHECK_EQ(g_ts_vk.last_result_flags, 3u); // 64_BIT | WAIT_BIT

        CHECK(std::fabs(dev->LastFrameGpuMs() - 1.0) < 1e-4);
        const auto sum = dev->LastFrameTimingSummary();
        CHECK_EQ(sum.source, EGpuPassTimingSource::HardwarePassTimestamps);
        CHECK_EQ(sum.coverage, EGpuPassTimingCoverage::Full);
        CHECK(sum.has_command_buffer_gpu_ms);
        CHECK(std::fabs(sum.command_buffer_gpu_ms - 1.0) < 1e-4);
        CHECK(sum.clock_calibration.valid);
        CHECK_EQ(sum.clock_calibration.method, std::string("vk_timestamp_period"));
        CHECK(std::fabs(sum.clock_calibration.ns_per_gpu_tick - 10.0) < 1e-6);

        const auto passes = dev->LastPassTimings();
        CHECK_EQ(passes.size(), 3u);
        CHECK(passes[0].has_measured_gpu && passes[0].source == EGpuPassTimingSource::HardwarePassTimestamps);
        CHECK(std::fabs(passes[0].gpu_ms - 0.20) < 1e-4);
        CHECK(std::fabs(passes[1].gpu_ms - 0.60) < 1e-4);
        CHECK(std::fabs(passes[2].gpu_ms - 0.10) < 1e-4);

        // Toggle off -> Unavailable and LastFrameGpuMs() MUST reset to 0.0 (no stale value!)
        dev->SetGpuTimestampCountersEnabled(false);
        CHECK(!dev->AreGpuTimestampCountersEnabled());
        g_ts_vk.ResetFrameCounters();
        CHECK(dev->RenderFrame(frame, {}, {}, nullptr));
        CHECK_EQ(g_ts_vk.reset_query_pool_calls, 0);
        CHECK_EQ(g_ts_vk.write_ts_calls, 0);
        CHECK_EQ(g_ts_vk.get_results_calls, 0);
        CHECK_EQ(dev->LastFrameGpuMs(), 0.0);
        CHECK_EQ(dev->LastFrameTimingSummary().source, EGpuPassTimingSource::Unavailable);

        // Re-enable, then simulate failed vkGetQueryPoolResults -> clean Unavailable + LastFrameGpuMs()==0.0
        dev->SetGpuTimestampCountersEnabled(true);
        CHECK(dev->RenderFrame(frame, {}, {}, nullptr));
        CHECK(std::fabs(dev->LastFrameGpuMs() - 1.0) < 1e-4);

        g_ts_vk.fail_readback = true;
        CHECK(dev->RenderFrame(frame, {}, {}, nullptr));
        CHECK_EQ(dev->LastFrameGpuMs(), 0.0);
        CHECK_EQ(dev->LastFrameTimingSummary().source, EGpuPassTimingSource::Unavailable);
        for (const auto& pe : dev->LastPassTimings()) {
            CHECK(!pe.has_measured_gpu);
            CHECK_EQ(pe.source, EGpuPassTimingSource::Unavailable);
        }

        dev->Shutdown();
    }
    CHECK_EQ(g_ts_vk.live_query_pools, 0);

    // --- Case 2: 36-bit Hardware Counter Wraparound ---
    g_ts_vk = {};
    g_ts_vk.valid_bits = 36u;
    g_ts_vk.period_ns = 25.0f;
    g_ts_vk.wraparound_36bit = true;
    {
        auto dev = CreateVulkanRHIDevice();
        CHECK(dev->Initialize(128, 72, true, nullptr));
        GpuFrameConstants frame{};
        frame.view_proj.m[0] = frame.view_proj.m[5] = frame.view_proj.m[10] = frame.view_proj.m[15] = 1.0f;
        frame.cascade_view_proj[0] = frame.view_proj;
        CHECK(dev->RenderFrame(frame, {}, {}, nullptr));
        CHECK(std::fabs(dev->LastFrameGpuMs() - 1.0) < 1e-4);
        const auto passes = dev->LastPassTimings();
        CHECK_EQ(passes.size(), 3u);
        CHECK(std::fabs(passes[0].gpu_ms - 0.25) < 1e-4);
        CHECK(std::fabs(passes[1].gpu_ms - 0.50) < 1e-4);
        CHECK(std::fabs(passes[2].gpu_ms - 0.10) < 1e-4);
        dev->Shutdown();
    }
    CHECK_EQ(g_ts_vk.live_query_pools, 0);

    // --- Case 3: 1-tick negative clock-skew jitter must clamp to 0.0 ms (not unsigned underflow!) ---
    g_ts_vk = {};
    g_ts_vk.valid_bits = 64u;
    g_ts_vk.period_ns = 10.0f;
    g_ts_vk.negative_skew_1tick = true;
    {
        auto dev = CreateVulkanRHIDevice();
        CHECK(dev->Initialize(128, 72, true, nullptr));
        GpuFrameConstants frame{};
        frame.view_proj.m[0] = frame.view_proj.m[5] = frame.view_proj.m[10] = frame.view_proj.m[15] = 1.0f;
        frame.cascade_view_proj[0] = frame.view_proj;
        CHECK(dev->RenderFrame(frame, {}, {}, nullptr));
        CHECK(std::fabs(dev->LastFrameGpuMs() - 1.0) < 1e-4);
        const auto passes = dev->LastPassTimings();
        CHECK_EQ(passes.size(), 3u);
        CHECK_EQ(passes[0].gpu_ms, 0.0);
        CHECK(std::fabs(passes[1].gpu_ms - 0.60) < 1e-4);
        CHECK(std::fabs(passes[2].gpu_ms - 0.10) < 1e-4);
        dev->Shutdown();
    }
    CHECK_EQ(g_ts_vk.live_query_pools, 0);

    // --- Case 4: timestampValidBits == 0 (unsupported queue) ---
    g_ts_vk = {};
    g_ts_vk.valid_bits = 0u;
    g_ts_vk.period_ns = 10.0f;
    {
        auto dev = CreateVulkanRHIDevice();
        CHECK(dev->Initialize(128, 72, true, nullptr));
        CHECK_EQ(g_ts_vk.create_query_pool_calls, 0);
        CHECK(!dev->AreGpuTimestampCountersEnabled());
        GpuFrameConstants frame{};
        CHECK(dev->RenderFrame(frame, {}, {}, nullptr));
        CHECK_EQ(dev->LastFrameGpuMs(), 0.0);
        CHECK_EQ(dev->LastFrameTimingSummary().source, EGpuPassTimingSource::Unavailable);
        dev->Shutdown();
    }
    SetCustomVulkanDispatchForTest(nullptr);
}

// ============================================================================
// Issue #150 (Live Hardware Vulkan 1.3 / MoltenVK):
// Verifies real hardware VkQueryPool timestamps end-to-end on the host ICD!
// ============================================================================
OOO_TEST(Issue150_Vulkan13LiveHardwareGpuTimestamps) {
    OOO_SKIP_IF_NO_VULKAN_GPU("Issue150_Vulkan13LiveHardwareGpuTimestamps");
    auto vk = CreateVulkanRHIDevice();
    CHECK(vk != nullptr);
    CHECK(vk->Initialize(320, 180, true, nullptr));
    const auto st = GetVulkanRuntimeStats(vk.get());
    CHECK(st.hardware_active);

    const Uuid7 mid = Uuid7::New();
    std::vector<GpuVertex> verts(3);
    verts[0].pos[0] = -100.f; verts[0].pos[1] = 200.f; verts[0].pos[2] = -50.f; verts[0].normal[1] = -32767; verts[0].color[0] = verts[0].color[1] = verts[0].color[2] = verts[0].color[3] = 255u;
    verts[1].pos[0] =  100.f; verts[1].pos[1] = 200.f; verts[1].pos[2] = -50.f; verts[1].normal[1] = -32767; verts[1].color[0] = verts[1].color[1] = verts[1].color[2] = verts[1].color[3] = 255u;
    verts[2].pos[0] =    0.f; verts[2].pos[1] = 200.f; verts[2].pos[2] = 100.f; verts[2].normal[1] = -32767; verts[2].color[0] = verts[2].color[1] = verts[2].color[2] = verts[2].color[3] = 255u;
    std::vector<uint32_t> idxs = {0u, 1u, 2u};
    CHECK(vk->UploadStaticMesh(mid, verts.data(), 3u, idxs.data(), 3u, 1u));

    GpuFrameConstants frame{};
    frame.view_proj.m[0] = frame.view_proj.m[5] = frame.view_proj.m[10] = frame.view_proj.m[15] = 1.0f;
    frame.inv_view_proj = frame.view_proj;
    frame.prev_view_proj = frame.view_proj;
    for (int c = 0; c < 3; ++c) frame.cascade_view_proj[c] = frame.view_proj;
    frame.sun_dir[2] = 1.0f; frame.sun_dir[3] = 4.0f;
    frame.sun_color[0] = frame.sun_color[1] = frame.sun_color[2] = 1.0f; frame.sun_color[3] = 1.8f;
    frame.sky_color[0] = 0.4f; frame.sky_color[1] = 0.6f; frame.sky_color[2] = 0.9f;
    frame.jitter_params[3] = static_cast<float>(1u | 2u | 8u | 32u);

    RenderDrawItem item{};
    item.mesh_id = mid;
    item.vertex_count = 3u;
    item.index_count = 3u;
    item.cast_shadow = true;
    item.uniforms.model = frame.view_proj;
    item.uniforms.base_color[0] = 0.8f; item.uniforms.base_color[1] = 0.7f; item.uniforms.base_color[2] = 0.6f; item.uniforms.base_color[3] = 1.0f;
    item.uniforms.material_params[0] = 0.6f;

    CHECK(vk->RenderFrame(frame, {item}, {}, nullptr));
    CHECK(vk->RenderFrame(frame, {item}, {}, nullptr));
    vk->WaitForGpuPassTimings();

    if (vk->AreGpuTimestampCountersEnabled()) {
        const auto sum = vk->LastFrameTimingSummary();
        const auto passes = vk->LastPassTimings();
        std::printf("  [Issue150 LiveVulkan] frame_gpu_ms=%.4f ms  passes=%zu  source=%s  ns_per_tick=%.4f\n",
                    vk->LastFrameGpuMs(), passes.size(),
                    GpuPassTimingSourceName(sum.source),
                    sum.clock_calibration.ns_per_gpu_tick);
        CHECK_EQ(sum.source, EGpuPassTimingSource::HardwarePassTimestamps);
        CHECK_EQ(sum.coverage, EGpuPassTimingCoverage::Full);
        CHECK(sum.clock_calibration.valid);
        CHECK(vk->LastFrameGpuMs() >= 0.0 && vk->LastFrameGpuMs() < 5000.0);
        CHECK(!passes.empty());
        int measured_cnt = 0;
        for (const auto& pe : passes) {
            if (pe.has_measured_gpu) {
                CHECK_EQ(pe.source, EGpuPassTimingSource::HardwarePassTimestamps);
                CHECK(pe.gpu_ms >= 0.0 && pe.gpu_ms < 5000.0);
                ++measured_cnt;
            }
        }
        CHECK(measured_cnt >= 2);

        // Disabling counters must cleanly turn off readback and reset LastFrameGpuMs() to 0.0
        vk->SetGpuTimestampCountersEnabled(false);
        CHECK(vk->RenderFrame(frame, {item}, {}, nullptr));
        CHECK_EQ(vk->LastFrameGpuMs(), 0.0);
        CHECK_EQ(vk->LastFrameTimingSummary().source, EGpuPassTimingSource::Unavailable);
    } else {
        std::printf("  [Issue150 LiveVulkan] ICD reported no timestamp support; verifying Unavailable contract\n");
        CHECK_EQ(vk->LastFrameGpuMs(), 0.0);
        CHECK_EQ(vk->LastFrameTimingSummary().source, EGpuPassTimingSource::Unavailable);
    }

    vk->Shutdown();
}
