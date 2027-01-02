#pragma once

#include "ooo/rhi.h"
#include "ooo/window.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace ooo {

// ============================================================================
// Self-contained Vulkan 1.3 C ABI definitions (no SDK header required)
// Compatible with Vulkan 1.3 spec on Linux, macOS (MoltenVK), and Windows.
// ============================================================================
using VioVkResult = int32_t;
using VioVkFlags = uint32_t;
using VioVkBool32 = uint32_t;
using VioVkDeviceSize = uint64_t;
using VioVkStructureType = uint32_t;

using VioVkInstance = void*;
using VioVkPhysicalDevice = void*;
using VioVkDevice = void*;
using VioVkQueue = void*;
using VioVkCommandBuffer = void*;

using VioVkCommandPool = uint64_t;
using VioVkFence = uint64_t;
using VioVkBuffer = uint64_t;
using VioVkDeviceMemory = uint64_t;
using VioVkImage = uint64_t;
using VioVkImageView = uint64_t;
using VioVkShaderModule = uint64_t;
using VioVkPipelineLayout = uint64_t;
using VioVkPipeline = uint64_t;
using VioVkPipelineCache = uint64_t;
using VioVkDescriptorSetLayout = uint64_t;
using VioVkDescriptorPool = uint64_t;
using VioVkDescriptorSet = uint64_t;
using VioVkSampler = uint64_t;
using VioVkQueryPool = uint64_t;
using VioVkSurfaceKHR = uint64_t;
using VioVkSwapchainKHR = uint64_t;
using VioVkAccelerationStructureKHR = uint64_t;

static constexpr VioVkResult VIO_VK_SUCCESS = 0;
static constexpr uint64_t VIO_VK_NULL_HANDLE = 0;

struct VioVkApplicationInfo {
    VioVkStructureType sType = 0;
    const void* pNext = nullptr;
    const char* pApplicationName = nullptr;
    uint32_t applicationVersion = 0;
    const char* pEngineName = nullptr;
    uint32_t engineVersion = 0;
    uint32_t apiVersion = 0;
};

struct VioVkInstanceCreateInfo {
    VioVkStructureType sType = 1;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    const VioVkApplicationInfo* pApplicationInfo = nullptr;
    uint32_t enabledLayerCount = 0;
    const char* const* ppEnabledLayerNames = nullptr;
    uint32_t enabledExtensionCount = 0;
    const char* const* ppEnabledExtensionNames = nullptr;
};

struct alignas(8) VioVkPhysicalDeviceLimits {
    uint8_t raw_before_sampled[80]{};
    uint32_t maxPerStageDescriptorSampledImages = 16u;
    uint8_t raw_between_sampled_and_aniso[188]{};
    float maxSamplerAnisotropy = 1.0f;
    uint8_t raw_between_aniso_and_ts[144]{};
    VioVkBool32 timestampComputeAndGraphics = 0;
    float timestampPeriod = 0.0f;
    uint8_t raw_after_timestamps[76]{};
};
static_assert(sizeof(VioVkPhysicalDeviceLimits) == 504, "VkPhysicalDeviceLimits must be 504 bytes");
static_assert(offsetof(VioVkPhysicalDeviceLimits, maxPerStageDescriptorSampledImages) == 80,
              "VkPhysicalDeviceLimits::maxPerStageDescriptorSampledImages offset must be 80");
static_assert(offsetof(VioVkPhysicalDeviceLimits, maxSamplerAnisotropy) == 272,
              "VkPhysicalDeviceLimits::maxSamplerAnisotropy offset must be 272");
static_assert(offsetof(VioVkPhysicalDeviceLimits, timestampComputeAndGraphics) == 420,
              "VkPhysicalDeviceLimits::timestampComputeAndGraphics offset must be 420");
static_assert(offsetof(VioVkPhysicalDeviceLimits, timestampPeriod) == 424,
              "VkPhysicalDeviceLimits::timestampPeriod offset must be 424");

struct VioVkPhysicalDeviceDescriptorIndexingFeatures {
    VioVkStructureType sType = 1000161001u; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES
    void* pNext = nullptr;
    VioVkBool32 fields[20]{}; // fields[4] == shaderSampledImageArrayNonUniformIndexing (byte offset 32)
};
static_assert(sizeof(VioVkPhysicalDeviceDescriptorIndexingFeatures) == 96,
              "VkPhysicalDeviceDescriptorIndexingFeatures must be 96 bytes");
static_assert(offsetof(VioVkPhysicalDeviceDescriptorIndexingFeatures, fields) + 4u * sizeof(VioVkBool32) == 32,
              "shaderSampledImageArrayNonUniformIndexing offset must be 32");

struct VioVkPhysicalDeviceSparseProperties {
    VioVkBool32 residencyStandard2DBlockShape = 0;
    VioVkBool32 residencyStandard2DMultisampleBlockShape = 0;
    VioVkBool32 residencyStandard3DBlockShape = 0;
    VioVkBool32 residencyAlignedMipSize = 0;
    VioVkBool32 residencyNonResidentStrict = 0;
};
static_assert(sizeof(VioVkPhysicalDeviceSparseProperties) == 20, "VkPhysicalDeviceSparseProperties must be 20 bytes");

struct VioVkPhysicalDeviceProperties {
    uint32_t apiVersion = 0;
    uint32_t driverVersion = 0;
    uint32_t vendorID = 0;
    uint32_t deviceID = 0;
    uint32_t deviceType = 0;
    char deviceName[256]{};
    uint8_t pipelineCacheUUID[16]{};
    VioVkPhysicalDeviceLimits limits{};
    VioVkPhysicalDeviceSparseProperties sparseProperties{};
};
static_assert(offsetof(VioVkPhysicalDeviceProperties, limits) == 296,
              "VkPhysicalDeviceProperties::limits offset must be 296");
static_assert(offsetof(VioVkPhysicalDeviceProperties, sparseProperties) == 800,
              "VkPhysicalDeviceProperties::sparseProperties offset must be 800");
static_assert(sizeof(VioVkPhysicalDeviceProperties) == 824,
              "VkPhysicalDeviceProperties must be 824 bytes");

struct VioVkMemoryType {
    VioVkFlags propertyFlags = 0;
    uint32_t heapIndex = 0;
};

struct VioVkMemoryHeap {
    VioVkDeviceSize size = 0;
    VioVkFlags flags = 0;
};

struct VioVkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount = 0;
    VioVkMemoryType memoryTypes[32]{};
    uint32_t memoryHeapCount = 0;
    VioVkMemoryHeap memoryHeaps[16]{};
};

struct VioVkExtent3D {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
};

struct VioVkQueueFamilyProperties {
    VioVkFlags queueFlags = 0;
    uint32_t queueCount = 0;
    uint32_t timestampValidBits = 0;
    VioVkExtent3D minImageTransferGranularity{};
};

struct VioVkDeviceQueueCreateInfo {
    VioVkStructureType sType = 2;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t queueFamilyIndex = 0;
    uint32_t queueCount = 1;
    const float* pQueuePriorities = nullptr;
};

struct VioVkDeviceCreateInfo {
    VioVkStructureType sType = 3;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t queueCreateInfoCount = 0;
    const VioVkDeviceQueueCreateInfo* pQueueCreateInfos = nullptr;
    uint32_t enabledLayerCount = 0;
    const char* const* ppEnabledLayerNames = nullptr;
    uint32_t enabledExtensionCount = 0;
    const char* const* ppEnabledExtensionNames = nullptr;
    const void* pEnabledFeatures = nullptr;
};

struct VioVkCommandPoolCreateInfo {
    VioVkStructureType sType = 39;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t queueFamilyIndex = 0;
};

struct VioVkCommandBufferAllocateInfo {
    VioVkStructureType sType = 40;
    const void* pNext = nullptr;
    VioVkCommandPool commandPool = 0;
    uint32_t level = 0;
    uint32_t commandBufferCount = 1;
};

struct VioVkCommandBufferBeginInfo {
    VioVkStructureType sType = 42;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    const void* pInheritanceInfo = nullptr;
};

struct VioVkSubmitInfo {
    VioVkStructureType sType = 4;
    const void* pNext = nullptr;
    uint32_t waitSemaphoreCount = 0;
    const uint64_t* pWaitSemaphores = nullptr;
    const VioVkFlags* pWaitDstStageMask = nullptr;
    uint32_t commandBufferCount = 0;
    const VioVkCommandBuffer* pCommandBuffers = nullptr;
    uint32_t signalSemaphoreCount = 0;
    const uint64_t* pSignalSemaphores = nullptr;
};

struct VioVkFenceCreateInfo {
    VioVkStructureType sType = 8;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
};

struct VioVkSemaphoreCreateInfo {
    VioVkStructureType sType = 9;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
};

struct VioVkQueryPoolCreateInfo {
    VioVkStructureType sType = 11; // VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t queryType = 2;        // VK_QUERY_TYPE_TIMESTAMP
    uint32_t queryCount = 0;
    VioVkFlags pipelineStatistics = 0;
};

struct VioVkPipelineCacheCreateInfo {
    VioVkStructureType sType = 17; // VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    size_t initialDataSize = 0;
    const void* pInitialData = nullptr;
};

struct VioVkBufferCreateInfo {
    VioVkStructureType sType = 12;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    VioVkDeviceSize size = 0;
    VioVkFlags usage = 0;
    uint32_t sharingMode = 0;
    uint32_t queueFamilyIndexCount = 0;
    const uint32_t* pQueueFamilyIndices = nullptr;
};

struct VioVkMemoryRequirements {
    VioVkDeviceSize size = 0;
    VioVkDeviceSize alignment = 16;
    uint32_t memoryTypeBits = 0xFFFFFFFFu;
};

struct VioVkMemoryAllocateInfo {
    VioVkStructureType sType = 5;
    const void* pNext = nullptr;
    VioVkDeviceSize allocationSize = 0;
    uint32_t memoryTypeIndex = 0;
};

struct VioVkImageCreateInfo {
    VioVkStructureType sType = 14;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t imageType = 1; // 2D
    uint32_t format = 37;   // R8G8B8A8_UNORM
    VioVkExtent3D extent{};
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    uint32_t samples = 1;
    uint32_t tiling = 0;
    VioVkFlags usage = 0;
    uint32_t sharingMode = 0;
    uint32_t queueFamilyIndexCount = 0;
    const uint32_t* pQueueFamilyIndices = nullptr;
    uint32_t initialLayout = 0;
};

struct VioVkImageSubresourceRange {
    VioVkFlags aspectMask = 1;
    uint32_t baseMipLevel = 0;
    uint32_t levelCount = 1;
    uint32_t baseArrayLayer = 0;
    uint32_t layerCount = 1;
};

struct VioVkImageViewCreateInfo {
    VioVkStructureType sType = 15;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    VioVkImage image = 0;
    uint32_t viewType = 1;
    uint32_t format = 37;
    uint32_t components[4]{};
    VioVkImageSubresourceRange subresourceRange{};
};

struct VioVkShaderModuleCreateInfo {
    VioVkStructureType sType = 16;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    size_t codeSize = 0;
    const uint32_t* pCode = nullptr;
};

struct VioVkPipelineLayoutCreateInfo {
    VioVkStructureType sType = 30;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t setLayoutCount = 0;
    const uint64_t* pSetLayouts = nullptr;
    uint32_t pushConstantRangeCount = 0;
    const void* pPushConstantRanges = nullptr;
};

struct VioVkPipelineShaderStageCreateInfo {
    VioVkStructureType sType = 18;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    VioVkFlags stage = 0;
    VioVkShaderModule module = 0;
    const char* pName = "main";
    const void* pSpecializationInfo = nullptr;
};

struct VioVkComputePipelineCreateInfo {
    VioVkStructureType sType = 29;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    VioVkPipelineShaderStageCreateInfo stage{};
    VioVkPipelineLayout layout = 0;
    VioVkPipeline basePipelineHandle = 0;
    int32_t basePipelineIndex = -1;
};

struct VioVkGraphicsPipelineCreateInfo {
    VioVkStructureType sType = 28;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t stageCount = 0;
    const VioVkPipelineShaderStageCreateInfo* pStages = nullptr;
    const void* pVertexInputState = nullptr;
    const void* pInputAssemblyState = nullptr;
    const void* pTessellationState = nullptr;
    const void* pViewportState = nullptr;
    const void* pRasterizationState = nullptr;
    const void* pMultisampleState = nullptr;
    const void* pDepthStencilState = nullptr;
    const void* pColorBlendState = nullptr;
    const void* pDynamicState = nullptr;
    VioVkPipelineLayout layout = 0;
    uint64_t renderPass = 0;
    uint32_t subpass = 0;
    VioVkPipeline basePipelineHandle = 0;
    int32_t basePipelineIndex = -1;
};

struct VioVkOffset2D { int32_t x = 0; int32_t y = 0; };
struct VioVkExtent2D { uint32_t width = 0; uint32_t height = 0; };
struct VioVkRect2D   { VioVkOffset2D offset{}; VioVkExtent2D extent{}; };

struct VioVkRenderingAttachmentInfo {
    VioVkStructureType sType = 1000044001;
    const void* pNext = nullptr;
    VioVkImageView imageView = 0;
    uint32_t imageLayout = 2;
    uint32_t resolveMode = 0;
    VioVkImageView resolveImageView = 0;
    uint32_t resolveImageLayout = 0;
    uint32_t loadOp = 1;
    uint32_t storeOp = 0;
    float clearValue[4]{};
};

struct VioVkRenderingInfo {
    VioVkStructureType sType = 1000044000;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    VioVkRect2D renderArea{};
    uint32_t layerCount = 1;
    uint32_t viewMask = 0;
    uint32_t colorAttachmentCount = 0;
    const VioVkRenderingAttachmentInfo* pColorAttachments = nullptr;
    const VioVkRenderingAttachmentInfo* pDepthAttachment = nullptr;
    const VioVkRenderingAttachmentInfo* pStencilAttachment = nullptr;
};

struct VioVkBufferCopy {
    VioVkDeviceSize srcOffset = 0;
    VioVkDeviceSize dstOffset = 0;
    VioVkDeviceSize size = 0;
};

struct VioVkImageSubresourceLayers {
    VioVkFlags aspectMask = 1;
    uint32_t mipLevel = 0;
    uint32_t baseArrayLayer = 0;
    uint32_t layerCount = 1;
};

struct VioVkOffset3D { int32_t x = 0; int32_t y = 0; int32_t z = 0; };

struct VioVkBufferImageCopy {
    VioVkDeviceSize bufferOffset = 0;
    uint32_t bufferRowLength = 0;
    uint32_t bufferImageHeight = 0;
    VioVkImageSubresourceLayers imageSubresource{};
    VioVkOffset3D imageOffset{};
    VioVkExtent3D imageExtent{};
};

struct VioVkImageMemoryBarrier {
    VioVkStructureType sType = 45;
    const void* pNext = nullptr;
    VioVkFlags srcAccessMask = 0;
    VioVkFlags dstAccessMask = 0;
    uint32_t oldLayout = 0;
    uint32_t newLayout = 0;
    uint32_t srcQueueFamilyIndex = 0xFFFFFFFFu;
    uint32_t dstQueueFamilyIndex = 0xFFFFFFFFu;
    VioVkImage image = 0;
    VioVkImageSubresourceRange subresourceRange{};
};

struct VioVkDrawIndexedIndirectCommand {
    uint32_t indexCount = 0;
    uint32_t instanceCount = 1;
    uint32_t firstIndex = 0;
    int32_t  vertexOffset = 0;
    uint32_t firstInstance = 0;
};
static_assert(sizeof(VioVkDrawIndexedIndirectCommand) == 20, "VkDrawIndexedIndirectCommand must be 20 bytes");

struct VioVkAccelerationStructureCreateInfoKHR {
    VioVkStructureType sType = 1000150017;
    const void* pNext = nullptr;
    VioVkFlags createFlags = 0;
    VioVkBuffer buffer = 0;
    VioVkDeviceSize offset = 0;
    VioVkDeviceSize size = 0;
    uint32_t type = 0; // 0=TLAS, 1=BLAS
    uint64_t deviceAddress = 0;
};

struct VioVkAccelerationStructureBuildGeometryInfoKHR {
    VioVkStructureType sType = 1000150000;
    const void* pNext = nullptr;
    uint32_t type = 0;
    VioVkFlags flags = 0;
    uint32_t mode = 0;
    VioVkAccelerationStructureKHR srcAccelerationStructure = 0;
    VioVkAccelerationStructureKHR dstAccelerationStructure = 0;
    uint32_t geometryCount = 0;
    const void* pGeometries = nullptr;
    const void* const* ppGeometries = nullptr;
    uint64_t scratchData = 0;
};

struct VioVkAccelerationStructureBuildRangeInfoKHR {
    uint32_t primitiveCount = 0;
    uint32_t primitiveOffset = 0;
    uint32_t firstVertex = 0;
    uint32_t transformOffset = 0;
};

struct VioVkExtensionProperties {
    char extensionName[256]{};
    uint32_t specVersion = 0;
};

struct VioVkPhysicalDeviceDynamicRenderingFeatures {
    VioVkStructureType sType = 1000044003;
    void* pNext = nullptr;
    VioVkBool32 dynamicRendering = 1;
};

struct VioVkPhysicalDeviceShaderDemoteToHelperInvocationFeatures {
    VioVkStructureType sType = 1000276000;
    void* pNext = nullptr;
    VioVkBool32 shaderDemoteToHelperInvocation = 0;
};

struct VioVkPhysicalDeviceFeatures2 {
    VioVkStructureType sType = 1000059000;
    void* pNext = nullptr;
    VioVkBool32 features[55]{};
};

struct VioVkPipelineRenderingCreateInfo {
    VioVkStructureType sType = 1000044002;
    const void* pNext = nullptr;
    uint32_t viewMask = 0;
    uint32_t colorAttachmentCount = 0;
    const uint32_t* pColorAttachmentFormats = nullptr;
    uint32_t depthAttachmentFormat = 0;
    uint32_t stencilAttachmentFormat = 0;
};

struct VioVkDescriptorSetLayoutBinding {
    uint32_t binding = 0;
    uint32_t descriptorType = 6; // VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
    uint32_t descriptorCount = 1;
    VioVkFlags stageFlags = 0;
    const uint64_t* pImmutableSamplers = nullptr;
};

struct VioVkDescriptorSetLayoutCreateInfo {
    VioVkStructureType sType = 32;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t bindingCount = 0;
    const VioVkDescriptorSetLayoutBinding* pBindings = nullptr;
};

struct VioVkDescriptorPoolSize {
    uint32_t type = 6;
    uint32_t descriptorCount = 1;
};

struct VioVkDescriptorPoolCreateInfo {
    VioVkStructureType sType = 33;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t maxSets = 1;
    uint32_t poolSizeCount = 0;
    const VioVkDescriptorPoolSize* pPoolSizes = nullptr;
};

struct VioVkDescriptorSetAllocateInfo {
    VioVkStructureType sType = 34;
    const void* pNext = nullptr;
    VioVkDescriptorPool descriptorPool = 0;
    uint32_t descriptorSetCount = 1;
    const VioVkDescriptorSetLayout* pSetLayouts = nullptr;
};

struct VioVkDescriptorBufferInfo {
    VioVkBuffer buffer = 0;
    VioVkDeviceSize offset = 0;
    VioVkDeviceSize range = 0;
};

struct VioVkDescriptorImageInfo {
    VioVkSampler sampler = 0;
    VioVkImageView imageView = 0;
    uint32_t imageLayout = 5; // SHADER_READ_ONLY_OPTIMAL
};

struct VioVkSamplerCreateInfo {
    VioVkStructureType sType = 31;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t magFilter = 1; // LINEAR
    uint32_t minFilter = 1; // LINEAR
    uint32_t mipmapMode = 1; // LINEAR
    uint32_t addressModeU = 0; // REPEAT
    uint32_t addressModeV = 0;
    uint32_t addressModeW = 0;
    float mipLodBias = 0.0f;
    VioVkBool32 anisotropyEnable = 0;
    float maxAnisotropy = 1.0f;
    VioVkBool32 compareEnable = 0;
    uint32_t compareOp = 0;
    float minLod = 0.0f;
    float maxLod = 0.0f;
    uint32_t borderColor = 4; // FLOAT_OPAQUE_WHITE
    VioVkBool32 unnormalizedCoordinates = 0;
};

struct VioVkMetalSurfaceCreateInfoEXT {
    VioVkStructureType sType = 1000217000;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    const void* pLayer = nullptr;
};

struct VioVkWin32SurfaceCreateInfoKHR {
    VioVkStructureType sType = 1000009000;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    void* hinstance = nullptr;
    void* hwnd = nullptr;
};

struct VioVkWaylandSurfaceCreateInfoKHR {
    VioVkStructureType sType = 1000006000u; // VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    void* display = nullptr;
    void* surface = nullptr;
};

struct VioVkXlibSurfaceCreateInfoKHR {
    VioVkStructureType sType = 1000004000u; // VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    void* dpy = nullptr;
    unsigned long window = 0;
};

struct VioVkSurfaceCapabilitiesKHR {
    uint32_t minImageCount = 2;
    uint32_t maxImageCount = 0;
    VioVkExtent2D currentExtent{};
    VioVkExtent2D minImageExtent{};
    VioVkExtent2D maxImageExtent{};
    uint32_t maxImageArrayLayers = 1;
    VioVkFlags supportedTransforms = 1;
    uint32_t currentTransform = 1;
    VioVkFlags supportedCompositeAlpha = 1;
    VioVkFlags supportedUsageFlags = 0x12;
};

struct VioVkSwapchainCreateInfoKHR {
    VioVkStructureType sType = 1000001000;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    VioVkSurfaceKHR surface = 0;
    uint32_t minImageCount = 2;
    uint32_t imageFormat = 37;
    uint32_t imageColorSpace = 0;
    VioVkExtent2D imageExtent{};
    uint32_t imageArrayLayers = 1;
    VioVkFlags imageUsage = 0x12; // COLOR_ATTACHMENT | TRANSFER_DST
    uint32_t imageSharingMode = 0;
    uint32_t queueFamilyIndexCount = 0;
    const uint32_t* pQueueFamilyIndices = nullptr;
    uint32_t preTransform = 1;
    uint32_t compositeAlpha = 1;
    uint32_t presentMode = 2; // FIFO
    VioVkBool32 clipped = 1;
    VioVkSwapchainKHR oldSwapchain = 0;
};

struct VioVkPresentInfoKHR {
    VioVkStructureType sType = 1000001001;
    const void* pNext = nullptr;
    uint32_t waitSemaphoreCount = 0;
    const uint64_t* pWaitSemaphores = nullptr;
    uint32_t swapchainCount = 0;
    const VioVkSwapchainKHR* pSwapchains = nullptr;
    const uint32_t* pImageIndices = nullptr;
    VioVkResult* pResults = nullptr;
};

struct VioVkImageCopy {
    VioVkImageSubresourceLayers srcSubresource{};
    VioVkOffset3D srcOffset{};
    VioVkImageSubresourceLayers dstSubresource{};
    VioVkOffset3D dstOffset{};
    VioVkExtent3D extent{};
};

struct VioVkImageBlit {
    VioVkImageSubresourceLayers srcSubresource{};
    VioVkOffset3D srcOffsets[2]{};
    VioVkImageSubresourceLayers dstSubresource{};
    VioVkOffset3D dstOffsets[2]{};
};

struct VioVkWriteDescriptorSet {
    VioVkStructureType sType = 35;
    const void* pNext = nullptr;
    VioVkDescriptorSet dstSet = 0;
    uint32_t dstBinding = 0;
    uint32_t dstArrayElement = 0;
    uint32_t descriptorCount = 1;
    uint32_t descriptorType = 6;
    const void* pImageInfo = nullptr;
    const VioVkDescriptorBufferInfo* pBufferInfo = nullptr;
    const void* pTexelBufferView = nullptr;
};

struct VioVkPushConstantRange {
    VioVkFlags stageFlags = 0;
    uint32_t offset = 0;
    uint32_t size = 0;
};

struct VioVkVertexInputBindingDescription {
    uint32_t binding = 0;
    uint32_t stride = 0;
    uint32_t inputRate = 0;
};

struct VioVkVertexInputAttributeDescription {
    uint32_t location = 0;
    uint32_t binding = 0;
    uint32_t format = 0;
    uint32_t offset = 0;
};

struct VioVkPipelineVertexInputStateCreateInfo {
    VioVkStructureType sType = 19;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t vertexBindingDescriptionCount = 0;
    const VioVkVertexInputBindingDescription* pVertexBindingDescriptions = nullptr;
    uint32_t vertexAttributeDescriptionCount = 0;
    const VioVkVertexInputAttributeDescription* pVertexAttributeDescriptions = nullptr;
};

struct VioVkPipelineInputAssemblyStateCreateInfo {
    VioVkStructureType sType = 20;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t topology = 3; // TRIANGLE_LIST
    VioVkBool32 primitiveRestartEnable = 0;
};

struct VioVkViewport {
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float minDepth = 0.0f;
    float maxDepth = 1.0f;
};

struct VioVkPipelineViewportStateCreateInfo {
    VioVkStructureType sType = 22;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t viewportCount = 1;
    const VioVkViewport* pViewports = nullptr;
    uint32_t scissorCount = 1;
    const VioVkRect2D* pScissors = nullptr;
};

struct VioVkPipelineRasterizationStateCreateInfo {
    VioVkStructureType sType = 23;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    VioVkBool32 depthClampEnable = 0;
    VioVkBool32 rasterizerDiscardEnable = 0;
    uint32_t polygonMode = 0; // FILL
    VioVkFlags cullMode = 0;  // NONE
    uint32_t frontFace = 0;   // COUNTER_CLOCKWISE
    VioVkBool32 depthBiasEnable = 0;
    float depthBiasConstantFactor = 0.0f;
    float depthBiasClamp = 0.0f;
    float depthBiasSlopeFactor = 0.0f;
    float lineWidth = 1.0f;
};

struct VioVkPipelineMultisampleStateCreateInfo {
    VioVkStructureType sType = 24;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t rasterizationSamples = 1;
    VioVkBool32 sampleShadingEnable = 0;
    float minSampleShading = 1.0f;
    const uint32_t* pSampleMask = nullptr;
    VioVkBool32 alphaToCoverageEnable = 0;
    VioVkBool32 alphaToOneEnable = 0;
};

struct VioVkStencilOpState {
    uint32_t failOp = 0;
    uint32_t passOp = 0;
    uint32_t depthFailOp = 0;
    uint32_t compareOp = 0;
    uint32_t compareMask = 0;
    uint32_t writeMask = 0;
    uint32_t reference = 0;
};

struct VioVkPipelineDepthStencilStateCreateInfo {
    VioVkStructureType sType = 25;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    VioVkBool32 depthTestEnable = 0;
    VioVkBool32 depthWriteEnable = 0;
    uint32_t depthCompareOp = 3; // LESS_OR_EQUAL
    VioVkBool32 depthBoundsTestEnable = 0;
    VioVkBool32 stencilTestEnable = 0;
    VioVkStencilOpState front{};
    VioVkStencilOpState back{};
    float minDepthBounds = 0.0f;
    float maxDepthBounds = 1.0f;
};

struct VioVkPipelineColorBlendAttachmentState {
    VioVkBool32 blendEnable = 0;
    uint32_t srcColorBlendFactor = 1;
    uint32_t dstColorBlendFactor = 0;
    uint32_t colorBlendOp = 0;
    uint32_t srcAlphaBlendFactor = 1;
    uint32_t dstAlphaBlendFactor = 0;
    uint32_t alphaBlendOp = 0;
    VioVkFlags colorWriteMask = 0xFu;
};

struct VioVkPipelineColorBlendStateCreateInfo {
    VioVkStructureType sType = 26;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    VioVkBool32 logicOpEnable = 0;
    uint32_t logicOp = 0;
    uint32_t attachmentCount = 0;
    const VioVkPipelineColorBlendAttachmentState* pAttachments = nullptr;
    float blendConstants[4]{};
};

struct VioVkPipelineDynamicStateCreateInfo {
    VioVkStructureType sType = 27;
    const void* pNext = nullptr;
    VioVkFlags flags = 0;
    uint32_t dynamicStateCount = 0;
    const uint32_t* pDynamicStates = nullptr;
};

// Dynamic Vulkan 1.3 dispatch table (populated from ICD via dlopen/LoadLibrary or test mock)
struct FVulkanDispatchTable {
    VioVkResult (*vkCreateInstance)(const VioVkInstanceCreateInfo*, const void*, VioVkInstance*) = nullptr;
    void        (*vkDestroyInstance)(VioVkInstance, const void*) = nullptr;
    VioVkResult (*vkEnumeratePhysicalDevices)(VioVkInstance, uint32_t*, VioVkPhysicalDevice*) = nullptr;
    void        (*vkGetPhysicalDeviceProperties)(VioVkPhysicalDevice, VioVkPhysicalDeviceProperties*) = nullptr;
    void        (*vkGetPhysicalDeviceMemoryProperties)(VioVkPhysicalDevice, VioVkPhysicalDeviceMemoryProperties*) = nullptr;
    void        (*vkGetPhysicalDeviceQueueFamilyProperties)(VioVkPhysicalDevice, uint32_t*, VioVkQueueFamilyProperties*) = nullptr;
    VioVkResult (*vkEnumerateDeviceExtensionProperties)(VioVkPhysicalDevice, const char*, uint32_t*, VioVkExtensionProperties*) = nullptr;
    VioVkResult (*vkCreateDevice)(VioVkPhysicalDevice, const VioVkDeviceCreateInfo*, const void*, VioVkDevice*) = nullptr;
    void        (*vkDestroyDevice)(VioVkDevice, const void*) = nullptr;
    void*       (*vkGetDeviceProcAddr)(VioVkDevice, const char*) = nullptr;
    void        (*vkGetDeviceQueue)(VioVkDevice, uint32_t, uint32_t, VioVkQueue*) = nullptr;

    VioVkResult (*vkCreateCommandPool)(VioVkDevice, const VioVkCommandPoolCreateInfo*, const void*, VioVkCommandPool*) = nullptr;
    void        (*vkDestroyCommandPool)(VioVkDevice, VioVkCommandPool, const void*) = nullptr;
    VioVkResult (*vkAllocateCommandBuffers)(VioVkDevice, const VioVkCommandBufferAllocateInfo*, VioVkCommandBuffer*) = nullptr;
    VioVkResult (*vkBeginCommandBuffer)(VioVkCommandBuffer, const VioVkCommandBufferBeginInfo*) = nullptr;
    VioVkResult (*vkEndCommandBuffer)(VioVkCommandBuffer) = nullptr;
    VioVkResult (*vkResetCommandBuffer)(VioVkCommandBuffer, VioVkFlags) = nullptr;
    VioVkResult (*vkQueueSubmit)(VioVkQueue, uint32_t, const VioVkSubmitInfo*, VioVkFence) = nullptr;
    VioVkResult (*vkQueueWaitIdle)(VioVkQueue) = nullptr;
    VioVkResult (*vkCreateFence)(VioVkDevice, const VioVkFenceCreateInfo*, const void*, VioVkFence*) = nullptr;
    void        (*vkDestroyFence)(VioVkDevice, VioVkFence, const void*) = nullptr;
    VioVkResult (*vkWaitForFences)(VioVkDevice, uint32_t, const VioVkFence*, VioVkBool32, uint64_t) = nullptr;
    VioVkResult (*vkResetFences)(VioVkDevice, uint32_t, const VioVkFence*) = nullptr;
    VioVkResult (*vkGetFenceStatus)(VioVkDevice, VioVkFence) = nullptr;
    VioVkResult (*vkCreateSemaphore)(VioVkDevice, const VioVkSemaphoreCreateInfo*, const void*, uint64_t*) = nullptr;
    void        (*vkDestroySemaphore)(VioVkDevice, uint64_t, const void*) = nullptr;

    VioVkResult (*vkCreateBuffer)(VioVkDevice, const VioVkBufferCreateInfo*, const void*, VioVkBuffer*) = nullptr;
    void        (*vkDestroyBuffer)(VioVkDevice, VioVkBuffer, const void*) = nullptr;
    void        (*vkGetBufferMemoryRequirements)(VioVkDevice, VioVkBuffer, VioVkMemoryRequirements*) = nullptr;
    VioVkResult (*vkAllocateMemory)(VioVkDevice, const VioVkMemoryAllocateInfo*, const void*, VioVkDeviceMemory*) = nullptr;
    void        (*vkFreeMemory)(VioVkDevice, VioVkDeviceMemory, const void*) = nullptr;
    VioVkResult (*vkBindBufferMemory)(VioVkDevice, VioVkBuffer, VioVkDeviceMemory, VioVkDeviceSize) = nullptr;
    VioVkResult (*vkMapMemory)(VioVkDevice, VioVkDeviceMemory, VioVkDeviceSize, VioVkDeviceSize, VioVkFlags, void**) = nullptr;
    void        (*vkUnmapMemory)(VioVkDevice, VioVkDeviceMemory) = nullptr;

    VioVkResult (*vkCreateImage)(VioVkDevice, const VioVkImageCreateInfo*, const void*, VioVkImage*) = nullptr;
    void        (*vkDestroyImage)(VioVkDevice, VioVkImage, const void*) = nullptr;
    void        (*vkGetImageMemoryRequirements)(VioVkDevice, VioVkImage, VioVkMemoryRequirements*) = nullptr;
    VioVkResult (*vkBindImageMemory)(VioVkDevice, VioVkImage, VioVkDeviceMemory, VioVkDeviceSize) = nullptr;
    VioVkResult (*vkCreateImageView)(VioVkDevice, const VioVkImageViewCreateInfo*, const void*, VioVkImageView*) = nullptr;
    void        (*vkDestroyImageView)(VioVkDevice, VioVkImageView, const void*) = nullptr;

    VioVkResult (*vkCreateShaderModule)(VioVkDevice, const VioVkShaderModuleCreateInfo*, const void*, VioVkShaderModule*) = nullptr;
    void        (*vkDestroyShaderModule)(VioVkDevice, VioVkShaderModule, const void*) = nullptr;
    VioVkResult (*vkCreatePipelineLayout)(VioVkDevice, const VioVkPipelineLayoutCreateInfo*, const void*, VioVkPipelineLayout*) = nullptr;
    void        (*vkDestroyPipelineLayout)(VioVkDevice, VioVkPipelineLayout, const void*) = nullptr;
    VioVkResult (*vkCreateComputePipelines)(VioVkDevice, VioVkPipelineCache, uint32_t, const VioVkComputePipelineCreateInfo*, const void*, VioVkPipeline*) = nullptr;
    VioVkResult (*vkCreateGraphicsPipelines)(VioVkDevice, VioVkPipelineCache, uint32_t, const VioVkGraphicsPipelineCreateInfo*, const void*, VioVkPipeline*) = nullptr;
    void        (*vkDestroyPipeline)(VioVkDevice, VioVkPipeline, const void*) = nullptr;
    VioVkResult (*vkCreateDescriptorSetLayout)(VioVkDevice, const VioVkDescriptorSetLayoutCreateInfo*, const void*, VioVkDescriptorSetLayout*) = nullptr;
    void        (*vkDestroyDescriptorSetLayout)(VioVkDevice, VioVkDescriptorSetLayout, const void*) = nullptr;
    VioVkResult (*vkCreateDescriptorPool)(VioVkDevice, const VioVkDescriptorPoolCreateInfo*, const void*, VioVkDescriptorPool*) = nullptr;
    void        (*vkDestroyDescriptorPool)(VioVkDevice, VioVkDescriptorPool, const void*) = nullptr;
    VioVkResult (*vkResetDescriptorPool)(VioVkDevice, VioVkDescriptorPool, VioVkFlags) = nullptr;
    VioVkResult (*vkAllocateDescriptorSets)(VioVkDevice, const VioVkDescriptorSetAllocateInfo*, VioVkDescriptorSet*) = nullptr;
    void        (*vkUpdateDescriptorSets)(VioVkDevice, uint32_t, const VioVkWriteDescriptorSet*, uint32_t, const void*) = nullptr;
    VioVkResult (*vkCreateSampler)(VioVkDevice, const VioVkSamplerCreateInfo*, const void*, VioVkSampler*) = nullptr;
    void        (*vkDestroySampler)(VioVkDevice, VioVkSampler, const void*) = nullptr;

    void (*vkCmdPipelineBarrier)(VioVkCommandBuffer, VioVkFlags, VioVkFlags, VioVkFlags, uint32_t, const void*, uint32_t, const void*, uint32_t, const VioVkImageMemoryBarrier*) = nullptr;
    void (*vkCmdCopyBuffer)(VioVkCommandBuffer, VioVkBuffer, VioVkBuffer, uint32_t, const VioVkBufferCopy*) = nullptr;
    void (*vkCmdCopyImage)(VioVkCommandBuffer, VioVkImage, uint32_t, VioVkImage, uint32_t, uint32_t, const VioVkImageCopy*) = nullptr;
    void (*vkCmdBlitImage)(VioVkCommandBuffer, VioVkImage, uint32_t, VioVkImage, uint32_t, uint32_t, const VioVkImageBlit*, uint32_t) = nullptr;
    void (*vkCmdCopyBufferToImage)(VioVkCommandBuffer, VioVkBuffer, VioVkImage, uint32_t, uint32_t, const VioVkBufferImageCopy*) = nullptr;
    void (*vkCmdCopyImageToBuffer)(VioVkCommandBuffer, VioVkImage, uint32_t, VioVkBuffer, uint32_t, const VioVkBufferImageCopy*) = nullptr;
    void (*vkCmdBindPipeline)(VioVkCommandBuffer, uint32_t, VioVkPipeline) = nullptr;
    void (*vkCmdBindDescriptorSets)(VioVkCommandBuffer, uint32_t, VioVkPipelineLayout, uint32_t, uint32_t, const VioVkDescriptorSet*, uint32_t, const uint32_t*) = nullptr;
    void (*vkCmdPushConstants)(VioVkCommandBuffer, VioVkPipelineLayout, VioVkFlags, uint32_t, uint32_t, const void*) = nullptr;
    void (*vkCmdSetViewport)(VioVkCommandBuffer, uint32_t, uint32_t, const VioVkViewport*) = nullptr;
    void (*vkCmdSetScissor)(VioVkCommandBuffer, uint32_t, uint32_t, const VioVkRect2D*) = nullptr;
    void (*vkCmdBindVertexBuffers)(VioVkCommandBuffer, uint32_t, uint32_t, const VioVkBuffer*, const VioVkDeviceSize*) = nullptr;
    void (*vkCmdBindIndexBuffer)(VioVkCommandBuffer, VioVkBuffer, VioVkDeviceSize, uint32_t) = nullptr;
    void (*vkCmdDispatch)(VioVkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
    void (*vkCmdBeginRendering)(VioVkCommandBuffer, const VioVkRenderingInfo*) = nullptr;
    void (*vkCmdEndRendering)(VioVkCommandBuffer) = nullptr;
    void (*vkCmdDraw)(VioVkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t) = nullptr;
    void (*vkCmdDrawIndexed)(VioVkCommandBuffer, uint32_t, uint32_t, uint32_t, int32_t, uint32_t) = nullptr;
    void (*vkCmdDrawIndexedIndirect)(VioVkCommandBuffer, VioVkBuffer, VioVkDeviceSize, uint32_t, uint32_t) = nullptr;

    // Core 1.0 Query Pool (Hardware GPU Timestamps) & Pipeline Cache
    VioVkResult (*vkCreateQueryPool)(VioVkDevice, const VioVkQueryPoolCreateInfo*, const void*, VioVkQueryPool*) = nullptr;
    void        (*vkDestroyQueryPool)(VioVkDevice, VioVkQueryPool, const void*) = nullptr;
    void        (*vkCmdResetQueryPool)(VioVkCommandBuffer, VioVkQueryPool, uint32_t, uint32_t) = nullptr;
    void        (*vkCmdWriteTimestamp)(VioVkCommandBuffer, VioVkFlags, VioVkQueryPool, uint32_t) = nullptr;
    VioVkResult (*vkGetQueryPoolResults)(VioVkDevice, VioVkQueryPool, uint32_t, uint32_t, size_t, void*, VioVkDeviceSize, VioVkFlags) = nullptr;
    VioVkResult (*vkCreatePipelineCache)(VioVkDevice, const VioVkPipelineCacheCreateInfo*, const void*, VioVkPipelineCache*) = nullptr;
    void        (*vkDestroyPipelineCache)(VioVkDevice, VioVkPipelineCache, const void*) = nullptr;
    VioVkResult (*vkGetPipelineCacheData)(VioVkDevice, VioVkPipelineCache, size_t*, void*) = nullptr;

    // Optional VK_KHR_acceleration_structure
    VioVkResult (*vkCreateAccelerationStructureKHR)(VioVkDevice, const VioVkAccelerationStructureCreateInfoKHR*, const void*, VioVkAccelerationStructureKHR*) = nullptr;
    void        (*vkDestroyAccelerationStructureKHR)(VioVkDevice, VioVkAccelerationStructureKHR, const void*) = nullptr;
    void        (*vkCmdBuildAccelerationStructuresKHR)(VioVkCommandBuffer, uint32_t, const VioVkAccelerationStructureBuildGeometryInfoKHR*, const VioVkAccelerationStructureBuildRangeInfoKHR* const*) = nullptr;

    // Optional VK_EXT_metal_surface / VK_KHR_win32_surface / VK_KHR_wayland_surface / VK_KHR_xlib_surface / VK_KHR_swapchain
    void*       (*vkGetInstanceProcAddr)(VioVkInstance, const char*) = nullptr;
    VioVkResult (*vkCreateMetalSurfaceEXT)(VioVkInstance, const VioVkMetalSurfaceCreateInfoEXT*, const void*, VioVkSurfaceKHR*) = nullptr;
    VioVkResult (*vkCreateWin32SurfaceKHR)(VioVkInstance, const VioVkWin32SurfaceCreateInfoKHR*, const void*, VioVkSurfaceKHR*) = nullptr;
    VioVkResult (*vkCreateWaylandSurfaceKHR)(VioVkInstance, const VioVkWaylandSurfaceCreateInfoKHR*, const void*, VioVkSurfaceKHR*) = nullptr;
    VioVkResult (*vkCreateXlibSurfaceKHR)(VioVkInstance, const VioVkXlibSurfaceCreateInfoKHR*, const void*, VioVkSurfaceKHR*) = nullptr;
    VioVkResult (*vkGetPhysicalDeviceSurfaceSupportKHR)(VioVkPhysicalDevice, uint32_t, VioVkSurfaceKHR, VioVkBool32*) = nullptr;
    VioVkResult (*vkGetPhysicalDeviceSurfaceCapabilitiesKHR)(VioVkPhysicalDevice, VioVkSurfaceKHR, VioVkSurfaceCapabilitiesKHR*) = nullptr;
    void        (*vkDestroySurfaceKHR)(VioVkInstance, VioVkSurfaceKHR, const void*) = nullptr;
    VioVkResult (*vkCreateSwapchainKHR)(VioVkDevice, const VioVkSwapchainCreateInfoKHR*, const void*, VioVkSwapchainKHR*) = nullptr;
    void        (*vkDestroySwapchainKHR)(VioVkDevice, VioVkSwapchainKHR, const void*) = nullptr;
    VioVkResult (*vkGetSwapchainImagesKHR)(VioVkDevice, VioVkSwapchainKHR, uint32_t*, VioVkImage*) = nullptr;
    VioVkResult (*vkAcquireNextImageKHR)(VioVkDevice, VioVkSwapchainKHR, uint64_t, uint64_t, VioVkFence, uint32_t*) = nullptr;
    VioVkResult (*vkQueuePresentKHR)(VioVkQueue, const VioVkPresentInfoKHR*) = nullptr;
};

struct VulkanDeviceInfo {
    bool available = false;
    int physical_device_count = 0;
    std::string device_name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t api_version_major = 0;
    uint32_t api_version_minor = 0;
    uint64_t device_local_vram_bytes = 0;
    bool ray_query_supported = false;
    bool mesh_shader_supported = false;
};

struct VulkanRuntimeStats {
    bool hardware_active = false;
    uint32_t buffers_created = 0;
    uint32_t images_created = 0;
    uint32_t pipelines_created = 0;
    uint32_t cmd_submissions = 0;
    uint32_t indirect_draws_encoded = 0;
    uint32_t vsm_draws_culled = 0;
    uint32_t blas_built = 0;
    uint32_t tlas_built = 0;
    uint32_t readbacks = 0;
    uint32_t spirv_modules_compiled = 0;
    uint32_t custom_material_pipelines = 0;
    uint32_t shadow_passes = 0;
    uint32_t post_passes = 0;
    uint32_t compute_skin_dispatches = 0;
    uint32_t compute_cull_dispatches = 0;
    uint32_t swapchain_presents = 0;
    uint32_t decal_passes = 0;
    uint32_t gtao_gi_passes = 0;
    uint32_t rvt_uploads = 0;
    uint32_t hud_passes = 0;
    uint32_t compute_particle_dispatches = 0;
    uint32_t pick_vel_passes = 0;
    uint32_t ocean_compute_dispatches = 0;
    uint32_t cloud_passes = 0;
    uint32_t fluid3d_passes = 0;
    uint32_t ocean_fft_dispatches = 0;
    uint32_t taau_passes = 0;
    uint32_t fluid3d_compute_steps = 0;
    uint32_t clustered_light_uploads = 0;
    uint32_t point_shadow_passes = 0;
    uint32_t meshlet_cull_dispatches = 0;
    uint32_t sparse_sdf_uploads = 0;
    uint32_t cloth_gpu_dispatches = 0;
    uint32_t hair_gpu_dispatches = 0;
    uint32_t frames_in_flight_slots = 1;
    uint32_t pipelined_submissions = 0;
    uint32_t descriptor_set_updates = 0;
};

// Install/clear a custom Vulkan dispatch table for deterministic hardware-path unit tests (pass nullptr to clear)
void SetCustomVulkanDispatchForTest(const FVulkanDispatchTable* table);

// Query Vulkan 1.3 hardware adapters (dynamic libvulkan/MoltenVK loader or active test dispatch)
VulkanDeviceInfo QueryVulkanDeviceInfo();

// Create a Vulkan 1.3 RHI device (full Vulkan 1.3 hardware lifecycle when ICD/dispatch available; software parity fallback otherwise)
std::unique_ptr<IRHIDevice> CreateVulkanRHIDevice();

// Inspect Vulkan hardware runtime counters on a VulkanRHIDevice instance
VulkanRuntimeStats GetVulkanRuntimeStats(const IRHIDevice* dev);

// Path to the GLSL 4.60 parity shader bundle (src/rhi/vulkan/shaders/ooo_vulkan.glsl)
const char* GetVulkanShaderSourcePath();

// Cross-platform structural & layout parity validator for ooo_vulkan.glsl
bool ValidateVulkanShaderParity(std::string* out_report = nullptr);

// End-to-end zero-copy Vulkan 1.3 <-> CUDA external memory + timeline semaphore interop check
bool VerifyVulkanCudaExternalInterop(uint32_t vertex_count = 64u, float* out_max_err = nullptr);

// Portable Linux Vulkan WSI surface dispatcher (VK_KHR_wayland_surface / VK_KHR_xlib_surface)
VioVkResult CreateLinuxVulkanSurface(const FVulkanDispatchTable& fn,
                                     VioVkInstance instance,
                                     const LinuxNativeWindowHandle& handle,
                                     VioVkSurfaceKHR* out_surface);

} // namespace ooo
