#pragma once

#include "ooovio/uuid7.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ooovio {

enum class EMaterialExprKind : uint8_t {
    Constant      = 0,
    Constant3     = 1,
    VertexColor   = 2,
    TextureSample = 3,
    ScalarParam   = 4,
    VectorParam   = 5,
    Time          = 6,
    TexCoord      = 7,
    Panner        = 8,
    Add           = 9,
    Multiply      = 10,
    Lerp          = 11,
    Fresnel       = 12,
    Clamp         = 13,
    Power         = 14,
    Subtract      = 15,
    Divide        = 16,
    OneMinus      = 17,
    Saturate      = 18,
    Sin           = 19,
    Cos           = 20,
    Dot           = 21,
    Normalize     = 22,
    WorldPosition = 23,
    ComponentMask = 24,
    WorldTriplanarGrid = 25,
    AppendVector  = 26,
    CustomCode    = 27,
    CollectionParameter = 28,
    ParallaxOcclusion   = 29,
    Abs                 = 30,
    Floor               = 31,
    Frac                = 32,
    Ceil                = 33,
    Min                 = 34,
    Max                 = 35,
    If                  = 36,
    Desaturation        = 37,
    Rotator             = 38,
    BumpOffset          = 39,
    DepthFade           = 40,
    ObjectPosition      = 41,
    CameraPosition      = 42,
    VertexNormalWS      = 43,
    PixelNormalWS       = 44,
    StaticSwitchParam   = 45,
    WorldAlignedTexture = 46,
    BlackBody           = 47,
    Noise               = 48,
    SphereMask          = 49,
    SmoothStep          = 50,
    Cross               = 51,
    Distance            = 52,
    Reflect             = 53,
    TransformVector     = 54,
    Switch              = 55,
    LandscapeLayerBlend = 56,
    PerInstanceRandom   = 57,
    VertexInterpolator  = 58,
    MaterialAttributesPass = 59,
    RuntimeVirtualTextureSample = 60,
    ConstantBiasScale   = 61,
    ObjectBounds        = 62,
    RotateAboutAxis     = 63,
    DistanceToNearestSurface = 64,
    HeightLerp          = 65,
    PixelDepth          = 66
};

enum class EMaterialShadingModel : uint8_t {
    DefaultLit       = 0,
    Subsurface       = 1,
    ClearCoat        = 2,
    Anisotropic      = 3,
    Unlit            = 4,
    LayeredSubstrate = 5,
    HairStrand       = 6
};

struct FCustomCodeInput {
    std::string name;
    Uuid7 source_id;
    uint8_t channel = 0;
};

struct FMaterialExprNode {
    Uuid7 node_id = Uuid7::New();
    EMaterialExprKind kind = EMaterialExprKind::Constant;
    float scalar_value = 0.0f;
    float vec3_value[3] = {0.0f, 0.0f, 0.0f};
    std::string param_name;
    std::string texture_path;
    std::string texture_param_name;
    std::string custom_code;
    uint8_t custom_output_type = 3; // 1=float, 2=float2, 3=float3, 4=float4
    std::vector<FCustomCodeInput> custom_inputs;
    Uuid7 collection_id;
    std::string collection_path;
    int function_output_index = 0;
    float pom_height_ratio = 0.04f;
    int pom_steps = 8;
    int texture_slot = 0;
    bool is_linear_texture = false;
    bool static_switch_default = false;
    float const_a = 0.0f;
    float const_b = 0.0f;
    int uv_index = 0;
    uint8_t mask_bits = 0x7u; // R=1, G=2, B=4 for ComponentMask
    uint8_t input_a_channel = 0; // 0=default/RGB, 1=R, 2=G, 3=B, 4=A
    uint8_t input_b_channel = 0;
    uint8_t input_c_channel = 0;
    uint8_t input_d_channel = 0;
    uint8_t input_e_channel = 0;
    Uuid7 input_a;
    Uuid7 input_b;
    Uuid7 input_c;
    Uuid7 input_d;
    Uuid7 input_e;
};

struct UMaterialGraph {
    Uuid7 graph_id = Uuid7::New();
    std::string name = "Material";
    EMaterialShadingModel shading_model = EMaterialShadingModel::DefaultLit;
    std::vector<FMaterialExprNode> nodes;

    Uuid7 BaseColor;
    Uuid7 Roughness;
    Uuid7 Metallic;
    Uuid7 Emissive;
    Uuid7 Opacity;
    Uuid7 Normal;
    Uuid7 ClearCoat;
    Uuid7 ClearCoatRoughness;
    Uuid7 Anisotropy;
    Uuid7 SubsurfaceColor;
    Uuid7 WorldPositionOffset;
    Uuid7 Specular;
    Uuid7 AmbientOcclusion;
    Uuid7 Refraction;
    Uuid7 FuzzColor;
    Uuid7 FuzzRoughness;
    Uuid7 SecondLayerBaseColor;
    Uuid7 SecondLayerRoughness;
    Uuid7 SecondLayerWeight;
    std::vector<std::pair<std::string, Uuid7>> FunctionOutputs;

    Uuid7 AddNode(FMaterialExprNode node) {
        if (node.node_id.IsNil()) {
            node.node_id = Uuid7::New();
        }
        Uuid7 id = node.node_id;
        nodes.push_back(std::move(node));
        return id;
    }

    const FMaterialExprNode* FindNode(const Uuid7& id) const {
        if (id.IsNil()) return nullptr;
        for (const auto& n : nodes) {
            if (n.node_id == id) return &n;
        }
        return nullptr;
    }
};

enum class EShaderTargetLang : uint8_t {
    MetalMSL      = 0,
    DirectX12HLSL = 1,
    VulkanGLSL    = 2
};

struct FCompiledTextureSlot {
    uint32_t slot = 0;
    std::string param_name;
    std::string default_texture_path;
};

struct FCompiledMaterialParamSlot {
    std::string original_name;
    uint32_t slot_index = 0;
    bool is_vector = false;
    float default_vals[4] = {0.f, 0.f, 0.f, 1.f};
};

struct FCompiledMaterialShader {
    bool ok = false;
    bool has_vertex_wpo = false;
    std::string source;
    std::string error;
    uint64_t hash = 0;
    std::vector<FCompiledTextureSlot> texture_slots;
    std::vector<FCompiledMaterialParamSlot> param_slots;
};

// Global Material Parameter Collection (MPC) asset and UUIDv7-keyed runtime registry
struct UMaterialParameterCollection {
    Uuid7 collection_id = Uuid7::New();
    std::string name = "MPC_Default";
    std::unordered_map<std::string, float> scalar_params;
    std::unordered_map<std::string, std::array<float, 4>> vector_params;

    void SetScalarParameter(const std::string& param, float value) { scalar_params[param] = value; }
    void SetVectorParameter(const std::string& param, const std::array<float, 4>& value) { vector_params[param] = value; }
    bool GetScalarParameter(const std::string& param, float& out) const {
        auto it = scalar_params.find(param);
        if (it == scalar_params.end()) return false;
        out = it->second;
        return true;
    }
    bool GetVectorParameter(const std::string& param, std::array<float, 4>& out) const {
        auto it = vector_params.find(param);
        if (it == vector_params.end()) return false;
        out = it->second;
        return true;
    }
};

class MaterialParameterCollectionRegistry {
public:
    static MaterialParameterCollectionRegistry& Get();

    Uuid7 Register(const UMaterialParameterCollection& collection);
    Uuid7 RegisterOrUpdateByPath(const std::string& asset_path, const UMaterialParameterCollection& collection);
    Uuid7 FindByPath(const std::string& asset_path) const;
    int GetOrAssignSlot(const Uuid7& collection_id, const std::string& param, bool is_vector, const std::array<float, 4>& default_val);
    void BuildGpuUniformSnapshot(float out_slots[64][4]) const;
    void SetScalarParameter(const Uuid7& collection_id, const std::string& param, float value);
    void SetVectorParameter(const Uuid7& collection_id, const std::string& param, const std::array<float, 4>& value);
    bool GetScalarParameter(const Uuid7& collection_id, const std::string& param, float& out) const;
    bool GetVectorParameter(const Uuid7& collection_id, const std::string& param, std::array<float, 4>& out) const;
    bool Contains(const Uuid7& collection_id) const;
    void Clear();

private:
    MaterialParameterCollectionRegistry() = default;
    mutable std::unordered_map<Uuid7, UMaterialParameterCollection> collections_;
    mutable std::unordered_map<std::string, Uuid7> path_to_id_;
    struct SlotBinding {
        Uuid7 collection_id;
        std::string param_name;
        bool is_vector = false;
        std::array<float, 4> default_val = {0.f, 0.f, 0.f, 1.f};
    };
    mutable std::vector<SlotBinding> slot_bindings_;
    mutable std::unordered_map<std::string, int> slot_lookup_;
};

// Maps a UE5 MaterialExpression class name (e.g. "MaterialExpressionDistanceToNearestSurface",
// "MaterialExpressionSmoothStep", "MaterialExpressionHeightLerp", "MaterialExpressionPixelDepth",
// "MaterialExpressionSceneDepth") to the corresponding EMaterialExprKind.
EMaterialExprKind MapUE5MaterialExpressionClass(const std::string& class_name);

// Walks a material expression DAG in topological order with CSE/deduplication and emits
// clean, compilable Metal MSL or DirectX 12 HLSL SM 6.x fragment evaluation shaders.
FCompiledMaterialShader CompileMaterialGraph(
    const UMaterialGraph& graph,
    EShaderTargetLang target,
    const std::unordered_map<std::string, bool>* static_switch_overrides = nullptr);

// Compiles a UMaterialGraph into a full standalone Metal 3 MRT PBR fragment shader (`custom_pbr_fs`)
// ready for direct MTLDevice runtime PSO compilation! Optional per-instance parameter overrides are
// baked directly into `kDefaultMatParams`.
FCompiledMaterialShader CompileMaterialGraphFullPbrMsl(
    const UMaterialGraph& graph,
    const std::unordered_map<std::string, float>* scalar_overrides = nullptr,
    const std::unordered_map<std::string, std::array<float, 4>>* vector_overrides = nullptr,
    const std::unordered_map<std::string, bool>* static_switch_overrides = nullptr);

// Compiles a UMaterialGraph into a full standalone Vulkan 1.3 GLSL 4.60 PBR fragment shader
// outputting linear HDR radiance (RGBA16F) with textured albedo/normal/MRA & 3-cascade CSM PCF shadows.
FCompiledMaterialShader CompileMaterialGraphFullPbrGlsl(
    const UMaterialGraph& graph,
    const std::unordered_map<std::string, float>* scalar_overrides = nullptr,
    const std::unordered_map<std::string, std::array<float, 4>>* vector_overrides = nullptr,
    const std::unordered_map<std::string, bool>* static_switch_overrides = nullptr);

// Compiles a UMaterialGraph into a full standalone DirectX 12 HLSL SM 6.5 PBR pixel shader (`custom_pbr_ps`)
// matching ooovio_dx12.hlsl's PbrVSOut semantics and gfx_root_sig_ (b0, b1, t0..t3, s0..s2).
FCompiledMaterialShader CompileMaterialGraphFullPbrHlsl(
    const UMaterialGraph& graph,
    const std::unordered_map<std::string, float>* scalar_overrides = nullptr,
    const std::unordered_map<std::string, std::array<float, 4>>* vector_overrides = nullptr,
    const std::unordered_map<std::string, bool>* static_switch_overrides = nullptr);

} // namespace ooovio
