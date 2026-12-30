#include "test_framework.h"
#include "ooovio/texture_decode.h"
#include "ooovio/rdg.h"
#include "ooovio/material_compiler.h"
#include "ue/Components/InstancedStaticMeshComponent.h"
#include "ue/Components/HierarchicalInstancedStaticMeshComponent.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Helper bit-writer for constructing exact 128-bit BC7 / ASTC test blocks
struct BitWriter128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    int pos = 0;

    void Write(uint32_t val, int bits) {
        for (int i = 0; i < bits; ++i) {
            uint64_t b = (val >> i) & 1u;
            int idx = pos + i;
            if (idx < 64) lo |= (b << idx);
            else if (idx < 128) hi |= (b << (idx - 64));
        }
        pos += bits;
    }

    void ToBytes(uint8_t out[16]) const {
        std::memcpy(out, &lo, 8);
        std::memcpy(out + 8, &hi, 8);
    }
};

} // namespace

OOOVIO_TEST(texture_decode_bcn_astc_and_mipmaps) {
    using namespace ooovio;

    // 1. BC1 opaque 4-color mode: c0 = pure red (0xF800), c1 = pure blue (0x001F), c0 > c1
    {
        uint8_t bc1[8] = {0x00, 0xF8, 0x1F, 0x00, 0xE4, 0x00, 0x00, 0x00};
        // First 4 pixels: indices 0, 1, 2, 3 (0b11_10_01_00 = 0xE4)
        std::vector<uint8_t> rgba;
        CHECK(DecodeCompressedTextureToRGBA8(ECompressedTexFormat::BC1_DXT1, 4, 4, bc1, sizeof(bc1), rgba));
        CHECK_EQ(rgba.size(), static_cast<size_t>(4 * 4 * 4));
        // Pixel 0 -> red (255, 0, 0, 255)
        CHECK_EQ(rgba[0], 255); CHECK_EQ(rgba[1], 0); CHECK_EQ(rgba[2], 0); CHECK_EQ(rgba[3], 255);
        // Pixel 1 -> blue (0, 0, 255, 255)
        CHECK_EQ(rgba[4], 0); CHECK_EQ(rgba[5], 0); CHECK_EQ(rgba[6], 255); CHECK_EQ(rgba[7], 255);
        // Pixel 2 -> (2*red + blue + 1)/3 = (170, 0, 85, 255)
        CHECK_EQ(rgba[8], 170); CHECK_EQ(rgba[9], 0); CHECK_EQ(rgba[10], 85); CHECK_EQ(rgba[11], 255);
        // Pixel 3 -> (red + 2*blue + 1)/3 = (85, 0, 170, 255)
        CHECK_EQ(rgba[12], 85); CHECK_EQ(rgba[13], 0); CHECK_EQ(rgba[14], 170); CHECK_EQ(rgba[15], 255);

        // BC1 1-bit alpha mode: c0 = 0x001F <= c1 = 0xF800, pixel 3 uses index 3 -> transparent (0,0,0,0)
        uint8_t bc1_alpha[8] = {0x1F, 0x00, 0x00, 0xF8, 0xE4, 0x00, 0x00, 0x00};
        CHECK(DecodeCompressedTextureToRGBA8(ECompressedTexFormat::BC1_DXT1, 4, 4, bc1_alpha, sizeof(bc1_alpha), rgba));
        CHECK_EQ(rgba[12], 0); CHECK_EQ(rgba[13], 0); CHECK_EQ(rgba[14], 0); CHECK_EQ(rgba[15], 0);
    }

    // 2. BC3 (DXT5): BC4 interpolated alpha + BC1 4-color RGB
    {
        uint8_t bc3[16] = {};
        // Alpha endpoints: a0=240, a1=30 (8-value mode: pal[0]=240, pal[1]=30, pal[2]=210, pal[3]=180, ...)
        bc3[0] = 240;
        bc3[1] = 30;
        // Pack alpha indices for pixels 0..3: 0, 1, 2, 3 -> 0 | (1<<3) | (2<<6) | (3<<9) = 0x0688
        bc3[2] = 0x88;
        bc3[3] = 0x06;
        // Color block: c0 = pure green (0x07E0), c1 = black (0x0000), all indices = 0
        bc3[8] = 0xE0; bc3[9] = 0x07;
        bc3[10] = 0x00; bc3[11] = 0x00;
        std::vector<uint8_t> rgba;
        CHECK(DecodeCompressedTextureToRGBA8(ECompressedTexFormat::BC3_DXT5, 4, 4, bc3, sizeof(bc3), rgba));
        CHECK_EQ(rgba[0], 0); CHECK_EQ(rgba[1], 255); CHECK_EQ(rgba[2], 0); CHECK_EQ(rgba[3], 240);
        CHECK_EQ(rgba[7], 30);
        CHECK_EQ(rgba[11], 210);
        CHECK_EQ(rgba[15], 180);
    }

    // 3. BC4 (ATI1): 6-value + 0/255 mode (a0=20 <= a1=220)
    {
        uint8_t bc4[8] = {};
        bc4[0] = 20;
        bc4[1] = 220;
        // Pixel indices 0..4: 0 (20), 1 (220), 2 (60), 6 (0), 7 (255)
        uint64_t bits = 0ULL | (1ULL << 3) | (2ULL << 6) | (6ULL << 9) | (7ULL << 12);
        for (int b = 0; b < 6; ++b) bc4[2 + b] = static_cast<uint8_t>((bits >> (8 * b)) & 0xFFu);
        std::vector<uint8_t> rgba;
        CHECK(DecodeCompressedTextureToRGBA8(ECompressedTexFormat::BC4_ATI1, 4, 4, bc4, sizeof(bc4), rgba));
        CHECK_EQ(rgba[0], 20);  CHECK_EQ(rgba[3], 255);
        CHECK_EQ(rgba[4], 220);
        CHECK_EQ(rgba[8], 60);
        CHECK_EQ(rgba[12], 0);
        CHECK_EQ(rgba[16], 255);
    }

    // 4. BC5 (ATI2): RG channels + reconstructed tangent-space normal Z
    {
        uint8_t bc5[16] = {};
        // R channel: a0=128, a1=255 -> pixel 0 idx=0 (128), pixel 1 idx=1 (255)
        bc5[0] = 128; bc5[1] = 255;
        bc5[2] = 0x08; // pixel 0=0, pixel 1=1
        // G channel: a0=128, a1=128 -> all pixels = 128
        bc5[8] = 128; bc5[9] = 128;
        std::vector<uint8_t> rgba;
        CHECK(DecodeCompressedTextureToRGBA8(ECompressedTexFormat::BC5_ATI2, 4, 4, bc5, sizeof(bc5), rgba));
        // Pixel 0: (128, 128) -> nx≈0, ny≈0 -> nz≈1 -> Z=255
        CHECK_EQ(rgba[0], 128); CHECK_EQ(rgba[1], 128); CHECK_EQ(rgba[2], 255); CHECK_EQ(rgba[3], 255);
        // Pixel 1: (255, 128) -> nx=1, ny≈0 -> nz≈0 -> Z=128
        CHECK_EQ(rgba[4], 255); CHECK_EQ(rgba[5], 128);
        CHECK(rgba[6] >= 127 && rgba[6] <= 129);
    }

    // 5. BC7 Mode 6: 1 subset, 7-bit RGBA endpoints + unique p-bit (= 8-bit exact RGBA), 4-bit indices
    {
        BitWriter128 bw;
        bw.Write(0x40u, 7); // Mode 6 prefix: 0000001 (bit 6 set)
        // Endpoints: E0 = (40, 80, 120, 200) [all even -> p0=0], E1 = (201, 161, 41, 255) [all odd -> p1=1]
        bw.Write(40 >> 1, 7);  bw.Write(201 >> 1, 7); // R0, R1
        bw.Write(80 >> 1, 7);  bw.Write(161 >> 1, 7); // G0, G1
        bw.Write(120 >> 1, 7); bw.Write(41 >> 1, 7);  // B0, B1
        bw.Write(200 >> 1, 7); bw.Write(255 >> 1, 7); // A0, A1
        bw.Write(0, 1); // p0
        bw.Write(1, 1); // p1
        // 16 indices: pixel 0 is anchor (3 bits = 0 -> weight 0), pixel 1 = 15 (weight 64), pixel 2 = 8 (weight 34)
        bw.Write(0, 3);  // pixel 0 -> E0
        bw.Write(15, 4); // pixel 1 -> E1
        bw.Write(8, 4);  // pixel 2 -> weight 34/64
        for (int i = 3; i < 16; ++i) bw.Write(0, 4);
        CHECK_EQ(bw.pos, 128);

        uint8_t bc7[16] = {};
        bw.ToBytes(bc7);
        std::vector<uint8_t> rgba;
        CHECK(DecodeCompressedTextureToRGBA8(ECompressedTexFormat::BC7, 4, 4, bc7, sizeof(bc7), rgba));
        CHECK_EQ(rgba[0], 40);  CHECK_EQ(rgba[1], 80);  CHECK_EQ(rgba[2], 120); CHECK_EQ(rgba[3], 200);
        CHECK_EQ(rgba[4], 201); CHECK_EQ(rgba[5], 161); CHECK_EQ(rgba[6], 41);  CHECK_EQ(rgba[7], 255);
        // Expected pixel 2: ((30*e0 + 34*e1 + 32) >> 6)
        CHECK_EQ(rgba[8],  static_cast<uint8_t>((30 * 40  + 34 * 201 + 32) >> 6));
        CHECK_EQ(rgba[9],  static_cast<uint8_t>((30 * 80  + 34 * 161 + 32) >> 6));
        CHECK_EQ(rgba[10], static_cast<uint8_t>((30 * 120 + 34 * 41  + 32) >> 6));
        CHECK_EQ(rgba[11], static_cast<uint8_t>((30 * 200 + 34 * 255 + 32) >> 6));
    }

    // 6. ASTC 4x4 (and 6x6) LDR Void-Extent block -> exact constant RGBA8 across entire block
    {
        uint8_t astc[16] = {};
        // bits[8:0] = 0b111111100 (0x1FC), bit 9 = 0 (LDR), bits[11:10] = 11, coords all 1s
        astc[0] = 0xFC;
        astc[1] = 0xFD;
        astc[2] = 0xFF; astc[3] = 0xFF; astc[4] = 0xFF; astc[5] = 0xFF; astc[6] = 0xFF; astc[7] = 0xFF;
        // 16-bit LE RGBA: R=0x8080 (128), G=0x4040 (64), B=0xC0C0 (192), A=0xFFFF (255)
        astc[8]  = 0x80; astc[9]  = 0x80;
        astc[10] = 0x40; astc[11] = 0x40;
        astc[12] = 0xC0; astc[13] = 0xC0;
        astc[14] = 0xFF; astc[15] = 0xFF;

        std::vector<uint8_t> rgba;
        CHECK(DecodeCompressedTextureToRGBA8(ECompressedTexFormat::ASTC_4x4, 4, 4, astc, sizeof(astc), rgba));
        CHECK_EQ(rgba.size(), static_cast<size_t>(4 * 4 * 4));
        for (int i = 0; i < 16; ++i) {
            CHECK_EQ(rgba[i * 4 + 0], 128);
            CHECK_EQ(rgba[i * 4 + 1], 64);
            CHECK_EQ(rgba[i * 4 + 2], 192);
            CHECK_EQ(rgba[i * 4 + 3], 255);
        }

        CHECK(DecodeCompressedTextureToRGBA8(ECompressedTexFormat::ASTC_6x6, 6, 6, astc, sizeof(astc), rgba));
        CHECK_EQ(rgba.size(), static_cast<size_t>(6 * 6 * 4));
        CHECK_EQ(rgba[35 * 4 + 0], 128);
        CHECK_EQ(rgba[35 * 4 + 2], 192);
    }

    // 7. Full mipmap chain from 16x16 -> 1x1 (5 levels)
    {
        std::vector<uint8_t> base(16 * 16 * 4);
        for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 16; ++x) {
                bool bright = ((x + y) & 1) == 0;
                size_t idx = static_cast<size_t>(y * 16 + x) * 4u;
                base[idx + 0] = bright ? 200 : 100;
                base[idx + 1] = bright ? 80  : 40;
                base[idx + 2] = 255;
                base[idx + 3] = 255;
            }
        }
        auto mips = GenerateMipChainRGBA8(16, 16, base.data());
        CHECK_EQ(mips.size(), static_cast<size_t>(5));
        CHECK_EQ(mips[0].width, 16); CHECK_EQ(mips[0].height, 16);
        CHECK_EQ(mips[1].width, 8);  CHECK_EQ(mips[1].height, 8);
        CHECK_EQ(mips[2].width, 4);  CHECK_EQ(mips[2].height, 4);
        CHECK_EQ(mips[3].width, 2);  CHECK_EQ(mips[3].height, 2);
        CHECK_EQ(mips[4].width, 1);  CHECK_EQ(mips[4].height, 1);
        CHECK_EQ(mips[4].pixels[0], 150);
        CHECK_EQ(mips[4].pixels[1], 60);
        CHECK_EQ(mips[4].pixels[2], 255);
        CHECK_EQ(mips[4].pixels[3], 255);
    }
}

OOOVIO_TEST(rdg_pass_graph_ordering_and_timing) {
    using namespace ooovio;

    FRDGBuilder rdg;
    auto shadow_map  = rdg.RegisterResource("ShadowMap", ERDGResourceKind::DepthStencil, 2048, 2048, 0);
    auto scene_color = rdg.RegisterResource("SceneColor", ERDGResourceKind::RenderTarget, 1280, 720, 0);
    auto backbuffer  = rdg.RegisterResource("Backbuffer", ERDGResourceKind::RenderTarget, 1280, 720, 0);

    CHECK(shadow_map.IsValid());
    CHECK(scene_color.IsValid());
    CHECK(backbuffer.IsValid());
    CHECK(shadow_map != scene_color);

    std::vector<std::string> ran;

    // Register passes intentionally out-of-order to verify topological sorting!
    rdg.AddPass("HudPass", {scene_color}, {backbuffer}, [&]() { ran.push_back("HudPass"); });
    rdg.AddPass("PbrPass", {shadow_map}, {scene_color}, [&]() { ran.push_back("PbrPass"); });
    rdg.AddPass("ShadowPass", {}, {shadow_map}, [&]() { ran.push_back("ShadowPass"); });

    CHECK(rdg.Execute());
    CHECK_EQ(ran.size(), static_cast<size_t>(3));
    CHECK_EQ(ran[0], std::string("ShadowPass"));
    CHECK_EQ(ran[1], std::string("PbrPass"));
    CHECK_EQ(ran[2], std::string("HudPass"));

    const auto& timings = rdg.GetTimings();
    CHECK_EQ(timings.size(), static_cast<size_t>(3));
    for (const auto& t : timings) {
        CHECK(t.pass_id.IsValid());
        CHECK(t.microseconds >= 0.0);
    }
    CHECK(rdg.GetTotalMicroseconds() >= 0.0);

    std::string json = rdg.DumpGraphJson();
    CHECK(json.find("\"ShadowPass\"") != std::string::npos);
    CHECK(json.find("\"PbrPass\"") != std::string::npos);
    CHECK(json.find("\"HudPass\"") != std::string::npos);
    CHECK(json.find("\"ShadowMap\"") != std::string::npos);
    CHECK(json.find("\"execution_order\"") != std::string::npos);

    // Cycle detection rejects cyclic graphs cleanly
    FRDGBuilder cyclic;
    auto a = cyclic.RegisterResource("ResA");
    auto b = cyclic.RegisterResource("ResB");
    cyclic.AddPass("PassA", {b}, {a}, []() {});
    cyclic.AddPass("PassB", {a}, {b}, []() {});
    CHECK(!cyclic.Execute());
    CHECK(!cyclic.GetLastError().empty());
}

OOOVIO_TEST(material_graph_compiler_msl_and_hlsl) {
    using namespace ooovio;

    UMaterialGraph graph;
    graph.name = "M_WetSurfacePBR";

    FMaterialExprNode uv_n;
    uv_n.kind = EMaterialExprKind::TexCoord;
    Uuid7 uv_id = graph.AddNode(uv_n);

    FMaterialExprNode tex_n;
    tex_n.kind = EMaterialExprKind::TextureSample;
    tex_n.input_a = uv_id;
    Uuid7 tex_id = graph.AddNode(tex_n);

    FMaterialExprNode vcol_n;
    vcol_n.kind = EMaterialExprKind::VertexColor;
    Uuid7 vcol_id = graph.AddNode(vcol_n);

    FMaterialExprNode mul_base;
    mul_base.kind = EMaterialExprKind::Multiply;
    mul_base.input_a = tex_id;
    mul_base.input_b = vcol_id;
    graph.BaseColor = graph.AddNode(mul_base);

    // Lerp(RoughnessParam, 0.18, WetParam)
    FMaterialExprNode rough_param;
    rough_param.kind = EMaterialExprKind::ScalarParam;
    rough_param.param_name = "RoughnessParam";
    rough_param.scalar_value = 0.65f;
    Uuid7 rough_p_id = graph.AddNode(rough_param);

    FMaterialExprNode wet_rough_c;
    wet_rough_c.kind = EMaterialExprKind::Constant;
    wet_rough_c.scalar_value = 0.18f;
    Uuid7 wet_c_id = graph.AddNode(wet_rough_c);

    FMaterialExprNode wet_param;
    wet_param.kind = EMaterialExprKind::ScalarParam;
    wet_param.param_name = "WetParam";
    wet_param.scalar_value = 0.5f;
    Uuid7 wet_p_id = graph.AddNode(wet_param);

    FMaterialExprNode lerp_rough;
    lerp_rough.kind = EMaterialExprKind::Lerp;
    lerp_rough.input_a = rough_p_id;
    lerp_rough.input_b = wet_c_id;
    lerp_rough.input_c = wet_p_id;
    Uuid7 lerp_id = graph.AddNode(lerp_rough);

    FMaterialExprNode clamp_rough;
    clamp_rough.kind = EMaterialExprKind::Clamp;
    clamp_rough.input_a = lerp_id;
    graph.Roughness = graph.AddNode(clamp_rough);

    // Fresnel -> Emissive
    FMaterialExprNode fresnel_n;
    fresnel_n.kind = EMaterialExprKind::Fresnel;
    fresnel_n.scalar_value = 5.0f;
    graph.Emissive = graph.AddNode(fresnel_n);

    // Metallic & Opacity constants
    FMaterialExprNode metal_c;
    metal_c.kind = EMaterialExprKind::Constant;
    metal_c.scalar_value = 0.25f;
    graph.Metallic = graph.AddNode(metal_c);

    FMaterialExprNode opac_c;
    opac_c.kind = EMaterialExprKind::Constant;
    opac_c.scalar_value = 1.0f;
    graph.Opacity = graph.AddNode(opac_c);

    auto msl = CompileMaterialGraph(graph, EShaderTargetLang::MetalMSL);
    CHECK(msl.ok);
    CHECK(msl.error.empty());
    CHECK(msl.hash != 0);
    CHECK(msl.source.find("#include <metal_stdlib>") != std::string::npos);
    CHECK(msl.source.find("EvaluateMaterial") != std::string::npos);
    CHECK(msl.source.find("albedo_tex.sample(mat_sampler") != std::string::npos);
    CHECK(msl.source.find("in_mat.vertex_color.rgb") != std::string::npos);
    CHECK(msl.source.find("mix(") != std::string::npos);
    CHECK(msl.source.find("p_RoughnessParam") != std::string::npos);
    CHECK(msl.source.find("p_WetParam") != std::string::npos);
    CHECK(msl.source.find("pow(") != std::string::npos);

    auto hlsl = CompileMaterialGraph(graph, EShaderTargetLang::DirectX12HLSL);
    CHECK(hlsl.ok);
    CHECK(hlsl.error.empty());
    CHECK(hlsl.hash != 0);
    CHECK(hlsl.hash != msl.hash);
    CHECK(hlsl.source.find("cbuffer FMaterialParams : register(b1)") != std::string::npos);
    CHECK(hlsl.source.find("EvaluateMaterial") != std::string::npos);
    CHECK(hlsl.source.find("albedo_tex.Sample(mat_sampler") != std::string::npos);
    CHECK(hlsl.source.find("lerp(") != std::string::npos);
    CHECK(hlsl.source.find("p_RoughnessParam") != std::string::npos);
    CHECK(hlsl.source.find("p_WetParam") != std::string::npos);

    // Verify cycle rejection
    UMaterialGraph bad;
    FMaterialExprNode n1, n2;
    n1.kind = EMaterialExprKind::Add;
    n2.kind = EMaterialExprKind::Add;
    n1.input_a = n2.node_id; n1.input_b = n2.node_id;
    n2.input_a = n1.node_id; n2.input_b = n1.node_id;
    bad.nodes.push_back(n1);
    bad.nodes.push_back(n2);
    bad.Roughness = n1.node_id;
    auto bad_res = CompileMaterialGraph(bad, EShaderTargetLang::MetalMSL);
    CHECK(!bad_res.ok);
    CHECK(!bad_res.error.empty());
}

OOOVIO_TEST(instanced_static_mesh_bounds_and_transforms) {
    UWorld* W = NewObject<UWorld>();
    AActor* Owner = W->SpawnActor<AActor>();

    auto* ISM = NewObject<UInstancedStaticMeshComponent>(Owner);
    Owner->SetRootComponent(ISM);
    ISM->RegisterComponent();

    CHECK(ISM->PrimitiveKind == EPrimitiveKind::InstancedStaticMesh);

    UStaticMesh* Cube = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
    CHECK(Cube != nullptr);
    CHECK(ISM->SetStaticMesh(Cube));

    // Add 100 instances on a 10x10 grid spaced 200 cm apart: X in [0..1800], Y in [0..1800], Z = 0
    for (int32 iy = 0; iy < 10; ++iy) {
        for (int32 ix = 0; ix < 10; ++ix) {
            FTransform xf(FVector(ix * 200.0, iy * 200.0, 0.0));
            int32 idx = ISM->AddInstance(xf);
            CHECK_EQ(idx, iy * 10 + ix);
        }
    }
    CHECK_EQ(ISM->GetInstanceCount(), 100);

    // Cube local bounds are [-50, 50]^3 -> total world box is [-50, 1850] x [-50, 1850] x [-50, 50]
    // Origin = (900, 900, 0), Extent = (950, 950, 50), SphereRadius = sqrt(950^2 + 950^2 + 50^2)
    CHECK_NEAR(ISM->Bounds.Origin.X, 900.0, 1e-3);
    CHECK_NEAR(ISM->Bounds.Origin.Y, 900.0, 1e-3);
    CHECK_NEAR(ISM->Bounds.Origin.Z, 0.0, 1e-3);
    const double expected_radius = std::sqrt(950.0 * 950.0 + 950.0 * 950.0 + 50.0 * 50.0);
    CHECK_NEAR(ISM->Bounds.SphereRadius, expected_radius, 1e-3);

    // GetInstanceTransform round-trip
    FTransform inst55;
    CHECK(ISM->GetInstanceTransform(55, inst55, false));
    CHECK_NEAR(inst55.Translation.X, 1000.0, 1e-3);
    CHECK_NEAR(inst55.Translation.Y, 1000.0, 1e-3);

    // UpdateInstanceTransform moves instance 0 to X = 4000 -> bounds expand
    CHECK(ISM->UpdateInstanceTransform(0, FTransform(FVector(4000.0, 0.0, 0.0)), false));
    CHECK(ISM->Bounds.SphereRadius > expected_radius + 500.0);

    // RemoveInstance removes moved instance 0 -> count becomes 99 and bounds shrink back
    CHECK(ISM->RemoveInstance(0));
    CHECK_EQ(ISM->GetInstanceCount(), 99);
    CHECK_NEAR(ISM->Bounds.SphereRadius, expected_radius, 1e-3);

    // Hierarchical subclass check
    auto* HISM = NewObject<UHierarchicalInstancedStaticMeshComponent>(Owner);
    CHECK(HISM != nullptr);
    CHECK(Cast<UInstancedStaticMeshComponent>(HISM) == HISM);
    CHECK(HISM->PrimitiveKind == EPrimitiveKind::InstancedStaticMesh);
}
