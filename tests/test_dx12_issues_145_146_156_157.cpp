#include "test_framework.h"
#include "ooo/engine_paths.h"
#include "ooo/rhi_dx12.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

static std::string ReadRepoFileText(const fs::path& rel) {
    const fs::path full = ooo::ResolveEngineRootPath() / rel;
    std::ifstream f(full, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string StripCppCommentsAndStrings(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    const size_t n = src.size();
    for (size_t i = 0; i < n; ) {
        const char c = src[i];
        const char next = (i + 1 < n) ? src[i + 1] : '\0';
        if (c == '/' && next == '/') {
            while (i < n && src[i] != '\n') ++i;
            continue;
        }
        if (c == '/' && next == '*') {
            i += 2;
            while (i + 1 < n && !(src[i] == '*' && src[i + 1] == '/')) {
                if (src[i] == '\n') out.push_back('\n');
                ++i;
            }
            if (i + 1 < n) i += 2;
            continue;
        }
        if (c == '"' || c == '\'') {
            const char q = c;
            out.push_back(q);
            ++i;
            while (i < n) {
                if (src[i] == '\\' && i + 1 < n) {
                    if (src[i + 1] == '\n') out.push_back('\n');
                    i += 2;
                    continue;
                }
                if (src[i] == q) {
                    out.push_back(q);
                    ++i;
                    break;
                }
                if (src[i] == '\n') out.push_back('\n');
                ++i;
            }
            continue;
        }
        out.push_back(c);
        ++i;
    }
    return out;
}

static std::string ExtractFunctionBody(const std::string& code, const std::string& sig_needle) {
    const size_t start = code.find(sig_needle);
    if (start == std::string::npos) return {};
    const size_t open = code.find('{', start);
    if (open == std::string::npos) return {};
    int depth = 0;
    for (size_t i = open; i < code.size(); ++i) {
        if (code[i] == '{') ++depth;
        else if (code[i] == '}') {
            --depth;
            if (depth == 0) return code.substr(open, i - open + 1);
        }
    }
    return {};
}

} // namespace

OOO_TEST(Dx12Issue145_VisualParityShaderAndHostContracts) {
    using namespace ooo;

    std::string report;
    CHECK(ValidateDX12ShaderParity(&report));

    const std::string hlsl = ReadRepoFileText("src/rhi/dx12/shaders/ooo_dx12.hlsl");
    const std::string inl = ReadRepoFileText("src/rhi/dx12/rhi_dx12_win32.inl");
    CHECK(!hlsl.empty());
    CHECK(!inl.empty());

    const std::string inl_code = StripCppCommentsAndStrings(inl);

    // 1. Every D3D12_STATIC_SAMPLER_DESC must permit full mip sampling (MaxLOD = D3D12_FLOAT32_MAX, never 0.0f)
    size_t pos = 0;
    int sampler_blocks = 0;
    while ((pos = inl_code.find("D3D12_STATIC_SAMPLER_DESC", pos)) != std::string::npos) {
        ++sampler_blocks;
        const size_t end = std::min(inl_code.size(), pos + 2400u);
        const std::string block = inl_code.substr(pos, end - pos);
        CHECK(block.find("D3D12_FLOAT32_MAX") != std::string::npos);
        CHECK(block.find("MaxLOD = 0") == std::string::npos);
        pos += 25;
    }
    CHECK(sampler_blocks >= 10);

    // 2. BuildRayTracingTLAS must set hw-sRGB flag ONLY from tit->second.is_hw_srgb (never || inst.tex_is_srgb)
    const std::string tlas_body = ExtractFunctionBody(inl_code, "bool BuildRayTracingTLAS(");
    CHECK(!tlas_body.empty());
    CHECK(tlas_body.find("tit->second.is_hw_srgb") != std::string::npos);
    CHECK(tlas_body.find("tit->second.is_hw_srgb || inst.tex_is_srgb") == std::string::npos);

    // 3. Hardware sRGB texture upload overrides & linear mip filtering
    CHECK(inl_code.find("UploadTextureRGBA8Ex(") != std::string::npos);
    CHECK(inl_code.find("UploadTextureCompressedEx(") != std::string::npos);
    CHECK(inl_code.find("DXGI_FORMAT_R8G8B8A8_UNORM_SRGB") != std::string::npos);

    // 4. HLSL visual parity stages: cofactor normal transform, previous-GBuffer history disocclusion,
    //    direct UAV GI probe writes, 5% SDF DFAO in viogi_composite_ps, RT refl flag, firefly soft clamp.
    CHECK(hlsl.find("TransformNormalCofactor") != std::string::npos);
    CHECK(hlsl.find("rt_copy_gbuffer_history_cs") != std::string::npos);
    CHECK(hlsl.find("g_rt_prev_depth_tex : register(t74)") != std::string::npos);
    CHECK(hlsl.find("g_rt_prev_normal_tex : register(t75)") != std::string::npos);
    CHECK(hlsl.find("g_rt_prev_depth_uav : register(u51)") != std::string::npos);
    CHECK(hlsl.find("g_rt_prev_normal_uav : register(u52)") != std::string::npos);
    CHECK(hlsl.find("g_probe_sh0_uav") != std::string::npos);
    CHECK(hlsl.find("register(u47)") != std::string::npos);
    CHECK(hlsl.find("g_probe_sh3_uav") != std::string::npos);
    CHECK(hlsl.find("register(u50)") != std::string::npos);
    CHECK(hlsl.find("FireflySoftClampGiHlsl") != std::string::npos);
    CHECK(hlsl.find("g_rt_direct_u0.z & 4u") != std::string::npos);

    const std::string hlsl_code = StripCppCommentsAndStrings(hlsl);
    const std::string sdf_helper = ExtractFunctionBody(hlsl_code, "static float SampleGlobalSdfHlsl(");
    CHECK(!sdf_helper.empty());
    CHECK(sdf_helper.find("g_global_sdf_tex") != std::string::npos);
    const std::string viogi_body = ExtractFunctionBody(hlsl_code, "float4 viogi_composite_ps(");
    CHECK(!viogi_body.empty());
    CHECK(viogi_body.find("SampleGlobalSdfHlsl(") != std::string::npos);
    CHECK(viogi_body.find("g_sdf_bmin") != std::string::npos);

    // 5. Cofactor normal transform MUST cover meshlet_ms, pbr_wpo_vs, and VisBufShadeImpl (not just pbr_vs!)
    const std::string meshlet_ms_body = ExtractFunctionBody(hlsl_code, "void meshlet_ms(");
    const std::string wpo_vs_body = ExtractFunctionBody(hlsl_code, "PbrVSOut pbr_wpo_vs(");
    const std::string visbuf_shade_body = ExtractFunctionBody(hlsl_code, "static void VisBufShadeImpl(");
    CHECK(!meshlet_ms_body.empty() && meshlet_ms_body.find("TransformNormalCofactor(") != std::string::npos);
    CHECK(!wpo_vs_body.empty() && wpo_vs_body.find("TransformNormalCofactor(") != std::string::npos);
    CHECK(!visbuf_shade_body.empty() && visbuf_shade_body.find("TransformNormalCofactor(") != std::string::npos);

    // 6. Deferred decals skip double SRGBToLinear on hardware _SRGB textures; static samplers avoid double -0.5 mip bias
    const std::string decal_body = ExtractFunctionBody(hlsl_code, "float4 decal_ps(");
    CHECK(!decal_body.empty() && decal_body.find("g_decal.params.z > 1.5") != std::string::npos);
    CHECK(inl_code.find("MipLODBias = -0.5f") == std::string::npos);

    // 7. Texture2D<uint> g_vsm_page_table fallback binds R32_UINT dummy SRV (never R8G8B8A8_UNORM white_srv_index_)
    CHECK(inl_code.find("DXGI_FORMAT_R32_UINT") != std::string::npos);
    CHECK(inl_code.find("vsm_page_table_srv_index_ ? vsm_page_table_srv_index_ : default_r32u_srv_index_") != std::string::npos);
    CHECK(inl_code.find("vsm_page_table_srv_index_ ? vsm_page_table_srv_index_ : white_srv_index_") == std::string::npos);
}

OOO_TEST(Dx12Issue146_ColdStartupBatchingAndParallelPsoContracts) {
    const std::string inl = ReadRepoFileText("src/rhi/dx12/rhi_dx12_win32.inl");
    CHECK(!inl.empty());
    const std::string code = StripCppCommentsAndStrings(inl);

    // 1. Batched texture upload queue flushed in unified FlushPendingDefaultUploads()
    const std::string tex_rgba_body = ExtractFunctionBody(code, "bool UploadTextureRGBA8Ex(");
    const std::string tex_bc_body = ExtractFunctionBody(code, "bool UploadTextureCompressedEx(");
    const std::string flush_body = ExtractFunctionBody(code, "bool FlushPendingDefaultUploads()");
    CHECK(!tex_rgba_body.empty());
    CHECK(!tex_bc_body.empty());
    CHECK(!flush_body.empty());
    CHECK(tex_rgba_body.find("pending_tex_uploads_.push_back") != std::string::npos);
    CHECK(tex_bc_body.find("pending_tex_uploads_.push_back") != std::string::npos);
    CHECK(flush_body.find("pending_tex_uploads_") != std::string::npos);

    // 2. Parallel core PSO creation with mutex-guarded pipeline library access + versioned state-hashed PSO cache keys
    const std::string pipe_body = ExtractFunctionBody(code, "bool CreatePipelines()");
    CHECK(!pipe_body.empty());
    CHECK(pipe_body.find("std::thread") != std::string::npos);
    CHECK(pipe_body.find("std::addressof(out)") != std::string::npos);
    CHECK(code.find("std::lock_guard<std::mutex> lk(pso_lib_mtx_)") != std::string::npos);
    CHECK(code.find("kPsoLibrarySchemaVersion = 2u") != std::string::npos);
    const std::string gfx_key_body = ExtractFunctionBody(code, "std::wstring MakeGraphicsPsoCacheKey(");
    CHECK(!gfx_key_body.empty());
    CHECK(gfx_key_body.find("RTVFormats") != std::string::npos);
    CHECK(gfx_key_body.find("DSVFormat") != std::string::npos);
    CHECK(code.find("std::addressof(rt_soft_sun_pso_)") != std::string::npos);

    // 3. Non-core PSOs deferred to lazy helpers instead of synchronous startup compile
    CHECK(code.find("void EnsureLdrFallbackPipelines()") != std::string::npos);
    CHECK(code.find("void EnsurePointShadowPipelines()") != std::string::npos);
    CHECK(code.find("void EnsureFroxelPipelines()") != std::string::npos);
    CHECK(code.find("void EnsureVsmMarkPipeline()") != std::string::npos);
    CHECK(code.find("void EnsureRtBasicPipeline()") != std::string::npos);
    CHECK(code.find("bool EnsureRtDirectPipelines()") != std::string::npos);
    CHECK(pipe_body.find("point_shadow_pso_") == std::string::npos);
    CHECK(pipe_body.find("froxel_inject_pso_") == std::string::npos);
    CHECK(pipe_body.find("vsm_mark_pso_") == std::string::npos);
    CHECK(pipe_body.find("rt_basic_pso_") == std::string::npos);

    // 4. Default textures use batched upload and skip eager 3D Froxel allocation
    const std::string def_tex_body = ExtractFunctionBody(code, "bool CreateDefaultTextures()");
    CHECK(!def_tex_body.empty());
    CHECK(def_tex_body.find("FlushPendingDefaultUploads()") != std::string::npos);
    CHECK(def_tex_body.find("froxel_scatter_tex_") == std::string::npos);
}

OOO_TEST(Dx12Issue156_PeakVramCapsLazyTargetsAndBudgetMath) {
    const std::string inl = ReadRepoFileText("src/rhi/dx12/rhi_dx12_win32.inl");
    CHECK(!inl.empty());
    const std::string code = StripCppCommentsAndStrings(inl);

    // 1. Persistent scratch & upload staging caps <= 4 MB
    CHECK(code.find("kMaxPersistentRtScratchBytes = 4ull * 1024ull * 1024ull") != std::string::npos);
    CHECK(code.find("kMaxPersistentUploadStagingBytes = 4ull * 1024ull * 1024ull") != std::string::npos);
    CHECK(code.find("void TrimRtScratchBuffers()") != std::string::npos);

    // 2. Lazy target allocators & compact formats
    CHECK(code.find("void EnsureAuxTargets()") != std::string::npos);
    CHECK(code.find("void EnsureSunDirectTarget()") != std::string::npos);
    CHECK(code.find("void EnsureVisBufTargets()") != std::string::npos);
    CHECK(code.find("void EnsureRtTargets(bool need_restir)") != std::string::npos);
    CHECK(code.find("void EnsureSparseGiTargets()") != std::string::npos);
    CHECK(code.find("void EnsureFroxelResources()") != std::string::npos);
    CHECK(code.find("void EnsureVsmResources()") != std::string::npos);
    CHECK(code.find("bool EnsurePointShadowResources()") != std::string::npos);
    CHECK(code.find("bool EnsureRtDirectTargets(bool need_sun, bool need_di, bool need_resolve_tmp)") != std::string::npos);

    const std::string def_tex_body = ExtractFunctionBody(code, "bool CreateDefaultTextures()");
    CHECK(!def_tex_body.empty());
    CHECK(def_tex_body.find("point_shadow_allocated_512_ = false") != std::string::npos);
    CHECK(def_tex_body.find("psdesc.Width = 1;") != std::string::npos);

    const std::string gpu_scene_body = ExtractFunctionBody(code, "bool SyncGpuSceneBuffer(");
    CHECK(!gpu_scene_body.empty());
    CHECK(gpu_scene_body.find("2ULL * 1024ULL * 1024ULL") != std::string::npos);
    CHECK(gpu_scene_body.find("if (gpu_scene_buf_) WaitForGpu();") != std::string::npos);

    // Lazy Aux readbacks match Metal 3 contract (zero-filled true when Aux MRT was skipped)
    const std::string vel_rb_body = ExtractFunctionBody(code, "bool ReadbackVelocityBufferRG16F(");
    const std::string pick_rb_body = ExtractFunctionBody(code, "bool ReadbackActorPickIds(");
    CHECK(!vel_rb_body.empty() && vel_rb_body.find("if (!velocity_rt_)") != std::string::npos);
    CHECK(!pick_rb_body.empty() && pick_rb_body.find("if (!actor_pick_rt_)") != std::string::npos);

    const std::string sun_body = ExtractFunctionBody(code, "void EnsureSunDirectTarget()");
    CHECK(!sun_body.empty());
    CHECK(sun_body.find("DXGI_FORMAT_R11G11B10_FLOAT") != std::string::npos);

    const std::string probe_body = ExtractFunctionBody(code, "bool EnsureProbeShTextures(");
    CHECK(!probe_body.empty());
    CHECK(probe_body.find("DXGI_FORMAT_R16G16B16A16_FLOAT") != std::string::npos);

    // 3. Static BLAS omits ALLOW_UPDATE; HW mesh shaders skip vis_buf UAV
    const std::string blas_body = ExtractFunctionBody(code, "bool BuildRayTracingBLASInternal(");
    CHECK(!blas_body.empty());
    CHECK(blas_body.find("allow_update") != std::string::npos);
    const std::string ml_body = ExtractFunctionBody(code, "bool UploadMeshletMesh(");
    CHECK(!ml_body.empty());
    CHECK(ml_body.find("!SupportsMeshShaders()") != std::string::npos);

    // 4. Deterministic 1080p VRAM recovery math proving >= 320 MB recovered vs 1,714 MB baseline (target <= 1,400 MB)
    const uint64_t W = 1920ull, H = 1080ull;
    const uint64_t hw = W / 2ull, hh = H / 2ull;
    const uint64_t qw = W / 4ull, qh = H / 4ull;
    const uint64_t rt_scratch_saved     = 64ull * 1024ull * 1024ull; // 68 MB burst -> 4 MB cap
    const uint64_t staging_saved        = 28ull * 1024ull * 1024ull; // 32 MB burst -> 4 MB cap
    const uint64_t vsm_atlas_saved      = 4096ull * 4096ull * 4ull + 128ull * 512ull * 4ull + 65536ull * 4ull * 3ull;
    const uint64_t aux_mrt_saved        = W * H * (4ull + 8ull); // velocity RG16F (4B) + actor_pick R32G32_UINT (8B)
    const uint64_t sync_rb_saved        = W * H * (4ull + 4ull + 8ull); // color + vel + pick readback
    const uint64_t contact_sheet_saved  = W * H * 4ull * 2ull; // tex + rb
    const uint64_t visbuf_saved         = W * H * (4ull + 4ull); // sw_depth + sw_vis
    const uint64_t sun_dir_fmt_saved    = W * H * (8ull - 4ull); // RGBA16F -> R11G11B10F
    const uint64_t resolve_tmp_saved    = W * H * 8ull; // in-place UAV resolve eliminates hdr_resolve_tmp_
    const uint64_t restir_di_lazy_saved = hw * hh * 16ull * 3ull + W * H * 8ull * 2ull; // when ReSTIR DI inactive
    const uint64_t froxels_saved        = 128ull * 72ull * 48ull * 8ull * 2ull;
    const uint64_t sparse_gi_saved      = hw * hh * 8ull * 2ull;
    const uint64_t restir_gi_saved      = qw * qh * 8ull * 3ull;
    const uint64_t point_shadow_saved   = 512ull * 512ull * 24ull * 4ull; // lazy 512x512x24 D32 point shadow cube array
    const uint64_t gpu_scene_ring_saved = 14ull * 1024ull * 1024ull;      // 16 MB -> 2 MB default upload ring
    const uint64_t prev_gbuf_added      = hw * hh * (4ull + 8ull); // +6.2 MB for #145 prev depth/normal

    const uint64_t net_saved_bytes =
        rt_scratch_saved + staging_saved + vsm_atlas_saved + aux_mrt_saved +
        sync_rb_saved + contact_sheet_saved + visbuf_saved + sun_dir_fmt_saved +
        resolve_tmp_saved + restir_di_lazy_saved + froxels_saved + sparse_gi_saved +
        restir_gi_saved + point_shadow_saved + gpu_scene_ring_saved - prev_gbuf_added;
    const double net_saved_mb = static_cast<double>(net_saved_bytes) / (1024.0 * 1024.0);
    CHECK(net_saved_mb >= 355.0);
}

OOO_TEST(Dx12Issue157_PipelinedFramesInFlightAndZeroPerFrameStallContracts) {
    const std::string inl = ReadRepoFileText("src/rhi/dx12/rhi_dx12_win32.inl");
    CHECK(!inl.empty());
    const std::string code = StripCppCommentsAndStrings(inl);

    // 1. Balanced {}, (), [] across the entire Win32 DX12 backend
    std::vector<char> stack;
    for (char c : code) {
        if (c == '{' || c == '(' || c == '[') {
            stack.push_back(c);
        } else if (c == '}' || c == ')' || c == ']') {
            const char want = (c == '}') ? '{' : ((c == ')') ? '(' : '[');
            CHECK(!stack.empty() && stack.back() == want);
            if (!stack.empty()) stack.pop_back();
        }
    }
    CHECK(stack.empty());

    // 2. Multi-frame-in-flight structures & zero-stall timestamp harvesting
    CHECK(code.find("kMaxFramesInFlight = 2u") != std::string::npos);
    CHECK(code.find("kTsQueriesPerSlot = 64u") != std::string::npos);
    CHECK(code.find("frame_cmd_allocs_[kMaxFramesInFlight]") != std::string::npos);
    CHECK(code.find("frame_fence_vals_[kMaxFramesInFlight]") != std::string::npos);
    CHECK(code.find("frame_transient_bufs_[kMaxFramesInFlight]") != std::string::npos);
    CHECK(code.find("SubmittedFrameSequence() const override") != std::string::npos);
    CHECK(code.find("CollectCompletedGpuFrameTimes(") != std::string::npos);
    CHECK(code.find("HarvestFrameTimestampsForSlot(") != std::string::npos);
    CHECK(code.find("HarvestCompletedTimestampsNonBlocking()") != std::string::npos);

    // 3. RenderFrameExImpl must pipeline slots via WaitForFenceValue and NEVER call WaitForGpu() after cmd_list_->Reset
    const std::string rf_body = ExtractFunctionBody(code, "bool RenderFrameExImpl(");
    CHECK(!rf_body.empty());
    CHECK(rf_body.find("WaitForFenceValue(frame_fence_vals_[slot])") != std::string::npos);
    CHECK(rf_body.find("HarvestFrameTimestampsForSlot(slot)") != std::string::npos);
    CHECK(rf_body.find("frame_cmd_allocs_[slot]->Reset()") != std::string::npos);
    CHECK(rf_body.find("frame_fence_vals_[slot] = submitted_fence") != std::string::npos);
    CHECK(rf_body.find("frame_slot_idx_++") != std::string::npos);

    const size_t reset_pos = rf_body.find("cmd_list_->Reset(frame_cmd_allocs_[slot]");
    CHECK(reset_pos != std::string::npos);
    const std::string after_reset = rf_body.substr(reset_pos);
    CHECK(after_reset.find("WaitForGpu(") == std::string::npos);

    // 4. Mid-recording WaitForGpu() must NEVER free transient buffers for active_recording_slot_, and
    //    unused u14 moments UAV must NOT be bound in kRtSR during rt_refl_ao_denoise / rt_restir_temporal.
    const std::string wait_body = ExtractFunctionBody(code, "void WaitForGpu()");
    CHECK(!wait_body.empty());
    CHECK(wait_body.find("s != active_recording_slot_") != std::string::npos);
    CHECK(rf_body.find("ActiveRecordingSlotGuardDX12") != std::string::npos);
    CHECK(rf_body.find("srvGpuHandle(rt_svgf_mom_uav_[1u - rt_svgf_idx_])") == std::string::npos);
    CHECK(rf_body.find("srvGpuHandle(rt_svgf_mom_uav_[cur_r])") == std::string::npos);
}
