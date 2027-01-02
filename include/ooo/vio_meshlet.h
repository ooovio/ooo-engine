#pragma once

#include "ooo/rhi.h"
#include "ooo/uuid7.h"
#include "ue/CoreMinimal.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace ooo {

inline constexpr uint32_t kVioMeshletFormatMagic = 0x4D4C5434u; // "MLT4"
inline constexpr uint32_t kVioMeshletFormatVersion = 4u;

struct FVioMeshletBuildSettings {
    uint32_t format_version = kVioMeshletFormatVersion;
    uint32_t max_lods       = 4u;
    uint32_t max_verts      = 64u;
    uint32_t max_tris       = 128u;
    uint32_t group_size     = 6u;
};

// Exact 64-byte cache-line GPU POD meshlet descriptor — bit-identical between C++ host and CUDA kernels.
struct alignas(16) FVioMeshlet {
    uint32_t vertex_offset;    // 0..3   : starting index in meshlet_vertices
    uint32_t vertex_count;     // 4..7   : unique local vertices in this meshlet (<= 64 default)
    uint32_t triangle_offset;  // 8..11  : starting element offset in meshlet_triangles (3 * tri index)
    uint32_t triangle_count;   // 12..15 : triangles in this meshlet (<= 128 default)

    float    bound_center[3];  // 16..27 : tight local-space bounding sphere center
    float    bound_radius;     // 28..31 : tight local-space bounding sphere radius

    float    cone_axis[3];     // 32..43 : unit average normal axis for backface cone culling
    float    cone_cutoff;      // 44..47 : sin(half_angle) = -cos(half_angle + pi/2); 1.0f disables cone culling

    float    lod_error;        // 48..51 : geometric simplification error of this LOD level
    float    parent_error;     // 52..55 : geometric simplification error of parent LOD level (1e30f at root)
    uint16_t lod_level;        // 56..57 : LOD level index (0 = finest)
    uint16_t material_index;   // 58..59 : submesh material slot index
    uint32_t group_id;         // 60..63 : cluster group identifier within the LOD hierarchy
};
static_assert(sizeof(FVioMeshlet) == 64, "FVioMeshlet must be exactly 64 bytes");
static_assert(std::is_trivially_copyable<FVioMeshlet>::value, "FVioMeshlet must be trivially copyable");

// Exact 32-byte GPU POD cluster-group descriptor (4-8 sibling meshlets sharing a watertight parent sphere & LOD error)
struct alignas(16) FVioMeshletGroup {
    float    parent_bound_center[3]; // 0..11  : tight enclosing local-space sphere center of all sibling meshlets
    float    parent_bound_radius;    // 12..15 : tight enclosing local-space sphere radius
    float    group_error;            // 16..19 : geometric error of this cluster group's LOD level
    float    parent_error;           // 20..23 : geometric error of parent LOD group (1e30f at root)
    uint32_t first_meshlet;          // 24..27 : first meshlet index in this group
    uint32_t meshlet_count;          // 28..31 : number of sibling meshlets in this group
};
static_assert(sizeof(FVioMeshletGroup) == 32, "FVioMeshletGroup must be exactly 32 bytes");
static_assert(std::is_trivially_copyable<FVioMeshletGroup>::value, "FVioMeshletGroup must be trivially copyable");

struct FVioMeshletMesh {
    Uuid7                  meshlet_mesh_id;
    std::vector<FVioMeshlet> meshlets;
    std::vector<FVioMeshletGroup> groups;      // hierarchical cluster groups for watertight per-group LOD cuts
    std::vector<uint32_t>  meshlet_vertices;   // global vertex index per local meshlet vertex
    std::vector<uint8_t>   meshlet_triangles;  // 3 uint8 local vertex indices per triangle
    std::vector<FVector3f> lod_positions;      // merged vertex pool across all LOD levels
    std::vector<FVector3f> lod_normals;
    std::vector<FVector2f> lod_uvs;
    std::vector<FColor>    lod_colors;         // optional vertex colors matching lod_positions
    uint32_t               lod_count = 1;

    FVioMeshletMesh() : meshlet_mesh_id(Uuid7::New()) {}

    std::string ToStatsJson() const;
};

struct FVioMeshletCullStats {
    uint32_t total_meshlets   = 0;
    uint32_t visible_meshlets = 0;
    uint32_t frustum_culled   = 0;
    uint32_t cone_culled      = 0;
    uint32_t lod_culled       = 0;
};

// Spatially clusters input triangles into bounded meshlets (<= max_verts, <= max_tris),
// computing tight bounding spheres and normal cones for backface cone culling.
void BuildMeshlets(const FVector3f* positions,
                   uint32_t vertex_count,
                   const uint32_t* indices,
                   uint32_t index_count,
                   FVioMeshletMesh& out,
                   uint32_t max_verts = 64,
                   uint32_t max_tris = 128,
                   uint16_t lod_level = 0,
                   float lod_error = 0.f,
                   float parent_error = 1e30f,
                   uint16_t material_index = 0);

// Builds a multi-level clustered meshlet LOD DAG starting from full-resolution LOD 0,
// iteratively simplifying via quadric-guided spatial voxel vertex clustering for LOD 1..max_lods-1
// with strictly monotonic lod_error / parent_error intervals covering the full mesh without holes.
void BuildMeshletLodHierarchy(const FVector3f* positions,
                              const FVector3f* normals,
                              const FVector2f* uvs,
                              uint32_t vertex_count,
                              const uint32_t* indices,
                              uint32_t index_count,
                              FVioMeshletMesh& out,
                              uint32_t max_lods = 4,
                              const FColor* colors = nullptr,
                              const std::atomic<bool>* cancel_flag = nullptr);

// Compact binary serialization ("MLT4") for persistent DerivedDataCache (DDC) caching of meshlet LOD DAGs.
bool SerializeMeshletMesh(const FVioMeshletMesh& in, std::vector<uint8_t>& out_blob);
bool DeserializeMeshletMesh(const uint8_t* data, size_t size, FVioMeshletMesh& out);
bool ValidateMeshletBlobHeader(const uint8_t* data, size_t size);

// Evaluates per-meshlet screen-space LOD DAG cut, world-space 6-plane frustum sphere test,
// and conservative normal-cone backface culling.
void CullMeshlets(const FVioMeshletMesh& mesh,
                  const FTransform& world_xf,
                  const float frustum_planes[6][4],
                  const FVector& camera_pos,
                  float screen_error_threshold_px,
                  float fov_y_rad,
                  float viewport_height_px,
                  std::vector<uint32_t>& out_visible_indices,
                  FVioMeshletCullStats* out_stats = nullptr);

// ============================================================================
// Multi-Material Seam-Stitched VioMeshlet LOD DAG
// ============================================================================
struct VioMeshletMaterialSection {
    uint32_t material_slot = 0;
    uint32_t first_index = 0;
    uint32_t index_count = 0;
};

// CPU-side meshlet descriptor carrying per-meshlet material slot, seam-vertex metadata,
// and LOD DAG error bounds while keeping the 64-byte GPU POD FVioMeshlet layout intact.
struct VioMeshlet {
    Uuid7    meshlet_id;
    uint32_t vertex_offset     = 0;
    uint32_t vertex_count      = 0;
    uint32_t triangle_offset   = 0;
    uint32_t triangle_count    = 0;
    float    bound_center[3]   = {0.f, 0.f, 0.f};
    float    bound_radius      = 0.f;
    float    cone_axis[3]      = {0.f, 0.f, 1.f};
    float    cone_cutoff       = 1.f;
    float    cluster_error     = 0.f;
    float    parent_error      = 1e30f;
    uint32_t lod_level         = 0;
    uint32_t material_slot     = 0;
    uint32_t seam_vertex_count = 0;
    uint32_t group_id          = 0;

    VioMeshlet() : meshlet_id(Uuid7::New()) {}
};

struct VioMeshletHierarchy {
    Uuid7                                  hierarchy_id;
    std::vector<VioMeshlet>                meshlets;
    std::vector<uint32_t>                  meshlet_vertices;
    std::vector<uint8_t>                   meshlet_triangles;
    std::vector<FVector3f>                 lod_positions;
    std::vector<FVector3f>                 lod_normals;
    std::vector<FVector2f>                 lod_uvs;
    std::vector<FColor>                    lod_colors;
    std::vector<VioMeshletMaterialSection> sections;
    std::vector<uint32_t>                  pinned_seam_vertex_indices;
    std::vector<FVector3f>                 seam_vertex_positions;
    uint32_t                               seam_vertices_pinned   = 0;
    uint32_t                               material_section_count = 0;
    uint32_t                               lod_count              = 1;
    FVioMeshletMesh                        gpu_mesh;

    VioMeshletHierarchy() : hierarchy_id(Uuid7::New()) {}
};

// Builds a multi-material, crack-free meshlet LOD DAG from GpuVertex + multi-section index buffers.
// Automatically detects and pins every seam vertex (shared across 2+ material slots, open boundary
// edges used by only 1 triangle, or spatially coincident within 1e-4 across distinct material slots)
// so all inter-material boundaries preserve exact coordinates with zero drift across every LOD level.
VioMeshletHierarchy BuildMultiMaterialMeshletLodHierarchy(
    const std::vector<GpuVertex>& vertices,
    const std::vector<uint32_t>& indices,
    const std::vector<VioMeshletMaterialSection>& sections,
    uint32_t max_lod_levels = 4,
    const std::atomic<bool>* cancel_flag = nullptr);

// Computes complete cryptographic BLAKE3 DDC key over ALL geometry & build inputs:
// domain, build settings, full positions, full index order, normals, UVs, colors, and optional material sections.
std::string ComputeMeshletDdcKey(const char* domain,
                                 const FVector3f* positions,
                                 uint32_t vertex_count,
                                 const FVector3f* normals,
                                 uint32_t normal_count,
                                 const FVector2f* uvs,
                                 uint32_t uv_count,
                                 const FColor* colors,
                                 uint32_t color_count,
                                 const uint32_t* indices,
                                 uint32_t index_count,
                                 const VioMeshletMaterialSection* sections = nullptr,
                                 uint32_t section_count = 0u,
                                 const FVioMeshletBuildSettings& settings = FVioMeshletBuildSettings{});

struct FVioMultiMaterialSlotMesh {
    uint32_t material_slot = 0u;
    uint32_t index_count   = 0u;
    FVioMeshletMesh mesh;
};

// Splits a multi-material FVioMeshletMesh by FVioMeshlet::material_index and rebuilds per-slot
// FVioMeshletGroup descriptors so each material slot retains watertight cluster-group LOD cuts.
void PartitionMeshletMeshByMaterial(const FVioMeshletMesh& combined,
                                    std::vector<FVioMultiMaterialSlotMesh>& out_slots);

} // namespace ooo
