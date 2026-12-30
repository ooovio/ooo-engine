#pragma once

#include "ooovio/uuid7.h"
#include "ue/CoreMinimal.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ooovio {

// Cache-aligned 32-byte BVH node (identical layout used by CUDA bvh_query.cu!)
struct alignas(32) BVHNode {
    float bmin[3];
    uint32_t left_or_first; // if count==0: left child index (right is left+1); else: first triangle index
    float bmax[3];
    uint32_t count;         // 0 = internal node, >0 = leaf triangle count
};
static_assert(sizeof(BVHNode) == 32, "BVHNode must be 32 bytes");

struct BVHTriangle {
    float v0[3];
    float v1[3];
    float v2[3];
    uint32_t section_index = 0;
};

struct BVHRayHit {
    bool hit = false;
    double distance = 0.0;
    double time = 1.0;
    FVector impact_point = FVector::ZeroVector;
    FVector impact_normal = FVector::UpVector;
    Uuid7 body_id;
    uint32_t section_index = 0;
    uint32_t triangle_index = 0;
    void* user_component = nullptr;
    void* user_actor = nullptr;
};

struct BVHOverlap {
    Uuid7 body_id;
    void* user_component = nullptr;
    void* user_actor = nullptr;
};

enum class CollisionShapeKind : uint8_t {
    Sphere = 0,
    Box = 1,
    Capsule = 2
};

struct CollisionShapeDesc {
    CollisionShapeKind kind = CollisionShapeKind::Sphere;
    FVector extent = FVector::ZeroVector; // Sphere: X=Radius; Box: half-extents; Capsule: X=Radius, Z=HalfHeight
};

class BVHMesh {
public:
    Uuid7 mesh_id;

    BVHMesh() : mesh_id(Uuid7::New()) {}

    void Build(std::vector<BVHTriangle>&& triangles);
    bool IsEmpty() const { return nodes_.empty(); }

    const std::vector<BVHNode>& Nodes() const { return nodes_; }
    const std::vector<BVHTriangle>& Triangles() const { return tris_; }
    const std::vector<uint32_t>& TriIndices() const { return tri_indices_; }
    FBox LocalBounds() const;

    bool RaycastLocal(const FVector& origin, const FVector& dir_unit, double max_dist,
                      double& out_t, FVector& out_normal, uint32_t& out_sec, uint32_t& out_tri) const;

    bool OverlapSphereLocal(const FVector& center, double radius) const;
    bool OverlapCapsuleLocal(const FVector& seg_a, const FVector& seg_b, double radius) const;
    bool OverlapCapsuleWorld(const FVector& world_a, const FVector& world_b, double world_radius,
                             const FTransform& world_xform) const;
    bool OverlapBoxLocal(const FVector& center, const FVector& half_extents) const;

private:
    std::vector<BVHTriangle> tris_;
    std::vector<uint32_t> tri_indices_;
    std::vector<BVHNode> nodes_;

    void UpdateBounds(uint32_t node_idx);
    void Subdivide(uint32_t node_idx, int depth);
};

struct CollisionBody {
    Uuid7 body_id;
    mutable std::shared_ptr<BVHMesh> mesh;
    std::function<std::shared_ptr<BVHMesh>()> lazy_builder;
    FBox local_bounds;
    FTransform world_transform = FTransform::Identity;
    FBox world_bounds;
    bool enabled = true;
    uint32_t channel_block_mask = 0xFFFFFFFFu; // bitmask of ECollisionChannel blocked
    void* user_component = nullptr;
    void* user_actor = nullptr;
};

class CollisionWorld {
public:
    Uuid7 AddOrUpdateBody(const Uuid7& existing_id,
                          std::shared_ptr<BVHMesh> mesh,
                          const FTransform& world_xform,
                          bool enabled,
                          uint32_t channel_block_mask,
                          void* user_component,
                          void* user_actor);
    Uuid7 AddOrUpdateLazyBody(const Uuid7& existing_id,
                              const FBox& local_bounds,
                              std::function<std::shared_ptr<BVHMesh>()> builder,
                              const FTransform& world_xform,
                              bool enabled,
                              uint32_t channel_block_mask,
                              void* user_component,
                              void* user_actor);
    void UpdateBodyTransform(const Uuid7& body_id, const FTransform& world_xform);
    void UpdateBodyState(const Uuid7& body_id, bool enabled, uint32_t channel_block_mask);
    void RemoveBody(const Uuid7& body_id);
    const CollisionBody* FindBody(const Uuid7& body_id) const;

    bool LineTraceSingle(const FVector& start, const FVector& end, uint32_t channel_bit,
                         const std::unordered_set<const void*>& ignored_components,
                         const std::unordered_set<const void*>& ignored_actors,
                         BVHRayHit& out_hit) const;

    bool LineTraceTest(const FVector& start, const FVector& end, uint32_t channel_bit,
                       const std::unordered_set<const void*>& ignored_components,
                       const std::unordered_set<const void*>& ignored_actors) const;

    bool LineTraceBody(const Uuid7& body_id, const FVector& start, const FVector& end,
                       BVHRayHit& out_hit) const;

    bool OverlapMulti(const FVector& pos, const FQuat& rot, const CollisionShapeDesc& shape,
                      uint32_t channel_bit,
                      const std::unordered_set<const void*>& ignored_components,
                      const std::unordered_set<const void*>& ignored_actors,
                      std::vector<BVHOverlap>& out_overlaps) const;

    bool OverlapBlockingTest(const FVector& pos, const FQuat& rot, const CollisionShapeDesc& shape,
                             uint32_t channel_bit,
                             const std::unordered_set<const void*>& ignored_components,
                             const std::unordered_set<const void*>& ignored_actors) const;

    size_t BodyCount() const { return bodies_.size(); }

private:
    static FBox ComputeWorldBounds(const FBox& local, const FTransform& xf);
    std::shared_ptr<BVHMesh> ResolveMesh(const CollisionBody& body) const;
    mutable std::mutex lazy_mutex_;
    std::unordered_map<Uuid7, CollisionBody> bodies_;
};

} // namespace ooovio
