#pragma once

#include "ooovio/uuid7.h"
#include "ooovio/vio_joints.h"
#include "ooovio/vio_physics_advanced.h"
#include "ue/CoreMinimal.h"
#include "ue/Engine/SkeletalMesh.h"

#include <string>
#include <vector>

namespace ooovio {

struct FVioBodySphereElem {
    FVector center = FVector::ZeroVector;
    double radius = 25.0;
};

struct FVioBodyBoxElem {
    FVector center = FVector::ZeroVector;
    FRotator rotation = FRotator::ZeroRotator;
    FVector half_extents = FVector(25.0, 25.0, 25.0);
};

struct FVioBodySphylElem {
    FVector center = FVector::ZeroVector;
    FRotator rotation = FRotator::ZeroRotator;
    double radius = 15.0;
    double length = 30.0; // cylinder length excluding hemispheres
};

struct FVioBodyConvexElem {
    std::vector<FVector> vertices;
    FBox bounds;
};

struct FVioBodySetupData {
    Uuid7 body_setup_id;
    std::string bone_name;
    std::vector<FVioBodySphereElem> spheres;
    std::vector<FVioBodyBoxElem> boxes;
    std::vector<FVioBodySphylElem> capsules;
    std::vector<FVioBodyConvexElem> convex_hulls;

    FVioBodySetupData() : body_setup_id(Uuid7::New()) {}

    size_t TotalShapeCount() const {
        return spheres.size() + boxes.size() + capsules.size() + convex_hulls.size();
    }

    // Converts the primary primitive shape (preferring capsule -> box -> sphere -> convex) into a physics collider.
    FVioColliderShape ToPrimaryColliderShape() const;
};

struct FVioPhysicsConstraintData {
    Uuid7 constraint_id;
    std::string joint_name;
    std::string bone1;
    std::string bone2;
    FVector pos1 = FVector::ZeroVector;
    FVector pos2 = FVector::ZeroVector;
    double swing1_limit_deg = 45.0;
    double swing2_limit_deg = 45.0;
    double twist_limit_deg = 30.0;
    bool angular_locked = false;

    FVioPhysicsConstraintData() : constraint_id(Uuid7::New()) {}
};

struct FVioPhysicsAssetData {
    Uuid7 physics_asset_id;
    std::string asset_name;
    std::vector<FVioBodySetupData> bodies;
    std::vector<FVioPhysicsConstraintData> constraints;
    std::vector<std::pair<std::string, std::string>> disabled_collision_pairs;

    FVioPhysicsAssetData() : physics_asset_id(Uuid7::New()) {}
};

// Decodes a BodySetup export (AggGeom spheres, boxes, capsules/sphyls, convex hulls) from a StaticMesh or BodySetup .uasset.
bool ExtractUAssetBodySetup(const std::string& file_path,
                            FVioBodySetupData& out_setup,
                            std::string* out_error = nullptr);

// Decodes all SkeletalBodySetup + PhysicsConstraintTemplate exports from a PhysicsAsset .uasset.
bool ExtractUAssetPhysicsAsset(const std::string& file_path,
                               FVioPhysicsAssetData& out_asset,
                               std::string* out_error = nullptr);

// Spawns a live articulated ragdoll in VioArticulatedWorld using decoded PhysicsAsset bodies & constraints.
FVioRagdollHandle SpawnRagdollFromPhysicsAsset(VioArticulatedWorld& world,
                                               const FVioPhysicsAssetData& phys_asset,
                                               const FReferenceSkeleton& ref_skel,
                                               const FTransform& root_xf);

} // namespace ooovio
