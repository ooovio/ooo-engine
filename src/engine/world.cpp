#include "Engine/World.h"
#include "Subsystems/WorldSubsystem.h"
#include "Engine/Engine.h"
#include "Engine/StaticMesh.h"
#include "Engine/SkeletalMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Components/StaticMeshComponent.h"
#include "Components/PoseableMeshComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "ooo/vio_particles.h"
#include "ooo/vio_joints.h"
#include "ooo/vio_cloth_fracture.h"
#include "ooo/vio_sim_ext.h"
#include "ooo/vio_groom.h"
#include "ooo/rhi.h"
#include "ooo/vio_anim_ext.h"
#include "ooo/vio_ai_ext.h"
#include "ooo/vio_framework_ext.h"
#include "ooo/vio_net_replay.h"
#include "ooo/blueprint_runtime.h"
#include "ooo/vio_sdf_gi.h"
#include "ooo/vio_sequencer.h"
#include "ooo/vio_streaming.h"
#include "ooo/audio.h"
#include "GameFramework/GameplayFrameworkExt.h"
#include "UI/UserWidget.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/PointLightComponent.h"
#include "Components/SkyLightComponent.h"
#include "Components/SkyAtmosphereComponent.h"
#include "Camera/CameraActor.h"
#include "Camera/CameraComponent.h"
#include "GameFramework/GameModeBase.h"
#include "GameFramework/Pawn.h"
#include "AI/BehaviorTree.h"
#include "GameFramework/HUD.h"
#include "GameFramework/PlayerController.h"
#include "GameFramework/Character.h"
#include "EnhancedInput.h"
#include "ProceduralMeshComponent.h"
#include "UnrealClient.h"
#include "ooo/telemetry.h"

#include <algorithm>
#include <mutex>
#include <queue>
#include <sstream>
#include <unordered_map>

// ============================================================================
// IConsoleManager & UEngine
// ============================================================================
namespace {

class ConsoleVarImpl final : public IConsoleVariable {
public:
    ConsoleVarImpl() = default;
    explicit ConsoleVarImpl(int32 v) : IntVal(v), FloatVal(static_cast<float>(v)), StrVal(FString::FromInt(v)) {}
    explicit ConsoleVarImpl(float v) : IntVal(static_cast<int32>(v)), FloatVal(v), StrVal(FString::SanitizeFloat(v)) {}

    void Set(int32 InValue, uint32) override {
        IntVal = InValue;
        FloatVal = static_cast<float>(InValue);
        StrVal = FString::FromInt(InValue);
    }
    void Set(float InValue, uint32) override {
        FloatVal = InValue;
        IntVal = static_cast<int32>(InValue);
        StrVal = FString::SanitizeFloat(InValue);
    }
    void Set(const TCHAR* InValue, uint32) override {
        StrVal = FString(InValue);
        IntVal = FCString::Atoi(InValue);
        FloatVal = FCString::Atof(InValue);
    }
    int32 GetInt() const override { return IntVal; }
    float GetFloat() const override { return FloatVal; }
    FString GetString() const override { return StrVal; }

private:
    int32 IntVal = 0;
    float FloatVal = 0.f;
    FString StrVal;
};

struct ConsoleManagerState {
    std::mutex Mutex;
    std::unordered_map<std::string, std::unique_ptr<ConsoleVarImpl>> Vars;

    ConsoleManagerState() {
        auto regInt = [&](const char* name, int32 val) {
            std::string k = name ? name : "";
            for (char& c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            Vars[std::move(k)] = std::make_unique<ConsoleVarImpl>(val);
        };
        auto regFloat = [&](const char* name, float val) {
            std::string k = name ? name : "";
            for (char& c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            Vars[std::move(k)] = std::make_unique<ConsoleVarImpl>(val);
        };
        // Pre-register all engine & meshlet defaults so FindConsoleVariable never auto-zeros them
        // and Renderer::Initialize never clobbers caller overrides set prior to initialization.
        regInt("r.GTAO", 1);
        regInt("r.VioGI", 1);
        regInt("r.VioGI.SurfaceCache", 1);
        regInt("r.Bloom", 1);
        regInt("r.VioTAA", 1);
        regInt("r.VolumetricFog", 1);
        regInt("r.Shadow.Enable", 1);
        regInt("r.VioMeshlet", 1);
        regInt("r.VioMeshlet.AutoBuild", 1);
        regInt("r.VioMeshlet.ConeCull", 0);
        regInt("r.VioMeshlet.AutoThresholdTris", 4096);
        regFloat("r.VioMeshlet.ScreenErrorPx", 1.5f);
        regInt("r.VioMeshlet.MaxMeshletsPerPass", 12000);
        regInt("r.VioMeshlet.AsyncWorkers", 2);
        regInt("r.VioMeshlet.MaxPublicationsPerFrame", 1);
        regInt("r.VioMeshlet.MaxQueueSize", 64);
        regFloat("r.Primitive.MinScreenRadiusPx", 6.0f);
        regInt("r.AutoExposure", 1);
        regInt("r.VioGI.DynamicSDF", 1);
        regInt("r.Texture.GpuCompression", 1);
        regInt("r.DDC.Enable", 1);
        regInt("r.Streaming.PoolSizeMB", 1024);
        regInt("r.Streaming.MipStreaming", 1);
        regInt("r.Streaming.MipBias", 0);
        regInt("r.Streaming.MaxUploadsPerFrame", 8);
        regInt("r.ClusteredLights", 1);
        regInt("r.RayTracing", 1);
        regInt("r.RayTracing.Quality", -1);
        regFloat("r.RayTracing.TargetFrameMs", 16.6f);
        regInt("r.RayTracing.MaxNewBlasPerFrame", 8);
        regInt("r.RayTracing.MaxNewBlasTrisPerFrame", 120000);
        regFloat("r.RayTracing.MaxBlasBuildMs", 4.0f);
        regInt("r.RayTracing.MaxTlasInstances", 1536);
        regFloat("r.RayTracing.MaxBlasDistCm", 18000.0f);
        regInt("r.RayTracing.Denoise", 1);
        regInt("r.RayTracing.MultiBounce", 1);
        regInt("r.RayTracing.ReSTIR", 1);
        regInt("r.RayTracing.SoftShadows", 1);
        regFloat("r.RayTracing.SoftShadows.SunAngleDeg", 0.55f);
        regInt("r.RayTracing.ReSTIR.DI", 1);
        regInt("r.Shadow.Virtual", 1);
        regInt("r.Shadow.Virtual.MaxPagesPerFrame", 12);
        regInt("r.GpuDriven.IndirectDraw", 1);
        regInt("r.AsyncCompute", 1);
        regInt("r.VolumetricFog.Froxels", 0);
        regInt("r.VolumetricClouds", 1);
        regInt("r.ScreenPercentage", 100);
        regInt("r.MetalFX", 1);
        regInt("r.MetalFX.NativeAA", 0);
        regInt("r.SpecularAA", 1);
        regInt("r.GpuTimestampCounters", 1);
        regInt("r.GpuPassProfiling", 0);
        regInt("r.ShaderPrewarmAsync", 1);
        regInt("r.VioVisBuf", 0);
        regFloat("r.VioVisBuf.ClusterErrorPx", 1.0f);
        regInt("r.VioGI.SparseBricks", 1);
        regInt("r.Physics.GpuClothHair", 1);
    }
};

static ConsoleManagerState& GetConsoleState() {
    static ConsoleManagerState S;
    return S;
}

static std::string LowerStr(const char* s) {
    std::string r = s ? s : "";
    for (char& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

} // namespace

IConsoleManager& IConsoleManager::Get() {
    static IConsoleManager M;
    return M;
}

IConsoleVariable* IConsoleManager::FindConsoleVariable(const TCHAR* Name) {
    auto& S = GetConsoleState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    std::string key = LowerStr(Name);
    auto it = S.Vars.find(key);
    if (it != S.Vars.end()) return it->second.get();
    // Auto-create known UE renderer cvars dynamically so game code setting them always succeeds
    auto cv = std::make_unique<ConsoleVarImpl>(0);
    auto* raw = cv.get();
    S.Vars[std::move(key)] = std::move(cv);
    return raw;
}

IConsoleVariable* IConsoleManager::RegisterConsoleVariable(const TCHAR* Name, int32 DefaultValue) {
    auto& S = GetConsoleState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    std::string key = LowerStr(Name);
    auto it = S.Vars.find(key);
    if (it != S.Vars.end() && it->second) {
        it->second->Set(DefaultValue, ECVF_SetByCode);
        return it->second.get();
    }
    auto cv = std::make_unique<ConsoleVarImpl>(DefaultValue);
    auto* raw = cv.get();
    S.Vars[std::move(key)] = std::move(cv);
    return raw;
}

IConsoleVariable* IConsoleManager::RegisterConsoleVariable(const TCHAR* Name, float DefaultValue) {
    auto& S = GetConsoleState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    std::string key = LowerStr(Name);
    auto it = S.Vars.find(key);
    if (it != S.Vars.end() && it->second) {
        it->second->Set(DefaultValue, ECVF_SetByCode);
        return it->second.get();
    }
    auto cv = std::make_unique<ConsoleVarImpl>(DefaultValue);
    auto* raw = cv.get();
    S.Vars[std::move(key)] = std::move(cv);
    return raw;
}

#if defined(_WIN32) && defined(ooo_EXPORTS)
__declspec(dllexport) UEngine* GEngine = nullptr;
#else
UEngine* GEngine = nullptr;
#endif

UEngine::UEngine() {
    LargeFont = NewObject<UFont>(this, FName(TEXT("DefaultLargeFont")));
    LargeFont->GlyphWidth = 10.f;
    LargeFont->GlyphHeight = 18.f;
}

void UEngine::AddOnScreenDebugMessage(uint64 Key, float TimeToDisplay, FColor DisplayColor, const FString& DebugMessage) {
    if (Key != static_cast<uint64>(-1)) {
        for (auto& m : OnScreenMessages) {
            if (m.Key == Key) {
                m.TimeRemaining = TimeToDisplay;
                m.DisplayColor = DisplayColor;
                m.Message = DebugMessage;
                return;
            }
        }
    }
    OnScreenMessages.Add({Key, TimeToDisplay, DisplayColor, DebugMessage});
}

void UEngine::TickDebugMessages(float DeltaSeconds) {
    for (int32 i = OnScreenMessages.Num() - 1; i >= 0; --i) {
        OnScreenMessages[i].TimeRemaining -= DeltaSeconds;
        if (OnScreenMessages[i].TimeRemaining <= 0.f) {
            OnScreenMessages.RemoveAt(i);
        }
    }
}

// ============================================================================
// FScreenshotRequest
// ============================================================================
namespace {
std::mutex g_shot_mutex;
std::queue<FString> g_shot_queue;
} // namespace

void FScreenshotRequest::RequestScreenshot(const FString& InFilename, bool, bool) {
    std::lock_guard<std::mutex> lk(g_shot_mutex);
    g_shot_queue.push(InFilename);
}

bool FScreenshotRequest::HasPendingRequest() {
    std::lock_guard<std::mutex> lk(g_shot_mutex);
    return !g_shot_queue.empty();
}

FString FScreenshotRequest::ConsumePendingRequest() {
    std::lock_guard<std::mutex> lk(g_shot_mutex);
    if (g_shot_queue.empty()) return {};
    FString s = g_shot_queue.front();
    g_shot_queue.pop();
    return s;
}

// ============================================================================
// UActorComponent / USceneComponent / UPrimitiveComponent / AActor
// ============================================================================
UWorld* UActorComponent::GetWorld() const {
    if (OwnerPrivate) return OwnerPrivate->GetWorld();
    if (auto* a = Cast<AActor>(OuterPrivate)) return a->GetWorld();
    return Cast<UWorld>(OuterPrivate);
}

void UActorComponent::RegisterComponent() {
    if (!OwnerPrivate) OwnerPrivate = Cast<AActor>(OuterPrivate);
    bRegistered = true;
    if (OwnerPrivate && !OwnerPrivate->OwnedComponents.Contains(this)) {
        OwnerPrivate->OwnedComponents.Add(this);
    }
    if (UWorld* W = GetWorld()) {
        if (auto* sc = Cast<USceneComponent>(this)) W->RegisterSceneComponent(sc);
        if (auto* pc = Cast<UPrimitiveComponent>(this)) {
            W->RegisterPrimitive(pc);
            pc->SyncCollisionBody();
        }
    }
}

void UActorComponent::UnregisterComponent() {
    if (UWorld* W = GetWorld()) {
        if (auto* pc = Cast<UPrimitiveComponent>(this)) {
            W->UnregisterPrimitive(pc);
        }
    }
    bRegistered = false;
}

static void PropagateTransformChanged(USceneComponent* Comp) {
    Comp->bWorldTransformDirty = true;
    const auto* groom_nb = Cast<UVioGroomComponent>(Comp);
    const auto* cloth_nb = Cast<UVioClothComponent>(Comp);
    if ((groom_nb && groom_nb->bGpuStatePendingSync) || (cloth_nb && cloth_nb->bGpuStatePendingSync)) {
        Comp->bBoundsValid = false;
    } else {
        Comp->UpdateBounds();
    }
    Comp->OnTransformChanged();
    for (USceneComponent* Child : Comp->AttachChildren) {
        if (Child) PropagateTransformChanged(Child);
    }
}

void USceneComponent::SetupAttachment(USceneComponent* InParent, FName) {
    if (AttachParent == InParent || InParent == this) return;
    if (AttachParent) {
        AttachParent->AttachChildren.Remove(this);
    }
    AttachParent = InParent;
    if (InParent && !InParent->AttachChildren.Contains(this)) {
        InParent->AttachChildren.Add(this);
    }
    if (!OwnerPrivate && InParent) OwnerPrivate = InParent->OwnerPrivate;
    PropagateTransformChanged(this);
}

void USceneComponent::UpdateBounds() {
    Bounds = FBoxSphereBounds(GetComponentLocation(), FVector::ZeroVector, 0.0);
    bBoundsValid = false;
}

FTransform USceneComponent::GetComponentTransform() const {
    if (bWorldTransformDirty) {
        CachedWorldTransform = AttachParent ? (RelativeTransform * AttachParent->GetComponentTransform()) : RelativeTransform;
        bWorldTransformDirty = false;
    }
    return CachedWorldTransform;
}

void USceneComponent::SetRelativeLocation(const FVector& NewLocation) {
    RelativeTransform.SetLocation(NewLocation);
    PropagateTransformChanged(this);
}
void USceneComponent::SetRelativeRotation(const FRotator& NewRotation) {
    RelativeTransform.SetRotation(NewRotation.Quaternion());
    PropagateTransformChanged(this);
}
void USceneComponent::SetRelativeRotation(const FQuat& NewRotation) {
    RelativeTransform.SetRotation(NewRotation.GetNormalized());
    PropagateTransformChanged(this);
}
void USceneComponent::SetRelativeScale3D(const FVector& NewScale) {
    RelativeTransform.SetScale3D(NewScale);
    PropagateTransformChanged(this);
}
void USceneComponent::SetRelativeTransform(const FTransform& NewTransform) {
    RelativeTransform = NewTransform;
    PropagateTransformChanged(this);
}

void USceneComponent::SetWorldTransform(const FTransform& NewTransform) {
    if (AttachParent) {
        RelativeTransform = NewTransform.GetRelativeTransform(AttachParent->GetComponentTransform());
    } else {
        RelativeTransform = NewTransform;
    }
    PropagateTransformChanged(this);
}

void USceneComponent::SetWorldLocation(const FVector& NewLocation) {
    FTransform W = GetComponentTransform();
    W.SetLocation(NewLocation);
    SetWorldTransform(W);
}
void USceneComponent::SetWorldRotation(const FRotator& NewRotation) {
    FTransform W = GetComponentTransform();
    W.SetRotation(NewRotation.Quaternion());
    SetWorldTransform(W);
}
void USceneComponent::SetWorldRotation(const FQuat& NewRotation) {
    FTransform W = GetComponentTransform();
    W.SetRotation(NewRotation.GetNormalized());
    SetWorldTransform(W);
}
void USceneComponent::SetWorldScale3D(const FVector& NewScale) {
    FTransform W = GetComponentTransform();
    W.SetScale3D(NewScale);
    SetWorldTransform(W);
}
void USceneComponent::SetWorldLocationAndRotation(const FVector& NewLocation, const FRotator& NewRotation) {
    FTransform W = GetComponentTransform();
    W.SetLocation(NewLocation);
    W.SetRotation(NewRotation.Quaternion());
    SetWorldTransform(W);
}
void USceneComponent::SetWorldLocationAndRotation(const FVector& NewLocation, const FQuat& NewRotation) {
    FTransform W = GetComponentTransform();
    W.SetLocation(NewLocation);
    W.SetRotation(NewRotation.GetNormalized());
    SetWorldTransform(W);
}

void USceneComponent::SetVisibility(bool bNewVisibility, bool bPropagateToChildren) {
    bVisible = bNewVisibility;
    if (bPropagateToChildren) {
        for (USceneComponent* Child : AttachChildren) {
            if (Child) Child->SetVisibility(bNewVisibility, true);
        }
    }
}

UPrimitiveComponent::~UPrimitiveComponent() {
    if (CollisionBodyId.IsValid()) {
        std::vector<UObject*> all_objs;
        ooo::ObjectRegistry::Get().GetAllObjects(all_objs);
        for (UObject* obj : all_objs) {
            if (!obj || obj == this || obj->IsGarbage()) continue;
            if (auto* W = Cast<UWorld>(obj)) {
                if (W->Collision.FindBody(CollisionBodyId) != nullptr) {
                    W->Collision.RemoveBody(CollisionBodyId);
                    break;
                }
            }
        }
        CollisionBodyId = ooo::Uuid7::Nil();
    }
}

void UPrimitiveComponent::SetCollisionEnabled(ECollisionEnabled::Type NewType) {
    CollisionEnabled = NewType;
    SyncCollisionBody();
}

void UPrimitiveComponent::SetCollisionResponseToAllChannels(ECollisionResponse NewResponse) {
    CollisionBlockMask = (NewResponse == ECR_Block) ? 0xFFFFFFFFu : 0u;
    if (UWorld* W = GetWorld(); W && CollisionBodyId.IsValid()) {
        W->Collision.UpdateBodyState(CollisionBodyId, IsCollisionEnabled(), CollisionBlockMask);
    }
}

void UPrimitiveComponent::SetCollisionResponseToChannel(ECollisionChannel Channel, ECollisionResponse NewResponse) {
    uint32 bit = (1u << static_cast<uint32>(Channel));
    if (NewResponse == ECR_Block) CollisionBlockMask |= bit;
    else CollisionBlockMask &= ~bit;
    if (UWorld* W = GetWorld(); W && CollisionBodyId.IsValid()) {
        W->Collision.UpdateBodyState(CollisionBodyId, IsCollisionEnabled(), CollisionBlockMask);
    }
}

void UPrimitiveComponent::AddImpulse(FVector Impulse, FName BoneName, bool bVelChange) {
    (void)BoneName;
    if (UWorld* W = GetWorld(); W && CollisionBodyId.IsValid()) {
        if (auto* body = W->PhysicsSim.FindBody(CollisionBodyId); body && body->type == ooo::VioBodyType::Dynamic) {
            FVector eff = bVelChange ? (Impulse * body->mass) : Impulse;
            W->PhysicsSim.AddImpulse(CollisionBodyId, eff);
        }
    }
}

void UPrimitiveComponent::AddForce(FVector Force, FName BoneName, bool bAccelChange) {
    (void)BoneName;
    if (UWorld* W = GetWorld(); W && CollisionBodyId.IsValid()) {
        if (auto* body = W->PhysicsSim.FindBody(CollisionBodyId); body && body->type == ooo::VioBodyType::Dynamic) {
            FVector eff = bAccelChange ? (Force * body->mass) : Force;
            W->PhysicsSim.AddForce(CollisionBodyId, eff);
        }
    }
}

void UPrimitiveComponent::AddImpulseAtLocation(FVector Impulse, FVector Location, FName BoneName) {
    (void)Location;
    AddImpulse(Impulse, BoneName, false);
}

void UPrimitiveComponent::SetMaterial(int32 ElementIndex, UMaterialInterface* Material) {
    if (ElementIndex < 0) return;
    if (OverrideMaterials.Num() <= ElementIndex) {
        OverrideMaterials.SetNumZeroed(ElementIndex + 1);
    }
    OverrideMaterials[ElementIndex] = Material;
    MarkRenderStateDirty();
}

UMaterialInterface* UPrimitiveComponent::GetMaterial(int32 ElementIndex) const {
    return OverrideMaterials.IsValidIndex(ElementIndex) ? OverrideMaterials[ElementIndex] : nullptr;
}

UMaterialInstanceDynamic* UPrimitiveComponent::CreateDynamicMaterialInstance(
    int32 ElementIndex, UMaterialInterface* SourceMaterial, FName OptionalName) {
    UMaterialInterface* Parent = SourceMaterial ? SourceMaterial : GetMaterial(ElementIndex);
    if (!Parent) {
        if (auto* smc = Cast<UStaticMeshComponent>(this)) {
            if (smc->GetStaticMesh() && smc->GetStaticMesh()->StaticMaterials.IsValidIndex(ElementIndex)) {
                Parent = smc->GetStaticMesh()->StaticMaterials[ElementIndex];
            }
        } else if (auto* pmc = Cast<UPoseableMeshComponent>(this)) {
            if (pmc->GetSkinnedAsset() && pmc->GetSkinnedAsset()->Materials.IsValidIndex(ElementIndex)) {
                Parent = pmc->GetSkinnedAsset()->Materials[ElementIndex];
            }
        }
    }
    UMaterialInstanceDynamic* MID = UMaterialInstanceDynamic::Create(Parent, this, OptionalName);
    SetMaterial(ElementIndex, MID);
    return MID;
}

void UPrimitiveComponent::SyncCollisionBody() {
    if (UWorld* W = GetWorld(); W && CollisionBodyId.IsValid()) {
        W->Collision.UpdateBodyState(CollisionBodyId, IsCollisionEnabled(), CollisionBlockMask);
        W->Collision.UpdateBodyTransform(CollisionBodyId, GetComponentTransform());
    }
}

void UPrimitiveComponent::OnTransformChanged() {
    if (UWorld* W = GetWorld(); W && CollisionBodyId.IsValid()) {
        W->Collision.UpdateBodyTransform(CollisionBodyId, GetComponentTransform());
    }
}

bool UPrimitiveComponent::LineTraceComponent(FHitResult& OutHit, const FVector& Start, const FVector& End,
                                             const FCollisionQueryParams&) const {
    OutHit = FHitResult{};
    OutHit.TraceStart = Start;
    OutHit.TraceEnd = End;
    UWorld* W = GetWorld();
    if (!W || !CollisionBodyId.IsValid()) return false;
    ooo::BVHRayHit h;
    if (!W->Collision.LineTraceBody(CollisionBodyId, Start, End, h)) return false;
    OutHit.bBlockingHit = true;
    OutHit.Distance = static_cast<float>(h.distance);
    OutHit.Time = static_cast<float>(h.time);
    OutHit.Location = h.impact_point;
    OutHit.ImpactPoint = h.impact_point;
    OutHit.Normal = h.impact_normal;
    OutHit.ImpactNormal = h.impact_normal;
    OutHit.Component = const_cast<UPrimitiveComponent*>(this);
    OutHit.HitActor = GetOwner();
    OutHit.FaceIndex = static_cast<int32>(h.triangle_index);
    return true;
}

void AActor::SetRootComponent(USceneComponent* NewRoot) {
    RootComponent = NewRoot;
    if (NewRoot) NewRoot->OwnerPrivate = this;
}

// ============================================================================
// UStaticMesh & UStaticMeshComponent
// ============================================================================
void UStaticMesh::RebuildCollisionBVH() {
    if (!RenderData || RenderData->LODResources.IsEmpty()) return;
    const auto& lod = RenderData->LODResources[0];
    if (lod.Positions.IsEmpty() || lod.Indices.Num() < 3) return;
    std::vector<ooo::BVHTriangle> tris;
    tris.reserve(static_cast<size_t>(lod.Indices.Num() / 3));
    for (int32 i = 0; i + 2 < lod.Indices.Num(); i += 3) {
        uint32 i0 = lod.Indices[i], i1 = lod.Indices[i + 1], i2 = lod.Indices[i + 2];
        if (!lod.Positions.IsValidIndex(static_cast<int32>(i0)) ||
            !lod.Positions.IsValidIndex(static_cast<int32>(i1)) ||
            !lod.Positions.IsValidIndex(static_cast<int32>(i2))) continue;
        const auto& p0 = lod.Positions[static_cast<int32>(i0)];
        const auto& p1 = lod.Positions[static_cast<int32>(i1)];
        const auto& p2 = lod.Positions[static_cast<int32>(i2)];
        ooo::BVHTriangle t{};
        t.v0[0] = p0.X; t.v0[1] = p0.Y; t.v0[2] = p0.Z;
        t.v1[0] = p1.X; t.v1[1] = p1.Y; t.v1[2] = p1.Z;
        t.v2[0] = p2.X; t.v2[1] = p2.Y; t.v2[2] = p2.Z;
        t.section_index = 0;
        tris.push_back(t);
    }
    CollisionBVH = std::make_shared<ooo::BVHMesh>();
    CollisionBVH->Build(std::move(tris));
}

bool UStaticMeshComponent::SetStaticMesh(UStaticMesh* NewMesh) {
    StaticMesh = NewMesh;
    UpdateBounds();
    MarkRenderStateDirty();
    SyncCollisionBody();
    return StaticMesh != nullptr;
}

void UStaticMeshComponent::UpdateBounds() {
    if (!StaticMesh) {
        USceneComponent::UpdateBounds();
        return;
    }
    FBox local = StaticMesh->GetBoundingBox();
    if (!local.IsValid) {
        USceneComponent::UpdateBounds();
        return;
    }
    FTransform xf = GetComponentTransform();
    FBox worldBox;
    const double xs[2] = {local.Min.X, local.Max.X};
    const double ys[2] = {local.Min.Y, local.Max.Y};
    const double zs[2] = {local.Min.Z, local.Max.Z};
    for (int ix = 0; ix < 2; ++ix)
        for (int iy = 0; iy < 2; ++iy)
            for (int iz = 0; iz < 2; ++iz)
                worldBox += xf.TransformPosition(FVector(xs[ix], ys[iy], zs[iz]));
    Bounds = FBoxSphereBounds(worldBox);
    bBoundsValid = worldBox.IsValid != 0;
}

void UStaticMeshComponent::SyncCollisionBody() {
    UWorld* W = GetWorld();
    if (!W) return;
    if (!StaticMesh || !IsCollisionEnabled()) {
        if (CollisionBodyId.IsValid()) {
            W->Collision.UpdateBodyState(CollisionBodyId, false, CollisionBlockMask);
        }
        return;
    }
    StaticMesh->bAnyCollidingInstance = true;
    if (StaticMesh->CollisionBVH) {
        if (StaticMesh->CollisionBVH->IsEmpty()) return;
        CollisionBodyId = W->Collision.AddOrUpdateBody(
            CollisionBodyId, StaticMesh->CollisionBVH, GetComponentTransform(),
            true, CollisionBlockMask, this, GetOwner());
        return;
    }
    // Lazy BVH construction: only builds CollisionBVH on first actual query intersecting this body's world AABB!
    // Eliminates eager BVH cooking for hundreds of NoCollision foliage/water/prop static meshes.
    UStaticMesh* mesh_ptr = StaticMesh;
    FBox local_box = mesh_ptr->GetBoundingBox();
    if (!local_box.IsValid) return;
    CollisionBodyId = W->Collision.AddOrUpdateLazyBody(
        CollisionBodyId, local_box,
        [mesh_ptr]() -> std::shared_ptr<ooo::BVHMesh> {
            if (!mesh_ptr->CollisionBVH) mesh_ptr->RebuildCollisionBVH();
            return mesh_ptr->CollisionBVH;
        },
        GetComponentTransform(), true, CollisionBlockMask, this, GetOwner());
}

// ============================================================================
// USkinnedMeshComponent & UPoseableMeshComponent
// ============================================================================
void USkinnedMeshComponent::UpdateBounds() {
    if (!SkinnedAsset || !SkinnedAsset->Bounds.IsValid) {
        USceneComponent::UpdateBounds();
        return;
    }
    // Conservative animated bounds (pad by 1.5x extent for limbs/wings/tails moving from bind pose)
    FBox local = SkinnedAsset->Bounds;
    FVector center = local.GetCenter();
    FVector ext = local.GetExtent() * 1.5 + FVector(100.0, 100.0, 100.0);
    FTransform xf = GetComponentTransform();
    FVector wCenter = xf.TransformPosition(center);
    FVector scl = xf.GetScale3D().GetAbs();
    double maxScl = FMath::Max(scl.X, FMath::Max(scl.Y, scl.Z));
    FVector wExt = ext * maxScl;
    Bounds = FBoxSphereBounds(wCenter, wExt, wExt.Size());
    bBoundsValid = true;
}

void USkinnedMeshComponent::RefreshBoneTransforms() {
    if (!SkinnedAsset) return;
    const auto& ref = SkinnedAsset->GetRefSkeleton();
    const int32 n = ref.GetNum();
    if (BoneSpaceTransforms.Num() != n) BoneSpaceTransforms = ref.GetRefBonePose();
    ComponentSpaceTransforms.SetNum(n);
    for (int32 i = 0; i < n; ++i) {
        int32 parent = ref.GetParentIndex(i);
        if (parent >= 0 && parent < i) {
            ComponentSpaceTransforms[i] = BoneSpaceTransforms[i] * ComponentSpaceTransforms[parent];
        } else {
            ComponentSpaceTransforms[i] = BoneSpaceTransforms[i];
        }
    }
    bRefreshTransformDirty = false;
    bRenderDynamicDataDirty = true;
}

void UPoseableMeshComponent::SetBoneTransformByName(FName BoneName, const FTransform& InTransform, EBoneSpaces::Type BoneSpace) {
    if (!SkinnedAsset) return;
    int32 idx = GetBoneIndex(BoneName);
    if (idx == INDEX_NONE || !BoneSpaceTransforms.IsValidIndex(idx)) return;
    FTransform comp_xf = (BoneSpace == EBoneSpaces::WorldSpace)
        ? InTransform.GetRelativeTransform(GetComponentTransform())
        : InTransform;
    int32 parent = SkinnedAsset->GetRefSkeleton().GetParentIndex(idx);
    if (parent >= 0 && ComponentSpaceTransforms.IsValidIndex(parent)) {
        if (bRefreshTransformDirty) RefreshBoneTransforms();
        BoneSpaceTransforms[idx] = comp_xf.GetRelativeTransform(ComponentSpaceTransforms[parent]);
    } else {
        BoneSpaceTransforms[idx] = comp_xf;
    }
    bRefreshTransformDirty = true;
    bRenderDynamicDataDirty = true;
}

FTransform UPoseableMeshComponent::GetBoneTransformByName(FName BoneName, EBoneSpaces::Type BoneSpace) const {
    if (!SkinnedAsset) return FTransform::Identity;
    int32 idx = GetBoneIndex(BoneName);
    if (idx == INDEX_NONE || !ComponentSpaceTransforms.IsValidIndex(idx)) return FTransform::Identity;
    if (BoneSpace == EBoneSpaces::WorldSpace) {
        return ComponentSpaceTransforms[idx] * GetComponentTransform();
    }
    return ComponentSpaceTransforms[idx];
}

// ============================================================================
// UProceduralMeshComponent
// ============================================================================
void UProceduralMeshComponent::CreateMeshSection(int32 SectionIndex,
                                                 const TArray<FVector>& Vertices,
                                                 const TArray<int32>& Triangles,
                                                 const TArray<FVector>& Normals,
                                                 const TArray<FVector2D>& UV0,
                                                 const TArray<FColor>& VertexColors,
                                                 const TArray<FProcMeshTangent>& Tangents,
                                                 bool bCreateCollision) {
    if (SectionIndex < 0) return;
    if (ProcMeshSections.Num() <= SectionIndex) {
        ProcMeshSections.SetNum(SectionIndex + 1);
    }
    FProcMeshSection& Sec = ProcMeshSections[SectionIndex];
    Sec.CollisionPositions.Empty();
    Sec.CompressedGpuBlob.clear();
    Sec.CompressedVertexCount = 0;
    Sec.CompressedIndexCount = 0;
    Sec.ProcVertexBuffer.Reset(Vertices.Num());
    Sec.SectionLocalBox = FBox();

    for (int32 i = 0; i < Vertices.Num(); ++i) {
        FProcMeshVertex V;
        V.Position = Vertices[i];
        V.Normal = Normals.IsValidIndex(i) ? Normals[i] : FVector::UpVector;
        V.UV0 = UV0.IsValidIndex(i) ? UV0[i] : FVector2D::ZeroVector;
        V.Color = VertexColors.IsValidIndex(i) ? VertexColors[i] : FColor::White;
        V.Tangent = Tangents.IsValidIndex(i) ? Tangents[i] : FProcMeshTangent();
        Sec.ProcVertexBuffer.Add(V);
        Sec.SectionLocalBox += V.Position;
    }

    Sec.ProcIndexBuffer.Reset(Triangles.Num());
    for (int32 idx : Triangles) {
        Sec.ProcIndexBuffer.Add(static_cast<uint32>(idx));
    }
    Sec.bEnableCollision = bCreateCollision;
    Sec.bSectionVisible = true;
    GeometryRevision++;
    UpdateBounds();
    MarkRenderStateDirty();

    if (bCreateCollision) {
        SyncCollisionBody();
    }
}

void UProceduralMeshComponent::UpdateBounds() {
    FBox local;
    for (const auto& s : ProcMeshSections) {
        if (s.bSectionVisible && s.SectionLocalBox.IsValid) local += s.SectionLocalBox;
    }
    if (!local.IsValid) {
        USceneComponent::UpdateBounds();
        return;
    }
    FTransform xf = GetComponentTransform();
    FBox worldBox;
    const double xs[2] = {local.Min.X, local.Max.X};
    const double ys[2] = {local.Min.Y, local.Max.Y};
    const double zs[2] = {local.Min.Z, local.Max.Z};
    for (int ix = 0; ix < 2; ++ix)
        for (int iy = 0; iy < 2; ++iy)
            for (int iz = 0; iz < 2; ++iz)
                worldBox += xf.TransformPosition(FVector(xs[ix], ys[iy], zs[iz]));
    Bounds = FBoxSphereBounds(worldBox);
    bBoundsValid = worldBox.IsValid != 0;
}

void UProceduralMeshComponent::UpdateMeshSection(int32 SectionIndex,
                                                 const TArray<FVector>& Vertices,
                                                 const TArray<FVector>& Normals,
                                                 const TArray<FVector2D>& UV0,
                                                 const TArray<FColor>& VertexColors,
                                                 const TArray<FProcMeshTangent>& Tangents) {
    FProcMeshSection* Sec = GetProcMeshSection(SectionIndex);
    if (!Sec) return;
    Sec->bAllowCpuVertexRelease = false;
    if (Sec->ProcVertexBuffer.IsEmpty() && !Vertices.IsEmpty()) {
        Sec->ProcVertexBuffer.SetNum(Vertices.Num());
    }
    int32 n = FMath::Min(Sec->ProcVertexBuffer.Num(), Vertices.Num());
    Sec->SectionLocalBox = FBox();
    for (int32 i = 0; i < n; ++i) {
        auto& V = Sec->ProcVertexBuffer[i];
        V.Position = Vertices[i];
        if (Normals.IsValidIndex(i)) V.Normal = Normals[i];
        if (UV0.IsValidIndex(i)) V.UV0 = UV0[i];
        if (VertexColors.IsValidIndex(i)) V.Color = VertexColors[i];
        if (Tangents.IsValidIndex(i)) V.Tangent = Tangents[i];
        Sec->SectionLocalBox += V.Position;
    }
    GeometryRevision++;
    UpdateBounds();
    MarkRenderStateDirty();
    if (Sec->bEnableCollision) SyncCollisionBody();
}

void UProceduralMeshComponent::ClearMeshSection(int32 SectionIndex) {
    if (FProcMeshSection* Sec = GetProcMeshSection(SectionIndex)) {
        Sec->ProcVertexBuffer.Empty();
        Sec->ProcIndexBuffer.Empty();
        Sec->CollisionPositions.Empty();
        Sec->CompressedGpuBlob.clear();
        Sec->CompressedVertexCount = 0;
        Sec->CompressedIndexCount = 0;
        Sec->bEnableCollision = false;
        GeometryRevision++;
        MarkRenderStateDirty();
    }
}

void UProceduralMeshComponent::ClearAllMeshSections() {
    ProcMeshSections.Empty();
    GeometryRevision++;
    MarkRenderStateDirty();
    SyncCollisionBody();
}

void UProceduralMeshComponent::SyncCollisionBody() {
    UWorld* W = GetWorld();
    if (!W) return;
    if (!IsCollisionEnabled()) {
        if (CollisionBodyId.IsValid()) W->Collision.UpdateBodyState(CollisionBodyId, false, CollisionBlockMask);
        return;
    }

    FString mesh_id_str;
    GetMeshId(mesh_id_str); // Honor UParkSurfaceComponent::GetMeshId override!

    FBox local;
    bool has_collidable_section = false;
    for (int32 s = 0; s < ProcMeshSections.Num(); ++s) {
        const auto& sec = ProcMeshSections[s];
        if (!sec.bEnableCollision || sec.ProcIndexBuffer.Num() < 3) continue;
        has_collidable_section = true;
        if (sec.SectionLocalBox.IsValid) local += sec.SectionLocalBox;
    }

    if (!has_collidable_section) {
        if (CollisionBodyId.IsValid()) W->Collision.RemoveBody(CollisionBodyId);
        CollisionBodyId = ooo::Uuid7::Nil();
        return;
    }
    if (!local.IsValid) {
        local = FBox(FVector(-1.0, -1.0, -1.0), FVector(1.0, 1.0, 1.0));
    }

    UProceduralMeshComponent* pmc = this;
    CollisionBodyId = W->Collision.AddOrUpdateLazyBody(
        CollisionBodyId, local,
        [pmc]() -> std::shared_ptr<ooo::BVHMesh> {
            std::vector<ooo::BVHTriangle> tris;
            for (int32 s = 0; s < pmc->ProcMeshSections.Num(); ++s) {
                const auto& sec = pmc->ProcMeshSections[s];
                const bool use_compact = !sec.CollisionPositions.IsEmpty();
                if (!sec.bEnableCollision || sec.ProcIndexBuffer.Num() < 3 ||
                    (!use_compact && sec.ProcVertexBuffer.IsEmpty())) continue;
                for (int32 i = 0; i + 2 < sec.ProcIndexBuffer.Num(); i += 3) {
                    uint32 i0 = sec.ProcIndexBuffer[i];
                    uint32 i1 = sec.ProcIndexBuffer[i + 1];
                    uint32 i2 = sec.ProcIndexBuffer[i + 2];
                    ooo::BVHTriangle t{};
                    if (use_compact) {
                        if (!sec.CollisionPositions.IsValidIndex(static_cast<int32>(i0)) ||
                            !sec.CollisionPositions.IsValidIndex(static_cast<int32>(i1)) ||
                            !sec.CollisionPositions.IsValidIndex(static_cast<int32>(i2))) continue;
                        const auto& p0 = sec.CollisionPositions[static_cast<int32>(i0)];
                        const auto& p1 = sec.CollisionPositions[static_cast<int32>(i1)];
                        const auto& p2 = sec.CollisionPositions[static_cast<int32>(i2)];
                        t.v0[0] = p0.X; t.v0[1] = p0.Y; t.v0[2] = p0.Z;
                        t.v1[0] = p1.X; t.v1[1] = p1.Y; t.v1[2] = p1.Z;
                        t.v2[0] = p2.X; t.v2[1] = p2.Y; t.v2[2] = p2.Z;
                    } else {
                        if (!sec.ProcVertexBuffer.IsValidIndex(static_cast<int32>(i0)) ||
                            !sec.ProcVertexBuffer.IsValidIndex(static_cast<int32>(i1)) ||
                            !sec.ProcVertexBuffer.IsValidIndex(static_cast<int32>(i2))) continue;
                        const auto& p0 = sec.ProcVertexBuffer[static_cast<int32>(i0)].Position;
                        const auto& p1 = sec.ProcVertexBuffer[static_cast<int32>(i1)].Position;
                        const auto& p2 = sec.ProcVertexBuffer[static_cast<int32>(i2)].Position;
                        t.v0[0] = static_cast<float>(p0.X); t.v0[1] = static_cast<float>(p0.Y); t.v0[2] = static_cast<float>(p0.Z);
                        t.v1[0] = static_cast<float>(p1.X); t.v1[1] = static_cast<float>(p1.Y); t.v1[2] = static_cast<float>(p1.Z);
                        t.v2[0] = static_cast<float>(p2.X); t.v2[1] = static_cast<float>(p2.Y); t.v2[2] = static_cast<float>(p2.Z);
                    }
                    t.section_index = static_cast<uint32_t>(s);
                    tris.push_back(t);
                }
            }
            if (tris.empty()) return nullptr;
            auto bvh = std::make_shared<ooo::BVHMesh>();
            bvh->Build(std::move(tris));
            // Once BVH is built, release compact collision positions & indices for GPU-uploaded sections
            for (int32 s = 0; s < pmc->ProcMeshSections.Num(); ++s) {
                auto& sec = pmc->ProcMeshSections[s];
                if (sec.bEnableCollision && sec.bAllowCpuVertexRelease && sec.ProcVertexBuffer.IsEmpty()) {
                    if (!sec.CollisionPositions.IsEmpty()) {
                        sec.CollisionPositions.Empty();
                        sec.CollisionPositions.Shrink();
                    }
                    if (!sec.ProcIndexBuffer.IsEmpty()) {
                        sec.CachedIndexCount = static_cast<uint32>(sec.ProcIndexBuffer.Num());
                        sec.ProcIndexBuffer.Empty();
                        sec.ProcIndexBuffer.Shrink();
                    }
                }
            }
            return bvh;
        },
        GetComponentTransform(),
        true, CollisionBlockMask, this, GetOwner());
}

// ============================================================================
// UWorld
// ============================================================================
UWorld::UWorld() = default;
UWorld::~UWorld() {
    std::vector<UObject*> all_objs;
    ooo::ObjectRegistry::Get().GetAllObjects(all_objs);
    for (UObject* obj : all_objs) {
        if (!obj || obj == this) continue;
        if (obj->OuterPrivate == this) obj->OuterPrivate = nullptr;
        if (auto* p = Cast<UPrimitiveComponent>(obj)) {
            if (p->CollisionBodyId.IsValid() && Collision.FindBody(p->CollisionBodyId) != nullptr) {
                p->CollisionBodyId = ooo::Uuid7::Nil();
            }
        }
        if (auto* a = Cast<AActor>(obj)) {
            if (a->WorldPrivate == this) a->WorldPrivate = nullptr;
        }
    }
}

ooo::VioArticulatedWorld& UWorld::GetArticulatedPhysics() {
    if (!ArticulatedPhysics) {
        ArticulatedPhysics = std::make_unique<ooo::VioArticulatedWorld>();
    }
    return *ArticulatedPhysics;
}

FVioAIPerceptionSystem& UWorld::GetAIPerception() {
    if (!AIPerception) {
        AIPerception = std::make_unique<FVioAIPerceptionSystem>();
    }
    return *AIPerception;
}

UVioCameraModifierStack& UWorld::GetCameraModifiers() {
    if (!CameraModifiers) {
        CameraModifiers = std::make_unique<UVioCameraModifierStack>();
    }
    return *CameraModifiers;
}

FVioDataLayerManager& UWorld::GetDataLayerManager() {
    if (!DataLayerManager) {
        DataLayerManager = std::make_unique<FVioDataLayerManager>();
    }
    return *DataLayerManager;
}

ooo::FVioIrradianceProbeGrid& UWorld::GetIrradianceGrid() {
    if (!IrradianceGrid) {
        IrradianceGrid = std::make_unique<ooo::FVioIrradianceProbeGrid>();
    }
    return *IrradianceGrid;
}

ooo::FVioGlobalSDF& UWorld::GetGlobalSDF() {
    if (!GlobalSDF) {
        GlobalSDF = std::make_unique<ooo::FVioGlobalSDF>();
    }
    return *GlobalSDF;
}

void UWorld::RegisterSequencePlayer(UVioSequencePlayer* Player) {
    if (Player && !ActiveSequencePlayers.Contains(Player)) {
        ActiveSequencePlayers.Add(Player);
    }
}

void UWorld::UnregisterSequencePlayer(UVioSequencePlayer* Player) {
    int32 idx = ActiveSequencePlayers.Find(Player);
    if (idx != INDEX_NONE) ActiveSequencePlayers.RemoveAt(idx);
}

AActor* UWorld::SpawnActorByClass(UClass* Class) {
    if (!Class) return nullptr;
    AActor* Actor = NewObject<AActor>(this, Class);
    if (Actor) RegisterActor(Actor);
    return Actor;
}

void UWorld::FinalizePawnAutoPossess(AActor* Actor) {
    APawn* Pawn = Cast<APawn>(Actor);
    if (!Pawn || Pawn->GetController() != nullptr) return;
    if (Pawn->AutoPossessAI != EAutoPossessAI::Spawned &&
        Pawn->AutoPossessAI != EAutoPossessAI::PlacedInWorldOrSpawned) {
        return;
    }
    UClass* CtrlClass = Pawn->AIControllerClass.Get();
    if (!CtrlClass) {
        CtrlClass = AAIController::StaticClass();
    }
    AController* Ctrl = Cast<AController>(SpawnActorByClass(CtrlClass));
    if (!Ctrl) return;
    Ctrl->SetActorLocation(Pawn->GetActorLocation());
    Ctrl->PreRegisterAllComponents();
    Ctrl->PostInitializeComponents();
    Ctrl->Possess(Pawn);
    Ctrl->BeginPlay();
}

void UWorld::RegisterActor(AActor* Actor) {
    if (!Actor) return;
    Actor->WorldPrivate = this;
    if (!Actors.Contains(Actor)) Actors.Add(Actor);

    std::function<void(USceneComponent*)> registerTree = [&](USceneComponent* sc) {
        if (!sc) return;
        sc->OwnerPrivate = Actor;
        if (!Actor->OwnedComponents.Contains(sc)) Actor->OwnedComponents.Add(sc);
        if (!sc->bRegistered) sc->RegisterComponent();
        else RegisterSceneComponent(sc);
        for (USceneComponent* child : sc->AttachChildren) {
            registerTree(child);
        }
    };
    if (Actor->RootComponent) {
        registerTree(Actor->RootComponent);
    }
    TArray<UActorComponent*> owned_snap = Actor->OwnedComponents;
    for (UActorComponent* comp : owned_snap) {
        if (!comp) continue;
        comp->OwnerPrivate = Actor;
        if (!comp->bRegistered) comp->RegisterComponent();
    }
}

void UWorld::RegisterPrimitive(UPrimitiveComponent* Prim) {
    if (Prim && !PrimitiveComponents.Contains(Prim)) PrimitiveComponents.Add(Prim);
}

void UWorld::UnregisterPrimitive(UPrimitiveComponent* Prim) {
    if (!Prim) return;
    if (Prim->CollisionBodyId.IsValid()) {
        Collision.RemoveBody(Prim->CollisionBodyId);
        Prim->CollisionBodyId = ooo::Uuid7::Nil();
    }
    int32 idx = PrimitiveComponents.Find(Prim);
    if (idx != INDEX_NONE) PrimitiveComponents.RemoveAt(idx);
}

void UWorld::RegisterSceneComponent(USceneComponent* Comp) {
    if (Comp && !SceneComponents.Contains(Comp)) SceneComponents.Add(Comp);
}

bool UWorld::LineTraceSingleByChannel(FHitResult& OutHit, const FVector& Start, const FVector& End,
                                      ECollisionChannel TraceChannel, const FCollisionQueryParams& Params) const {
    const_cast<UWorld*>(this)->RaycastCountThisFrame++;
    OutHit = FHitResult{};
    OutHit.TraceStart = Start;
    OutHit.TraceEnd = End;
    ooo::BVHRayHit h;
    uint32 bit = (1u << static_cast<uint32>(TraceChannel));
    if (!Collision.LineTraceSingle(Start, End, bit, Params.IgnoredComponents, Params.IgnoredActors, h)) {
        return false;
    }
    OutHit.bBlockingHit = true;
    OutHit.Distance = static_cast<float>(h.distance);
    OutHit.Time = static_cast<float>(h.time);
    OutHit.Location = h.impact_point;
    OutHit.ImpactPoint = h.impact_point;
    OutHit.Normal = h.impact_normal;
    OutHit.ImpactNormal = h.impact_normal;
    OutHit.Component = static_cast<UPrimitiveComponent*>(h.user_component);
    OutHit.PhysMaterial = OutHit.Component ? OutHit.Component->PhysMaterial : nullptr;
    OutHit.HitActor = static_cast<AActor*>(h.user_actor);
    OutHit.FaceIndex = static_cast<int32>(h.triangle_index);
    return true;
}

bool UWorld::LineTraceTestByChannel(const FVector& Start, const FVector& End,
                                    ECollisionChannel TraceChannel, const FCollisionQueryParams& Params) const {
    const_cast<UWorld*>(this)->RaycastCountThisFrame++;
    uint32 bit = (1u << static_cast<uint32>(TraceChannel));
    return Collision.LineTraceTest(Start, End, bit, Params.IgnoredComponents, Params.IgnoredActors);
}

bool UWorld::OverlapBlockingTestByChannel(const FVector& Pos, const FQuat& Rot,
                                          ECollisionChannel TraceChannel, const FCollisionShape& Shape,
                                          const FCollisionQueryParams& Params) const {
    const_cast<UWorld*>(this)->OverlapCountThisFrame++;
    uint32 bit = (1u << static_cast<uint32>(TraceChannel));
    return Collision.OverlapBlockingTest(Pos, Rot, Shape.Desc, bit, Params.IgnoredComponents, Params.IgnoredActors);
}

bool UWorld::OverlapMultiByChannel(TArray<FOverlapResult>& OutOverlaps, const FVector& Pos, const FQuat& Rot,
                                   ECollisionChannel TraceChannel, const FCollisionShape& Shape,
                                   const FCollisionQueryParams& Params) const {
    const_cast<UWorld*>(this)->OverlapCountThisFrame++;
    OutOverlaps.Empty();
    uint32 bit = (1u << static_cast<uint32>(TraceChannel));
    std::vector<ooo::BVHOverlap> hits;
    if (!Collision.OverlapMulti(Pos, Rot, Shape.Desc, bit, Params.IgnoredComponents, Params.IgnoredActors, hits)) {
        return false;
    }
    for (const auto& h : hits) {
        FOverlapResult r;
        r.Component = static_cast<UPrimitiveComponent*>(h.user_component);
        r.OverlapObjectHandle = static_cast<AActor*>(h.user_actor);
        r.bBlockingHit = true;
        OutOverlaps.Add(r);
    }
    return !OutOverlaps.IsEmpty();
}

bool UWorld::SweepSingleByChannel(FHitResult& OutHit, const FVector& Start, const FVector& End,
                                  const FQuat& Rot, ECollisionChannel TraceChannel,
                                  const FCollisionShape& CollisionShape,
                                  const FCollisionQueryParams& Params) const {
    OutHit = FHitResult{};
    OutHit.TraceStart = Start;
    OutHit.TraceEnd = End;
    uint32 bit = (1u << static_cast<uint32>(TraceChannel));
    FVector delta = End - Start;
    double totalLen = delta.Size();

    // Check initial penetration at t=0
    std::vector<ooo::BVHOverlap> hits;
    if (Collision.OverlapMulti(Start, Rot, CollisionShape.Desc, bit, Params.IgnoredComponents, Params.IgnoredActors, hits) && !hits.empty()) {
        OutHit.bBlockingHit = true;
        OutHit.bStartPenetrating = true;
        OutHit.Time = 0.f;
        OutHit.Distance = 0.f;
        OutHit.Location = Start;
        OutHit.ImpactPoint = Start;
        OutHit.Normal = totalLen > 1e-6 ? (-delta / totalLen) : FVector::UpVector;
        OutHit.ImpactNormal = OutHit.Normal;
        OutHit.Component = static_cast<UPrimitiveComponent*>(hits[0].user_component);
        OutHit.HitActor = static_cast<AActor*>(hits[0].user_actor);
        return true;
    }

    if (totalLen <= 1e-6) return false;

    // Conservative step + binary refinement TOI sweep against BVH geometry
    double radius = std::max(4.0, CollisionShape.Desc.extent.X * 0.5);
    int steps = FMath::Clamp(static_cast<int>(std::ceil(totalLen / radius)), 4, 64);
    double prevT = 0.0;
    bool found = false;
    double hitT = 1.0;
    ooo::BVHOverlap hitInfo{};
    for (int s = 1; s <= steps; ++s) {
        double t = static_cast<double>(s) / static_cast<double>(steps);
        FVector p = Start + delta * t;
        hits.clear();
        if (Collision.OverlapMulti(p, Rot, CollisionShape.Desc, bit, Params.IgnoredComponents, Params.IgnoredActors, hits) && !hits.empty()) {
            double lo = prevT, hi = t;
            hitInfo = hits[0];
            for (int iter = 0; iter < 8; ++iter) {
                double mid = 0.5 * (lo + hi);
                hits.clear();
                if (Collision.OverlapMulti(Start + delta * mid, Rot, CollisionShape.Desc, bit, Params.IgnoredComponents, Params.IgnoredActors, hits) && !hits.empty()) {
                    hi = mid;
                    hitInfo = hits[0];
                } else {
                    lo = mid;
                }
            }
            hitT = hi;
            found = true;
            break;
        }
        prevT = t;
    }
    if (!found) return false;

    OutHit.bBlockingHit = true;
    OutHit.Time = static_cast<float>(hitT);
    OutHit.Distance = static_cast<float>(hitT * totalLen);
    OutHit.Location = Start + delta * hitT;
    OutHit.ImpactPoint = OutHit.Location;
    // Estimate surface normal via fine raycast along sweep direction
    ooo::BVHRayHit rh;
    if (Collision.LineTraceSingle(Start, End + (delta / totalLen) * (CollisionShape.Desc.extent.X + 2.0), bit,
                                  Params.IgnoredComponents, Params.IgnoredActors, rh) && rh.hit) {
        OutHit.ImpactNormal = rh.impact_normal;
        OutHit.Normal = rh.impact_normal;
    } else {
        OutHit.ImpactNormal = -delta / totalLen;
        OutHit.Normal = OutHit.ImpactNormal;
    }
    OutHit.Component = static_cast<UPrimitiveComponent*>(hitInfo.user_component);
    OutHit.HitActor = static_cast<AActor*>(hitInfo.user_actor);
    return true;
}

bool UWorld::SweepMultiByChannel(TArray<FHitResult>& OutHits, const FVector& Start, const FVector& End,
                                 const FQuat& Rot, ECollisionChannel TraceChannel,
                                 const FCollisionShape& CollisionShape,
                                 const FCollisionQueryParams& Params) const {
    OutHits.Empty();
    FHitResult single;
    if (SweepSingleByChannel(single, Start, End, Rot, TraceChannel, CollisionShape, Params)) {
        OutHits.Add(single);
        return true;
    }
    return false;
}

void UWorld::Tick(float DeltaSeconds) {
    OOO_TRACE_SCOPE("UWorld::Tick", "sim");
    const double t_tick_start = FPlatformTime::Seconds();
    this->DeltaSeconds = DeltaSeconds;
    TimeSeconds += static_cast<double>(DeltaSeconds);
    ++TickCount;
    RaycastCountThisFrame = 0;
    OverlapCountThisFrame = 0;
    const double t_timers0 = FPlatformTime::Seconds();
    TimerManager.Tick(DeltaSeconds);
    SubsystemCollection.ForEachSubsystem([DeltaSeconds](USubsystem* sub) {
        if (auto* tws = Cast<UTickableWorldSubsystem>(sub)) {
            if (tws->IsTickable()) {
                tws->Tick(DeltaSeconds);
            }
        }
    });
    const double t_phys0 = FPlatformTime::Seconds();
    ooo::RecordCpuHotspot("Subsystem", ObjectId, "TimersAndSubsystems", (t_phys0 - t_timers0) * 1000.0);
    if (FixedPhysicsStepHz > 1.0f) {
        const double fixed_dt = 1.0 / static_cast<double>(FixedPhysicsStepHz);
        PhysicsAccumulatorSeconds = std::min(PhysicsAccumulatorSeconds + static_cast<double>(DeltaSeconds), fixed_dt * 8.0);
        while (PhysicsAccumulatorSeconds >= fixed_dt) {
            if (PhysicsSim.BodyCount() > 0) PhysicsSim.Step(fixed_dt, &Collision, 1);
            if (ArticulatedPhysics && ArticulatedPhysics->BodyCount() > 0) {
                ArticulatedPhysics->Step(fixed_dt, &Collision, 1, 6);
            }
            PhysicsAccumulatorSeconds -= fixed_dt;
        }
    } else {
        if (PhysicsSim.BodyCount() > 0) {
            PhysicsSim.Step(static_cast<double>(DeltaSeconds), &Collision, 2);
        }
        if (ArticulatedPhysics && ArticulatedPhysics->BodyCount() > 0) {
            ArticulatedPhysics->Step(static_cast<double>(DeltaSeconds), &Collision, 2, 6);
        }
    }
    for (UVioSequencePlayer* sp : ActiveSequencePlayers) {
        if (sp && sp->IsPlaying()) {
            sp->Tick(DeltaSeconds);
        }
    }
    if (WorldStreamer) {
        FVector viewer_pos = FVector::ZeroVector;
        if (FirstPlayerController && FirstPlayerController->GetViewTarget()) {
            viewer_pos = FirstPlayerController->GetViewTarget()->GetActorLocation();
        }
        WorldStreamer->UpdateStreaming(viewer_pos);
        if (DataLayerManager) {
            DataLayerManager->UpdateHLOD(viewer_pos);
        }
    }
    if (AIPerception) {
        AIPerception->Tick(this, DeltaSeconds);
    }
    if (CameraModifiers) {
        CameraModifiers->Tick(DeltaSeconds);
    }
    // Keep 3D audio listener synchronized with active view target / player pawn
    if (FirstPlayerController) {
        AActor* listener_actor = FirstPlayerController->GetViewTarget();
        if (!listener_actor) listener_actor = FirstPlayerController->GetPawn();
        if (IsValid(listener_actor)) {
            const FVector lpos = listener_actor->GetActorLocation();
            const FRotator lrot = listener_actor->GetActorRotation();
            const double yr = lrot.Yaw * (PI / 180.0);
            const FVector lright(-std::sin(yr), std::cos(yr), 0.0);
            ooo::AudioEngine::Get().SetListenerTransform(lpos, lright);
        }
    }
    const double t_anim0 = FPlatformTime::Seconds();
    ooo::RecordCpuHotspot("Subsystem", ObjectId, "PhysicsAndWorldSystems", (t_anim0 - t_phys0) * 1000.0);
    UVioWaterBodyComponent* primary_water = nullptr;
    for (UPrimitiveComponent* pc : PrimitiveComponents) {
        if (!pc) continue;
        if (pc->GetOwner() && pc->GetOwner()->IsActorBeingDestroyed()) continue;
        if (pc->PrimitiveKind == EPrimitiveKind::SkinnedMesh) {
            if (auto* skc = Cast<USkeletalMeshComponent>(pc)) {
                const bool always_full = skc->bSimulatePhysics || skc->bActiveMontagePlaying ||
                    (FirstPlayerController && skc->GetOwner() == FirstPlayerController->GetPawn());
                if (always_full) {
                    skc->TickAnimation(DeltaSeconds);
                } else {
                    float eff_dt = DeltaSeconds;
                    if (ooo::ShouldTickSkinnedAnimThisFrame(skc->ObjectId, DeltaSeconds, eff_dt)) {
                        skc->TickAnimation(eff_dt);
                    }
                }
            }
        } else if (pc->PrimitiveKind == EPrimitiveKind::ParticleSystem) {
            auto* vpc = static_cast<UVioParticleComponent*>(pc);
            if (vpc->IsActive() && !vpc->Asset) {
                // Ensure active Niagara/VFX components spawned without a CDO asset emit a visible glowing burst
                auto* sys = NewObject<UVioParticleSystem>(vpc, TEXT("DefaultGlowingVfx"));
                auto* em = NewObject<UVioParticleEmitter>(sys, TEXT("GlowEmitter"));
                em->SpawnRate = 65.0f;
                em->MinLifetime = 0.35f;
                em->MaxLifetime = 0.55f;
                em->StartSize = 18.0f;
                em->EndSize = 4.0f;
                em->StartColor = FLinearColor(0.35f, 0.78f, 1.0f, 0.95f);
                em->EndColor = FLinearColor(0.65f, 0.25f, 1.0f, 0.0f);
                em->InitialVelocityMin = FVector(-35.0, -35.0, -35.0);
                em->InitialVelocityMax = FVector(35.0, 35.0, 35.0);
                em->Gravity = FVector::ZeroVector;
                sys->AddEmitter(em);
                vpc->SetAsset(sys);
            }
            vpc->TickParticles(DeltaSeconds);
        } else if (pc->PrimitiveKind == EPrimitiveKind::ProceduralMesh) {
            if (auto* cloth = Cast<UVioClothComponent>(pc)) {
                (void)cloth; // Issue #136: Stepped once below via single-owner world clock (batched GPU or CPU)
            } else if (auto* dest = Cast<UVioDestructibleComponent>(pc)) {
                dest->TickDestructible(DeltaSeconds, this);
            } else if (auto* water = Cast<UVioWaterBodyComponent>(pc)) {
                water->TickWater(DeltaSeconds);
                if (!primary_water) primary_water = water;
            }
        }
    }

    // Issue #136: Single-owner, single-clock cloth & groom simulation (deterministic_world_tick offscreen policy).
    // Independent of camera frustum visibility and render count; batches all objects into one async GPU command buffer when enabled.
    if (DeltaSeconds > 0.0f) {
        bool gpu_cloth_hair_enabled = true;
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Physics.GpuClothHair"))) {
            gpu_cloth_hair_enabled = (cv->GetInt() != 0);
        }
        ooo::IRHIDevice* gpu_dev = (gpu_cloth_hair_enabled && GpuSimDevice && GpuSimDevice->SupportsGpuClothAndHair())
            ? GpuSimDevice : nullptr;

        std::vector<UVioClothComponent*> world_cloths;
        std::vector<UVioGroomComponent*> world_grooms;
        for (UPrimitiveComponent* pc : PrimitiveComponents) {
            if (!pc) continue;
            if (pc->PrimitiveKind == EPrimitiveKind::ProceduralMesh) {
                if (auto* cloth = Cast<UVioClothComponent>(pc)) {
                    if (cloth->bSimulateInWorldTick && cloth->Sim.ParticleCount() > 0) {
                        world_cloths.push_back(cloth);
                    }
                }
            } else if (pc->PrimitiveKind == EPrimitiveKind::Groom) {
                if (auto* gc = Cast<UVioGroomComponent>(pc)) {
                    if (gc->bSimulateInWorldTick && !gc->SimStrands.empty()) {
                        world_grooms.push_back(gc);
                    }
                }
            }
        }

        if (gpu_dev && (!world_cloths.empty() || !world_grooms.empty())) {
            const float sim_dt = std::min(DeltaSeconds, 0.05f);
            std::vector<std::vector<ooo::GpuClothParticle>> cloth_init_bufs;
            std::vector<std::vector<ooo::GpuClothConstraint>> cloth_cons_bufs;
            std::vector<ooo::IRHIDevice::GpuResidentClothStepItem> cloth_batch;
            std::vector<UVioClothComponent*> batched_cloths;
            cloth_init_bufs.reserve(world_cloths.size());
            cloth_cons_bufs.reserve(world_cloths.size());
            cloth_batch.reserve(world_cloths.size());
            batched_cloths.reserve(world_cloths.size());

            for (UVioClothComponent* cloth : world_cloths) {
                const size_t np = cloth->Sim.ParticleCount();
                if (np == 0) continue;
                const auto& pos_v = cloth->Sim.RawPositionsNoSync();
                const auto& prev_v = cloth->Sim.RawPrevPositionsNoSync();
                const auto& inv_m = cloth->Sim.InvMasses();
                cloth_init_bufs.emplace_back(np);
                auto& gpu_p = cloth_init_bufs.back();
                for (size_t pi = 0; pi < np; ++pi) {
                    gpu_p[pi].pos_invmass[0] = static_cast<float>(pos_v[pi].X);
                    gpu_p[pi].pos_invmass[1] = static_cast<float>(pos_v[pi].Y);
                    gpu_p[pi].pos_invmass[2] = static_cast<float>(pos_v[pi].Z);
                    gpu_p[pi].pos_invmass[3] = cloth->Sim.IsPinned(pi) ? 0.0f : static_cast<float>(inv_m[pi]);
                    gpu_p[pi].prev_pos_pad[0] = static_cast<float>(prev_v[pi].X);
                    gpu_p[pi].prev_pos_pad[1] = static_cast<float>(prev_v[pi].Y);
                    gpu_p[pi].prev_pos_pad[2] = static_cast<float>(prev_v[pi].Z);
                    gpu_p[pi].prev_pos_pad[3] = static_cast<float>(cloth->Sim.LinearDamping);
                }
                cloth_cons_bufs.emplace_back();
                auto& gpu_c = cloth_cons_bufs.back();
                cloth->Sim.ForEachConstraint([&](uint32_t i0, uint32_t i1, float rlen, float comp) {
                    gpu_c.push_back(ooo::GpuClothConstraint{i0, i1, rlen, comp});
                });
                ooo::GpuClothStepParams cp{};
                cp.gravity_dt[0] = static_cast<float>(cloth->Sim.Gravity.X);
                cp.gravity_dt[1] = static_cast<float>(cloth->Sim.Gravity.Y);
                cp.gravity_dt[2] = static_cast<float>(cloth->Sim.Gravity.Z);
                cp.gravity_dt[3] = sim_dt;
                const FVector wnd = cloth->Sim.GetWind();
                cp.wind_turb[0] = static_cast<float>(wnd.X);
                cp.wind_turb[1] = static_cast<float>(wnd.Y);
                cp.wind_turb[2] = static_cast<float>(wnd.Z);
                cp.wind_turb[3] = static_cast<float>(cloth->Sim.SimTime());
                if (!cloth->Sim.SphereColliders().empty()) {
                    const auto& sc_col = cloth->Sim.SphereColliders()[0];
                    cp.sphere_col[0] = static_cast<float>(sc_col.center.X);
                    cp.sphere_col[1] = static_cast<float>(sc_col.center.Y);
                    cp.sphere_col[2] = static_cast<float>(sc_col.center.Z);
                    cp.sphere_col[3] = static_cast<float>(sc_col.radius);
                }
                cp.counts[0] = static_cast<uint32_t>(np);
                cp.counts[1] = static_cast<uint32_t>(gpu_c.size());
                cp.counts[2] = static_cast<uint32_t>(std::clamp(cloth->Sim.ConstraintIterations, 1, 12));
                cp.counts[3] = 1u;

                ooo::IRHIDevice::GpuResidentClothStepItem item{};
                item.object_id = cloth->ObjectId;
                item.cpu_state_revision = cloth->CpuStateRevision;
                item.params = cp;
                item.constraints = gpu_c.empty() ? nullptr : gpu_c.data();
                item.constraint_count = static_cast<uint32_t>(gpu_c.size());
                item.initial_particles = gpu_p.data();
                item.particle_count = static_cast<uint32_t>(np);
                cloth_batch.push_back(item);
                batched_cloths.push_back(cloth);
            }

            std::vector<std::vector<ooo::GpuHairPoint>> groom_rest_bufs;
            std::vector<std::vector<ooo::GpuHairPoint>> groom_cur_bufs;
            std::vector<ooo::IRHIDevice::GpuResidentGroomStepItem> groom_batch;
            std::vector<UVioGroomComponent*> batched_grooms;
            std::vector<UVioGroomComponent*> cpu_fallback_grooms;
            groom_rest_bufs.reserve(world_grooms.size());
            groom_cur_bufs.reserve(world_grooms.size());
            groom_batch.reserve(world_grooms.size());
            batched_grooms.reserve(world_grooms.size());

            for (UVioGroomComponent* gc : world_grooms) {
                const size_t nstrands = gc->SimStrands.size();
                const size_t pps = nstrands > 0 ? gc->SimStrands[0].points.size() : 0u;
                bool uniform = (pps >= 2u && gc->GetRestPositions().size() == nstrands &&
                                gc->GetRestSegmentLengths().size() == nstrands);
                for (size_t si = 0; uniform && si < nstrands; ++si) {
                    if (gc->SimStrands[si].points.size() != pps ||
                        gc->GetRestPositions()[si].size() != pps) {
                        uniform = false;
                    }
                }
                if (!uniform) {
                    cpu_fallback_grooms.push_back(gc);
                    continue;
                }
                const size_t tot = nstrands * pps;
                groom_rest_bufs.emplace_back(tot);
                groom_cur_bufs.emplace_back(tot);
                auto& rest_pts = groom_rest_bufs.back();
                auto& cur_pts = groom_cur_bufs.back();
                for (size_t si = 0; si < nstrands; ++si) {
                    const auto& st = gc->SimStrands[si];
                    const auto& rp = gc->GetRestPositions()[si];
                    const auto& rl = gc->GetRestSegmentLengths()[si];
                    for (size_t j = 0; j < pps; ++j) {
                        const size_t idx = si * pps + j;
                        rest_pts[idx].pos_invmass[0] = rp[j].X;
                        rest_pts[idx].pos_invmass[1] = rp[j].Y;
                        rest_pts[idx].pos_invmass[2] = rp[j].Z;
                        rest_pts[idx].pos_invmass[3] = (j == 0u) ? 0.0f : 1.0f;
                        const float rlen = (j > 0u && (j - 1u) < rl.size()) ? rl[j - 1u] : 2.0f;
                        rest_pts[idx].prev_pos_restlen[3] = rlen;

                        cur_pts[idx].pos_invmass[0] = st.points[j].X;
                        cur_pts[idx].pos_invmass[1] = st.points[j].Y;
                        cur_pts[idx].pos_invmass[2] = st.points[j].Z;
                        cur_pts[idx].pos_invmass[3] = (j == 0u) ? 0.0f : 1.0f;
                        const FVector3f pp = (j < st.prev_points.size()) ? st.prev_points[j] : st.points[j];
                        cur_pts[idx].prev_pos_restlen[0] = pp.X;
                        cur_pts[idx].prev_pos_restlen[1] = pp.Y;
                        cur_pts[idx].prev_pos_restlen[2] = pp.Z;
                        cur_pts[idx].prev_pos_restlen[3] = rlen;
                    }
                }
                const FQuat inv_rot = gc->GetComponentQuat().Inverse();
                const FVector local_grav = inv_rot.RotateVector(gc->Gravity);
                const FVector local_wind = inv_rot.RotateVector(gc->WindVelocity);
                ooo::GpuHairStepParams hp{};
                hp.gravity_dt[0] = static_cast<float>(local_grav.X);
                hp.gravity_dt[1] = static_cast<float>(local_grav.Y);
                hp.gravity_dt[2] = static_cast<float>(local_grav.Z);
                hp.gravity_dt[3] = sim_dt;
                hp.wind_stiff[0] = static_cast<float>(local_wind.X);
                hp.wind_stiff[1] = static_cast<float>(local_wind.Y);
                hp.wind_stiff[2] = static_cast<float>(local_wind.Z);
                hp.wind_stiff[3] = gc->Stiffness;
                hp.counts[0] = static_cast<uint32_t>(nstrands);
                hp.counts[1] = static_cast<uint32_t>(pps);
                hp.counts[2] = static_cast<uint32_t>(std::clamp(gc->ConstraintIterations, 1, 12));
                hp.counts[3] = static_cast<uint32_t>(std::max(0.0f, gc->SimTimeRef() * 1000.0f));

                ooo::IRHIDevice::GpuResidentGroomStepItem item{};
                item.object_id = gc->ObjectId;
                item.cpu_state_revision = gc->CpuStateRevision;
                item.params = hp;
                item.rest_points = rest_pts.data();
                item.initial_points = cur_pts.data();
                item.total_points = static_cast<uint32_t>(tot);
                groom_batch.push_back(item);
                batched_grooms.push_back(gc);
            }

            const bool batch_ok = (!cloth_batch.empty() || !groom_batch.empty()) &&
                gpu_dev->StepClothAndGroomBatchResidentGpu(cloth_batch, groom_batch);

            if (batch_ok) {
                for (UVioClothComponent* cloth : batched_cloths) {
                    cloth->Sim.AdvanceSimTimeOnly(static_cast<double>(sim_dt));
                    ++cloth->SimStepRevision;
                    cloth->ExpandConservativeBoundsForGpuStep(sim_dt);
                    const ooo::Uuid7 cid = cloth->ObjectId;
                    const double last_dt = static_cast<double>(sim_dt);
                    cloth->bGpuStatePendingSync = true;
                    auto sync_fn = [this, cid, last_dt]() {
                        if (!GpuSimDevice) return;
                        auto* c = Cast<UVioClothComponent>(ooo::ObjectRegistry::Get().FindObjectById(cid));
                        if (!c) return;
                        c->bGpuStatePendingSync = false;
                        c->PendingGpuSyncFn = nullptr;
                        c->Sim.ClearOnBeforeCpuRead();
                        std::vector<ooo::GpuClothParticle> gpu_p;
                        if (GpuSimDevice->ReadbackResidentClothGpu(cid, gpu_p) && !gpu_p.empty()) {
                            const size_t np = gpu_p.size();
                            std::vector<FVector> new_pos(np), new_prev(np);
                            for (size_t pi = 0; pi < np; ++pi) {
                                new_pos[pi] = FVector(gpu_p[pi].pos_invmass[0], gpu_p[pi].pos_invmass[1], gpu_p[pi].pos_invmass[2]);
                                new_prev[pi] = FVector(gpu_p[pi].prev_pos_pad[0], gpu_p[pi].prev_pos_pad[1], gpu_p[pi].prev_pos_pad[2]);
                            }
                            c->Sim.ApplyExternalStatePreserveTime(new_pos, new_prev, last_dt);
                            c->RefreshConservativeBoundsFromCpu();
                        }
                    };
                    cloth->PendingGpuSyncFn = sync_fn;
                    cloth->Sim.SetOnBeforeCpuRead(sync_fn);
                }
                for (UVioGroomComponent* gc : batched_grooms) {
                    gc->SimTimeRef() += sim_dt;
                    ++gc->SimStepRevision;
                    const ooo::Uuid7 gid = gc->ObjectId;
                    const size_t nstrands = gc->SimStrands.size();
                    const size_t pps = gc->SimStrands[0].points.size();
                    gc->bGpuStatePendingSync = true;
                    gc->PendingGpuSyncFn = [this, gid, nstrands, pps]() {
                        if (!GpuSimDevice) return;
                        auto* g = Cast<UVioGroomComponent>(ooo::ObjectRegistry::Get().FindObjectById(gid));
                        if (!g) return;
                        g->bGpuStatePendingSync = false;
                        g->PendingGpuSyncFn = nullptr;
                        std::vector<ooo::GpuHairPoint> cur_pts;
                        if (GpuSimDevice->ReadbackResidentGroomGpu(gid, cur_pts) && cur_pts.size() >= nstrands * pps) {
                            for (size_t si = 0; si < nstrands && si < g->SimStrands.size(); ++si) {
                                auto& st = g->SimStrands[si];
                                if (st.points.size() != pps) st.points.resize(pps);
                                if (st.prev_points.size() != pps) st.prev_points.resize(pps);
                                for (size_t j = 0; j < pps; ++j) {
                                    const size_t idx = si * pps + j;
                                    st.points[j] = FVector3f(cur_pts[idx].pos_invmass[0], cur_pts[idx].pos_invmass[1], cur_pts[idx].pos_invmass[2]);
                                    st.prev_points[j] = FVector3f(cur_pts[idx].prev_pos_restlen[0], cur_pts[idx].prev_pos_restlen[1], cur_pts[idx].prev_pos_restlen[2]);
                                }
                            }
                        }
                    };
                }
            } else {
                for (UVioClothComponent* cloth : batched_cloths) {
                    cloth->TickCloth(DeltaSeconds, this);
                }
                for (UVioGroomComponent* gc : batched_grooms) {
                    gc->TickGroom(DeltaSeconds, gc->WindVelocity);
                }
            }
            for (UVioGroomComponent* gc : cpu_fallback_grooms) {
                gc->TickGroom(DeltaSeconds, gc->WindVelocity);
            }
        } else {
            for (UVioClothComponent* cloth : world_cloths) {
                cloth->TickCloth(DeltaSeconds, this);
            }
            for (UVioGroomComponent* gc : world_grooms) {
                gc->TickGroom(DeltaSeconds, gc->WindVelocity);
            }
        }
    }
    const double t_ui0 = FPlatformTime::Seconds();
    ooo::RecordCpuHotspot("Subsystem", ObjectId, "AnimationAndPrimitives", (t_ui0 - t_anim0) * 1000.0);
    ooo::TickUIWidgets(DeltaSeconds);
    const double t_bp0 = FPlatformTime::Seconds();
    ooo::TickWorldBlueprintRuntimes(this, DeltaSeconds);
    const double t_bp1 = FPlatformTime::Seconds();
    ooo::RecordCpuHotspot("Subsystem", ObjectId, "UI", (t_bp0 - t_ui0) * 1000.0);
    ooo::RecordCpuHotspot("Subsystem", ObjectId, "BlueprintRuntimes", (t_bp1 - t_bp0) * 1000.0);

    // Pump possessed-pawn player input (Enhanced Input first, then standard WASD/Jump/Mouse fallback)
    bool pawn_input_active = false;
    FVector pawn_pre_loc = FVector::ZeroVector;
    APawn* possessed_pawn = FirstPlayerController ? FirstPlayerController->GetPawn() : nullptr;
    if (FirstPlayerController && possessed_pawn && IsValid(possessed_pawn)) {
        pawn_pre_loc = possessed_pawn->GetActorLocation();
        bool handled_by_enhanced = false;
        if (ULocalPlayer* lp = FirstPlayerController->GetLocalPlayer()) {
            if (auto* eis = lp->GetSubsystem<UEnhancedInputLocalPlayerSubsystem>()) {
                if (!eis->ActiveContexts.IsEmpty()) {
                    if (auto* eic = possessed_pawn->FindComponentByClass<UEnhancedInputComponent>()) {
                        eis->ProcessPlayerInput(FirstPlayerController, eic, DeltaSeconds);
                        handled_by_enhanced = true;
                    }
                }
            }
        }
        if (!handled_by_enhanced) {
            float mdx = 0.0f, mdy = 0.0f;
            FirstPlayerController->GetInputMouseDelta(mdx, mdy);
            if (std::fabs(mdx) > 1e-4f || std::fabs(mdy) > 1e-4f) {
                FirstPlayerController->ControlRotation.Yaw += static_cast<double>(mdx) * 0.25;
                FirstPlayerController->ControlRotation.Pitch = std::clamp(
                    FirstPlayerController->ControlRotation.Pitch - static_cast<double>(mdy) * 0.20,
                    -70.0, 70.0);
                pawn_input_active = true;
            }
            const double yaw_rad = FirstPlayerController->ControlRotation.Yaw * (PI / 180.0);
            const FVector fwd(std::cos(yaw_rad), std::sin(yaw_rad), 0.0);
            const FVector right(-std::sin(yaw_rad), std::cos(yaw_rad), 0.0);
            FVector move_dir = FVector::ZeroVector;
            if (FirstPlayerController->IsInputKeyDown(EKeys::W)) move_dir += fwd;
            if (FirstPlayerController->IsInputKeyDown(EKeys::S)) move_dir -= fwd;
            if (FirstPlayerController->IsInputKeyDown(EKeys::D)) move_dir += right;
            if (FirstPlayerController->IsInputKeyDown(EKeys::A)) move_dir -= right;
            if (!move_dir.IsNearlyZero(1e-4)) {
                move_dir.Normalize();
                possessed_pawn->AddMovementInput(move_dir, 1.0f);
                const double target_yaw = std::atan2(move_dir.Y, move_dir.X) * (180.0 / PI);
                FRotator cur_rot = possessed_pawn->GetActorRotation();
                double dyaw = target_yaw - cur_rot.Yaw;
                while (dyaw > 180.0) dyaw -= 360.0;
                while (dyaw < -180.0) dyaw += 360.0;
                const double step = std::clamp(static_cast<double>(DeltaSeconds) * 12.0, 0.0, 1.0);
                cur_rot.Yaw += dyaw * step;
                possessed_pawn->SetActorRotation(cur_rot);
                pawn_input_active = true;
            }
            if (FirstPlayerController->WasInputKeyJustPressed(EKeys::SpaceBar)) {
                if (auto* ch = Cast<ACharacter>(possessed_pawn)) {
                    ch->Jump();
                    pawn_input_active = true;
                }
            }
        }
    }

    // Snapshot actors so actors spawned during Tick don't invalidate iteration
    TArray<AActor*> snap = Actors;
    const double t_actors0 = FPlatformTime::Seconds();
    const bool record_idle_actors = (snap.Num() <= 64);
    for (AActor* Actor : snap) {
        if (!IsValid(Actor)) continue;
        if (Actor->IsActorBeingDestroyed()) continue;
        // Pooled / deactivated actors (hidden with collision disabled via ReleaseToPool) must not tick movement/overlap components
        if (Actor->bHidden && !Actor->bActorEnableCollision) continue;
        const bool actor_ticks = Actor->PrimaryActorTick.bCanEverTick && Actor->PrimaryActorTick.bStartWithTickEnabled;
        if (!actor_ticks && !record_idle_actors && Actor->OwnedComponents.Num() == 1) {
            UActorComponent* c0 = Actor->OwnedComponents[0];
            if (c0 && !c0->PrimaryComponentTick.bCanEverTick && c0->GetClass() == UStaticMeshComponent::StaticClass()) {
                continue;
            }
        }
        const double t_a0 = FPlatformTime::Seconds();
        for (UActorComponent* Comp : Actor->OwnedComponents) {
            if (!Comp) continue;
            if (Actor->IsActorBeingDestroyed()) break;
            if (auto* veh = Cast<UVioVehicleMovementComponent>(Comp)) {
                veh->TickVehicle(this, DeltaSeconds);
            } else if (auto* asc = Cast<UVioAbilitySystemComponent>(Comp)) {
                asc->Tick(DeltaSeconds);
            } else if (auto* buoy = Cast<UVioBuoyancyComponent>(Comp)) {
                if (primary_water) buoy->TickBuoyancy(DeltaSeconds, primary_water, this);
            } else if (auto* phys_anim = Cast<UVioPhysicalAnimationComponent>(Comp)) {
                if (phys_anim->IsInitialized()) {
                    phys_anim->TickPhysicalAnimation(DeltaSeconds, GetArticulatedPhysics());
                }
            }
            if (Comp->IsActive()) {
                Comp->TickComponent(DeltaSeconds, LEVELTICK_All, &Comp->PrimaryComponentTick);
            }
            if (Actor->IsActorBeingDestroyed()) break;
        }
        if (!Actor->IsActorBeingDestroyed() && actor_ticks) {
            Actor->Tick(DeltaSeconds);
        }
        const double a_ms = (FPlatformTime::Seconds() - t_a0) * 1000.0;
        if (record_idle_actors || actor_ticks || a_ms >= 0.01) {
            ooo::RecordCpuHotspot("Actor", Actor->ObjectId, Actor->GetName().Std(), a_ms);
        }
    }
    ooo::RecordCpuHotspot("Subsystem", ObjectId, "ActorTicksTotal", (FPlatformTime::Seconds() - t_actors0) * 1000.0);
    ooo::RecordCpuHotspot("Subsystem", ObjectId, "UWorld::Tick", (FPlatformTime::Seconds() - t_tick_start) * 1000.0);

    // Disable collision bodies on newly destroyed actors so spent projectiles/props cannot block subsequent traces
    for (AActor* Actor : Actors) {
        if (!Actor || !Actor->IsActorBeingDestroyed()) continue;
        for (UActorComponent* Comp : Actor->OwnedComponents) {
            if (auto* prim = Cast<UPrimitiveComponent>(Comp)) {
                if (prim->CollisionEnabled != ECollisionEnabled::NoCollision) {
                    prim->SetCollisionEnabled(ECollisionEnabled::NoCollision);
                }
            }
        }
    }

    // Smooth chase-camera follow for possessed pawn when moving or looking (preserves static MCP camera overrides)
    if (FirstPlayerController && possessed_pawn && IsValid(possessed_pawn)) {
        const FVector pawn_post_loc = possessed_pawn->GetActorLocation();
        const bool pawn_moved = (pawn_post_loc - pawn_pre_loc).SizeSquared() > 1e-4;
        if (pawn_input_active || pawn_moved) {
            if (auto* cam = Cast<ACameraActor>(FirstPlayerController->GetViewTarget())) {
                const FRotator ctrl = FirstPlayerController->ControlRotation;
                const double yaw_rad = ctrl.Yaw * (PI / 180.0);
                const FVector fwd(std::cos(yaw_rad), std::sin(yaw_rad), 0.0);
                const FVector desired_cam_loc = pawn_post_loc - fwd * 360.0 + FVector(0.0, 0.0, 160.0);
                const FRotator desired_cam_rot(std::clamp(ctrl.Pitch - 12.0, -70.0, 45.0), ctrl.Yaw, 0.0);
                cam->SetActorLocation(desired_cam_loc);
                cam->SetActorRotation(desired_cam_rot);
            }
        }
    }
    if (ActiveReplayDriver) {
        if (ActiveReplayDriver->IsRecording()) {
            ActiveReplayDriver->RecordFrame(this, DeltaSeconds);
        } else if (ActiveReplayDriver->IsPlaying()) {
            ActiveReplayDriver->TickPlayback(this, DeltaSeconds);
        }
    }
}

std::string UWorld::DumpSceneJson() const {
    std::ostringstream oss;
    oss << "{"
        << "\"world_id\":\"" << ObjectId.ToString() << "\","
        << "\"time_seconds\":" << TimeSeconds << ","
        << "\"actor_count\":" << Actors.Num() << ","
        << "\"primitive_count\":" << PrimitiveComponents.Num() << ","
        << "\"collision_bodies\":" << Collision.BodyCount() << ","
        << "\"actors\":[";
    for (int32 i = 0; i < Actors.Num(); ++i) {
        const AActor* a = Actors[i];
        if (i) oss << ",";
        FVector loc = a->GetActorLocation();
        FRotator rot = a->GetActorRotation();
        oss << "{\"id\":\"" << a->ObjectId.ToString() << "\""
            << ",\"class\":\"" << ooo::Telemetry::EscapeJson(a->GetClass()->ClassName.Std()) << "\""
            << ",\"location\":[" << loc.X << "," << loc.Y << "," << loc.Z << "]"
            << ",\"rotation\":[" << rot.Pitch << "," << rot.Yaw << "," << rot.Roll << "]"
            << ",\"components\":" << a->OwnedComponents.Num() << "}";
    }
    oss << "]}";
    return oss.str();
}
