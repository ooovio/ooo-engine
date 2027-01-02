#pragma once

#include "CoreMinimal.h"
#include "Engine/Engine.h"
#include "Engine/OverlapResult.h"
#include "DrawDebugHelpers.h"
#include "TimerManager.h"
#include "Subsystems/Subsystem.h"
#include "ooo/bvh.h"
#include "ooo/vio_physics.h"

#include <unordered_set>

class UWorld;
class AActor;
class USceneComponent;
class UPrimitiveComponent;
class APlayerController;
class AGameModeBase;
class UGameInstance;
class UMaterialInterface;
class UMaterialInstanceDynamic;
class UVioSequencePlayer;
class UVioWorldStreamer;
class UPhysicalMaterial;
class FVioAIPerceptionSystem;
class UVioCameraModifierStack;
class FVioDataLayerManager;
class UVioReplayDriver;

namespace ooo {
class VioArticulatedWorld;
class FVioIrradianceProbeGrid;
class FVioGlobalSDF;
}

// Collision enums matching v1018
enum ECollisionChannel : uint8 {
    ECC_WorldStatic = 0,
    ECC_WorldDynamic = 1,
    ECC_Pawn = 2,
    ECC_Visibility = 3,
    ECC_Camera = 4,
    ECC_PhysicsBody = 5,
    ECC_Vehicle = 6,
    ECC_Destructible = 7,
    ECC_MAX = 32
};

enum ECollisionResponse : uint8 {
    ECR_Ignore = 0,
    ECR_Overlap = 1,
    ECR_Block = 2
};

namespace ECollisionEnabled {
enum Type : uint8 {
    NoCollision = 0,
    QueryOnly = 1,
    PhysicsOnly = 2,
    QueryAndPhysics = 3
};
} // namespace ECollisionEnabled

namespace EComponentMobility {
enum Type : uint8 {
    Static = 0,
    Stationary = 1,
    Movable = 2
};
} // namespace EComponentMobility

#define SCENE_QUERY_STAT(TagName) FName(TEXT(#TagName))

struct FCollisionQueryParams {
    FName TraceTag = NAME_None;
    bool bTraceComplex = false;
    bool bReturnPhysicalMaterial = false;
    bool bReturnFaceIndex = false;
    std::unordered_set<const void*> IgnoredActors;
    std::unordered_set<const void*> IgnoredComponents;

    FCollisionQueryParams() = default;
    explicit FCollisionQueryParams(FName InTraceTag, bool bInTraceComplex = false, const AActor* InIgnoreActor = nullptr)
        : TraceTag(InTraceTag), bTraceComplex(bInTraceComplex) {
        if (InIgnoreActor) AddIgnoredActor(InIgnoreActor);
    }

    void AddIgnoredActor(const AActor* Actor) { if (Actor) IgnoredActors.insert(Actor); }
    void AddIgnoredComponent(const UPrimitiveComponent* Comp) { if (Comp) IgnoredComponents.insert(Comp); }
};

enum EObjectTypeQuery : uint8 {
    ObjectTypeQuery1 = 0,
    ObjectTypeQuery2 = 1,
    ObjectTypeQuery3 = 2,
    ObjectTypeQuery4 = 3,
    ObjectTypeQuery5 = 4,
    ObjectTypeQuery6 = 5,
    ObjectTypeQuery7 = 6,
    ObjectTypeQuery8 = 7,
    ObjectTypeQuery_MAX = 32
};

struct UEngineTypes {
    static EObjectTypeQuery ConvertToObjectType(ECollisionChannel Channel) {
        return static_cast<EObjectTypeQuery>(static_cast<uint8>(Channel));
    }
};

struct FCollisionShape {
    ooo::CollisionShapeDesc Desc;

    void SetSphere(float Radius) {
        Desc.kind = ooo::CollisionShapeKind::Sphere;
        Desc.extent = FVector(Radius, Radius, Radius);
    }
    void SetBox(const FVector& HalfExtent) {
        Desc.kind = ooo::CollisionShapeKind::Box;
        Desc.extent = HalfExtent;
    }
    void SetCapsule(float Radius, float HalfHeight) {
        Desc.kind = ooo::CollisionShapeKind::Capsule;
        Desc.extent = FVector(Radius, Radius, HalfHeight);
    }

    static FCollisionShape MakeSphere(float Radius) {
        FCollisionShape S;
        S.SetSphere(Radius);
        return S;
    }
    static FCollisionShape MakeBox(const FVector& HalfExtent) {
        FCollisionShape S;
        S.SetBox(HalfExtent);
        return S;
    }
    static FCollisionShape MakeCapsule(float Radius, float HalfHeight) {
        FCollisionShape S;
        S.SetCapsule(Radius, HalfHeight);
        return S;
    }
};

struct FHitResult {
    bool bBlockingHit = false;
    bool bStartPenetrating = false;
    float Time = 1.f;
    float Distance = 0.f;
    FVector Location = FVector::ZeroVector;
    FVector ImpactPoint = FVector::ZeroVector;
    FVector Normal = FVector::UpVector;
    FVector ImpactNormal = FVector::UpVector;
    FVector TraceStart = FVector::ZeroVector;
    FVector TraceEnd = FVector::ZeroVector;
    AActor* HitActor = nullptr;
    TWeakObjectPtr<UPrimitiveComponent> Component;
    UPhysicalMaterial* PhysMaterial = nullptr;
    FName BoneName = NAME_None;
    int32 Item = INDEX_NONE;
    int32 FaceIndex = INDEX_NONE;

    FHitResult() = default;
    FHitResult(AActor* InActor, UPrimitiveComponent* InComponent, const FVector& InLocation, const FVector& InNormal)
        : bBlockingHit(InActor != nullptr || InComponent != nullptr),
          Location(InLocation), ImpactPoint(InLocation),
          Normal(InNormal), ImpactNormal(InNormal),
          HitActor(InActor), Component(InComponent) {}

    AActor* GetActor() const { return HitActor; }
    UPrimitiveComponent* GetComponent() const { return Component.Get(); }
};

namespace EAsyncTraceType {
enum Type : uint8 {
    Test = 0,
    Single = 1,
    Multi = 2
};
} // namespace EAsyncTraceType

struct FCollisionResponseParams {
    static const FCollisionResponseParams DefaultResponseParam;
};
inline const FCollisionResponseParams FCollisionResponseParams::DefaultResponseParam{};

struct FTraceDatum {
    FVector Start = FVector::ZeroVector;
    FVector End = FVector::ZeroVector;
    TArray<FHitResult> OutHits;
    TArray<FOverlapResult> OutOverlaps;
    uint32 UserData = 0;
};

DECLARE_DELEGATE_TwoParams(FTraceDelegate, const FTraceHandle&, FTraceDatum&);

struct FTickFunction {
    bool bCanEverTick = false;
    bool bStartWithTickEnabled = true;
    bool bTickEnabled = true;
    bool bRunOnAnyThread = false;
    float TickInterval = 0.0f;
    ETickingGroup TickGroup = TG_PrePhysics;
    virtual ~FTickFunction() = default;
    void SetTickFunctionEnable(bool bInEnabled) { bTickEnabled = bInEnabled; }
    bool IsTickFunctionEnabled() const { return bTickEnabled; }
    void RegisterTickFunction(ULevel* Level) { (void)Level; }
    void UnRegisterTickFunction() {}
    virtual void ExecuteTick(float DeltaTime, ELevelTick TickType, ENamedThreads::Type CurrentThread, const FGraphEventRef& MyCompletionGraphEvent) {
        (void)DeltaTime; (void)TickType; (void)CurrentThread; (void)MyCompletionGraphEvent;
    }
    virtual FString DiagnosticMessage() { return TEXT("FTickFunction"); }
};

struct FActorTickFunction : public FTickFunction {};
struct FActorComponentTickFunction : public FTickFunction {};

DECLARE_DYNAMIC_MULTICAST_DELEGATE_FiveParams(FComponentHitSignature, UPrimitiveComponent*, HitComponent, AActor*, OtherActor, UPrimitiveComponent*, OtherComp, FVector, NormalImpulse, const FHitResult&, Hit);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_SixParams(FComponentBeginOverlapSignature, UPrimitiveComponent*, OverlappedComponent, AActor*, OtherActor, UPrimitiveComponent*, OtherComp, int32, OtherBodyIndex, bool, bFromSweep, const FHitResult&, SweepResult);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_FourParams(FComponentEndOverlapSignature, UPrimitiveComponent*, OverlappedComponent, AActor*, OtherActor, UPrimitiveComponent*, OtherComp, int32, OtherBodyIndex);

class UActorComponent : public UObject {
    OOO_DECLARE_CLASS(UActorComponent, UObject, Engine)
public:
    AActor* OwnerPrivate = nullptr;
    FActorComponentTickFunction PrimaryComponentTick;
    bool bRegistered = false;
    bool bRenderStateDirty = true;
    bool bWantsInitializeComponent = false;
    bool bInitialized = false;
    bool bIsReplicated = false;
    bool bAutoActivate = false;
    bool bIsActive = true;
    bool bReplicateUsingRegisteredSubObjectList = false;

    UActorComponent() = default;
    explicit UActorComponent(const FObjectInitializer&) {}

    AActor* GetOwner() const { return OwnerPrivate; }
    template <typename T>
    T* GetOwner() const { return Cast<T>(OwnerPrivate); }
    UWorld* GetWorld() const;
    virtual UWorld* GetWorldInternal() const override { return GetWorld(); }

    virtual void RegisterComponent();
    virtual void UnregisterComponent();
    void RegisterComponentWithWorld(UWorld* InWorld) { (void)InWorld; RegisterComponent(); }
    virtual void InitializeComponent() { bInitialized = true; }
    virtual void UninitializeComponent() { bInitialized = false; }
    virtual void BeginPlay() {}
    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) { (void)EndPlayReason; }
    virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) {
        (void)DeltaTime; (void)TickType; (void)ThisTickFunction;
    }
    virtual void Activate(bool bReset = false) { (void)bReset; bIsActive = true; }
    virtual void Deactivate() { bIsActive = false; }
    bool IsActive() const { return bIsActive; }
    void SetAutoActivate(bool bNewAutoActivate) { bAutoActivate = bNewAutoActivate; }
    void SetComponentTickEnabled(bool bEnabled) { PrimaryComponentTick.SetTickFunctionEnable(bEnabled); }
    bool HasBeenInitialized() const { return bInitialized; }
    void SetIsReplicatedByDefault(bool bIn) { bIsReplicated = bIn; }
    void SetIsReplicated(bool bIn) { bIsReplicated = bIn; }
    ENetRole GetOwnerRole() const;
    bool IsNetMode(ENetMode Mode) const;
    void AddReplicatedSubObject(UObject* SubObject) { (void)SubObject; }
    void RemoveReplicatedSubObject(UObject* SubObject) { (void)SubObject; }
    void DestroyReplicatedSubObjectOnRemotePeers(UObject* SubObject) { (void)SubObject; }
    void DestroyComponent(bool bPromoteChildren = false) { (void)bPromoteChildren; UnregisterComponent(); }
    void MarkRenderStateDirty() { bRenderStateDirty = true; }
};

class USceneComponent : public UActorComponent {
    OOO_DECLARE_CLASS(USceneComponent, UActorComponent, Engine)
public:
    USceneComponent* AttachParent = nullptr;
    TArray<USceneComponent*> AttachChildren;
    FTransform RelativeTransform = FTransform::Identity;
    mutable FTransform CachedWorldTransform = FTransform::Identity;
    mutable bool bWorldTransformDirty = true;
    EComponentMobility::Type Mobility = EComponentMobility::Movable;
    FBoxSphereBounds Bounds;
    bool bBoundsValid = false;
    bool bVisible = true;

    void SetupAttachment(USceneComponent* InParent, FName InSocketName = NAME_None);
    void SetMobility(EComponentMobility::Type NewMobility) { Mobility = NewMobility; }
    EComponentMobility::Type GetMobility() const { return Mobility; }
    void SetUsingAbsoluteRotation(bool bInAbsoluteRotation) { (void)bInAbsoluteRotation; }
    bool WasRecentlyRendered(float Tolerance = 0.2f) const { (void)Tolerance; return bVisible; }
    virtual FVector GetSocketLocation(FName InSocketName) const { (void)InSocketName; return GetComponentLocation(); }
    virtual FTransform GetSocketTransform(FName InSocketName) const { (void)InSocketName; return GetComponentTransform(); }
    virtual bool DoesSocketExist(FName InSocketName) const { (void)InSocketName; return false; }
    virtual void UpdateBounds();

    FTransform GetComponentTransform() const;
    FVector GetComponentLocation() const { return GetComponentTransform().GetLocation(); }
    FRotator GetComponentRotation() const { return GetComponentTransform().Rotator(); }
    FQuat GetComponentQuat() const { return GetComponentTransform().GetRotation(); }
    FVector GetComponentScale() const { return GetComponentTransform().GetScale3D(); }
    FVector GetForwardVector() const { return GetComponentQuat().RotateVector(FVector::ForwardVector); }
    FVector GetRightVector() const { return GetComponentQuat().RotateVector(FVector::RightVector); }
    FVector GetUpVector() const { return GetComponentQuat().RotateVector(FVector::UpVector); }

    const FTransform& GetRelativeTransform() const { return RelativeTransform; }
    const FVector& GetRelativeLocation() const { return RelativeTransform.Translation; }
    FRotator GetRelativeRotation() const { return RelativeTransform.Rotator(); }
    const FVector& GetRelativeScale3D() const { return RelativeTransform.Scale3D; }

    void SetRelativeLocation(const FVector& NewLocation);
    void AddRelativeLocation(const FVector& DeltaLocation, bool bSweep = false, FHitResult* OutSweepHitResult = nullptr, ETeleportType Teleport = ETeleportType::None) {
        (void)bSweep; (void)OutSweepHitResult; (void)Teleport;
        SetRelativeLocation(GetRelativeLocation() + DeltaLocation);
    }
    void SetRelativeRotation(const FRotator& NewRotation);
    void SetRelativeRotation(const FQuat& NewRotation);
    void AddRelativeRotation(const FRotator& DeltaRotation, bool bSweep = false, FHitResult* OutSweepHitResult = nullptr, ETeleportType Teleport = ETeleportType::None) {
        (void)bSweep; (void)OutSweepHitResult; (void)Teleport;
        SetRelativeRotation(GetRelativeRotation() + DeltaRotation);
    }
    void SetRelativeScale3D(const FVector& NewScale);
    void SetRelativeTransform(const FTransform& NewTransform);

    void SetWorldLocation(const FVector& NewLocation);
    void SetWorldRotation(const FRotator& NewRotation);
    void SetWorldRotation(const FQuat& NewRotation);
    void SetWorldScale3D(const FVector& NewScale);
    void SetWorldLocationAndRotation(const FVector& NewLocation, const FRotator& NewRotation);
    void SetWorldLocationAndRotation(const FVector& NewLocation, const FQuat& NewRotation);
    void SetWorldTransform(const FTransform& NewTransform);

    void SetVisibility(bool bNewVisibility, bool bPropagateToChildren = false);
    bool IsVisible() const { return bVisible; }

    virtual void OnTransformChanged() {}
};

enum class EPrimitiveKind : uint8 {
    Generic = 0,
    ProceduralMesh = 1,
    StaticMesh = 2,
    SkinnedMesh = 3,
    InstancedStaticMesh = 4,
    ParticleSystem = 5,
    Groom = 6
};

class UPrimitiveComponent : public USceneComponent {
    OOO_DECLARE_CLASS(UPrimitiveComponent, USceneComponent, Engine)
public:
    EPrimitiveKind PrimitiveKind = EPrimitiveKind::Generic;
    ECollisionEnabled::Type CollisionEnabled = ECollisionEnabled::QueryAndPhysics;
    uint32 CollisionBlockMask = 0xFFFFFFFFu;
    bool bCastShadow = true;
    bool bReceivesDecals = true;
    bool bApplyImpulseOnDamage = true;
    bool bSimulatePhysics = false;
    bool bGenerateOverlapEvents = true;
    FName CollisionProfileName = NAME_None;
    TArray<UMaterialInterface*> OverrideMaterials;
    UPhysicalMaterial* PhysMaterial = nullptr;
    ooo::Uuid7 CollisionBodyId;
    FComponentHitSignature OnComponentHit;
    FComponentBeginOverlapSignature OnComponentBeginOverlap;
    FComponentEndOverlapSignature OnComponentEndOverlap;

    virtual ~UPrimitiveComponent() override;

    void SetCollisionEnabled(ECollisionEnabled::Type NewType);
    void SetCollisionProfileName(FName InCollisionProfileName, bool bUpdateOverlaps = true) {
        (void)bUpdateOverlaps;
        CollisionProfileName = InCollisionProfileName;
    }
    void SetCanEverAffectNavigation(bool bRelevant) { (void)bRelevant; }
    void SetGenerateOverlapEvents(bool bInGenerateOverlapEvents) { bGenerateOverlapEvents = bInGenerateOverlapEvents; }
    void IgnoreActorWhenMoving(AActor* Actor, bool bShouldIgnore) { (void)Actor; (void)bShouldIgnore; }
    void SetSimulatePhysics(bool bSimulate) { bSimulatePhysics = bSimulate; }
    bool IsSimulatingPhysics(FName BoneName = NAME_None) const { (void)BoneName; return bSimulatePhysics; }
    virtual void AddImpulse(FVector Impulse, FName BoneName = NAME_None, bool bVelChange = false);
    virtual void AddForce(FVector Force, FName BoneName = NAME_None, bool bAccelChange = false);
    virtual void AddImpulseAtLocation(FVector Impulse, FVector Location, FName BoneName = NAME_None);
    void SetScalarParameterValueOnMaterials(FName ParameterName, float ParameterValue) {
        (void)ParameterName; (void)ParameterValue;
    }
    void SetVectorParameterValueOnMaterials(FName ParameterName, FVector ParameterValue) {
        (void)ParameterName; (void)ParameterValue;
    }
    void SetCustomPrimitiveDataFloat(int32 DataIndex, float Value) {
        (void)DataIndex; (void)Value;
    }
    template <typename Vec4T>
    void SetCustomPrimitiveDataVector4(int32 DataIndex, const Vec4T& Value) {
        (void)DataIndex; (void)Value;
    }
    void SetCollisionResponseToAllChannels(ECollisionResponse NewResponse);
    void SetCollisionResponseToChannel(ECollisionChannel Channel, ECollisionResponse NewResponse);
    ECollisionResponse GetCollisionResponseToChannel(ECollisionChannel Channel) const {
        return (CollisionBlockMask & (1u << static_cast<uint32>(Channel))) ? ECR_Block : ECR_Ignore;
    }
    bool IsCollisionEnabled() const { return CollisionEnabled != ECollisionEnabled::NoCollision; }

    void SetCastShadow(bool bCast) { bCastShadow = bCast; }
    void SetCastShadows(bool bCast) { bCastShadow = bCast; }

    virtual void SetMaterial(int32 ElementIndex, UMaterialInterface* Material);
    virtual UMaterialInterface* GetMaterial(int32 ElementIndex) const;
    virtual int32 GetNumMaterials() const { return OverrideMaterials.Num(); }
    UMaterialInstanceDynamic* CreateDynamicMaterialInstance(int32 ElementIndex,
                                                            UMaterialInterface* SourceMaterial = nullptr,
                                                            FName OptionalName = NAME_None);

    bool LineTraceComponent(FHitResult& OutHit, const FVector& Start, const FVector& End,
                            const FCollisionQueryParams& Params) const;

    virtual void SyncCollisionBody();
    virtual void OnTransformChanged() override;
};

class AActor : public UObject {
    OOO_DECLARE_CLASS(AActor, UObject, Engine)
public:
    UWorld* WorldPrivate = nullptr;
    USceneComponent* RootComponent = nullptr;
    TArray<UActorComponent*> OwnedComponents;
    FActorTickFunction PrimaryActorTick;
    bool bHidden = false;
    bool bReplicates = false;
    bool bReplicateMovement = false;
    bool bCanBeDamaged = true;
    bool bActorEnableCollision = true;
    bool bActorBeingDestroyed = false;
    ENetRole LocalRole = ROLE_Authority;
    ENetRole RemoteRole = ROLE_None;
    float InitialLifeSpan = 0.0f;
    float NetUpdateFrequency = 100.0f;
    APawn* Instigator = nullptr;
    AActor* Owner = nullptr;

    AActor() = default;
    explicit AActor(const FObjectInitializer&) {}

    UWorld* GetWorld() const { return WorldPrivate; }
    virtual UWorld* GetWorldInternal() const override { return WorldPrivate; }
    USceneComponent* GetRootComponent() const { return RootComponent; }
    void SetRootComponent(USceneComponent* NewRoot);

    bool HasAuthority() const { return LocalRole == ROLE_Authority; }
    ENetRole GetLocalRole() const { return LocalRole; }
    ENetRole GetRemoteRole() const { return RemoteRole; }
    ENetMode GetNetMode() const;
    bool IsNetMode(ENetMode Mode) const;
    virtual void GetActorEyesViewPoint(FVector& OutLocation, FRotator& OutRotation) const {
        OutLocation = GetActorLocation();
        OutRotation = GetActorRotation();
    }
    virtual void DisableInput(APlayerController* PlayerController) { (void)PlayerController; }
    virtual void EnableInput(APlayerController* PlayerController) { (void)PlayerController; }
    void SetReplicates(bool bInReplicates) { bReplicates = bInReplicates; }
    void SetReplicateMovement(bool bInReplicateMovement) { bReplicateMovement = bInReplicateMovement; }
    void SetNetUpdateFrequency(float InFreq) { NetUpdateFrequency = InFreq; }

    APawn* GetInstigator() const { return Instigator; }
    template <typename T>
    T* GetInstigator() const { return Cast<T>(Instigator); }
    void SetInstigator(APawn* InInstigator) { Instigator = InInstigator; }
    AController* GetInstigatorController() const;
    AActor* GetOwner() const { return Owner; }
    void SetOwner(AActor* NewOwner) { Owner = NewOwner; }

    FTimerManager& GetWorldTimerManager() const;
    UGameInstance* GetGameInstance() const;
    template <typename T>
    T* GetGameInstance() const { return Cast<T>(GetGameInstance()); }

    FVector GetActorLocation() const { return RootComponent ? RootComponent->GetComponentLocation() : FVector::ZeroVector; }
    FRotator GetActorRotation() const { return RootComponent ? RootComponent->GetComponentRotation() : FRotator::ZeroRotator; }
    FQuat GetActorQuat() const { return RootComponent ? RootComponent->GetComponentQuat() : FQuat::Identity; }
    FVector GetActorScale3D() const { return RootComponent ? RootComponent->GetComponentScale() : FVector::OneVector; }
    FTransform GetActorTransform() const { return RootComponent ? RootComponent->GetComponentTransform() : FTransform::Identity; }
    FVector GetActorForwardVector() const { return GetActorQuat().RotateVector(FVector::ForwardVector); }
    FVector GetActorRightVector() const { return GetActorQuat().RotateVector(FVector::RightVector); }
    FVector GetActorUpVector() const { return GetActorQuat().RotateVector(FVector::UpVector); }
    virtual FVector GetTargetLocation(AActor* RequestedBy = nullptr) const { (void)RequestedBy; return GetActorLocation(); }

    void SetActorLocation(const FVector& L) { if (RootComponent) RootComponent->SetWorldLocation(L); }
    void SetActorRotation(const FRotator& R) { if (RootComponent) RootComponent->SetWorldRotation(R); }
    void SetActorRotation(const FQuat& R) { if (RootComponent) RootComponent->SetWorldRotation(R); }
    void SetActorLocationAndRotation(const FVector& L, const FRotator& R) {
        if (RootComponent) RootComponent->SetWorldLocationAndRotation(L, R);
    }
    void SetActorLocationAndRotation(const FVector& L, const FQuat& R) {
        if (RootComponent) RootComponent->SetWorldLocationAndRotation(L, R);
    }
    void SetActorTransform(const FTransform& T) { if (RootComponent) RootComponent->SetWorldTransform(T); }
    void SetActorScale3D(const FVector& S) { if (RootComponent) RootComponent->SetWorldScale3D(S); }
    void SetActorHiddenInGame(bool bNewHidden) { bHidden = bNewHidden; }
    bool IsHidden() const { return bHidden; }
    bool WasRecentlyRendered(float Tolerance = 0.2f) const { (void)Tolerance; return !bHidden; }
    bool CanBeDamaged() const { return bCanBeDamaged; }
    void DispatchBeginPlay(bool bFromLevelStreaming = false) { (void)bFromLevelStreaming; BeginPlay(); }
    void RouteEndPlay(const EEndPlayReason::Type EndPlayReason) { EndPlay(EndPlayReason); }
    void SetActorEnableCollision(bool bNewEnableCollision) { bActorEnableCollision = bNewEnableCollision; }
    bool GetActorEnableCollision() const { return bActorEnableCollision; }
    void SetActorTickEnabled(bool bEnabled) { PrimaryActorTick.SetTickFunctionEnable(bEnabled); }

    void SetLifeSpan(float InLifespan) { InitialLifeSpan = InLifespan; }
    float GetLifeSpan() const { return InitialLifeSpan; }
    virtual void LifeSpanExpired() { Destroy(); }
    bool IsActorBeingDestroyed() const { return bActorBeingDestroyed; }
    bool Destroy(bool bNetForce = false, bool bShouldModifyLevel = true) {
        (void)bNetForce; (void)bShouldModifyLevel;
        if (bActorBeingDestroyed) return false;
        bActorBeingDestroyed = true;
        EndPlay(EEndPlayReason::Destroyed);
        bHidden = true;
        return true;
    }
    void FinishSpawning(const FTransform& Transform, bool bIsDefaultTransform = false) {
        (void)bIsDefaultTransform;
        SetActorTransform(Transform);
        PostInitializeComponents();
        BeginPlay();
    }

    template <typename T>
    T* FindComponentByClass() const {
        for (UActorComponent* c : OwnedComponents) {
            if (T* hit = Cast<T>(c)) return hit;
        }
        return nullptr;
    }
    void GetComponents(TArray<UActorComponent*>& OutComponents) const { OutComponents = OwnedComponents; }
    template <typename T>
    void GetComponents(TArray<T*>& OutComponents) const {
        OutComponents.Empty();
        for (UActorComponent* c : OwnedComponents) {
            if (T* hit = Cast<T>(c)) OutComponents.Add(hit);
        }
    }
    template <typename T>
    void GetComponents(UClass* ComponentClass, TArray<T*>& OutComponents, bool bIncludeFromChildActors = false) const {
        (void)bIncludeFromChildActors;
        OutComponents.Empty();
        for (UActorComponent* c : OwnedComponents) {
            if (c && (!ComponentClass || c->IsA(ComponentClass))) {
                if (T* hit = Cast<T>(c)) OutComponents.Add(hit);
            }
        }
    }

    template <typename T>
    T* CreateDefaultSubobject(FName SubobjectName, bool bTransient = false) {
        T* Comp = NewObject<T>(this, SubobjectName, RF_DefaultSubObject | (bTransient ? RF_Transient : RF_NoFlags));
        if constexpr (std::is_base_of_v<UActorComponent, T>) {
            Comp->OwnerPrivate = this;
            OwnedComponents.Add(Comp);
        }
        return Comp;
    }

    virtual void PreRegisterAllComponents() {}
    virtual void PostInitializeComponents() {
        TArray<UActorComponent*> comps = OwnedComponents;
        for (UActorComponent* c : comps) {
            if (c && c->bWantsInitializeComponent && !c->bInitialized) {
                c->InitializeComponent();
            }
        }
    }
    virtual void OnConstruction(const FTransform& Transform) { (void)Transform; }
    virtual void BeginPlay() {
        TArray<UActorComponent*> comps = OwnedComponents;
        for (UActorComponent* c : comps) {
            if (c) c->BeginPlay();
        }
    }
    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) {
        TArray<UActorComponent*> comps = OwnedComponents;
        for (UActorComponent* c : comps) {
            if (c) c->EndPlay(EndPlayReason);
        }
    }
    virtual void Tick(float DeltaSeconds) { (void)DeltaSeconds; }
};

namespace ooo { class IRHIDevice; }

class UWorld : public UObject {
    OOO_DECLARE_CLASS(UWorld, UObject, Engine)
public:
    AGameModeBase* AuthorityGameMode = nullptr;
    AGameStateBase* GameStatePrivate = nullptr;
    APlayerController* FirstPlayerController = nullptr;
    UGameInstance* GameInstancePrivate = nullptr;
    ULevel* PersistentLevel = nullptr;
    EWorldType::Type WorldType = EWorldType::Game;
    ENetMode NetMode = NM_Standalone;
    float DeltaSeconds = 1.0f / 60.0f;
    FTimerManager TimerManager;
    FSubsystemCollection SubsystemCollection;
    TArray<AActor*> Actors;
    TArray<UPrimitiveComponent*> PrimitiveComponents;
    TArray<USceneComponent*> SceneComponents;
    ooo::CollisionWorld Collision;
    ooo::VioPhysicsWorld PhysicsSim;
    std::unique_ptr<ooo::VioArticulatedWorld> ArticulatedPhysics;
    std::unique_ptr<FVioAIPerceptionSystem> AIPerception;
    std::unique_ptr<UVioCameraModifierStack> CameraModifiers;
    std::unique_ptr<FVioDataLayerManager> DataLayerManager;
    std::unique_ptr<ooo::FVioIrradianceProbeGrid> IrradianceGrid;
    std::unique_ptr<ooo::FVioGlobalSDF> GlobalSDF;
    UVioReplayDriver* ActiveReplayDriver = nullptr;
    TArray<UVioSequencePlayer*> ActiveSequencePlayers;
    UVioWorldStreamer* WorldStreamer = nullptr;
    float FixedPhysicsStepHz = 0.0f; // 0 = variable step; >0 = fixed-timestep substep accumulator
    double PhysicsAccumulatorSeconds = 0.0;
    uint64 RaycastCountThisFrame = 0;
    uint64 OverlapCountThisFrame = 0;
    double TimeSeconds = 0.0;
    uint64_t TickCount = 0;

    UWorld();
    virtual ~UWorld() override;

    ooo::VioArticulatedWorld& GetArticulatedPhysics();
    void ApplyRadialExplosionEffects(const FVector& Origin,
                                     float RadiusCm,
                                     float Strength,
                                     float DestructibleDamage,
                                     bool bAsImpulse,
                                     bool bLinearFalloff,
                                     bool bVelChange,
                                     AActor* IgnoreOwner);
    FVioAIPerceptionSystem& GetAIPerception();
    UVioCameraModifierStack& GetCameraModifiers();
    FVioDataLayerManager& GetDataLayerManager();
    ooo::FVioIrradianceProbeGrid& GetIrradianceGrid();
    ooo::FVioGlobalSDF& GetGlobalSDF();
    void RegisterSequencePlayer(UVioSequencePlayer* Player);
    void UnregisterSequencePlayer(UVioSequencePlayer* Player);

    AGameModeBase* GetAuthGameMode() const { return AuthorityGameMode; }
    template <typename T>
    T* GetAuthGameMode() const { return Cast<T>(AuthorityGameMode); }
    AGameStateBase* GetGameState() const { return GameStatePrivate; }
    template <typename T>
    T* GetGameState() const { return Cast<T>(GameStatePrivate); }
    APlayerController* GetFirstPlayerController() const { return FirstPlayerController; }
    UGameInstance* GetGameInstance() const { return GameInstancePrivate; }
    template <typename T>
    T* GetGameInstance() const { return Cast<T>(GameInstancePrivate); }
    ENetMode GetNetMode() const { return NetMode; }
    bool IsNetMode(ENetMode Mode) const { return NetMode == Mode; }
    float GetDeltaSeconds() const { return DeltaSeconds; }
    float GetGravityZ() const { return -980.0f; }
    bool IsPlayInEditor() const { return false; }
    int32 GetNumPlayerControllers() const { return FirstPlayerController ? 1 : 0; }
    struct FConstPlayerControllerIterator {
        APlayerController* PC = nullptr;
        bool bDone = false;
        explicit FConstPlayerControllerIterator(APlayerController* InPC) : PC(InPC), bDone(InPC == nullptr) {}
        explicit operator bool() const { return !bDone && PC != nullptr; }
        FConstPlayerControllerIterator& operator++() { bDone = true; return *this; }
        TWeakObjectPtr<APlayerController> operator*() const { return TWeakObjectPtr<APlayerController>(PC); }
        TWeakObjectPtr<APlayerController> Get() const { return TWeakObjectPtr<APlayerController>(PC); }
        const FConstPlayerControllerIterator* operator->() const { return this; }
    };
    FConstPlayerControllerIterator GetPlayerControllerIterator() const {
        return FConstPlayerControllerIterator(FirstPlayerController);
    }
    virtual UWorld* GetWorldInternal() const override { return const_cast<UWorld*>(this); }
    FTimerManager& GetTimerManager() { return TimerManager; }
    double GetTimeSeconds() const { return TimeSeconds; }

    template <typename T>
    T* GetSubsystem() {
        if (T* existing = SubsystemCollection.GetSubsystem<T>()) return existing;
        UClass* cls = T::StaticClass();
        T* sub = NewObject<T>(this);
        sub->AddToRoot();
        if (auto* ws = Cast<UWorldSubsystem>(sub)) ws->WorldPrivate = this;
        SubsystemCollection.RegisterSubsystem(cls->ClassId, sub);
        static_cast<USubsystem*>(sub)->Initialize(SubsystemCollection);
        return sub;
    }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        UObject::AddReferencedObjects(Collector);
        for (AActor* a : Actors) Collector.AddReferencedObject(a);
        for (USceneComponent* sc : SceneComponents) Collector.AddReferencedObject(sc);
    }

    template <typename T>
    T* SpawnActor() {
        T* Actor = NewObject<T>(this);
        RegisterActor(Actor);
        return Actor;
    }

    template <typename T>
    T* SpawnActor(UClass* Class, const FVector* Location, const FRotator* Rotation,
                  const FActorSpawnParameters& SpawnParameters = FActorSpawnParameters()) {
        UClass* UseClass = Class ? Class : T::StaticClass();
        AActor* Raw = SpawnActorByClass(UseClass);
        T* Actor = Cast<T>(Raw);
        if (!Actor) {
            Actor = NewObject<T>(this, SpawnParameters.Name);
            RegisterActor(Actor);
        }
        if (Actor) {
            if (SpawnParameters.Owner) Actor->SetOwner(SpawnParameters.Owner);
            if (SpawnParameters.Instigator) Actor->SetInstigator(SpawnParameters.Instigator);
            if (Location) Actor->SetActorLocation(*Location);
            if (Rotation) Actor->SetActorRotation(*Rotation);
            if (!SpawnParameters.bDeferConstruction) {
                Actor->PostInitializeComponents();
                FinalizePawnAutoPossess(Actor);
                Actor->BeginPlay();
            }
        }
        return Actor;
    }

    template <typename T>
    T* SpawnActor(UClass* Class, const FTransform& Transform,
                  const FActorSpawnParameters& SpawnParameters = FActorSpawnParameters()) {
        FVector Loc = Transform.GetLocation();
        FRotator Rot = Transform.Rotator();
        T* Actor = SpawnActor<T>(Class, &Loc, &Rot, SpawnParameters);
        if (Actor) Actor->SetActorScale3D(Transform.GetScale3D());
        return Actor;
    }

    template <typename T>
    T* SpawnActor(const FVector& Location, const FRotator& Rotation,
                  const FActorSpawnParameters& SpawnParameters = FActorSpawnParameters()) {
        return SpawnActor<T>(T::StaticClass(), &Location, &Rotation, SpawnParameters);
    }

    template <typename T>
    T* SpawnActor(UClass* Class, const FVector& Location, const FRotator& Rotation,
                  const FActorSpawnParameters& SpawnParameters = FActorSpawnParameters()) {
        return SpawnActor<T>(Class, &Location, &Rotation, SpawnParameters);
    }

    template <typename T>
    T* SpawnActor(const FTransform& Transform,
                  const FActorSpawnParameters& SpawnParameters = FActorSpawnParameters()) {
        return SpawnActor<T>(T::StaticClass(), Transform, SpawnParameters);
    }

    template <typename T>
    T* SpawnActor(UClass* Class, const FActorSpawnParameters& SpawnParameters) {
        return SpawnActor<T>(Class, static_cast<const FVector*>(nullptr), static_cast<const FRotator*>(nullptr), SpawnParameters);
    }

    template <typename T>
    T* SpawnActorDeferred(UClass* Class, const FTransform& Transform, AActor* Owner = nullptr,
                          APawn* Instigator = nullptr,
                          ESpawnActorCollisionHandlingMethod CollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::Undefined) {
        FActorSpawnParameters P;
        P.Owner = Owner;
        P.Instigator = Instigator;
        P.SpawnCollisionHandlingOverride = CollisionHandlingOverride;
        P.bDeferConstruction = true;
        return SpawnActor<T>(Class, Transform, P);
    }

    FTraceHandle AsyncSweepByChannel(int32 TraceType, const FVector& Start, const FVector& End,
                                     const FQuat& Rot, ECollisionChannel TraceChannel,
                                     const FCollisionShape& CollisionShape,
                                     const FCollisionQueryParams& Params = FCollisionQueryParams(),
                                     const FTraceDelegate* InDelegate = nullptr, uint32 UserData = 0) {
        (void)TraceType;
        FTraceHandle H(ooo::Uuid7::New().Hash());
        FTraceDatum Datum;
        Datum.Start = Start;
        Datum.End = End;
        Datum.UserData = UserData;
        SweepMultiByChannel(Datum.OutHits, Start, End, Rot, TraceChannel, CollisionShape, Params);
        if (InDelegate) InDelegate->ExecuteIfBound(H, Datum);
        return H;
    }

    FTraceHandle AsyncSweepByChannel(EAsyncTraceType::Type TraceType, const FVector& Start, const FVector& End,
                                     const FQuat& Rot, ECollisionChannel TraceChannel,
                                     const FCollisionShape& CollisionShape,
                                     const FCollisionQueryParams& Params,
                                     const FCollisionResponseParams& ResponseParam,
                                     const FTraceDelegate* InDelegate = nullptr, uint32 UserData = 0) {
        (void)ResponseParam;
        return AsyncSweepByChannel(static_cast<int32>(TraceType), Start, End, Rot, TraceChannel, CollisionShape, Params, InDelegate, UserData);
    }

    AActor* SpawnActorByClass(UClass* Class);
    void FinalizePawnAutoPossess(AActor* Actor);
    void RegisterActor(AActor* Actor);
    void RegisterPrimitive(UPrimitiveComponent* Prim);
    void UnregisterPrimitive(UPrimitiveComponent* Prim);
    void RegisterSceneComponent(USceneComponent* Comp);

    bool LineTraceSingleByChannel(FHitResult& OutHit, const FVector& Start, const FVector& End,
                                  ECollisionChannel TraceChannel,
                                  const FCollisionQueryParams& Params = FCollisionQueryParams()) const;

    bool LineTraceTestByChannel(const FVector& Start, const FVector& End,
                                ECollisionChannel TraceChannel,
                                const FCollisionQueryParams& Params = FCollisionQueryParams()) const;

    bool OverlapBlockingTestByChannel(const FVector& Pos, const FQuat& Rot,
                                      ECollisionChannel TraceChannel, const FCollisionShape& Shape,
                                      const FCollisionQueryParams& Params = FCollisionQueryParams()) const;

    bool OverlapMultiByChannel(TArray<FOverlapResult>& OutOverlaps, const FVector& Pos, const FQuat& Rot,
                               ECollisionChannel TraceChannel, const FCollisionShape& Shape,
                               const FCollisionQueryParams& Params = FCollisionQueryParams()) const;

    bool OverlapAnyTestByChannel(const FVector& Pos, const FQuat& Rot,
                                 ECollisionChannel TraceChannel, const FCollisionShape& Shape,
                                 const FCollisionQueryParams& Params = FCollisionQueryParams()) const {
        return OverlapBlockingTestByChannel(Pos, Rot, TraceChannel, Shape, Params);
    }

    bool SweepSingleByChannel(FHitResult& OutHit, const FVector& Start, const FVector& End,
                              const FQuat& Rot, ECollisionChannel TraceChannel,
                              const FCollisionShape& CollisionShape,
                              const FCollisionQueryParams& Params = FCollisionQueryParams()) const;

    bool SweepMultiByChannel(TArray<FHitResult>& OutHits, const FVector& Start, const FVector& End,
                             const FQuat& Rot, ECollisionChannel TraceChannel,
                             const FCollisionShape& CollisionShape,
                             const FCollisionQueryParams& Params = FCollisionQueryParams()) const;

    void Tick(float DeltaSeconds);
    std::string DumpSceneJson() const;

    // Issue #136: Non-owning GPU device bound by active Renderer/McpServer so UWorld::Tick owns
    // batched resident GPU cloth & groom stepping on the single world simulation clock.
    ooo::IRHIDevice* GpuSimDevice = nullptr;
};

inline ENetRole UActorComponent::GetOwnerRole() const {
    return OwnerPrivate ? OwnerPrivate->GetLocalRole() : ROLE_None;
}
inline bool UActorComponent::IsNetMode(ENetMode Mode) const {
    UWorld* W = GetWorld();
    return W ? W->IsNetMode(Mode) : (Mode == NM_Standalone);
}
inline ENetMode AActor::GetNetMode() const {
    return WorldPrivate ? WorldPrivate->GetNetMode() : NM_Standalone;
}
inline bool AActor::IsNetMode(ENetMode Mode) const {
    return WorldPrivate ? WorldPrivate->IsNetMode(Mode) : (Mode == NM_Standalone);
}
inline FTimerManager& AActor::GetWorldTimerManager() const {
    static FTimerManager FallbackTimer;
    return WorldPrivate ? WorldPrivate->GetTimerManager() : FallbackTimer;
}
inline UGameInstance* AActor::GetGameInstance() const {
    return WorldPrivate ? WorldPrivate->GetGameInstance() : nullptr;
}

using FConstPlayerControllerIterator = UWorld::FConstPlayerControllerIterator;
