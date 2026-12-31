#include "GameFramework/GameplayFrameworkExt.h"
#include "AbilitySystemComponent.h"

#include <limits>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <vector>

// ============================================================================
// AGameStateBase
// ============================================================================

void AGameStateBase::AddPlayerState(APlayerState* PlayerState) {
    if (!PlayerState) return;
    if (FindPlayerStateById(PlayerState->GetPlayerId()) != nullptr) return;
    PlayerArray.Add(PlayerState);
}

void AGameStateBase::RemovePlayerState(APlayerState* PlayerState) {
    if (!PlayerState) return;
    const ooovio::Uuid7 target_id = PlayerState->GetPlayerId();
    for (int32 i = PlayerArray.Num() - 1; i >= 0; --i) {
        if (PlayerArray[i] && PlayerArray[i]->GetPlayerId() == target_id) {
            PlayerArray.RemoveAt(i);
            return;
        }
    }
}

APlayerState* AGameStateBase::FindPlayerStateById(const ooovio::Uuid7& InPlayerId) const {
    if (!InPlayerId.IsValid()) return nullptr;
    for (APlayerState* ps : PlayerArray) {
        if (ps && ps->GetPlayerId() == InPlayerId) return ps;
    }
    return nullptr;
}

void AGameStateBase::Tick(float DeltaSeconds) {
    if (DeltaSeconds > 0.0f) {
        ServerWorldTimeSeconds += static_cast<double>(DeltaSeconds);
    }
}

void AGameStateBase::AddReferencedObjects(FReferenceCollector& Collector) {
    AActor::AddReferencedObjects(Collector);
    for (APlayerState* ps : PlayerArray) {
        if (ps) Collector.AddReferencedObject(ps);
    }
}

// ============================================================================
// UBoxComponent (12-triangle box BVH)
// ============================================================================

namespace {

inline ooovio::BVHTriangle MakeBvhTri(const FVector& a, const FVector& b, const FVector& c) {
    ooovio::BVHTriangle t{};
    t.v0[0] = static_cast<float>(a.X); t.v0[1] = static_cast<float>(a.Y); t.v0[2] = static_cast<float>(a.Z);
    t.v1[0] = static_cast<float>(b.X); t.v1[1] = static_cast<float>(b.Y); t.v1[2] = static_cast<float>(b.Z);
    t.v2[0] = static_cast<float>(c.X); t.v2[1] = static_cast<float>(c.Y); t.v2[2] = static_cast<float>(c.Z);
    t.section_index = 0;
    return t;
}

std::shared_ptr<ooovio::BVHMesh> BuildBoxBvhMesh(const FVector& ext) {
    const double ex = std::max(0.01, std::fabs(ext.X));
    const double ey = std::max(0.01, std::fabs(ext.Y));
    const double ez = std::max(0.01, std::fabs(ext.Z));

    const FVector v000(-ex, -ey, -ez);
    const FVector v100( ex, -ey, -ez);
    const FVector v110( ex,  ey, -ez);
    const FVector v010(-ex,  ey, -ez);
    const FVector v001(-ex, -ey,  ez);
    const FVector v101( ex, -ey,  ez);
    const FVector v111( ex,  ey,  ez);
    const FVector v011(-ex,  ey,  ez);

    std::vector<ooovio::BVHTriangle> tris;
    tris.reserve(12);
    // +Z top face
    tris.push_back(MakeBvhTri(v001, v101, v111));
    tris.push_back(MakeBvhTri(v001, v111, v011));
    // -Z bottom face
    tris.push_back(MakeBvhTri(v000, v110, v100));
    tris.push_back(MakeBvhTri(v000, v010, v110));
    // +X front face
    tris.push_back(MakeBvhTri(v100, v110, v111));
    tris.push_back(MakeBvhTri(v100, v111, v101));
    // -X back face
    tris.push_back(MakeBvhTri(v000, v011, v010));
    tris.push_back(MakeBvhTri(v000, v001, v011));
    // +Y right face
    tris.push_back(MakeBvhTri(v010, v011, v111));
    tris.push_back(MakeBvhTri(v010, v111, v110));
    // -Y left face
    tris.push_back(MakeBvhTri(v000, v100, v101));
    tris.push_back(MakeBvhTri(v000, v101, v001));

    auto bvh = std::make_shared<ooovio::BVHMesh>();
    bvh->Build(std::move(tris));
    return bvh;
}

std::shared_ptr<ooovio::BVHMesh> BuildSphereBvhMesh(double radius) {
    const double r = std::max(0.01, radius);
    constexpr int kStacks = 10;
    constexpr int kSlices = 16;

    std::vector<ooovio::BVHTriangle> tris;
    tris.reserve(static_cast<size_t>(kSlices * 2 + (kStacks - 2) * kSlices * 2));

    auto spherePt = [r](int stack, int slice) -> FVector {
        const double phi = PI * static_cast<double>(stack) / static_cast<double>(kStacks);
        const double theta = (2.0 * PI) * static_cast<double>(slice) / static_cast<double>(kSlices);
        const double sin_phi = std::sin(phi);
        return FVector(r * sin_phi * std::cos(theta),
                       r * sin_phi * std::sin(theta),
                       r * std::cos(phi));
    };

    const FVector north(0.0, 0.0, r);
    const FVector south(0.0, 0.0, -r);

    for (int s = 0; s < kSlices; ++s) {
        const int s_next = (s + 1) % kSlices;
        // Top cap
        tris.push_back(MakeBvhTri(north, spherePt(1, s), spherePt(1, s_next)));
        // Bottom cap
        tris.push_back(MakeBvhTri(south, spherePt(kStacks - 1, s_next), spherePt(kStacks - 1, s)));
    }

    for (int st = 1; st < kStacks - 1; ++st) {
        for (int s = 0; s < kSlices; ++s) {
            const int s_next = (s + 1) % kSlices;
            const FVector p00 = spherePt(st, s);
            const FVector p10 = spherePt(st + 1, s);
            const FVector p11 = spherePt(st + 1, s_next);
            const FVector p01 = spherePt(st, s_next);
            tris.push_back(MakeBvhTri(p00, p10, p11));
            tris.push_back(MakeBvhTri(p00, p11, p01));
        }
    }

    auto bvh = std::make_shared<ooovio::BVHMesh>();
    bvh->Build(std::move(tris));
    return bvh;
}

} // namespace

void UBoxComponent::InitBoxExtent(const FVector& InBoxExtent) {
    BoxExtent = InBoxExtent.GetAbs();
    UpdateBounds();
    SyncCollisionBody();
}

void UBoxComponent::SetBoxExtent(const FVector& InBoxExtent, bool bUpdateOverlaps) {
    BoxExtent = InBoxExtent.GetAbs();
    UpdateBounds();
    if (bUpdateOverlaps) {
        SyncCollisionBody();
    }
}

FVector UBoxComponent::GetScaledBoxExtent() const {
    return BoxExtent * GetComponentScale().GetAbs();
}

void UBoxComponent::UpdateBounds() {
    const FTransform xf = GetComponentTransform();
    const double xs[2] = {-BoxExtent.X, BoxExtent.X};
    const double ys[2] = {-BoxExtent.Y, BoxExtent.Y};
    const double zs[2] = {-BoxExtent.Z, BoxExtent.Z};

    FBox world_box;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                world_box += xf.TransformPosition(FVector(xs[ix], ys[iy], zs[iz]));
            }
        }
    }
    Bounds = FBoxSphereBounds(world_box);
    bBoundsValid = world_box.IsValid != 0;
}

void UBoxComponent::SyncCollisionBody() {
    UWorld* W = GetWorld();
    if (!W) return;
    if (!IsCollisionEnabled()) {
        if (CollisionBodyId.IsValid()) {
            W->Collision.UpdateBodyState(CollisionBodyId, false, CollisionBlockMask);
        }
        return;
    }
    auto mesh = BuildBoxBvhMesh(BoxExtent);
    CollisionBodyId = W->Collision.AddOrUpdateBody(
        CollisionBodyId,
        std::move(mesh),
        GetComponentTransform(),
        true,
        CollisionBlockMask,
        this,
        GetOwner());
}

// ============================================================================
// USphereComponent (triangulated sphere BVH)
// ============================================================================

void USphereComponent::InitSphereRadius(float InSphereRadius) {
    SphereRadius = FMath::Max(0.01f, InSphereRadius);
    UpdateBounds();
    SyncCollisionBody();
}

void USphereComponent::SetSphereRadius(float InSphereRadius, bool bUpdateOverlaps) {
    SphereRadius = FMath::Max(0.01f, InSphereRadius);
    UpdateBounds();
    if (bUpdateOverlaps) {
        SyncCollisionBody();
    }
}

float USphereComponent::GetScaledSphereRadius() const {
    const FVector s = GetComponentScale().GetAbs();
    const double max_s = FMath::Max3(s.X, s.Y, s.Z);
    return static_cast<float>(static_cast<double>(SphereRadius) * max_s);
}

void USphereComponent::UpdateBounds() {
    const double r = static_cast<double>(GetScaledSphereRadius());
    const FVector center = GetComponentLocation();
    Bounds = FBoxSphereBounds(center, FVector(r, r, r), r);
    bBoundsValid = true;
}

void USphereComponent::SyncCollisionBody() {
    UWorld* W = GetWorld();
    if (!W) return;
    if (!IsCollisionEnabled()) {
        if (CollisionBodyId.IsValid()) {
            W->Collision.UpdateBodyState(CollisionBodyId, false, CollisionBlockMask);
        }
        return;
    }
    auto mesh = BuildSphereBvhMesh(static_cast<double>(SphereRadius));
    CollisionBodyId = W->Collision.AddOrUpdateBody(
        CollisionBodyId,
        std::move(mesh),
        GetComponentTransform(),
        true,
        CollisionBlockMask,
        this,
        GetOwner());
}

// ============================================================================
// UWidgetComponent
// ============================================================================

void UWidgetComponent::SetWidget(UUserWidget* InWidget) {
    Widget = InWidget;
    MarkRenderStateDirty();
}

void UWidgetComponent::SetDrawSize(const FVector2D& InDrawSize) {
    DrawSize.X = FMath::Max(1.0, InDrawSize.X);
    DrawSize.Y = FMath::Max(1.0, InDrawSize.Y);
    UpdateBounds();
    MarkRenderStateDirty();
}

void UWidgetComponent::SetWorldSpace(bool bInWorldSpace) {
    bWorldSpace = bInWorldSpace;
    UpdateBounds();
    MarkRenderStateDirty();
}

void UWidgetComponent::UpdateBounds() {
    const FTransform xf = GetComponentTransform();
    const double min_y = -Pivot.X * DrawSize.X;
    const double max_y = (1.0 - Pivot.X) * DrawSize.X;
    const double min_z = -Pivot.Y * DrawSize.Y;
    const double max_z = (1.0 - Pivot.Y) * DrawSize.Y;

    FBox world_box;
    world_box += xf.TransformPosition(FVector(-1.0, min_y, min_z));
    world_box += xf.TransformPosition(FVector( 1.0, max_y, min_z));
    world_box += xf.TransformPosition(FVector(-1.0, max_y, max_z));
    world_box += xf.TransformPosition(FVector( 1.0, min_y, max_z));
    Bounds = FBoxSphereBounds(world_box);
    bBoundsValid = world_box.IsValid != 0;
}

void UWidgetComponent::AddReferencedObjects(FReferenceCollector& Collector) {
    USceneComponent::AddReferencedObjects(Collector);
    if (Widget) Collector.AddReferencedObject(Widget);
}

// ============================================================================
// Hierarchical Gameplay Tags (UUIDv7-Interned)
// ============================================================================

namespace {

struct GameplayTagEntry {
    ooovio::Uuid7 tag_id;
    ooovio::Uuid7 parent_id;
    FString canonical_name;
    std::vector<ooovio::Uuid7> ancestor_ids; // ordered from root to self (inclusive)
};

class GameplayTagRegistry {
public:
    static GameplayTagRegistry& Get() {
        static GameplayTagRegistry inst;
        return inst;
    }

    FGameplayTag Intern(const FString& raw_path) {
        const FString trimmed = raw_path.TrimStartAndEnd();
        if (trimmed.IsEmpty()) return FGameplayTag();

        TArray<FString> segments;
        trimmed.ParseIntoArray(segments, TEXT("."), true);
        if (segments.IsEmpty()) return FGameplayTag();

        std::lock_guard<std::mutex> lk(mutex_);

        ooovio::Uuid7 parent_id = ooovio::Uuid7::Nil();
        std::vector<ooovio::Uuid7> chain;
        chain.reserve(static_cast<size_t>(segments.Num()));

        FString accum_canonical;
        std::string accum_key;
        FGameplayTag result;

        for (int32 i = 0; i < segments.Num(); ++i) {
            const FString seg = segments[i].TrimStartAndEnd();
            if (seg.IsEmpty()) continue;

            if (!accum_canonical.IsEmpty()) {
                accum_canonical += TEXT(".");
                accum_key.push_back('.');
            }
            accum_canonical += seg;
            accum_key += seg.ToLower().Std();

            auto it = key_to_id_.find(accum_key);
            if (it != key_to_id_.end()) {
                const auto& entry = id_to_entry_[it->second];
                parent_id = entry.tag_id;
                chain = entry.ancestor_ids;
                result.TagId = entry.tag_id;
                result.TagName = entry.canonical_name;
            } else {
                GameplayTagEntry entry;
                entry.tag_id = ooovio::Uuid7::New();
                entry.parent_id = parent_id;
                entry.canonical_name = accum_canonical;
                entry.ancestor_ids = chain;
                entry.ancestor_ids.push_back(entry.tag_id);

                key_to_id_.emplace(accum_key, entry.tag_id);
                parent_id = entry.tag_id;
                chain = entry.ancestor_ids;

                result.TagId = entry.tag_id;
                result.TagName = entry.canonical_name;
                id_to_entry_.emplace(entry.tag_id, std::move(entry));
            }
        }
        return result;
    }

    FGameplayTag FindById(const ooovio::Uuid7& id) const {
        if (!id.IsValid()) return FGameplayTag();
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = id_to_entry_.find(id);
        if (it == id_to_entry_.end()) return FGameplayTag();
        FGameplayTag out;
        out.TagId = it->second.tag_id;
        out.TagName = it->second.canonical_name;
        return out;
    }

    bool MatchesAncestor(const ooovio::Uuid7& child_id, const ooovio::Uuid7& parent_id) const {
        if (!child_id.IsValid() || !parent_id.IsValid()) return false;
        if (child_id == parent_id) return true;
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = id_to_entry_.find(child_id);
        if (it == id_to_entry_.end()) return false;
        const auto& ancestors = it->second.ancestor_ids;
        for (const auto& anc : ancestors) {
            if (anc == parent_id) return true;
        }
        return false;
    }

    FGameplayTag GetParent(const ooovio::Uuid7& id) const {
        if (!id.IsValid()) return FGameplayTag();
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = id_to_entry_.find(id);
        if (it == id_to_entry_.end() || !it->second.parent_id.IsValid()) return FGameplayTag();
        auto pit = id_to_entry_.find(it->second.parent_id);
        if (pit == id_to_entry_.end()) return FGameplayTag();
        FGameplayTag out;
        out.TagId = pit->second.tag_id;
        out.TagName = pit->second.canonical_name;
        return out;
    }

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, ooovio::Uuid7> key_to_id_;
    std::unordered_map<ooovio::Uuid7, GameplayTagEntry> id_to_entry_;
};

} // namespace

FGameplayTag::FGameplayTag(const TCHAR* InTagPath) {
    if (InTagPath && *InTagPath) {
        *this = RequestTag(FString(InTagPath));
    }
}

FGameplayTag::FGameplayTag(const FString& InTagPath) {
    if (!InTagPath.IsEmpty()) {
        *this = RequestTag(InTagPath);
    }
}

FGameplayTag FGameplayTag::RequestTag(const FString& TagPath) {
    return GameplayTagRegistry::Get().Intern(TagPath);
}

FGameplayTag FGameplayTag::RequestTag(const TCHAR* TagPath) {
    return TagPath ? GameplayTagRegistry::Get().Intern(FString(TagPath)) : FGameplayTag();
}

FGameplayTag FGameplayTag::FindTagById(const ooovio::Uuid7& InTagId) {
    return GameplayTagRegistry::Get().FindById(InTagId);
}

bool FGameplayTag::MatchesTag(const FGameplayTag& ParentTag) const {
    return GameplayTagRegistry::Get().MatchesAncestor(TagId, ParentTag.TagId);
}

FGameplayTag FGameplayTag::GetParentTag() const {
    return GameplayTagRegistry::Get().GetParent(TagId);
}

// ============================================================================
// FGameplayTagContainer
// ============================================================================

void FGameplayTagContainer::AddTag(const FGameplayTag& Tag) {
    if (!Tag.IsValid()) return;
    if (TagIds_.insert(Tag.TagId).second) {
        Tags_.push_back(Tag);
    }
}

void FGameplayTagContainer::AppendTags(const FGameplayTagContainer& Other) {
    for (const FGameplayTag& t : Other.Tags_) {
        AddTag(t);
    }
}

bool FGameplayTagContainer::RemoveTag(const FGameplayTag& Tag) {
    if (!Tag.IsValid()) return false;
    if (TagIds_.erase(Tag.TagId) == 0) return false;
    for (auto it = Tags_.begin(); it != Tags_.end(); ++it) {
        if (it->TagId == Tag.TagId) {
            Tags_.erase(it);
            break;
        }
    }
    return true;
}

void FGameplayTagContainer::Reset() {
    Tags_.clear();
    TagIds_.clear();
}

bool FGameplayTagContainer::HasTagExact(const FGameplayTag& Tag) const {
    return Tag.IsValid() && TagIds_.find(Tag.TagId) != TagIds_.end();
}

bool FGameplayTagContainer::HasTag(const FGameplayTag& Tag) const {
    if (!Tag.IsValid()) return false;
    if (TagIds_.find(Tag.TagId) != TagIds_.end()) return true;
    for (const FGameplayTag& t : Tags_) {
        if (t.MatchesTag(Tag)) return true;
    }
    return false;
}

bool FGameplayTagContainer::HasAll(const FGameplayTagContainer& Other) const {
    for (const FGameplayTag& req : Other.Tags_) {
        if (!HasTag(req)) return false;
    }
    return true;
}

bool FGameplayTagContainer::HasAny(const FGameplayTagContainer& Other) const {
    for (const FGameplayTag& q : Other.Tags_) {
        if (HasTag(q)) return true;
    }
    return false;
}

bool FGameplayTagContainer::HasAllExact(const FGameplayTagContainer& Other) const {
    for (const FGameplayTag& req : Other.Tags_) {
        if (!HasTagExact(req)) return false;
    }
    return true;
}

bool FGameplayTagContainer::HasAnyExact(const FGameplayTagContainer& Other) const {
    for (const FGameplayTag& q : Other.Tags_) {
        if (HasTagExact(q)) return true;
    }
    return false;
}

// ============================================================================
// VioGAS â€” UVioAttributeSet, UVioGameplayAbility, UVioAbilitySystemComponent
// ============================================================================

ooovio::Uuid7 UVioAttributeSet::RegisterAttribute(float InitialValue,
                                                  float MinValue,
                                                  float MaxValue,
                                                  const FString& DebugName) {
    const ooovio::Uuid7 id = ooovio::Uuid7::New();
    RegisterAttributeWithId(id, InitialValue, MinValue, MaxValue, DebugName);
    return id;
}

bool UVioAttributeSet::RegisterAttributeWithId(const ooovio::Uuid7& AttributeId,
                                               float InitialValue,
                                               float MinValue,
                                               float MaxValue,
                                               const FString& DebugName) {
    if (!AttributeId.IsValid()) return false;
    FVioAttribute attr(AttributeId, InitialValue, MinValue, MaxValue, DebugName);
    Attributes_[AttributeId] = std::move(attr);
    return true;
}

FVioAttribute* UVioAttributeSet::FindAttribute(const ooovio::Uuid7& AttributeId) {
    auto it = Attributes_.find(AttributeId);
    return it != Attributes_.end() ? &it->second : nullptr;
}

const FVioAttribute* UVioAttributeSet::FindAttribute(const ooovio::Uuid7& AttributeId) const {
    auto it = Attributes_.find(AttributeId);
    return it != Attributes_.end() ? &it->second : nullptr;
}

float UVioAttributeSet::GetBaseValue(const ooovio::Uuid7& AttributeId) const {
    const FVioAttribute* attr = FindAttribute(AttributeId);
    return attr ? attr->BaseValue : 0.0f;
}

float UVioAttributeSet::GetCurrentValue(const ooovio::Uuid7& AttributeId) const {
    const FVioAttribute* attr = FindAttribute(AttributeId);
    return attr ? attr->CurrentValue : 0.0f;
}

void UVioAttributeSet::SetBaseValue(const ooovio::Uuid7& AttributeId, float NewValue) {
    if (FVioAttribute* attr = FindAttribute(AttributeId)) {
        attr->BaseValue = FMath::Clamp(NewValue, attr->MinValue, attr->MaxValue);
        attr->CurrentValue = FMath::Clamp(attr->CurrentValue, attr->MinValue, attr->MaxValue);
    }
}

void UVioAttributeSet::SetCurrentValue(const ooovio::Uuid7& AttributeId, float NewValue) {
    if (FVioAttribute* attr = FindAttribute(AttributeId)) {
        attr->CurrentValue = FMath::Clamp(NewValue, attr->MinValue, attr->MaxValue);
    }
}

bool UVioGameplayAbility::CanActivate(const UVioAbilitySystemComponent* ASC) const {
    if (!ASC) return false;
    const FGameplayTagContainer owned = ASC->GetOwnedTags();
    if (!ActivationRequiredTags.IsEmpty() && !owned.HasAll(ActivationRequiredTags)) {
        return false;
    }
    if (!ActivationBlockedTags.IsEmpty() && owned.HasAny(ActivationBlockedTags)) {
        return false;
    }
    if (CostAttribute.IsValid() && CostAmount > 0.0f) {
        const UVioAttributeSet* set = ASC->GetAttributeSet();
        if (!set) return false;
        const FVioAttribute* attr = set->FindAttribute(CostAttribute);
        if (!attr || attr->CurrentValue + 1e-5f < CostAmount) {
            return false;
        }
    }
    return true;
}

void UVioGameplayAbility::ActivateAbility(UVioAbilitySystemComponent* ASC) {
    if (!ASC) return;
    ++ActivationCount;
    for (const FVioGameplayEffect& eff : OnActivateEffects) {
        ASC->ApplyEffect(eff);
    }
    if (OnActivatedCallback) {
        OnActivatedCallback(ASC, this);
    }
}

UVioAbilitySystemComponent::UVioAbilitySystemComponent() {
    AttributeSet = NewObject<UVioAttributeSet>(this);
}

UVioAttributeSet* UVioAbilitySystemComponent::GetOrCreateAttributeSet() {
    if (!AttributeSet) {
        AttributeSet = NewObject<UVioAttributeSet>(this);
    }
    return AttributeSet;
}

void UVioAbilitySystemComponent::AddLooseTag(const FGameplayTag& Tag) {
    LooseTags_.AddTag(Tag);
}

void UVioAbilitySystemComponent::RemoveLooseTag(const FGameplayTag& Tag) {
    LooseTags_.RemoveTag(Tag);
}

FGameplayTagContainer UVioAbilitySystemComponent::GetOwnedTags() const {
    FGameplayTagContainer result = LooseTags_;
    for (const auto& kv : ActiveEffects_) {
        result.AppendTags(kv.second.Spec.GrantedTags);
    }
    return result;
}

bool UVioAbilitySystemComponent::HasMatchingTag(const FGameplayTag& Tag) const {
    return GetOwnedTags().HasTag(Tag);
}

void UVioAbilitySystemComponent::ApplyModifierListToBase(const TArray<FVioAttributeModifier>& Modifiers) {
    UVioAttributeSet* set = GetOrCreateAttributeSet();
    for (const FVioAttributeModifier& mod : Modifiers) {
        FVioAttribute* attr = set->FindAttribute(mod.AttributeId);
        if (!attr) continue;
        switch (mod.Op) {
            case EVioModifierOp::Additive:
                attr->BaseValue += mod.Magnitude;
                break;
            case EVioModifierOp::Multiplicative:
                attr->BaseValue *= mod.Magnitude;
                break;
            case EVioModifierOp::Override:
                attr->BaseValue = mod.Magnitude;
                break;
        }
        attr->BaseValue = FMath::Clamp(attr->BaseValue, attr->MinValue, attr->MaxValue);
    }
}

ooovio::Uuid7 UVioAbilitySystemComponent::ApplyEffect(const FVioGameplayEffect& Effect) {
    const FGameplayTagContainer owned = GetOwnedTags();
    if (!Effect.ApplicationRequiredTags.IsEmpty() && !owned.HasAll(Effect.ApplicationRequiredTags)) {
        return ooovio::Uuid7::Nil();
    }
    if (!Effect.ApplicationBlockedTags.IsEmpty() && owned.HasAny(Effect.ApplicationBlockedTags)) {
        return ooovio::Uuid7::Nil();
    }

    if (Effect.DurationPolicy == EVioEffectDuration::Instant) {
        ApplyModifierListToBase(Effect.Modifiers);
        RecalculateAttributes();
        return ooovio::Uuid7::New();
    }

    FVioActiveGameplayEffect active;
    active.HandleId = ooovio::Uuid7::New();
    active.Spec = Effect;
    active.TimeRemaining = (Effect.DurationPolicy == EVioEffectDuration::HasDuration)
        ? FMath::Max(0.0f, Effect.DurationSeconds)
        : std::numeric_limits<float>::infinity();
    active.PeriodTimer = 0.0f;

    const ooovio::Uuid7 handle = active.HandleId;
    ActiveEffects_.emplace(handle, std::move(active));
    RecalculateAttributes();
    return handle;
}

bool UVioAbilitySystemComponent::RemoveActiveEffect(const ooovio::Uuid7& HandleId) {
    if (ActiveEffects_.erase(HandleId) == 0) return false;
    RecalculateAttributes();
    return true;
}

ooovio::Uuid7 UVioAbilitySystemComponent::GrantAbility(UVioGameplayAbility* Ability) {
    if (!Ability) return ooovio::Uuid7::Nil();
    if (!Ability->AbilityId.IsValid()) {
        Ability->AbilityId = ooovio::Uuid7::New();
    }
    GrantedAbilities_[Ability->AbilityId] = Ability;
    return Ability->AbilityId;
}

bool UVioAbilitySystemComponent::RevokeAbility(const ooovio::Uuid7& AbilityId) {
    AbilityCooldowns_.erase(AbilityId);
    return GrantedAbilities_.erase(AbilityId) > 0;
}

UVioGameplayAbility* UVioAbilitySystemComponent::FindAbility(const ooovio::Uuid7& AbilityId) const {
    auto it = GrantedAbilities_.find(AbilityId);
    return it != GrantedAbilities_.end() ? it->second : nullptr;
}

float UVioAbilitySystemComponent::GetAbilityCooldownRemaining(const ooovio::Uuid7& AbilityId) const {
    auto it = AbilityCooldowns_.find(AbilityId);
    return it != AbilityCooldowns_.end() ? std::max(0.0f, it->second) : 0.0f;
}

bool UVioAbilitySystemComponent::CanActivateAbility(const ooovio::Uuid7& AbilityId) const {
    UVioGameplayAbility* ability = FindAbility(AbilityId);
    if (!ability) return false;
    if (GetAbilityCooldownRemaining(AbilityId) > 0.0f) return false;
    return ability->CanActivate(this);
}

bool UVioAbilitySystemComponent::TryActivateAbility(const ooovio::Uuid7& AbilityId) {
    if (!CanActivateAbility(AbilityId)) return false;
    UVioGameplayAbility* ability = FindAbility(AbilityId);
    if (!ability) return false;

    // Deduct resource cost
    if (ability->CostAttribute.IsValid() && ability->CostAmount > 0.0f) {
        UVioAttributeSet* set = GetOrCreateAttributeSet();
        if (FVioAttribute* attr = set->FindAttribute(ability->CostAttribute)) {
            attr->BaseValue = FMath::Clamp(attr->BaseValue - ability->CostAmount, attr->MinValue, attr->MaxValue);
            RecalculateAttributes();
        }
    }

    // Start cooldown
    if (ability->CooldownSeconds > 0.0f) {
        AbilityCooldowns_[AbilityId] = ability->CooldownSeconds;
    }

    ability->ActivateAbility(this);
    return true;
}

void UVioAbilitySystemComponent::Tick(float DeltaSeconds) {
    if (DeltaSeconds <= 0.0f) return;

    // Advance ability cooldowns
    for (auto it = AbilityCooldowns_.begin(); it != AbilityCooldowns_.end();) {
        it->second -= DeltaSeconds;
        if (it->second <= 0.0f) {
            it = AbilityCooldowns_.erase(it);
        } else {
            ++it;
        }
    }

    // Advance active effects (periodic ticks + expiration)
    std::vector<ooovio::Uuid7> expired;
    for (auto& kv : ActiveEffects_) {
        FVioActiveGameplayEffect& eff = kv.second;
        const float step_dt = (eff.Spec.DurationPolicy == EVioEffectDuration::HasDuration)
            ? std::min(DeltaSeconds, eff.TimeRemaining)
            : DeltaSeconds;

        if (eff.Spec.PeriodSeconds > 0.0f && step_dt > 0.0f) {
            eff.PeriodTimer += step_dt;
            while (eff.PeriodTimer + 1e-6f >= eff.Spec.PeriodSeconds) {
                eff.PeriodTimer -= eff.Spec.PeriodSeconds;
                ApplyModifierListToBase(eff.Spec.Modifiers);
            }
        }

        if (eff.Spec.DurationPolicy == EVioEffectDuration::HasDuration) {
            eff.TimeRemaining -= DeltaSeconds;
            if (eff.TimeRemaining <= 0.0f) {
                expired.push_back(kv.first);
            }
        }
    }

    for (const auto& id : expired) {
        ActiveEffects_.erase(id);
    }

    RecalculateAttributes();
}

void UVioAbilitySystemComponent::RecalculateAttributes() {
    UVioAttributeSet* set = GetOrCreateAttributeSet();
    for (auto& kv : set->GetAttributesMutable()) {
        const ooovio::Uuid7& attr_id = kv.first;
        FVioAttribute& attr = kv.second;

        float add_sum = 0.0f;
        float mul_prod = 1.0f;
        bool has_override = false;
        float override_val = 0.0f;

        for (const auto& eff_kv : ActiveEffects_) {
            const FVioGameplayEffect& spec = eff_kv.second.Spec;
            // Periodic effects mutate BaseValue directly on ticks; non-periodic effects are continuous modifiers
            if (spec.PeriodSeconds > 0.0f) continue;

            for (const FVioAttributeModifier& mod : spec.Modifiers) {
                if (mod.AttributeId != attr_id) continue;
                switch (mod.Op) {
                    case EVioModifierOp::Additive:
                        add_sum += mod.Magnitude;
                        break;
                    case EVioModifierOp::Multiplicative:
                        mul_prod *= mod.Magnitude;
                        break;
                    case EVioModifierOp::Override:
                        has_override = true;
                        override_val = mod.Magnitude;
                        break;
                }
            }
        }

        const float computed = has_override ? override_val : ((attr.BaseValue + add_sum) * mul_prod);
        attr.CurrentValue = FMath::Clamp(computed, attr.MinValue, attr.MaxValue);
    }
}

void UVioAbilitySystemComponent::AddReferencedObjects(FReferenceCollector& Collector) {
    UActorComponent::AddReferencedObjects(Collector);
    if (AttributeSet) Collector.AddReferencedObject(AttributeSet);
    for (const auto& kv : GrantedAbilities_) {
        if (kv.second) Collector.AddReferencedObject(kv.second);
    }
}

// ============================================================================
// GAS Extensions: UAttributeSet, UGameplayCueManager, UGameplayAbility,
// UAbilityTask_WaitDelay, UAbilityTask_PlayMontageAndWait, UAbilitySystemComponent
// ============================================================================

void UAttributeSet::PreAttributeChange(const FName& AttributeName, float& NewValue) {
    (void)AttributeName;
    (void)NewValue;
}

void UAttributeSet::PostGameplayEffectExecute(const FGameplayEffectModCallbackData& Data) {
    (void)Data;
}

UGameplayCueManager& UGameplayCueManager::Get() {
    static UGameplayCueManager* Instance = []() {
        auto* mgr = NewObject<UGameplayCueManager>(nullptr, TEXT("GlobalGameplayCueManager"));
        mgr->AddToRoot();
        return mgr;
    }();
    return *Instance;
}

ooovio::Uuid7 UGameplayCueManager::RegisterCueHandler(const FGameplayTag& CueTag, CueHandlerFn Handler) {
    if (!CueTag.IsValid() || !Handler) return ooovio::Uuid7::Nil();
    CueHandlerEntry entry;
    entry.HandlerId = ooovio::Uuid7::New();
    entry.CueTag = CueTag;
    entry.Callback = std::move(Handler);
    const ooovio::Uuid7 id = entry.HandlerId;
    Handlers_.emplace(id, std::move(entry));
    return id;
}

bool UGameplayCueManager::UnregisterCueHandler(const ooovio::Uuid7& HandlerId) {
    if (!HandlerId.IsValid()) return false;
    return Handlers_.erase(HandlerId) > 0;
}

int32 UGameplayCueManager::HandleGameplayCue(AActor* TargetActor,
                                             const FGameplayTag& CueTag,
                                             EGameplayCueEvent EventType,
                                             const FGameplayCueParameters& Parameters) {
    if (!CueTag.IsValid()) return 0;
    std::vector<CueHandlerEntry> matched;
    for (const auto& kv : Handlers_) {
        if (CueTag.MatchesTag(kv.second.CueTag)) {
            matched.push_back(kv.second);
        }
    }
    std::sort(matched.begin(), matched.end(), [](const CueHandlerEntry& a, const CueHandlerEntry& b) {
        return a.HandlerId < b.HandlerId;
    });
    FGameplayCueParameters params = Parameters;
    if (!params.OriginalTag.IsValid()) params.OriginalTag = CueTag;
    int32 invoked = 0;
    for (const auto& entry : matched) {
        if (entry.Callback) {
            entry.Callback(TargetActor, CueTag, EventType, params);
            ++invoked;
        }
    }
    return invoked;
}

void UGameplayCueManager::ClearHandlers() {
    Handlers_.clear();
}

bool UGameplayAbility::CheckCost(const FGameplayAbilitySpecHandle Handle,
                                 const FGameplayAbilityActorInfo* ActorInfo) const {
    (void)Handle;
    if (!CostGameplayEffect) return true;
    if (!ActorInfo || !ActorInfo->AbilitySystemComponent) return false;
    const UAbilitySystemComponent* asc = ActorInfo->AbilitySystemComponent;
    for (const FGameplayModifierInfo& mod : CostGameplayEffect->Modifiers) {
        if (mod.ModifierOp == EGameplayModOp::Additive && mod.Magnitude < 0.0f) {
            const float cur = asc->GetNumericAttribute(mod.AttributeName);
            if (cur + mod.Magnitude < -1e-4f) {
                return false;
            }
        }
    }
    return true;
}

bool UGameplayAbility::CheckCooldown(const FGameplayAbilitySpecHandle Handle,
                                     const FGameplayAbilityActorInfo* ActorInfo) const {
    (void)Handle;
    if (!CooldownGameplayEffect || CooldownGameplayEffect->GrantedTags.IsEmpty()) return true;
    if (!ActorInfo || !ActorInfo->AbilitySystemComponent) return false;
    const FGameplayTagContainer owned = ActorInfo->AbilitySystemComponent->GetOwnedGameplayTags();
    return !owned.HasAny(CooldownGameplayEffect->GrantedTags);
}

bool UGameplayAbility::CanActivateAbility(const FGameplayAbilitySpecHandle Handle,
                                          const FGameplayAbilityActorInfo* ActorInfo) const {
    if (!ActorInfo || !ActorInfo->AbilitySystemComponent) return false;
    const FGameplayTagContainer owned = ActorInfo->AbilitySystemComponent->GetOwnedGameplayTags();
    if (!ActivationRequiredTags.IsEmpty() && !owned.HasAll(ActivationRequiredTags)) return false;
    if (!ActivationBlockedTags.IsEmpty() && owned.HasAny(ActivationBlockedTags)) return false;
    if (!CheckCooldown(Handle, ActorInfo)) return false;
    if (!CheckCost(Handle, ActorInfo)) return false;
    return true;
}

bool UGameplayAbility::CommitAbility(const FGameplayAbilitySpecHandle Handle,
                                     const FGameplayAbilityActorInfo* ActorInfo,
                                     const FGameplayAbilityActivationInfo ActivationInfo) {
    (void)ActivationInfo;
    if (!ActorInfo || !ActorInfo->AbilitySystemComponent) return false;
    if (!CheckCooldown(Handle, ActorInfo) || !CheckCost(Handle, ActorInfo)) return false;
    UAbilitySystemComponent* asc = ActorInfo->AbilitySystemComponent;
    if (CostGameplayEffect) {
        asc->ApplyGameplayEffectToSelf(CostGameplayEffect, 1.0f);
    }
    if (CooldownGameplayEffect) {
        asc->ApplyGameplayEffectToSelf(CooldownGameplayEffect, 1.0f);
    }
    return true;
}

void UGameplayAbility::ActivateAbility(const FGameplayAbilitySpecHandle Handle,
                                       const FGameplayAbilityActorInfo* ActorInfo,
                                       const FGameplayAbilityActivationInfo ActivationInfo) {
    CurrentSpecHandle = Handle;
    if (ActorInfo) CurrentActorInfo = *ActorInfo;
    CurrentActivationInfo = ActivationInfo;
    bIsActive = true;
    ++ActivationCount;

    if (UAbilitySystemComponent* asc = CurrentActorInfo.AbilitySystemComponent) {
        if (!CancelAbilitiesWithTag.IsEmpty()) {
            asc->CancelAbilities(&CancelAbilitiesWithTag);
        }
        asc->OwnedTags.AppendTags(ActivationOwnedTags);
        if (FGameplayAbilitySpec* spec = asc->FindAbilitySpecFromHandle(Handle)) {
            spec->bActive = true;
            spec->ActivationInfo = ActivationInfo;
        }
    }

    if (OnActivatedCallback) {
        OnActivatedCallback(this, Handle, &CurrentActorInfo);
    }
}

void UGameplayAbility::EndAbility(const FGameplayAbilitySpecHandle Handle,
                                  const FGameplayAbilityActorInfo* ActorInfo,
                                  const FGameplayAbilityActivationInfo ActivationInfo,
                                  bool bReplicateEndAbility,
                                  bool bWasCancelled) {
    (void)ActivationInfo;
    (void)bReplicateEndAbility;
    if (!bIsActive) return;
    bIsActive = false;
    ++EndCount;

    UAbilitySystemComponent* asc = (ActorInfo && ActorInfo->AbilitySystemComponent)
        ? ActorInfo->AbilitySystemComponent
        : CurrentActorInfo.AbilitySystemComponent;

    if (asc) {
        asc->OwnedTags.RemoveTags(ActivationOwnedTags);
        if (FGameplayAbilitySpec* spec = asc->FindAbilitySpecFromHandle(Handle)) {
            spec->bActive = false;
        }
        asc->EndTasksForAbility(AbilityId, bWasCancelled);
    }

    if (OnEndedCallback) {
        OnEndedCallback(this, bWasCancelled);
    }
}

void UGameplayAbility::CancelAbility(const FGameplayAbilitySpecHandle Handle,
                                     const FGameplayAbilityActorInfo* ActorInfo,
                                     const FGameplayAbilityActivationInfo ActivationInfo,
                                     bool bReplicateCancelAbility) {
    if (!bIsActive) return;
    ++CancelCount;
    EndAbility(Handle, ActorInfo, ActivationInfo, bReplicateCancelAbility, true);
}

void UGameplayAbility::AddReferencedObjects(FReferenceCollector& Collector) {
    UObject::AddReferencedObjects(Collector);
    if (CostGameplayEffect) Collector.AddReferencedObject(CostGameplayEffect);
    if (CooldownGameplayEffect) Collector.AddReferencedObject(CooldownGameplayEffect);
}

void UAbilityTask::ReadyForActivation() {
    if (!AbilitySystemComponent && Ability) {
        AbilitySystemComponent = Ability->GetAbilitySystemComponentFromActorInfo();
    }
    Activate();
}

void UAbilityTask::Activate() {
    bIsActive = true;
    bIsFinished = false;
    if (AbilitySystemComponent) {
        AbilitySystemComponent->RegisterActiveTask(this);
    }
}

void UAbilityTask::EndTask() {
    bIsActive = false;
    bIsFinished = true;
    if (AbilitySystemComponent) {
        AbilitySystemComponent->UnregisterActiveTask(TaskId);
    }
}

void UAbilityTask::OnAbilityEnded(bool bWasCancelled) {
    (void)bWasCancelled;
    EndTask();
}

void UAbilityTask::AddReferencedObjects(FReferenceCollector& Collector) {
    UObject::AddReferencedObjects(Collector);
    if (Ability) Collector.AddReferencedObject(Ability);
    if (AbilitySystemComponent) Collector.AddReferencedObject(AbilitySystemComponent);
}

UAbilityTask_WaitDelay* UAbilityTask_WaitDelay::WaitDelay(UGameplayAbility* OwningAbility, float Time) {
    auto* task = NewObject<UAbilityTask_WaitDelay>(OwningAbility);
    task->Ability = OwningAbility;
    task->AbilitySystemComponent = OwningAbility ? OwningAbility->GetAbilitySystemComponentFromActorInfo() : nullptr;
    task->TargetDelay = FMath::Max(0.0f, Time);
    task->ElapsedTime = 0.0f;
    return task;
}

void UAbilityTask_WaitDelay::Activate() {
    UAbilityTask::Activate();
    ElapsedTime = 0.0f;
    if (TargetDelay <= 0.0f) {
        auto cb = OnFinish;
        EndTask();
        if (cb) cb();
    }
}

void UAbilityTask_WaitDelay::TickTask(float DeltaTime) {
    if (!bIsActive || bIsFinished || DeltaTime <= 0.0f) return;
    ElapsedTime += DeltaTime;
    if (ElapsedTime + 1e-6f >= TargetDelay) {
        auto cb = OnFinish;
        EndTask();
        if (cb) cb();
    }
}

UAbilityTask_PlayMontageAndWait* UAbilityTask_PlayMontageAndWait::CreatePlayMontageAndWaitProxy(
    UGameplayAbility* OwningAbility,
    FName TaskInstanceName,
    UAnimMontage* MontageToPlay,
    float Rate,
    const ooovio::Uuid7& StartSectionId) {
    auto* task = NewObject<UAbilityTask_PlayMontageAndWait>(OwningAbility);
    task->Ability = OwningAbility;
    task->AbilitySystemComponent = OwningAbility ? OwningAbility->GetAbilitySystemComponentFromActorInfo() : nullptr;
    task->InstanceName = TaskInstanceName;
    task->MontageToPlay = MontageToPlay;
    task->PlayRate = Rate;
    task->StartSectionId = StartSectionId;
    return task;
}

void UAbilityTask_PlayMontageAndWait::Activate() {
    UAbilityTask::Activate();
    bBlendOutTriggered = false;
    if (!MontageToPlay) {
        auto cb = OnCancelled;
        EndTask();
        if (cb) cb();
        return;
    }
    PlayState = PlayMontage(MontageToPlay, PlayRate, StartSectionId);
    if (!PlayState.bPlaying) {
        auto cb = OnCancelled;
        EndTask();
        if (cb) cb();
    }
}

void UAbilityTask_PlayMontageAndWait::TickTask(float DeltaTime) {
    if (!bIsActive || bIsFinished || DeltaTime <= 0.0f) return;
    USkeletalMeshComponent* sk = Ability ? Ability->CurrentActorInfo.SkeletalMeshComponent : nullptr;
    AdvanceMontage(PlayState, DeltaTime, sk);
    if (PlayState.bBlendingOut && !bBlendOutTriggered) {
        bBlendOutTriggered = true;
        if (OnBlendOut) OnBlendOut();
    }
    if (!PlayState.bPlaying) {
        if (!bBlendOutTriggered) {
            bBlendOutTriggered = true;
            if (OnBlendOut) OnBlendOut();
        }
        auto cb = OnCompleted;
        EndTask();
        if (cb) cb();
    }
}

void UAbilityTask_PlayMontageAndWait::OnAbilityEnded(bool bWasCancelled) {
    if (!bIsActive || bIsFinished) return;
    USkeletalMeshComponent* sk = Ability ? Ability->CurrentActorInfo.SkeletalMeshComponent : nullptr;
    StopMontage(PlayState, true, sk);
    auto cb = bWasCancelled ? OnCancelled : OnInterrupted;
    EndTask();
    if (cb) cb();
}

void UAbilityTask_PlayMontageAndWait::Interrupt() {
    if (!bIsActive || bIsFinished) return;
    USkeletalMeshComponent* sk = Ability ? Ability->CurrentActorInfo.SkeletalMeshComponent : nullptr;
    StopMontage(PlayState, true, sk);
    auto cb = OnInterrupted;
    EndTask();
    if (cb) cb();
}

void UAbilityTask_PlayMontageAndWait::AddReferencedObjects(FReferenceCollector& Collector) {
    UAbilityTask::AddReferencedObjects(Collector);
    if (MontageToPlay) Collector.AddReferencedObject(MontageToPlay);
}

void UAbilitySystemComponent::InitAbilityActorInfo(AActor* InOwnerActor, AActor* InAvatarActor) {
    AbilityActorInfo.OwnerActor = InOwnerActor;
    AbilityActorInfo.AvatarActor = InAvatarActor ? InAvatarActor : InOwnerActor;
    AbilityActorInfo.AbilitySystemComponent = this;
    AbilityActorInfo.SkeletalMeshComponent = AbilityActorInfo.AvatarActor
        ? AbilityActorInfo.AvatarActor->FindComponentByClass<USkeletalMeshComponent>()
        : nullptr;
}

void UAbilitySystemComponent::AddAttributeSetSubobject(UAttributeSet* AttributeSet) {
    if (!AttributeSet) return;
    AttributeSet->OwningAbilitySystemComponent = this;
    for (UAttributeSet* existing : SpawnedAttributes) {
        if (existing && existing->AttributeSetId == AttributeSet->AttributeSetId) return;
    }
    SpawnedAttributes.Add(AttributeSet);
}

void UAbilitySystemComponent::SetNumericAttributeBase(FName AttributeName, float NewValue) {
    float adjusted = NewValue;
    for (UAttributeSet* set : SpawnedAttributes) {
        if (set) set->PreAttributeChange(AttributeName, adjusted);
    }
    Attributes[AttributeName.ToString().Std()] = adjusted;
}

float UAbilitySystemComponent::GetNumericAttribute(FName AttributeName) const {
    auto it = Attributes.find(AttributeName.ToString().Std());
    return it != Attributes.end() ? it->second : 0.0f;
}

void UAbilitySystemComponent::AddLooseGameplayTag(const FGameplayTag& Tag) {
    LooseTags_.AddTag(Tag);
    OwnedTags.AddTag(Tag);
}

void UAbilitySystemComponent::RemoveLooseGameplayTag(const FGameplayTag& Tag) {
    LooseTags_.RemoveTag(Tag);
    OwnedTags.RemoveTag(Tag);
}

FGameplayTagContainer UAbilitySystemComponent::GetOwnedGameplayTags() const {
    FGameplayTagContainer out = OwnedTags;
    out.AppendTags(LooseTags_);
    for (const FGameplayEffectSpec& spec : ActiveEffects) {
        if (spec.Def) out.AppendTags(spec.Def->GrantedTags);
        out.AppendTags(spec.DynamicGrantedTags);
    }
    for (const auto& kv : ActivatableAbilities) {
        if (kv.second.bActive && kv.second.Ability) {
            out.AppendTags(kv.second.Ability->ActivationOwnedTags);
        }
    }
    return out;
}

bool UAbilitySystemComponent::HasMatchingGameplayTag(const FGameplayTag& Tag) const {
    return GetOwnedGameplayTags().HasTag(Tag);
}

ooovio::Uuid7 UAbilitySystemComponent::ApplyGameplayEffectToSelf(const UGameplayEffect* Effect, float Level) {
    if (!Effect) return ooovio::Uuid7::Nil();
    FGameplayEffectSpec spec;
    spec.Def = Effect;
    spec.Level = Level;
    spec.Duration = Effect->DurationMagnitude;
    spec.RemainingTime = Effect->DurationMagnitude;

    for (const auto& Mod : Effect->Modifiers) {
        std::string key = Mod.AttributeName.ToString().Std();
        const float old_val = Attributes[key];
        float next_val = old_val;
        const float mag = (Mod.ModifierOp == EGameplayModOp::Additive) ? (Mod.Magnitude * Level) : Mod.Magnitude;
        switch (Mod.ModifierOp) {
            case EGameplayModOp::Additive:       next_val += mag; break;
            case EGameplayModOp::Multiplicative: next_val *= mag; break;
            case EGameplayModOp::Division:       if (std::fabs(mag) > 1e-6f) next_val /= mag; break;
            case EGameplayModOp::Override:       next_val = mag; break;
        }
        for (UAttributeSet* set : SpawnedAttributes) {
            if (set) set->PreAttributeChange(Mod.AttributeName, next_val);
        }
        Attributes[key] = next_val;

        FGameplayEffectModCallbackData cb_data;
        cb_data.Effect = Effect;
        cb_data.EffectSpec = spec;
        cb_data.EvaluatedAttributeName = Mod.AttributeName;
        cb_data.ModifierOp = Mod.ModifierOp;
        cb_data.EvaluatedMagnitude = mag;
        cb_data.OldValue = old_val;
        cb_data.NewValue = next_val;
        cb_data.Target = this;
        for (UAttributeSet* set : SpawnedAttributes) {
            if (set) set->PostGameplayEffectExecute(cb_data);
        }
    }

    OwnedTags.AppendTags(Effect->GrantedTags);
    if (Effect->DurationPolicy != EGameplayEffectDurationType::Instant) {
        ActiveEffects.Add(spec);
    }
    return spec.SpecId;
}

bool UAbilitySystemComponent::RemoveActiveGameplayEffect(const ooovio::Uuid7& SpecId) {
    for (int32 i = ActiveEffects.Num() - 1; i >= 0; --i) {
        if (ActiveEffects[i].SpecId == SpecId) {
            const UGameplayEffect* def = ActiveEffects[i].Def;
            ActiveEffects.RemoveAt(i);
            if (def && !def->GrantedTags.IsEmpty()) {
                for (const FGameplayTag& t : def->GrantedTags.GetTags()) {
                    bool still_held = LooseTags_.HasTagExact(t);
                    if (!still_held) {
                        for (const auto& rem : ActiveEffects) {
                            if (rem.Def && rem.Def->GrantedTags.HasTagExact(t)) { still_held = true; break; }
                        }
                    }
                    if (!still_held) OwnedTags.RemoveTag(t);
                }
            }
            return true;
        }
    }
    return false;
}

void UAbilitySystemComponent::TickEffects(float DeltaSeconds) {
    if (DeltaSeconds <= 0.0f) return;
    for (int32 i = ActiveEffects.Num() - 1; i >= 0; --i) {
        auto& eff = ActiveEffects[i];
        if (eff.Def && eff.Def->DurationPolicy == EGameplayEffectDurationType::HasDuration) {
            eff.RemainingTime -= DeltaSeconds;
            if (eff.RemainingTime <= 0.0f) {
                const ooovio::Uuid7 expired_id = eff.SpecId;
                RemoveActiveGameplayEffect(expired_id);
            }
        }
    }
}

FGameplayAbilitySpecHandle UAbilitySystemComponent::GiveAbility(UGameplayAbility* Ability, int32 Level) {
    if (!Ability) return FGameplayAbilitySpecHandle();
    FGameplayAbilitySpec spec;
    spec.Handle = FGameplayAbilitySpecHandle(ooovio::Uuid7::New());
    spec.Ability = Ability;
    spec.Level = FMath::Max(1, Level);
    spec.bActive = false;
    const FGameplayAbilitySpecHandle h = spec.Handle;
    ActivatableAbilities.emplace(h.HandleId, std::move(spec));
    return h;
}

bool UAbilitySystemComponent::ClearAbility(const FGameplayAbilitySpecHandle& Handle) {
    if (!Handle.IsValid()) return false;
    CancelAbilityHandle(Handle);
    return ActivatableAbilities.erase(Handle.HandleId) > 0;
}

FGameplayAbilitySpec* UAbilitySystemComponent::FindAbilitySpecFromHandle(const FGameplayAbilitySpecHandle& Handle) {
    if (!Handle.IsValid()) return nullptr;
    auto it = ActivatableAbilities.find(Handle.HandleId);
    return it != ActivatableAbilities.end() ? &it->second : nullptr;
}

const FGameplayAbilitySpec* UAbilitySystemComponent::FindAbilitySpecFromHandle(const FGameplayAbilitySpecHandle& Handle) const {
    if (!Handle.IsValid()) return nullptr;
    auto it = ActivatableAbilities.find(Handle.HandleId);
    return it != ActivatableAbilities.end() ? &it->second : nullptr;
}

bool UAbilitySystemComponent::TryActivateAbility(const FGameplayAbilitySpecHandle& Handle) {
    FGameplayAbilitySpec* spec = FindAbilitySpecFromHandle(Handle);
    if (!spec || !spec->Ability) return false;
    if (!AbilityActorInfo.AbilitySystemComponent) {
        InitAbilityActorInfo(GetOwner(), GetOwner());
    }
    if (!spec->Ability->CanActivateAbility(Handle, &AbilityActorInfo)) {
        return false;
    }
    FGameplayAbilityActivationInfo act_info;
    spec->Ability->ActivateAbility(Handle, &AbilityActorInfo, act_info);
    return true;
}

FPredictionKey UAbilitySystemComponent::TryActivateAbilitySpeculative(const FGameplayAbilitySpecHandle& Handle) {
    FGameplayAbilitySpec* spec = FindAbilitySpecFromHandle(Handle);
    if (!spec || !spec->Ability) return FPredictionKey{};
    if (!AbilityActorInfo.AbilitySystemComponent) {
        InitAbilityActorInfo(GetOwner(), GetOwner());
    }
    if (!spec->Ability->CanActivateAbility(Handle, &AbilityActorInfo)) {
        return FPredictionKey{};
    }

    FSpeculativeSnapshot snap;
    snap.Key = FPredictionKey::CreateNew();
    snap.AbilityHandle = Handle;
    snap.SavedAttributes = Attributes;
    snap.SavedOwnedTags = OwnedTags;

    std::unordered_set<ooovio::Uuid7> prev_effects;
    for (const auto& ef : ActiveEffects) prev_effects.insert(ef.SpecId);

    FGameplayAbilityActivationInfo act_info;
    spec->Ability->ActivateAbility(Handle, &AbilityActorInfo, act_info);

    for (const auto& ef : ActiveEffects) {
        if (prev_effects.find(ef.SpecId) == prev_effects.end()) {
            snap.AddedEffectIds.push_back(ef.SpecId);
        }
    }
    FPredictionKey out_key = snap.Key;
    PendingPredictions_.emplace(out_key.KeyId, std::move(snap));
    return out_key;
}

bool UAbilitySystemComponent::ConfirmPredictionKey(const ooovio::Uuid7& KeyId) {
    auto it = PendingPredictions_.find(KeyId);
    if (it == PendingPredictions_.end()) return false;
    PendingPredictions_.erase(it);
    return true;
}

bool UAbilitySystemComponent::RejectPredictionKey(const ooovio::Uuid7& KeyId) {
    auto it = PendingPredictions_.find(KeyId);
    if (it == PendingPredictions_.end()) return false;
    FSpeculativeSnapshot snap = std::move(it->second);
    PendingPredictions_.erase(it);

    // Cancel speculative ability if still active
    CancelAbilityHandle(snap.AbilityHandle);
    // Remove any speculative duration/infinite effects added by this prediction
    for (const ooovio::Uuid7& eid : snap.AddedEffectIds) {
        RemoveActiveGameplayEffect(eid);
    }
    // Restore exact pre-prediction attribute values & tags
    Attributes = std::move(snap.SavedAttributes);
    OwnedTags = std::move(snap.SavedOwnedTags);
    return true;
}

bool UAbilitySystemComponent::CancelAbilityHandle(const FGameplayAbilitySpecHandle& Handle) {
    FGameplayAbilitySpec* spec = FindAbilitySpecFromHandle(Handle);
    if (!spec || !spec->Ability || !spec->Ability->IsActive()) return false;
    spec->Ability->CancelAbility(Handle, &AbilityActorInfo, spec->ActivationInfo, true);
    return true;
}

void UAbilitySystemComponent::CancelAbilities(const FGameplayTagContainer* WithTags) {
    if (!WithTags || WithTags->IsEmpty()) return;
    std::vector<FGameplayAbilitySpecHandle> to_cancel;
    for (const auto& kv : ActivatableAbilities) {
        const FGameplayAbilitySpec& spec = kv.second;
        if (spec.bActive && spec.Ability && spec.Ability->AbilityTags.HasAny(*WithTags)) {
            to_cancel.push_back(spec.Handle);
        }
    }
    for (const auto& h : to_cancel) {
        CancelAbilityHandle(h);
    }
}

void UAbilitySystemComponent::RegisterActiveTask(UAbilityTask* Task) {
    if (!Task || !Task->TaskId.IsValid()) return;
    ActiveTasks[Task->TaskId] = Task;
}

void UAbilitySystemComponent::UnregisterActiveTask(const ooovio::Uuid7& TaskId) {
    if (!TaskId.IsValid()) return;
    ActiveTasks.erase(TaskId);
}

void UAbilitySystemComponent::EndTasksForAbility(const ooovio::Uuid7& AbilityId, bool bWasCancelled) {
    if (!AbilityId.IsValid()) return;
    std::vector<UAbilityTask*> owned;
    for (const auto& kv : ActiveTasks) {
        if (kv.second && kv.second->Ability && kv.second->Ability->AbilityId == AbilityId) {
            owned.push_back(kv.second);
        }
    }
    for (UAbilityTask* t : owned) {
        t->OnAbilityEnded(bWasCancelled);
    }
}

void UAbilitySystemComponent::TickTasks(float DeltaSeconds) {
    if (DeltaSeconds <= 0.0f || ActiveTasks.empty()) return;
    std::vector<ooovio::Uuid7> task_ids;
    task_ids.reserve(ActiveTasks.size());
    for (const auto& kv : ActiveTasks) task_ids.push_back(kv.first);
    std::sort(task_ids.begin(), task_ids.end());

    for (const ooovio::Uuid7& tid : task_ids) {
        auto it = ActiveTasks.find(tid);
        if (it != ActiveTasks.end() && it->second && it->second->bIsActive && !it->second->bIsFinished) {
            it->second->TickTask(DeltaSeconds);
        }
    }
}

int32 UAbilitySystemComponent::ExecuteGameplayCue(const FGameplayTag& CueTag,
                                                  const FGameplayCueParameters& Parameters) {
    AActor* target = AbilityActorInfo.AvatarActor ? AbilityActorInfo.AvatarActor : GetOwner();
    return UGameplayCueManager::Get().HandleGameplayCue(target, CueTag, EGameplayCueEvent::Executed, Parameters);
}

void UAbilitySystemComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) {
    UActorComponent::TickComponent(DeltaTime, TickType, ThisTickFunction);
    TickEffects(DeltaTime);
    TickTasks(DeltaTime);
}

void UAbilitySystemComponent::AddReferencedObjects(FReferenceCollector& Collector) {
    UActorComponent::AddReferencedObjects(Collector);
    for (UAttributeSet* set : SpawnedAttributes) {
        if (set) Collector.AddReferencedObject(set);
    }
    for (const auto& kv : ActivatableAbilities) {
        if (kv.second.Ability) Collector.AddReferencedObject(kv.second.Ability);
    }
    for (const auto& kv : ActiveTasks) {
        if (kv.second) Collector.AddReferencedObject(kv.second);
    }
}
