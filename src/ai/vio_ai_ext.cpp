#include "ooovio/vio_ai_ext.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>

// ============================================================================
// 1. Environment Query System (UVioEQS)
// ============================================================================

namespace {

void GenerateEQSCandidates(UNavigationSystemV1* NavSys,
                           const FEQSQuerySpec& Spec,
                           std::vector<FEQSCandidate>& OutCandidates) {
    OutCandidates.clear();
    const double radius = std::max(0.0, Spec.radius_cm);
    const double inner_radius = std::clamp(Spec.inner_radius_cm, 0.0, radius);
    const double spacing = std::max(1.0, Spec.spacing_cm);

    switch (Spec.generator) {
        case EEQSGeneratorType::Grid: {
            const int32 half_steps = static_cast<int32>(std::floor(radius / spacing));
            for (int32 gy = -half_steps; gy <= half_steps; ++gy) {
                for (int32 gx = -half_steps; gx <= half_steps; ++gx) {
                    FEQSCandidate cand;
                    cand.Location = FVector(
                        Spec.origin.X + static_cast<double>(gx) * spacing,
                        Spec.origin.Y + static_cast<double>(gy) * spacing,
                        Spec.origin.Z);
                    cand.Score = 0.0f;
                    cand.bPassedFilter = true;
                    OutCandidates.push_back(cand);
                }
            }
            break;
        }
        case EEQSGeneratorType::Donut: {
            const int32 rings = std::max(1, Spec.ring_count);
            const int32 pts = std::max(1, Spec.points_per_ring);
            for (int32 r = 0; r < rings; ++r) {
                const double t = (rings == 1) ? 0.5 : static_cast<double>(r) / static_cast<double>(rings - 1);
                const double cur_r = inner_radius + (radius - inner_radius) * t;
                for (int32 p = 0; p < pts; ++p) {
                    const double angle = (2.0 * PI * static_cast<double>(p)) / static_cast<double>(pts);
                    FEQSCandidate cand;
                    cand.Location = FVector(
                        Spec.origin.X + std::cos(angle) * cur_r,
                        Spec.origin.Y + std::sin(angle) * cur_r,
                        Spec.origin.Z);
                    cand.Score = 0.0f;
                    cand.bPassedFilter = true;
                    OutCandidates.push_back(cand);
                }
            }
            break;
        }
        case EEQSGeneratorType::Ring: {
            const int32 pts = std::max(1, Spec.points_per_ring);
            for (int32 p = 0; p < pts; ++p) {
                const double angle = (2.0 * PI * static_cast<double>(p)) / static_cast<double>(pts);
                FEQSCandidate cand;
                cand.Location = FVector(
                    Spec.origin.X + std::cos(angle) * radius,
                    Spec.origin.Y + std::sin(angle) * radius,
                    Spec.origin.Z);
                cand.Score = 0.0f;
                cand.bPassedFilter = true;
                OutCandidates.push_back(cand);
            }
            break;
        }
        case EEQSGeneratorType::NavMeshPoints: {
            if (!NavSys || !NavSys->IsBuilt()) {
                break;
            }
            const double step = (Spec.spacing_cm > 0.0) ? Spec.spacing_cm : std::max(5.0, NavSys->Config.CellSize);
            const int32 half_steps = static_cast<int32>(std::floor(radius / step));
            const double r2 = radius * radius;
            for (int32 gy = -half_steps; gy <= half_steps; ++gy) {
                const double dy = static_cast<double>(gy) * step;
                for (int32 gx = -half_steps; gx <= half_steps; ++gx) {
                    const double dx = static_cast<double>(gx) * step;
                    if (dx * dx + dy * dy > r2 + 1e-6) {
                        continue;
                    }
                    FVector sample(Spec.origin.X + dx, Spec.origin.Y + dy, Spec.origin.Z);
                    double height_z = sample.Z;
                    if (NavSys->IsPointWalkable(sample, &height_z)) {
                        FEQSCandidate cand;
                        cand.Location = FVector(sample.X, sample.Y, height_z);
                        cand.Score = 0.0f;
                        cand.bPassedFilter = true;
                        OutCandidates.push_back(cand);
                    }
                }
            }
            break;
        }
    }
}

} // namespace

void UVioEQS::RunQuery(UWorld* World,
                       UNavigationSystemV1* NavSys,
                       const FEQSQuerySpec& Spec,
                       std::vector<FEQSCandidate>& OutRanked) {
    OutRanked.clear();

    std::vector<FEQSCandidate> candidates;
    GenerateEQSCandidates(NavSys, Spec, candidates);
    if (candidates.empty()) {
        return;
    }

    const size_t n = candidates.size();
    std::vector<float> accum_scores(n, 0.0f);
    float total_weight = 0.0f;
    std::vector<float> raw_values(n, 0.0f);

    for (const FEQSTestSpec& test : Spec.tests) {
        float min_raw = std::numeric_limits<float>::max();
        float max_raw = std::numeric_limits<float>::lowest();
        bool any_valid = false;

        const FVector ref_dir = test.ref_direction.GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);
        const FVector z_offset(0.0, 0.0, test.trace_height_offset_cm);

        for (size_t i = 0; i < n; ++i) {
            if (!candidates[i].bPassedFilter) {
                continue;
            }

            float raw = 0.0f;
            bool passed = true;

            switch (test.type) {
                case EEQSTestType::Distance: {
                    raw = static_cast<float>(FVector::Distance(candidates[i].Location, Spec.target_pos));
                    passed = (raw >= test.min_value && raw <= test.max_value);
                    break;
                }
                case EEQSTestType::VisibilityTrace: {
                    bool bVisible = true;
                    if (World) {
                        const bool bHit = World->LineTraceTestByChannel(
                            candidates[i].Location + z_offset,
                            Spec.target_pos + z_offset,
                            test.trace_channel);
                        bVisible = !bHit;
                    }
                    const bool bMatchesRequirement = (bVisible == test.require_visible);
                    raw = bMatchesRequirement ? 1.0f : 0.0f;
                    if (test.filter_only) {
                        passed = bMatchesRequirement;
                    } else {
                        passed = (raw >= test.min_value && raw <= test.max_value);
                    }
                    break;
                }
                case EEQSTestType::DotProduct: {
                    const FVector to_cand = candidates[i].Location - Spec.origin;
                    if (to_cand.SizeSquared() <= SMALL_NUMBER) {
                        raw = 0.0f;
                    } else {
                        raw = static_cast<float>(FVector::DotProduct(to_cand.GetSafeNormal(), ref_dir));
                    }
                    passed = (raw >= test.min_value && raw <= test.max_value);
                    break;
                }
                case EEQSTestType::PathLength: {
                    if (NavSys && NavSys->IsBuilt()) {
                        TArray<FVector> path;
                        if (!NavSys->FindPathToLocationSynchronously(World, candidates[i].Location, Spec.target_pos, path) ||
                            path.Num() < 2) {
                            passed = false;
                        } else {
                            double len = 0.0;
                            for (int32 k = 1; k < path.Num(); ++k) {
                                len += FVector::Distance(path[k - 1], path[k]);
                            }
                            raw = static_cast<float>(len);
                            passed = (raw >= test.min_value && raw <= test.max_value);
                        }
                    } else {
                        raw = static_cast<float>(FVector::Distance(candidates[i].Location, Spec.target_pos));
                        passed = (raw >= test.min_value && raw <= test.max_value);
                    }
                    break;
                }
            }

            if (!passed) {
                candidates[i].bPassedFilter = false;
                continue;
            }

            raw_values[i] = raw;
            min_raw = std::min(min_raw, raw);
            max_raw = std::max(max_raw, raw);
            any_valid = true;
        }

        if (test.filter_only || !any_valid) {
            continue;
        }

        const float abs_weight = std::max(0.0f, test.weight);
        if (abs_weight <= 0.0f) {
            continue;
        }
        total_weight += abs_weight;

        const float span = max_raw - min_raw;
        for (size_t i = 0; i < n; ++i) {
            if (!candidates[i].bPassedFilter) {
                continue;
            }
            float norm = 0.0f;
            if (test.type == EEQSTestType::VisibilityTrace) {
                norm = FMath::Clamp(raw_values[i], 0.0f, 1.0f);
            } else if (span > 1e-6f) {
                norm = FMath::Clamp((raw_values[i] - min_raw) / span, 0.0f, 1.0f);
            } else {
                norm = 1.0f;
            }

            if (test.invert_score) {
                norm = 1.0f - norm;
            }
            accum_scores[i] += norm * abs_weight;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        if (!candidates[i].bPassedFilter) {
            continue;
        }
        candidates[i].Score = (total_weight > 0.0f) ? (accum_scores[i] / total_weight) : 1.0f;
        OutRanked.push_back(candidates[i]);
    }

    std::stable_sort(OutRanked.begin(), OutRanked.end(), [](const FEQSCandidate& A, const FEQSCandidate& B) {
        if (std::fabs(A.Score - B.Score) > 1e-6f) {
            return A.Score > B.Score;
        }
        if (A.Location.X != B.Location.X) return A.Location.X < B.Location.X;
        if (A.Location.Y != B.Location.Y) return A.Location.Y < B.Location.Y;
        return A.Location.Z < B.Location.Z;
    });
}

// ============================================================================
// 2. AI Perception (UVioAIPerceptionComponent & FVioAIPerceptionSystem)
// ============================================================================

std::vector<ooovio::Uuid7> UVioAIPerceptionComponent::GetPerceivedActors(EVioSenseType Sense) const {
    std::vector<ooovio::Uuid7> result;
    const size_t idx = static_cast<size_t>(Sense);
    if (idx >= 3) return result;

    for (const auto& kv : Stimuli_) {
        const auto& opt = kv.second.BySense[idx];
        if (opt.has_value() && opt->bSuccessfullySensed) {
            result.push_back(kv.first);
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

const FVioStimulus* UVioAIPerceptionComponent::GetStimulus(const ooovio::Uuid7& SourceActorId,
                                                           EVioSenseType Sense) const {
    const size_t idx = static_cast<size_t>(Sense);
    if (idx >= 3) return nullptr;
    auto it = Stimuli_.find(SourceActorId);
    if (it == Stimuli_.end()) return nullptr;
    const auto& opt = it->second.BySense[idx];
    return opt.has_value() ? &(*opt) : nullptr;
}

const FVioStimulus* UVioAIPerceptionComponent::GetStimulus(const ooovio::Uuid7& SourceActorId) const {
    auto it = Stimuli_.find(SourceActorId);
    if (it == Stimuli_.end()) return nullptr;

    const FVioStimulus* best = nullptr;
    for (const auto& opt : it->second.BySense) {
        if (!opt.has_value()) continue;
        if (!best) {
            best = &(*opt);
            continue;
        }
        if (opt->bSuccessfullySensed && !best->bSuccessfullySensed) {
            best = &(*opt);
        } else if (opt->bSuccessfullySensed == best->bSuccessfullySensed && opt->AgeSeconds < best->AgeSeconds) {
            best = &(*opt);
        }
    }
    return best;
}

void UVioAIPerceptionComponent::SetStimulusInternal(const FVioStimulus& Stim, bool bNotify) {
    const size_t idx = static_cast<size_t>(Stim.Sense);
    if (idx >= 3 || !Stim.SourceActorId.IsValid()) return;

    Stimuli_[Stim.SourceActorId].BySense[idx] = Stim;
    if (bNotify && OnTargetPerceptionUpdated) {
        OnTargetPerceptionUpdated(Stim.SourceActorId, Stim);
    }
}

void UVioAIPerceptionComponent::AgeAndExpireInternal(float Dt) {
    if (Dt <= 0.0f) return;

    const float max_ages[3] = {
        SightConfig.MaxAgeSeconds,
        HearingConfig.MaxAgeSeconds,
        DamageConfig.MaxAgeSeconds
    };

    for (auto it = Stimuli_.begin(); it != Stimuli_.end(); ) {
        bool any_left = false;
        for (size_t s = 0; s < 3; ++s) {
            auto& opt = it->second.BySense[s];
            if (!opt.has_value()) continue;

            // Sight only ages once direct sight is lost; Hearing and Damage are event-based and always age.
            const bool should_age = (s != static_cast<size_t>(EVioSenseType::Sight)) || !opt->bSuccessfullySensed;
            if (should_age) {
                opt->AgeSeconds += Dt;
                if (max_ages[s] > 0.0f && opt->AgeSeconds >= max_ages[s]) {
                    if (opt->bSuccessfullySensed) {
                        opt->bSuccessfullySensed = false;
                        if (OnTargetPerceptionUpdated) {
                            OnTargetPerceptionUpdated(opt->SourceActorId, *opt);
                        }
                    }
                    opt.reset();
                    continue;
                }
            }
            any_left = true;
        }
        if (!any_left) {
            it = Stimuli_.erase(it);
        } else {
            ++it;
        }
    }
}

void FVioAIPerceptionSystem::RegisterListener(UVioAIPerceptionComponent* Listener) {
    if (!Listener || !Listener->PerceptionId.IsValid()) return;
    Listeners_[Listener->PerceptionId] = Listener;
}

void FVioAIPerceptionSystem::UnregisterListener(UVioAIPerceptionComponent* Listener) {
    if (!Listener) return;
    Listeners_.erase(Listener->PerceptionId);
}

void FVioAIPerceptionSystem::RegisterStimulusSource(AActor* SourceActor) {
    if (!SourceActor || !SourceActor->GetObjectId().IsValid()) return;
    Sources_[SourceActor->GetObjectId()] = SourceActor;
}

void FVioAIPerceptionSystem::UnregisterStimulusSource(AActor* SourceActor) {
    if (!SourceActor) return;
    Sources_.erase(SourceActor->GetObjectId());
}

void FVioAIPerceptionSystem::ReportNoiseEvent(const FVector& Pos,
                                              float Loudness,
                                              float MaxRangeCm,
                                              const ooovio::Uuid7& InstigatorId) {
    if (!InstigatorId.IsValid() || Loudness <= 0.0f) return;

    for (auto& kv : Listeners_) {
        UVioAIPerceptionComponent* listener = kv.second;
        if (!listener || !listener->HearingConfig.bEnabled) continue;
        AActor* owner = listener->GetOwner();
        if (!owner || owner->GetObjectId() == InstigatorId) continue;

        float effective_range = listener->HearingConfig.HearingRangeCm * Loudness;
        if (MaxRangeCm > 0.0f) {
            effective_range = std::min(effective_range, MaxRangeCm);
        }

        const double dist = FVector::Distance(owner->GetActorLocation(), Pos);
        if (dist <= static_cast<double>(effective_range)) {
            FVioStimulus stim;
            stim.SourceActorId = InstigatorId;
            stim.Sense = EVioSenseType::Hearing;
            stim.Location = Pos;
            stim.Strength = Loudness;
            stim.AgeSeconds = 0.0f;
            stim.bSuccessfullySensed = true;
            listener->SetStimulusInternal(stim, true);
        }
    }
}

void FVioAIPerceptionSystem::ReportDamageEvent(const ooovio::Uuid7& VictimId,
                                               const ooovio::Uuid7& InstigatorId,
                                               float Amount,
                                               const FVector& HitPos) {
    if (!VictimId.IsValid() || !InstigatorId.IsValid()) return;

    for (auto& kv : Listeners_) {
        UVioAIPerceptionComponent* listener = kv.second;
        if (!listener || !listener->DamageConfig.bEnabled) continue;
        AActor* owner = listener->GetOwner();
        if (!owner || owner->GetObjectId() != VictimId) continue;

        FVioStimulus stim;
        stim.SourceActorId = InstigatorId;
        stim.Sense = EVioSenseType::Damage;
        stim.Location = HitPos;
        stim.Strength = Amount;
        stim.AgeSeconds = 0.0f;
        stim.bSuccessfullySensed = true;
        listener->SetStimulusInternal(stim, true);
    }
}

void FVioAIPerceptionSystem::Tick(UWorld* World, float Dt) {
    for (auto& lkv : Listeners_) {
        UVioAIPerceptionComponent* listener = lkv.second;
        if (!listener) continue;

        AActor* owner = listener->GetOwner();
        if (owner && listener->SightConfig.bEnabled) {
            const FVector eye_pos = owner->GetActorLocation();
            const FVector forward = owner->GetActorRotation().Vector().GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);
            const double half_angle_rad = FMath::DegreesToRadians(
                static_cast<double>(FMath::Clamp(listener->SightConfig.PeripheralVisionHalfAngleDeg, 0.0f, 180.0f)));
            const double cos_half_angle = std::cos(half_angle_rad);

            for (const auto& skv : Sources_) {
                AActor* source = skv.second;
                if (!source || source == owner || source->GetObjectId() == owner->GetObjectId()) {
                    continue;
                }

                const ooovio::Uuid7 src_id = source->GetObjectId();
                const FVioStimulus* existing = listener->GetStimulus(src_id, EVioSenseType::Sight);
                const bool was_sensed = (existing != nullptr && existing->bSuccessfullySensed);

                const double effective_radius = static_cast<double>(
                    was_sensed
                        ? std::max(listener->SightConfig.SightRadiusCm, listener->SightConfig.LoseSightRadiusCm)
                        : listener->SightConfig.SightRadiusCm);

                const FVector target_pos = source->GetActorLocation();
                const FVector delta = target_pos - eye_pos;
                const double dist = delta.Size();

                bool can_see = false;
                if (dist <= effective_radius) {
                    const bool in_cone = (dist <= 1e-4) || (FVector::DotProduct(delta / dist, forward) >= cos_half_angle);
                    if (in_cone) {
                        if (World) {
                            FCollisionQueryParams params;
                            params.AddIgnoredActor(owner);
                            params.AddIgnoredActor(source);
                            const bool blocked = World->LineTraceTestByChannel(
                                eye_pos, target_pos, listener->SightConfig.SightTraceChannel, params);
                            can_see = !blocked;
                        } else {
                            can_see = true;
                        }
                    }
                }

                if (can_see) {
                    FVioStimulus stim;
                    stim.SourceActorId = src_id;
                    stim.Sense = EVioSenseType::Sight;
                    stim.Location = target_pos;
                    stim.Strength = 1.0f;
                    stim.AgeSeconds = 0.0f;
                    stim.bSuccessfullySensed = true;
                    listener->SetStimulusInternal(stim, !was_sensed);
                } else if (was_sensed) {
                    FVioStimulus lost = *existing;
                    lost.bSuccessfullySensed = false;
                    lost.AgeSeconds = 0.0f;
                    listener->SetStimulusInternal(lost, true);
                }
            }
        }

        listener->AgeAndExpireInternal(Dt);
    }
}

// ============================================================================
// 3. Hierarchical StateTree (UVioStateTree)
// ============================================================================

bool FVioStateTreeContext::GetBool(const ooovio::Uuid7& KeyId, bool DefaultVal) const {
    auto it = Blackboard.find(KeyId);
    if (it != Blackboard.end()) {
        if (const auto* p = std::get_if<bool>(&it->second)) return *p;
    }
    return DefaultVal;
}

int32 FVioStateTreeContext::GetInt(const ooovio::Uuid7& KeyId, int32 DefaultVal) const {
    auto it = Blackboard.find(KeyId);
    if (it != Blackboard.end()) {
        if (const auto* p = std::get_if<int32>(&it->second)) return *p;
    }
    return DefaultVal;
}

float FVioStateTreeContext::GetFloat(const ooovio::Uuid7& KeyId, float DefaultVal) const {
    auto it = Blackboard.find(KeyId);
    if (it != Blackboard.end()) {
        if (const auto* p = std::get_if<float>(&it->second)) return *p;
    }
    return DefaultVal;
}

FVector FVioStateTreeContext::GetVector(const ooovio::Uuid7& KeyId, const FVector& DefaultVal) const {
    auto it = Blackboard.find(KeyId);
    if (it != Blackboard.end()) {
        if (const auto* p = std::get_if<FVector>(&it->second)) return *p;
    }
    return DefaultVal;
}

ooovio::Uuid7 FVioStateTreeContext::GetId(const ooovio::Uuid7& KeyId, const ooovio::Uuid7& DefaultVal) const {
    auto it = Blackboard.find(KeyId);
    if (it != Blackboard.end()) {
        if (const auto* p = std::get_if<ooovio::Uuid7>(&it->second)) return *p;
    }
    return DefaultVal;
}

ooovio::Uuid7 UVioStateTree::AddState(const FVioStateTreeState& State) {
    FVioStateTreeState copy = State;
    if (!copy.StateId.IsValid()) {
        copy.StateId = ooovio::Uuid7::New();
    }
    for (auto& tr : copy.Transitions) {
        if (!tr.TransitionId.IsValid()) {
            tr.TransitionId = ooovio::Uuid7::New();
        }
    }
    const ooovio::Uuid7 id = copy.StateId;
    States_[id] = std::move(copy);
    return id;
}

ooovio::Uuid7 UVioStateTree::AddEvaluator(const FVioStateTreeEvaluator& Evaluator) {
    FVioStateTreeEvaluator copy = Evaluator;
    if (!copy.EvaluatorId.IsValid()) {
        copy.EvaluatorId = ooovio::Uuid7::New();
    }
    const ooovio::Uuid7 id = copy.EvaluatorId;
    if (Evaluators_.find(id) == Evaluators_.end()) {
        EvaluatorOrder_.push_back(id);
    }
    Evaluators_[id] = std::move(copy);
    return id;
}

bool UVioStateTree::BuildPathFromRoot(const ooovio::Uuid7& TargetStateId,
                                      std::vector<ooovio::Uuid7>& OutPath) const {
    OutPath.clear();
    if (!TargetStateId.IsValid()) return false;

    std::unordered_set<ooovio::Uuid7> visited;
    ooovio::Uuid7 cur = TargetStateId;
    while (cur.IsValid()) {
        auto it = States_.find(cur);
        if (it == States_.end()) {
            OutPath.clear();
            return false;
        }
        if (!visited.insert(cur).second) {
            OutPath.clear();
            return false; // cycle guard
        }
        OutPath.push_back(cur);
        cur = it->second.ParentStateId;
    }

    std::reverse(OutPath.begin(), OutPath.end());
    return !OutPath.empty();
}

bool UVioStateTree::TransitionTo(FVioStateTreeContext& Context, const ooovio::Uuid7& TargetStateId) {
    std::vector<ooovio::Uuid7> target_path;
    if (!BuildPathFromRoot(TargetStateId, target_path)) {
        return false;
    }

    // Find Lowest Common Ancestor (LCA) prefix length
    size_t lca_len = 0;
    const size_t min_len = std::min(ActiveStack_.size(), target_path.size());
    while (lca_len < min_len && ActiveStack_[lca_len] == target_path[lca_len]) {
        ++lca_len;
    }

    // Self-transition re-enters the leaf state
    if (lca_len == ActiveStack_.size() && lca_len == target_path.size() && lca_len > 0) {
        lca_len -= 1;
    }

    // Validate enter conditions for every state being entered before mutating active stack
    for (size_t i = lca_len; i < target_path.size(); ++i) {
        const auto& st = States_.at(target_path[i]);
        if (st.EnterCondition && !st.EnterCondition(Context)) {
            return false;
        }
    }

    // Exit-up from current leaf down to (but not including) LCA
    for (size_t i = ActiveStack_.size(); i > lca_len; --i) {
        const auto& st = States_.at(ActiveStack_[i - 1]);
        if (st.OnExit) {
            st.OnExit(Context);
        }
    }
    ActiveStack_.resize(lca_len);

    // Enter-down from LCA child to target leaf
    for (size_t i = lca_len; i < target_path.size(); ++i) {
        ActiveStack_.push_back(target_path[i]);
        const auto& st = States_.at(target_path[i]);
        if (st.OnEnter) {
            st.OnEnter(Context);
        }
    }

    return true;
}

bool UVioStateTree::Start(FVioStateTreeContext& Context, const ooovio::Uuid7& RootStateId) {
    Stop(Context);
    return TransitionTo(Context, RootStateId);
}

void UVioStateTree::Stop(FVioStateTreeContext& Context) {
    for (size_t i = ActiveStack_.size(); i > 0; --i) {
        auto it = States_.find(ActiveStack_[i - 1]);
        if (it != States_.end() && it->second.OnExit) {
            it->second.OnExit(Context);
        }
    }
    ActiveStack_.clear();
}

void UVioStateTree::SendEvent(FVioStateTreeContext& Context, const ooovio::Uuid7& EventTagId) {
    if (EventTagId.IsValid()) {
        Context.PendingEventTagIds.push_back(EventTagId);
    }
}

EVioStateTreeStatus UVioStateTree::Tick(FVioStateTreeContext& Context, float Dt) {
    Context.DeltaSeconds = Dt;
    if (ActiveStack_.empty()) {
        Context.PendingEventTagIds.clear();
        return EVioStateTreeStatus::Failed;
    }

    // 1. Run evaluators
    for (const auto& eval_id : EvaluatorOrder_) {
        auto it = Evaluators_.find(eval_id);
        if (it != Evaluators_.end() && it->second.TickFn) {
            it->second.TickFn(Context);
        }
    }

    // 2. Tick active states top-down (root -> leaf)
    std::vector<EVioStateTreeStatus> level_status(ActiveStack_.size(), EVioStateTreeStatus::Running);
    for (size_t i = 0; i < ActiveStack_.size(); ++i) {
        auto it = States_.find(ActiveStack_[i]);
        if (it != States_.end() && it->second.OnTick) {
            level_status[i] = it->second.OnTick(Context);
        }
    }

    // 3. Evaluate transitions bottom-up (leaf -> root), highest Priority first per state
    bool transitioned = false;
    for (size_t idx = ActiveStack_.size(); idx > 0 && !transitioned; --idx) {
        const size_t level = idx - 1;
        auto it = States_.find(ActiveStack_[level]);
        if (it == States_.end() || it->second.Transitions.empty()) {
            continue;
        }

        const auto& transitions = it->second.Transitions;
        std::vector<size_t> order(transitions.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return transitions[a].Priority > transitions[b].Priority;
        });

        for (size_t ti : order) {
            const FVioStateTreeTransition& tr = transitions[ti];
            bool trigger_matched = false;
            switch (tr.Trigger) {
                case EVioTransitionTrigger::OnTick:
                    trigger_matched = true;
                    break;
                case EVioTransitionTrigger::OnStateSucceeded:
                    trigger_matched = (level_status[level] == EVioStateTreeStatus::Succeeded);
                    break;
                case EVioTransitionTrigger::OnStateFailed:
                    trigger_matched = (level_status[level] == EVioStateTreeStatus::Failed);
                    break;
                case EVioTransitionTrigger::OnEvent:
                    for (const auto& ev_id : Context.PendingEventTagIds) {
                        if (ev_id == tr.EventTagId) {
                            trigger_matched = true;
                            break;
                        }
                    }
                    break;
            }

            if (!trigger_matched) {
                continue;
            }
            if (tr.Condition && !tr.Condition(Context)) {
                continue;
            }

            if (TransitionTo(Context, tr.TargetStateId)) {
                transitioned = true;
                break;
            }
        }
    }

    Context.PendingEventTagIds.clear();

    if (transitioned) {
        return EVioStateTreeStatus::Running;
    }
    return level_status.empty() ? EVioStateTreeStatus::Failed : level_status.back();
}

ooovio::Uuid7 UVioStateTree::GetActiveLeafStateId() const {
    return ActiveStack_.empty() ? ooovio::Uuid7::Nil() : ActiveStack_.back();
}

bool UVioStateTree::IsStateActive(const ooovio::Uuid7& StateId) const {
    for (const auto& id : ActiveStack_) {
        if (id == StateId) return true;
    }
    return false;
}

// ============================================================================
// 4. Smart Objects (UVioSmartObjectSubsystem)
// ============================================================================

ooovio::Uuid7 UVioSmartObjectSubsystem::RegisterSmartObject(const FTransform& WorldXf,
                                                            const TArray<FTransform>& LocalSlotOffsets,
                                                            const FGameplayTagContainer& Tags) {
    const ooovio::Uuid7 object_id = ooovio::Uuid7::New();
    std::vector<ooovio::Uuid7> slot_ids;
    slot_ids.reserve(static_cast<size_t>(LocalSlotOffsets.Num()));

    for (int32 i = 0; i < LocalSlotOffsets.Num(); ++i) {
        FVioSmartObjectSlot slot;
        slot.SlotId = ooovio::Uuid7::New();
        slot.ObjectId = object_id;
        slot.WorldTransform = LocalSlotOffsets[i] * WorldXf;
        slot.ActivityTags = Tags;
        slot.bClaimed = false;
        slot.ClaimantId = ooovio::Uuid7::Nil();
        slot.bInUse = false;

        slot_ids.push_back(slot.SlotId);
        Slots_[slot.SlotId] = std::move(slot);
    }

    ObjectSlots_[object_id] = std::move(slot_ids);
    return object_id;
}

bool UVioSmartObjectSubsystem::UnregisterSmartObject(const ooovio::Uuid7& ObjectId) {
    auto it = ObjectSlots_.find(ObjectId);
    if (it == ObjectSlots_.end()) return false;
    for (const auto& sid : it->second) {
        Slots_.erase(sid);
        SlotActiveHandle_.erase(sid);
    }
    ObjectSlots_.erase(it);
    return true;
}

void UVioSmartObjectSubsystem::FindSlots(const FVector& QueryPos,
                                         double MaxRadiusCm,
                                         const FGameplayTagContainer& RequiredTags,
                                         bool bOnlyUnclaimed,
                                         std::vector<FVioSmartObjectSlot>& OutSlots) const {
    OutSlots.clear();
    const double max_r2 = MaxRadiusCm * MaxRadiusCm;

    for (const auto& kv : Slots_) {
        const FVioSmartObjectSlot& slot = kv.second;
        if (bOnlyUnclaimed && slot.bClaimed) {
            continue;
        }
        if (FVector::DistSquared(QueryPos, slot.WorldTransform.GetLocation()) > max_r2) {
            continue;
        }
        if (!RequiredTags.IsEmpty() && !slot.ActivityTags.HasAll(RequiredTags)) {
            continue;
        }
        OutSlots.push_back(slot);
    }

    std::sort(OutSlots.begin(), OutSlots.end(), [&](const FVioSmartObjectSlot& A, const FVioSmartObjectSlot& B) {
        const double da = FVector::DistSquared(QueryPos, A.WorldTransform.GetLocation());
        const double db = FVector::DistSquared(QueryPos, B.WorldTransform.GetLocation());
        if (std::fabs(da - db) > 1e-6) return da < db;
        return A.SlotId < B.SlotId;
    });
}

FVioSmartObjectClaimHandle UVioSmartObjectSubsystem::ClaimSlot(const ooovio::Uuid7& SlotId,
                                                               const ooovio::Uuid7& ClaimantId) {
    FVioSmartObjectClaimHandle handle;
    if (!SlotId.IsValid() || !ClaimantId.IsValid()) {
        return handle;
    }
    auto it = Slots_.find(SlotId);
    if (it == Slots_.end() || it->second.bClaimed) {
        return handle;
    }

    it->second.bClaimed = true;
    it->second.ClaimantId = ClaimantId;
    it->second.bInUse = false;

    handle.HandleId = ooovio::Uuid7::New();
    handle.SlotId = SlotId;
    handle.ClaimantId = ClaimantId;
    SlotActiveHandle_[SlotId] = handle.HandleId;
    return handle;
}

bool UVioSmartObjectSubsystem::UseSlot(const FVioSmartObjectClaimHandle& Handle) {
    if (!Handle.IsValid()) return false;
    auto it = Slots_.find(Handle.SlotId);
    auto hit = SlotActiveHandle_.find(Handle.SlotId);
    if (it == Slots_.end() || hit == SlotActiveHandle_.end()) return false;
    if (!it->second.bClaimed || it->second.ClaimantId != Handle.ClaimantId || hit->second != Handle.HandleId) {
        return false;
    }
    it->second.bInUse = true;
    return true;
}

bool UVioSmartObjectSubsystem::ReleaseSlot(const FVioSmartObjectClaimHandle& Handle) {
    if (!Handle.IsValid()) return false;
    auto it = Slots_.find(Handle.SlotId);
    auto hit = SlotActiveHandle_.find(Handle.SlotId);
    if (it == Slots_.end() || hit == SlotActiveHandle_.end()) return false;
    if (!it->second.bClaimed || it->second.ClaimantId != Handle.ClaimantId || hit->second != Handle.HandleId) {
        return false;
    }
    it->second.bClaimed = false;
    it->second.bInUse = false;
    it->second.ClaimantId = ooovio::Uuid7::Nil();
    SlotActiveHandle_.erase(hit);
    return true;
}

const FVioSmartObjectSlot* UVioSmartObjectSubsystem::GetSlot(const ooovio::Uuid7& SlotId) const {
    auto it = Slots_.find(SlotId);
    return (it != Slots_.end()) ? &it->second : nullptr;
}

// ============================================================================
// 5. RVO / ORCA Local Crowd Avoidance (FVioCrowdManager) & NavLink / Regions
// ============================================================================

bool FNavLinkProxy::CanTraverseFrom(const FVector& Pos, double ToleranceCm, FVector& OutExit) const {
    const double tol2 = ToleranceCm * ToleranceCm;
    if (FVector::DistSquared(Pos, Start) <= tol2) {
        OutExit = End;
        return true;
    }
    if (bBidirectional && FVector::DistSquared(Pos, End) <= tol2) {
        OutExit = Start;
        return true;
    }
    return false;
}

namespace {

struct Vec2d {
    double x = 0.0;
    double y = 0.0;

    Vec2d operator+(const Vec2d& o) const { return {x + o.x, y + o.y}; }
    Vec2d operator-(const Vec2d& o) const { return {x - o.x, y - o.y}; }
    Vec2d operator-() const { return {-x, -y}; }
    Vec2d operator*(double s) const { return {x * s, y * s}; }
    Vec2d operator/(double s) const { return {x / s, y / s}; }
};

inline Vec2d operator*(double s, const Vec2d& v) { return {v.x * s, v.y * s}; }
inline double Dot2(const Vec2d& a, const Vec2d& b) { return a.x * b.x + a.y * b.y; }
inline double Det2(const Vec2d& a, const Vec2d& b) { return a.x * b.y - a.y * b.x; }
inline double AbsSq2(const Vec2d& a) { return a.x * a.x + a.y * a.y; }
inline double Abs2(const Vec2d& a) { return std::sqrt(AbsSq2(a)); }
inline Vec2d Normalize2(const Vec2d& a) {
    const double len = Abs2(a);
    return (len > 1e-12) ? (a / len) : Vec2d{0.0, 0.0};
}

struct OrcaLine {
    Vec2d point;
    Vec2d direction;
};

constexpr double kOrcaEps = 1e-6;

bool LinearProgram1(const std::vector<OrcaLine>& lines,
                    size_t line_no,
                    double radius,
                    const Vec2d& opt_velocity,
                    bool direction_opt,
                    Vec2d& result) {
    const double dot_product = Dot2(lines[line_no].point, lines[line_no].direction);
    const double discriminant = dot_product * dot_product + radius * radius - AbsSq2(lines[line_no].point);

    if (discriminant < 0.0) {
        return false;
    }

    const double sqrt_disc = std::sqrt(discriminant);
    double t_left = -dot_product - sqrt_disc;
    double t_right = -dot_product + sqrt_disc;

    for (size_t i = 0; i < line_no; ++i) {
        const double denominator = Det2(lines[line_no].direction, lines[i].direction);
        const double numerator = Det2(lines[i].direction, lines[line_no].point - lines[i].point);

        if (std::fabs(denominator) <= kOrcaEps) {
            if (numerator < 0.0) {
                return false;
            }
            continue;
        }

        const double t = numerator / denominator;
        if (denominator >= 0.0) {
            t_right = std::min(t_right, t);
        } else {
            t_left = std::max(t_left, t);
        }

        if (t_left > t_right) {
            return false;
        }
    }

    if (direction_opt) {
        if (Dot2(opt_velocity, lines[line_no].direction) > 0.0) {
            result = lines[line_no].point + t_right * lines[line_no].direction;
        } else {
            result = lines[line_no].point + t_left * lines[line_no].direction;
        }
    } else {
        const double t = Dot2(lines[line_no].direction, opt_velocity - lines[line_no].point);
        if (t < t_left) {
            result = lines[line_no].point + t_left * lines[line_no].direction;
        } else if (t > t_right) {
            result = lines[line_no].point + t_right * lines[line_no].direction;
        } else {
            result = lines[line_no].point + t * lines[line_no].direction;
        }
    }

    return true;
}

size_t LinearProgram2(const std::vector<OrcaLine>& lines,
                      double radius,
                      const Vec2d& opt_velocity,
                      bool direction_opt,
                      Vec2d& result) {
    if (direction_opt) {
        result = opt_velocity * radius;
    } else if (AbsSq2(opt_velocity) > radius * radius) {
        result = Normalize2(opt_velocity) * radius;
    } else {
        result = opt_velocity;
    }

    for (size_t i = 0; i < lines.size(); ++i) {
        if (Det2(lines[i].direction, lines[i].point - result) > 0.0) {
            const Vec2d temp_result = result;
            if (!LinearProgram1(lines, i, radius, opt_velocity, direction_opt, result)) {
                result = temp_result;
                return i;
            }
        }
    }

    return lines.size();
}

void LinearProgram3(const std::vector<OrcaLine>& lines,
                    size_t begin_line,
                    double radius,
                    Vec2d& result) {
    double distance = 0.0;

    for (size_t i = begin_line; i < lines.size(); ++i) {
        if (Det2(lines[i].direction, lines[i].point - result) > distance) {
            std::vector<OrcaLine> proj_lines;
            proj_lines.reserve(i);

            for (size_t j = 0; j < i; ++j) {
                OrcaLine line;
                const double determinant = Det2(lines[i].direction, lines[j].direction);
                if (std::fabs(determinant) <= kOrcaEps) {
                    if (Dot2(lines[i].direction, lines[j].direction) > 0.0) {
                        continue;
                    }
                    line.point = 0.5 * (lines[i].point + lines[j].point);
                } else {
                    line.point = lines[i].point +
                                 (Det2(lines[j].direction, lines[i].point - lines[j].point) / determinant) *
                                     lines[i].direction;
                }
                line.direction = Normalize2(lines[j].direction - lines[i].direction);
                proj_lines.push_back(line);
            }

            const Vec2d temp_result = result;
            const Vec2d opt_dir{-lines[i].direction.y, lines[i].direction.x};
            if (LinearProgram2(proj_lines, radius, opt_dir, true, result) < proj_lines.size()) {
                result = temp_result;
            }

            distance = Det2(lines[i].direction, lines[i].point - result);
        }
    }
}

} // namespace

ooovio::Uuid7 FVioCrowdManager::AddAgent(const FVioCrowdAgent& Agent) {
    FVioCrowdAgent copy = Agent;
    if (!copy.AgentId.IsValid()) {
        copy.AgentId = ooovio::Uuid7::New();
    }
    const ooovio::Uuid7 id = copy.AgentId;
    if (Agents_.find(id) == Agents_.end()) {
        AgentOrder_.push_back(id);
    }
    Agents_[id] = copy;
    return id;
}

bool FVioCrowdManager::RemoveAgent(const ooovio::Uuid7& AgentId) {
    if (Agents_.erase(AgentId) == 0) return false;
    AgentOrder_.erase(std::remove(AgentOrder_.begin(), AgentOrder_.end(), AgentId), AgentOrder_.end());
    return true;
}

bool FVioCrowdManager::SetPreferredVelocity(const ooovio::Uuid7& AgentId, const FVector& PrefVel) {
    auto it = Agents_.find(AgentId);
    if (it == Agents_.end()) return false;
    it->second.PreferredVelocity = PrefVel;
    return true;
}

FVioCrowdAgent* FVioCrowdManager::GetAgent(const ooovio::Uuid7& AgentId) {
    auto it = Agents_.find(AgentId);
    return (it != Agents_.end()) ? &it->second : nullptr;
}

const FVioCrowdAgent* FVioCrowdManager::GetAgent(const ooovio::Uuid7& AgentId) const {
    auto it = Agents_.find(AgentId);
    return (it != Agents_.end()) ? &it->second : nullptr;
}

void FVioCrowdManager::Step(float Dt) {
    if (Dt <= 0.0f || AgentOrder_.empty()) {
        return;
    }

    const size_t n = AgentOrder_.size();
    std::vector<FVioCrowdAgent> snapshot(n);
    for (size_t i = 0; i < n; ++i) {
        snapshot[i] = Agents_.at(AgentOrder_[i]);
    }

    std::vector<Vec2d> new_velocities(n);
    const double dt_d = static_cast<double>(Dt);
    const double inv_time_step = 1.0 / std::max(dt_d, 1e-4);

    // Small safety inflation prevents discrete-step grazing overlap
    constexpr double kRadiusSafetyMarginCm = 1.5;

    for (size_t i = 0; i < n; ++i) {
        const FVioCrowdAgent& ai = snapshot[i];
        const Vec2d pos_i{ai.Position.X, ai.Position.Y};
        const Vec2d vel_i{ai.Velocity.X, ai.Velocity.Y};
        const double max_speed = std::max(0.0, static_cast<double>(ai.MaxSpeedCmS));
        const double inv_time_horizon = 1.0 / std::max(0.05, static_cast<double>(ai.TimeHorizonS));
        const double neighbor_dist_sq = static_cast<double>(ai.NeighborDistCm) * static_cast<double>(ai.NeighborDistCm);

        Vec2d pref_vel{ai.PreferredVelocity.X, ai.PreferredVelocity.Y};
        const double pref_len = Abs2(pref_vel);
        if (pref_len > max_speed && pref_len > 1e-9) {
            pref_vel = pref_vel * (max_speed / pref_len);
        }

        // Gather neighbors within NeighborDistCm, sorted closest-first
        struct NeighborEntry {
            size_t idx;
            double dist_sq;
        };
        std::vector<NeighborEntry> neighbors;
        neighbors.reserve(n);
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const Vec2d rel{snapshot[j].Position.X - pos_i.x, snapshot[j].Position.Y - pos_i.y};
            const double d2 = AbsSq2(rel);
            const double min_r = static_cast<double>(ai.RadiusCm + snapshot[j].RadiusCm) + kRadiusSafetyMarginCm;
            if (d2 <= neighbor_dist_sq || d2 <= min_r * min_r * 4.0) {
                neighbors.push_back({j, d2});
            }
        }
        std::sort(neighbors.begin(), neighbors.end(), [](const NeighborEntry& a, const NeighborEntry& b) {
            return a.dist_sq < b.dist_sq;
        });

        std::vector<OrcaLine> orca_lines;
        orca_lines.reserve(neighbors.size());

        for (const auto& nb : neighbors) {
            const FVioCrowdAgent& aj = snapshot[nb.idx];
            const Vec2d rel_pos{aj.Position.X - pos_i.x, aj.Position.Y - pos_i.y};
            const Vec2d rel_vel{vel_i.x - aj.Velocity.X, vel_i.y - aj.Velocity.Y};
            const double dist_sq = AbsSq2(rel_pos);
            const double combined_radius = static_cast<double>(ai.RadiusCm + aj.RadiusCm) + kRadiusSafetyMarginCm;
            const double combined_radius_sq = combined_radius * combined_radius;

            OrcaLine line;
            Vec2d u;

            if (dist_sq > combined_radius_sq) {
                // No collision
                const Vec2d w = rel_vel - inv_time_horizon * rel_pos;
                const double w_len_sq = AbsSq2(w);
                const double dot1 = Dot2(w, rel_pos);

                if (dot1 < 0.0 && dot1 * dot1 > combined_radius_sq * w_len_sq) {
                    // Project onto cut-off circle
                    const double w_len = std::sqrt(w_len_sq);
                    const Vec2d unit_w = (w_len > 1e-12) ? (w / w_len) : Vec2d{1.0, 0.0};
                    line.direction = Vec2d{unit_w.y, -unit_w.x};
                    u = (combined_radius * inv_time_horizon - w_len) * unit_w;
                } else {
                    // Project onto legs
                    const double leg = std::sqrt(std::max(0.0, dist_sq - combined_radius_sq));
                    if (Det2(rel_pos, w) > 0.0) {
                        // Left leg
                        line.direction = Vec2d{
                            rel_pos.x * leg - rel_pos.y * combined_radius,
                            rel_pos.x * combined_radius + rel_pos.y * leg
                        } / dist_sq;
                    } else {
                        // Right leg
                        line.direction = -Vec2d{
                            rel_pos.x * leg + rel_pos.y * combined_radius,
                            -rel_pos.x * combined_radius + rel_pos.y * leg
                        } / dist_sq;
                    }
                    const double dot2 = Dot2(rel_vel, line.direction);
                    u = dot2 * line.direction - rel_vel;
                }
            } else {
                // Already overlapping: resolve penetration within one time step
                const Vec2d w = rel_vel - inv_time_step * rel_pos;
                const double w_len = Abs2(w);
                Vec2d unit_w;
                if (w_len > 1e-9) {
                    unit_w = w / w_len;
                } else if (dist_sq > 1e-12) {
                    unit_w = Normalize2(-rel_pos);
                } else {
                    const double ang = static_cast<double>(i) * 2.399963229728653;
                    unit_w = Vec2d{std::cos(ang), std::sin(ang)};
                }
                line.direction = Vec2d{unit_w.y, -unit_w.x};
                u = (combined_radius * inv_time_step - w_len) * unit_w;
            }

            line.point = vel_i + 0.5 * u;
            orca_lines.push_back(line);
        }

        Vec2d opt_v = pref_vel;
        const size_t line_fail = LinearProgram2(orca_lines, max_speed, pref_vel, false, opt_v);
        if (line_fail < orca_lines.size()) {
            LinearProgram3(orca_lines, line_fail, max_speed, opt_v);
        }

        // If neighbors constrain forward progress (e.g., symmetric head-on / ring deadlock),
        // apply a small deterministic per-agent right-hand yield & stagger re-solved against
        // the exact same collision-free ORCA half-plane constraints.
        if (!orca_lines.empty() && pref_len > 1e-3 && Abs2(opt_v) < 0.92 * pref_len) {
            const uint64_t h = ai.AgentId.Hash();
            const double hash_a = static_cast<double>(h & 0xFFu) / 255.0;
            const double hash_b = static_cast<double>((h >> 8) & 0xFFu) / 255.0;
            const double sidestep_angle = 0.22 + 0.25 * hash_a; // right-hand passing bias
            const double speed_stagger = 0.78 + 0.22 * hash_b;  // breaks exact radial ring symmetry
            const double cb = std::cos(sidestep_angle);
            const double sb = std::sin(sidestep_angle);
            const Vec2d alt_pref{
                (pref_vel.x * cb + pref_vel.y * sb) * speed_stagger,
                (-pref_vel.x * sb + pref_vel.y * cb) * speed_stagger
            };
            Vec2d alt_v = alt_pref;
            const size_t alt_fail = LinearProgram2(orca_lines, max_speed, alt_pref, false, alt_v);
            if (alt_fail < orca_lines.size()) {
                LinearProgram3(orca_lines, alt_fail, max_speed, alt_v);
            }
            opt_v = alt_v;
        }

        new_velocities[i] = opt_v;
    }

    // Apply synchronous position & velocity integration
    for (size_t i = 0; i < n; ++i) {
        FVioCrowdAgent& agent = Agents_.at(AgentOrder_[i]);
        agent.Velocity = FVector(new_velocities[i].x, new_velocities[i].y, 0.0);
        agent.Position.X += new_velocities[i].x * dt_d;
        agent.Position.Y += new_velocities[i].y * dt_d;
    }
}

ooovio::Uuid7 FVioCrowdManager::AddNavLink(const FNavLinkProxy& Link) {
    FNavLinkProxy copy = Link;
    if (!copy.LinkId.IsValid()) {
        copy.LinkId = ooovio::Uuid7::New();
    }
    const ooovio::Uuid7 id = copy.LinkId;
    NavLinks_[id] = copy;
    return id;
}

bool FVioCrowdManager::RemoveNavLink(const ooovio::Uuid7& LinkId) {
    return NavLinks_.erase(LinkId) > 0;
}

void FVioCrowdManager::FindNavLinksNear(const FVector& Pos,
                                        double MaxRadiusCm,
                                        std::vector<FNavLinkProxy>& OutLinks) const {
    OutLinks.clear();
    const double r2 = MaxRadiusCm * MaxRadiusCm;
    for (const auto& kv : NavLinks_) {
        const FNavLinkProxy& l = kv.second;
        if (FVector::DistSquared(Pos, l.Start) <= r2 ||
            (l.bBidirectional && FVector::DistSquared(Pos, l.End) <= r2)) {
            OutLinks.push_back(l);
        }
    }
}

ooovio::Uuid7 FVioCrowdManager::AddNavRegion(const FNavRegion& Region) {
    FNavRegion copy = Region;
    if (!copy.RegionId.IsValid()) {
        copy.RegionId = ooovio::Uuid7::New();
    }
    const ooovio::Uuid7 id = copy.RegionId;
    NavRegions_[id] = copy;
    return id;
}

bool FVioCrowdManager::RemoveNavRegion(const ooovio::Uuid7& RegionId) {
    return NavRegions_.erase(RegionId) > 0;
}

float FVioCrowdManager::GetRegionCostMultiplier(const FVector& Pos) const {
    float mult = 1.0f;
    for (const auto& kv : NavRegions_) {
        if (kv.second.Contains(Pos)) {
            mult = std::max(mult, kv.second.CostMultiplier);
        }
    }
    return mult;
}
