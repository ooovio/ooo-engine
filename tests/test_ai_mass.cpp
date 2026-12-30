#include "test_framework.h"
#include "ooovio/vio_ai_ext.h"
#include "ooovio/vio_mass_ecs.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <unordered_set>
#include <vector>

// ============================================================================
// 1. Environment Query System (UVioEQS) — BVH Wall Cover + Generators + NavMesh
// ============================================================================

OOOVIO_TEST(vio_eqs_cover_behind_wall_and_generators) {
    UWorld* world = NewObject<UWorld>();

    // Floor slab at Z = 0 (top face at Z = 0)
    AActor* floor_actor = world->SpawnActor<AActor>();
    UBoxComponent* floor_box = NewObject<UBoxComponent>(floor_actor);
    floor_actor->SetRootComponent(floor_box);
    floor_box->InitBoxExtent(FVector(1200.0, 1200.0, 20.0));
    floor_box->SetWorldLocation(FVector(0.0, 0.0, -20.0));
    floor_box->RegisterComponent();

    // Tall BVH cover wall at X = 0, Y in [-150, 150], Z in [0, 300]
    AActor* wall_actor = world->SpawnActor<AActor>();
    UBoxComponent* wall_box = NewObject<UBoxComponent>(wall_actor);
    wall_actor->SetRootComponent(wall_box);
    wall_box->InitBoxExtent(FVector(25.0, 150.0, 150.0));
    wall_box->SetWorldLocation(FVector(0.0, 0.0, 150.0));
    wall_box->RegisterComponent();

    // Enemy is at (+500, 0, 100); agent queries grid at X in [-450, -50], Y in [-200, 200]
    // Points behind the wall (|Y| <= 100) have occluded LOS; points at |Y| = 200 are visible.
    FEQSQuerySpec cover_spec;
    cover_spec.generator = EEQSGeneratorType::Grid;
    cover_spec.origin = FVector(-250.0, 0.0, 100.0);
    cover_spec.target_pos = FVector(500.0, 0.0, 100.0);
    cover_spec.radius_cm = 200.0;
    cover_spec.spacing_cm = 50.0;

    // Test 1: Filter only occluded points (in cover behind wall)
    FEQSTestSpec vis_filter;
    vis_filter.type = EEQSTestType::VisibilityTrace;
    vis_filter.filter_only = true;
    vis_filter.require_visible = false;
    vis_filter.trace_channel = ECC_Visibility;
    cover_spec.tests.push_back(vis_filter);

    // Test 2: Prefer closer to the wall/target while remaining in cover (inverted distance)
    FEQSTestSpec dist_score;
    dist_score.type = EEQSTestType::Distance;
    dist_score.weight = 2.0f;
    dist_score.invert_score = true;
    cover_spec.tests.push_back(dist_score);

    // Test 3: Prefer points aligned with +X from origin
    FEQSTestSpec dot_score;
    dot_score.type = EEQSTestType::DotProduct;
    dot_score.weight = 1.0f;
    dot_score.ref_direction = FVector(1.0, 0.0, 0.0);
    cover_spec.tests.push_back(dot_score);

    std::vector<FEQSCandidate> ranked;
    UVioEQS::RunQuery(world, nullptr, cover_spec, ranked);

    CHECK(!ranked.empty());
    // Every returned candidate must be occluded from target_pos and have Score in [0, 1]
    for (size_t i = 0; i < ranked.size(); ++i) {
        CHECK(ranked[i].bPassedFilter);
        CHECK(ranked[i].Score >= -1e-4f && ranked[i].Score <= 1.0001f);
        CHECK(world->LineTraceTestByChannel(ranked[i].Location, cover_spec.target_pos, ECC_Visibility));
        if (i > 0) {
            CHECK(ranked[i - 1].Score >= ranked[i].Score - 1e-6f);
        }
    }
    // Best candidate must be directly behind the wall (X < 0 and |Y| <= 200)
    CHECK(ranked[0].Location.X < -25.0);
    CHECK(std::fabs(ranked[0].Location.Y) <= 200.0);

    // Test Donut and Ring generators
    FEQSQuerySpec donut_spec;
    donut_spec.generator = EEQSGeneratorType::Donut;
    donut_spec.origin = FVector(0.0, 0.0, 100.0);
    donut_spec.target_pos = FVector(500.0, 0.0, 100.0);
    donut_spec.inner_radius_cm = 100.0;
    donut_spec.radius_cm = 300.0;
    donut_spec.ring_count = 3;
    donut_spec.points_per_ring = 8;

    std::vector<FEQSCandidate> donut_out;
    UVioEQS::RunQuery(world, nullptr, donut_spec, donut_out);
    CHECK_EQ(donut_out.size(), static_cast<size_t>(24));

    FEQSQuerySpec ring_spec = donut_spec;
    ring_spec.generator = EEQSGeneratorType::Ring;
    std::vector<FEQSCandidate> ring_out;
    UVioEQS::RunQuery(world, nullptr, ring_spec, ring_out);
    CHECK_EQ(ring_out.size(), static_cast<size_t>(8));

    // Test NavMeshPoints generator + PathLength test
    UNavigationSystemV1* nav = world->GetSubsystem<UNavigationSystemV1>();
    FNavMeshConfig nav_cfg;
    nav_cfg.BoundsMin = FVector(-600.0, -600.0, -100.0);
    nav_cfg.BoundsMax = FVector(600.0, 600.0, 400.0);
    nav_cfg.CellSize = 50.0;
    nav->BuildNavMesh(world, nav_cfg);
    CHECK(nav->IsBuilt());
    CHECK(nav->GetWalkableCellCount() > 0);

    FEQSQuerySpec nav_spec;
    nav_spec.generator = EEQSGeneratorType::NavMeshPoints;
    nav_spec.origin = FVector(-250.0, 0.0, 0.0);
    nav_spec.target_pos = FVector(250.0, 0.0, 0.0);
    nav_spec.radius_cm = 200.0;
    nav_spec.spacing_cm = 100.0;

    FEQSTestSpec path_test;
    path_test.type = EEQSTestType::PathLength;
    path_test.weight = 1.0f;
    path_test.invert_score = true;
    nav_spec.tests.push_back(path_test);

    std::vector<FEQSCandidate> nav_out;
    UVioEQS::RunQuery(world, nav, nav_spec, nav_out);
    CHECK(!nav_out.empty());
    CHECK_NEAR(nav_out[0].Location.Z, 0.0, 1.0);
}

// ============================================================================
// 2. AI Perception — Sight Cone, BVH Wall LOS Occlusion, Hearing, Damage, Expiry
// ============================================================================

OOOVIO_TEST(vio_ai_perception_sight_occlusion_hearing_damage_expiry) {
    UWorld* world = NewObject<UWorld>();

    // Observer at (0, 0, 100) facing +X (Yaw = 0)
    AActor* observer = world->SpawnActor<AActor>();
    USceneComponent* obs_root = NewObject<USceneComponent>(observer);
    observer->SetRootComponent(obs_root);
    observer->SetActorLocationAndRotation(FVector(0.0, 0.0, 100.0), FRotator(0.0, 0.0, 0.0));

    UVioAIPerceptionComponent* perception = NewObject<UVioAIPerceptionComponent>(observer);
    perception->OwnerPrivate = observer;
    perception->SightConfig.SightRadiusCm = 1000.0f;
    perception->SightConfig.LoseSightRadiusCm = 1200.0f;
    perception->SightConfig.PeripheralVisionHalfAngleDeg = 45.0f;
    perception->SightConfig.MaxAgeSeconds = 2.0f;
    perception->HearingConfig.HearingRangeCm = 900.0f;
    perception->HearingConfig.MaxAgeSeconds = 1.5f;
    perception->DamageConfig.MaxAgeSeconds = 2.0f;

    int callback_count = 0;
    FVioStimulus last_cb_stim;
    perception->OnTargetPerceptionUpdated = [&](const ooovio::Uuid7&, const FVioStimulus& s) {
        ++callback_count;
        last_cb_stim = s;
    };

    // Target actor
    AActor* target = world->SpawnActor<AActor>();
    USceneComponent* tgt_root = NewObject<USceneComponent>(target);
    target->SetRootComponent(tgt_root);
    target->SetActorLocation(FVector(500.0, 0.0, 100.0)); // directly ahead, within cone & range

    FVioAIPerceptionSystem sys;
    sys.RegisterListener(perception);
    sys.RegisterStimulusSource(target);

    // 1. Clear sight inside cone
    sys.Tick(world, 0.1f);
    auto seen = perception->GetPerceivedActors(EVioSenseType::Sight);
    CHECK_EQ(seen.size(), static_cast<size_t>(1));
    CHECK(seen[0] == target->GetObjectId());
    CHECK_EQ(callback_count, 1);
    CHECK(last_cb_stim.bSuccessfullySensed);
    CHECK(last_cb_stim.Sense == EVioSenseType::Sight);

    // 2. Place BVH wall directly between observer and target at X = 250
    AActor* wall = world->SpawnActor<AActor>();
    UBoxComponent* wall_box = NewObject<UBoxComponent>(wall);
    wall->SetRootComponent(wall_box);
    wall_box->InitBoxExtent(FVector(20.0, 200.0, 200.0));
    wall_box->SetWorldLocation(FVector(250.0, 0.0, 100.0));
    wall_box->RegisterComponent();

    sys.Tick(world, 0.1f);
    seen = perception->GetPerceivedActors(EVioSenseType::Sight);
    CHECK(seen.empty());
    CHECK_EQ(callback_count, 2);
    CHECK(!last_cb_stim.bSuccessfullySensed);

    const FVioStimulus* lost_stim = perception->GetStimulus(target->GetObjectId());
    CHECK(lost_stim != nullptr);
    CHECK(!lost_stim->bSuccessfullySensed);

    // 3. Sight memory expires after MaxAgeSeconds (2.0s)
    sys.Tick(world, 2.1f);
    CHECK(perception->GetStimulus(target->GetObjectId()) == nullptr);

    // 4. Target behind observer (outside 45 deg cone, even with wall moved away)
    wall_box->SetWorldLocation(FVector(0.0, 2000.0, 100.0));
    target->SetActorLocation(FVector(-300.0, 0.0, 100.0));
    sys.Tick(world, 0.1f);
    CHECK(perception->GetPerceivedActors(EVioSenseType::Sight).empty());

    // 5. Hearing event: out-of-range noise ignored, in-range noise detected & expires
    const ooovio::Uuid7 noisy_id = ooovio::Uuid7::New();
    sys.ReportNoiseEvent(FVector(2000.0, 0.0, 100.0), 1.0f, 1500.0f, noisy_id);
    CHECK(perception->GetPerceivedActors(EVioSenseType::Hearing).empty());

    sys.ReportNoiseEvent(FVector(-400.0, 100.0, 100.0), 1.0f, 800.0f, noisy_id);
    auto heard = perception->GetPerceivedActors(EVioSenseType::Hearing);
    CHECK_EQ(heard.size(), static_cast<size_t>(1));
    CHECK(heard[0] == noisy_id);

    // Hearing stimulus expires after MaxAgeSeconds (1.5s)
    sys.Tick(world, 1.6f);
    CHECK(perception->GetPerceivedActors(EVioSenseType::Hearing).empty());
    CHECK(perception->GetStimulus(noisy_id) == nullptr);

    // 6. Damage event delivered to victim by UUIDv7
    const ooovio::Uuid7 attacker_id = ooovio::Uuid7::New();
    sys.ReportDamageEvent(observer->GetObjectId(), attacker_id, 35.0f, FVector(10.0, 0.0, 100.0));
    auto dmg = perception->GetPerceivedActors(EVioSenseType::Damage);
    CHECK_EQ(dmg.size(), static_cast<size_t>(1));
    CHECK(dmg[0] == attacker_id);
    const FVioStimulus* dmg_stim = perception->GetStimulus(attacker_id, EVioSenseType::Damage);
    CHECK(dmg_stim != nullptr);
    CHECK_NEAR(dmg_stim->Strength, 35.0f, 1e-4);
}

// ============================================================================
// 3. Hierarchical StateTree (UVioStateTree) — LCA Exit-Up / Enter-Down & Events
// ============================================================================

OOOVIO_TEST(vio_state_tree_lca_hierarchical_transitions_and_events) {
    UVioStateTree* tree = NewObject<UVioStateTree>();
    FVioStateTreeContext ctx;

    const ooovio::Uuid7 key_eval_ticks = ooovio::Uuid7::New();
    const ooovio::Uuid7 key_allow_b1 = ooovio::Uuid7::New();
    const ooovio::Uuid7 ev_alert = ooovio::Uuid7::New();
    const ooovio::Uuid7 ev_advance = ooovio::Uuid7::New();

    ctx.SetInt(key_eval_ticks, 0);
    ctx.SetBool(key_allow_b1, false);

    std::vector<std::string> log;

    const ooovio::Uuid7 id_root = ooovio::Uuid7::New();
    const ooovio::Uuid7 id_branch_a = ooovio::Uuid7::New();
    const ooovio::Uuid7 id_leaf_a1 = ooovio::Uuid7::New();
    const ooovio::Uuid7 id_leaf_a2 = ooovio::Uuid7::New();
    const ooovio::Uuid7 id_branch_b = ooovio::Uuid7::New();
    const ooovio::Uuid7 id_leaf_b1 = ooovio::Uuid7::New();

    // Evaluator increments tick counter in UUIDv7 blackboard
    FVioStateTreeEvaluator eval;
    eval.TickFn = [&](FVioStateTreeContext& c) {
        c.SetInt(key_eval_ticks, c.GetInt(key_eval_ticks) + 1);
    };
    tree->AddEvaluator(eval);

    // Root
    FVioStateTreeState st_root;
    st_root.StateId = id_root;
    st_root.OnEnter = [&](FVioStateTreeContext&) { log.push_back("enter:root"); };
    st_root.OnExit = [&](FVioStateTreeContext&) { log.push_back("exit:root"); };
    tree->AddState(st_root);

    // Branch A (child of Root)
    FVioStateTreeState st_branch_a;
    st_branch_a.StateId = id_branch_a;
    st_branch_a.ParentStateId = id_root;
    st_branch_a.OnEnter = [&](FVioStateTreeContext&) { log.push_back("enter:branchA"); };
    st_branch_a.OnExit = [&](FVioStateTreeContext&) { log.push_back("exit:branchA"); };
    {
        // Event transition on Branch A -> Leaf B1 (requires EnterCondition on Leaf B1)
        FVioStateTreeTransition tr;
        tr.TargetStateId = id_leaf_b1;
        tr.Trigger = EVioTransitionTrigger::OnEvent;
        tr.EventTagId = ev_alert;
        tr.Priority = 10;
        st_branch_a.Transitions.push_back(tr);
    }
    tree->AddState(st_branch_a);

    // Leaf A1 (child of Branch A) -> transitions to Leaf A2 on ev_advance
    FVioStateTreeState st_leaf_a1;
    st_leaf_a1.StateId = id_leaf_a1;
    st_leaf_a1.ParentStateId = id_branch_a;
    st_leaf_a1.OnEnter = [&](FVioStateTreeContext&) { log.push_back("enter:leafA1"); };
    st_leaf_a1.OnExit = [&](FVioStateTreeContext&) { log.push_back("exit:leafA1"); };
    {
        FVioStateTreeTransition tr;
        tr.TargetStateId = id_leaf_a2;
        tr.Trigger = EVioTransitionTrigger::OnEvent;
        tr.EventTagId = ev_advance;
        tr.Priority = 5;
        st_leaf_a1.Transitions.push_back(tr);
    }
    tree->AddState(st_leaf_a1);

    // Leaf A2 (child of Branch A)
    FVioStateTreeState st_leaf_a2;
    st_leaf_a2.StateId = id_leaf_a2;
    st_leaf_a2.ParentStateId = id_branch_a;
    st_leaf_a2.OnEnter = [&](FVioStateTreeContext&) { log.push_back("enter:leafA2"); };
    st_leaf_a2.OnExit = [&](FVioStateTreeContext&) { log.push_back("exit:leafA2"); };
    tree->AddState(st_leaf_a2);

    // Branch B (child of Root)
    FVioStateTreeState st_branch_b;
    st_branch_b.StateId = id_branch_b;
    st_branch_b.ParentStateId = id_root;
    st_branch_b.OnEnter = [&](FVioStateTreeContext&) { log.push_back("enter:branchB"); };
    st_branch_b.OnExit = [&](FVioStateTreeContext&) { log.push_back("exit:branchB"); };
    tree->AddState(st_branch_b);

    // Leaf B1 (child of Branch B) with EnterCondition & OnStateSucceeded back to Leaf A1
    FVioStateTreeState st_leaf_b1;
    st_leaf_b1.StateId = id_leaf_b1;
    st_leaf_b1.ParentStateId = id_branch_b;
    st_leaf_b1.EnterCondition = [&](const FVioStateTreeContext& c) {
        return c.GetBool(key_allow_b1);
    };
    st_leaf_b1.OnEnter = [&](FVioStateTreeContext&) { log.push_back("enter:leafB1"); };
    st_leaf_b1.OnTick = [&](FVioStateTreeContext&) { return EVioStateTreeStatus::Succeeded; };
    st_leaf_b1.OnExit = [&](FVioStateTreeContext&) { log.push_back("exit:leafB1"); };
    {
        FVioStateTreeTransition tr;
        tr.TargetStateId = id_leaf_a1;
        tr.Trigger = EVioTransitionTrigger::OnStateSucceeded;
        tr.Priority = 1;
        st_leaf_b1.Transitions.push_back(tr);
    }
    tree->AddState(st_leaf_b1);

    // Start directly at Leaf A1 -> enters [root, branchA, leafA1]
    CHECK(tree->Start(ctx, id_leaf_a1));
    CHECK_EQ(log.size(), static_cast<size_t>(3));
    CHECK(log[0] == "enter:root");
    CHECK(log[1] == "enter:branchA");
    CHECK(log[2] == "enter:leafA1");
    CHECK(tree->GetActiveLeafStateId() == id_leaf_a1);

    // Sibling transition: Leaf A1 -> Leaf A2 (LCA = Branch A -> ONLY leafA1 exits & leafA2 enters!)
    log.clear();
    tree->SendEvent(ctx, ev_advance);
    tree->Tick(ctx, 0.016f);
    CHECK_EQ(ctx.GetInt(key_eval_ticks), 1);
    CHECK(tree->GetActiveLeafStateId() == id_leaf_a2);
    CHECK_EQ(log.size(), static_cast<size_t>(2));
    CHECK(log[0] == "exit:leafA1");
    CHECK(log[1] == "enter:leafA2");

    // Cross-branch event blocked by EnterCondition (key_allow_b1 == false)
    log.clear();
    tree->SendEvent(ctx, ev_alert);
    tree->Tick(ctx, 0.016f);
    CHECK(tree->GetActiveLeafStateId() == id_leaf_a2);
    CHECK(log.empty());

    // Allow EnterCondition and re-send ev_alert -> LCA = Root -> exit [leafA2, branchA], enter [branchB, leafB1]
    ctx.SetBool(key_allow_b1, true);
    tree->SendEvent(ctx, ev_alert);
    tree->Tick(ctx, 0.016f);
    CHECK(tree->GetActiveLeafStateId() == id_leaf_b1);
    CHECK(tree->IsStateActive(id_root));
    CHECK(tree->IsStateActive(id_branch_b));
    CHECK(!tree->IsStateActive(id_branch_a));
    CHECK_EQ(log.size(), static_cast<size_t>(4));
    CHECK(log[0] == "exit:leafA2");
    CHECK(log[1] == "exit:branchA");
    CHECK(log[2] == "enter:branchB");
    CHECK(log[3] == "enter:leafB1");

    // Next tick: Leaf B1 returns Succeeded -> OnStateSucceeded transitions back to Leaf A1
    log.clear();
    tree->Tick(ctx, 0.016f);
    CHECK(tree->GetActiveLeafStateId() == id_leaf_a1);
    CHECK_EQ(log.size(), static_cast<size_t>(4));
    CHECK(log[0] == "exit:leafB1");
    CHECK(log[1] == "exit:branchB");
    CHECK(log[2] == "enter:branchA");
    CHECK(log[3] == "enter:leafA1");
}

// ============================================================================
// 4. Smart Objects (UVioSmartObjectSubsystem) — Tag Filter & Exclusive Claim
// ============================================================================

OOOVIO_TEST(vio_smart_objects_tag_filter_and_exclusive_claim) {
    UWorld* world = NewObject<UWorld>();
    UVioSmartObjectSubsystem* sos = world->GetSubsystem<UVioSmartObjectSubsystem>();
    CHECK(sos != nullptr);

    const FGameplayTag tag_seat = FGameplayTag::RequestTag(TEXT("Activity.Seat"));
    const FGameplayTag tag_bench = FGameplayTag::RequestTag(TEXT("Activity.Seat.Bench"));
    const FGameplayTag tag_work = FGameplayTag::RequestTag(TEXT("Activity.Work.Anvil"));

    FGameplayTagContainer bench_tags;
    bench_tags.AddTag(tag_bench);
    FGameplayTagContainer anvil_tags;
    anvil_tags.AddTag(tag_work);

    TArray<FTransform> bench_offsets;
    bench_offsets.Add(FTransform(FVector(-50.0, 0.0, 0.0)));
    bench_offsets.Add(FTransform(FVector(50.0, 0.0, 0.0)));

    TArray<FTransform> anvil_offsets;
    anvil_offsets.Add(FTransform(FVector(0.0, 0.0, 0.0)));

    const ooovio::Uuid7 bench_id = sos->RegisterSmartObject(
        FTransform(FVector(200.0, 0.0, 0.0)), bench_offsets, bench_tags);
    const ooovio::Uuid7 anvil_id = sos->RegisterSmartObject(
        FTransform(FVector(300.0, 0.0, 0.0)), anvil_offsets, anvil_tags);

    CHECK(bench_id.IsValid());
    CHECK(anvil_id.IsValid());
    CHECK_EQ(sos->GetSlotCount(), static_cast<size_t>(3));

    // Hierarchical tag query for parent tag Activity.Seat finds only the 2 bench slots
    FGameplayTagContainer req_seat;
    req_seat.AddTag(tag_seat);

    std::vector<FVioSmartObjectSlot> found;
    sos->FindSlots(FVector(0.0, 0.0, 0.0), 500.0, req_seat, true, found);
    CHECK_EQ(found.size(), static_cast<size_t>(2));
    // Nearest slot should be at X = 150 (200 - 50), second at X = 250 (200 + 50)
    CHECK_NEAR(found[0].WorldTransform.GetLocation().X, 150.0, 1e-3);
    CHECK_NEAR(found[1].WorldTransform.GetLocation().X, 250.0, 1e-3);

    const ooovio::Uuid7 npc_a = ooovio::Uuid7::New();
    const ooovio::Uuid7 npc_b = ooovio::Uuid7::New();
    const ooovio::Uuid7 target_slot_id = found[0].SlotId;

    // Exclusive claim by NPC A succeeds; second claim by NPC B fails
    FVioSmartObjectClaimHandle handle_a = sos->ClaimSlot(target_slot_id, npc_a);
    CHECK(handle_a.IsValid());
    FVioSmartObjectClaimHandle handle_b_fail = sos->ClaimSlot(target_slot_id, npc_b);
    CHECK(!handle_b_fail.IsValid());

    // Unclaimed filter now returns only 1 bench slot
    sos->FindSlots(FVector(0.0, 0.0, 0.0), 500.0, req_seat, true, found);
    CHECK_EQ(found.size(), static_cast<size_t>(1));

    // UseSlot transitions bInUse = true; invalid/mismatched handle rejected
    CHECK(sos->UseSlot(handle_a));
    const FVioSmartObjectSlot* slot_ptr = sos->GetSlot(target_slot_id);
    CHECK(slot_ptr != nullptr && slot_ptr->bClaimed && slot_ptr->bInUse && slot_ptr->ClaimantId == npc_a);

    FVioSmartObjectClaimHandle forged = handle_a;
    forged.ClaimantId = npc_b;
    CHECK(!sos->ReleaseSlot(forged));

    // Release by NPC A succeeds, allowing NPC B to claim
    CHECK(sos->ReleaseSlot(handle_a));
    CHECK(!sos->UseSlot(handle_a)); // stale handle rejected
    slot_ptr = sos->GetSlot(target_slot_id);
    CHECK(slot_ptr != nullptr && !slot_ptr->bClaimed && !slot_ptr->bInUse);

    FVioSmartObjectClaimHandle handle_b = sos->ClaimSlot(target_slot_id, npc_b);
    CHECK(handle_b.IsValid());
}

// ============================================================================
// 5. RVO / ORCA Crowd Avoidance — 20 Agents Crossing a Circle with Zero Overlaps
// ============================================================================

OOOVIO_TEST(vio_rvo_crowd_20_agents_circle_crossing_zero_overlaps) {
    FVioCrowdManager crowd;
    constexpr int kNumAgents = 20;
    constexpr double kCircleRadiusCm = 650.0;
    constexpr float kAgentRadiusCm = 35.0f;
    constexpr float kMaxSpeedCmS = 260.0f;

    std::vector<ooovio::Uuid7> agent_ids;
    std::vector<FVector> goals;
    agent_ids.reserve(kNumAgents);
    goals.reserve(kNumAgents);

    for (int i = 0; i < kNumAgents; ++i) {
        const double angle = (2.0 * PI * static_cast<double>(i)) / static_cast<double>(kNumAgents);
        const FVector start_pos(std::cos(angle) * kCircleRadiusCm, std::sin(angle) * kCircleRadiusCm, 0.0);
        const FVector goal_pos(-start_pos.X, -start_pos.Y, 0.0);

        FVioCrowdAgent agent;
        agent.Position = start_pos;
        agent.RadiusCm = kAgentRadiusCm;
        agent.MaxSpeedCmS = kMaxSpeedCmS;
        agent.NeighborDistCm = 450.0f;
        agent.TimeHorizonS = 2.0f;

        agent_ids.push_back(crowd.AddAgent(agent));
        goals.push_back(goal_pos);
    }

    CHECK_EQ(crowd.GetAgentCount(), static_cast<size_t>(kNumAgents));

    const float dt = 1.0f / 30.0f;
    constexpr int kSteps = 320;
    int overlap_violations = 0;
    const double min_allowed_dist = static_cast<double>(kAgentRadiusCm * 2.0f) - 0.5;

    for (int step = 0; step < kSteps; ++step) {
        for (int i = 0; i < kNumAgents; ++i) {
            const FVioCrowdAgent* a = crowd.GetAgent(agent_ids[i]);
            FVector to_goal = goals[i] - a->Position;
            to_goal.Z = 0.0;
            const double dist = to_goal.Size();
            FVector pref = FVector::ZeroVector;
            if (dist > 5.0) {
                const double speed = std::min(static_cast<double>(kMaxSpeedCmS), dist / static_cast<double>(dt));
                pref = (to_goal / dist) * speed;
            }
            crowd.SetPreferredVelocity(agent_ids[i], pref);
        }

        crowd.Step(dt);

        // Verify zero pairwise overlaps on every simulation step
        for (int i = 0; i < kNumAgents; ++i) {
            const FVector pi = crowd.GetAgent(agent_ids[i])->Position;
            for (int j = i + 1; j < kNumAgents; ++j) {
                const FVector pj = crowd.GetAgent(agent_ids[j])->Position;
                const double d = FVector::Dist2D(pi, pj);
                if (d < min_allowed_dist) {
                    ++overlap_violations;
                }
            }
        }
    }

    CHECK_EQ(overlap_violations, 0);

    // All 20 agents must have crossed the circle and reached their antipodal goals
    for (int i = 0; i < kNumAgents; ++i) {
        const FVioCrowdAgent* a = crowd.GetAgent(agent_ids[i]);
        const double remaining = FVector::Dist2D(a->Position, goals[i]);
        CHECK(remaining < 35.0);
    }

    // Verify NavLinkProxy & NavRegion helpers
    FNavLinkProxy link;
    link.Start = FVector(0.0, 0.0, 0.0);
    link.End = FVector(200.0, 0.0, 100.0);
    link.bBidirectional = true;
    const ooovio::Uuid7 link_id = crowd.AddNavLink(link);
    CHECK(link_id.IsValid());

    std::vector<FNavLinkProxy> near_links;
    crowd.FindNavLinksNear(FVector(195.0, 0.0, 100.0), 30.0, near_links);
    CHECK_EQ(near_links.size(), static_cast<size_t>(1));
    FVector exit_pt;
    CHECK(near_links[0].CanTraverseFrom(FVector(195.0, 0.0, 100.0), 30.0, exit_pt));
    CHECK_NEAR(exit_pt.X, 0.0, 1e-3);

    FNavRegion mud;
    mud.Bounds = FBox(FVector(-100.0, -100.0, -50.0), FVector(100.0, 100.0, 50.0));
    mud.CostMultiplier = 2.5f;
    crowd.AddNavRegion(mud);
    CHECK_NEAR(crowd.GetRegionCostMultiplier(FVector(0.0, 0.0, 0.0)), 2.5f, 1e-4);
    CHECK_NEAR(crowd.GetRegionCostMultiplier(FVector(500.0, 0.0, 0.0)), 1.0f, 1e-4);
}

// ============================================================================
// 6. Mass ECS — 10,000 Entities Parallel Tick, Swap-Remove, Spatial Query & ISM
// ============================================================================

OOOVIO_TEST(vio_mass_ecs_10000_entities_parallel_spatial_and_ism_sync) {
    FVioMassEntityManager ecs;
    constexpr size_t kEntityCount = 10000;
    const uint32_t mask = FMassArchetypeMask::Transform |
                          FMassArchetypeMask::Velocity |
                          FMassArchetypeMask::Avoidance |
                          FMassArchetypeMask::Goal;

    std::vector<ooovio::Uuid7> ids;
    ecs.SpawnEntities(kEntityCount, mask, &ids);
    CHECK_EQ(ids.size(), kEntityCount);
    CHECK_EQ(ecs.GetEntityCount(), kEntityCount);
    CHECK_EQ(ecs.GetArchetypeCount(), static_cast<size_t>(1));
    CHECK_EQ(ecs.GetChunkCount(0), static_cast<size_t>((kEntityCount + FMassChunk::kCapacity - 1) / FMassChunk::kCapacity));

    // Place 10,000 entities on a 100x100 grid with 100 cm spacing, each heading +500 cm in +X
    for (size_t i = 0; i < kEntityCount; ++i) {
        const float gx = static_cast<float>(i % 100) * 100.0f;
        const float gy = static_cast<float>(i / 100) * 100.0f;
        CHECK(ecs.SetEntityTransform(ids[i], FVector(gx, gy, 0.0), 0.0f, 1.0f));
        CHECK(ecs.SetEntityAvoidance(ids[i], 30.0f, 200.0f));
        CHECK(ecs.SetEntityGoal(ids[i], FVector(gx + 500.0f, gy, 0.0)));
    }

    // Test O(1) swap-remove on first, middle, and last entities
    CHECK(ecs.DestroyEntity(ids[0]));
    CHECK(ecs.DestroyEntity(ids[128]));
    CHECK(ecs.DestroyEntity(ids[kEntityCount - 1]));
    CHECK_EQ(ecs.GetEntityCount(), kEntityCount - 3);
    CHECK(!ecs.HasEntity(ids[0]));
    CHECK(!ecs.HasEntity(ids[128]));
    CHECK(!ecs.HasEntity(ids[kEntityCount - 1]));

    // Verify surviving neighbor handle remained valid after swap-remove
    FVector surviving_pos;
    CHECK(ecs.GetEntityTransform(ids[255], surviving_pos));
    CHECK_NEAR(surviving_pos.X, 5500.0, 1e-2);
    CHECK_NEAR(surviving_pos.Y, 200.0, 1e-2);

    // Register Avoidance + Movement + custom parallel chunk counter processor
    ecs.AddDefaultAvoidanceProcessor(250.0f);
    ecs.AddDefaultMovementProcessor();

    std::atomic<uint32_t> processed_entities{0};
    const ooovio::Uuid7 custom_proc_id = ooovio::Uuid7::New();
    ecs.AddProcessor(custom_proc_id, mask, [&](FMassChunk& chunk, float) {
        processed_entities.fetch_add(chunk.Count, std::memory_order_relaxed);
    });

    // Tick 5 frames of 0.1s (total 0.5s at 200 cm/s -> +100 cm in +X)
    for (int f = 0; f < 5; ++f) {
        ecs.Tick(0.1f);
    }
    CHECK_EQ(processed_entities.load(), static_cast<uint32_t>((kEntityCount - 3) * 5));

    // Check sample entity moved forward toward its +X goal
    FVector moved_pos;
    float moved_yaw = 0.0f;
    CHECK(ecs.GetEntityTransform(ids[500], moved_pos, &moved_yaw));
    CHECK(moved_pos.X > 90.0); // started at (0, 500), moved ~100 cm in +X
    CHECK_NEAR(moved_yaw, 0.0f, 5.0f);

    // Spatial hash query vs exact brute-force verification
    ecs.RebuildSpatialHash(250.0f);
    const FVector query_center(2550.0, 2550.0, 0.0);
    const float query_radius = 260.0f;
    std::vector<ooovio::Uuid7> spatial_hits;
    ecs.QueryRadius(query_center, query_radius, spatial_hits);
    CHECK(!spatial_hits.empty());

    std::unordered_set<ooovio::Uuid7> expected_hits;
    for (size_t i = 0; i < kEntityCount; ++i) {
        FVector p;
        if (!ecs.GetEntityTransform(ids[i], p)) continue;
        if (FVector::Distance(p, query_center) <= static_cast<double>(query_radius)) {
            expected_hits.insert(ids[i]);
        }
    }
    CHECK_EQ(spatial_hits.size(), expected_hits.size());
    for (const auto& hit_id : spatial_hits) {
        CHECK(expected_hits.find(hit_id) != expected_hits.end());
    }

    // Batch sync to UInstancedStaticMeshComponent
    UWorld* world = NewObject<UWorld>();
    AActor* crowd_actor = world->SpawnActor<AActor>();
    UInstancedStaticMeshComponent* ism = NewObject<UInstancedStaticMeshComponent>(crowd_actor);
    crowd_actor->SetRootComponent(ism);

    ecs.SyncToInstancedMesh(ism, mask);
    CHECK_EQ(static_cast<size_t>(ism->GetInstanceCount()), kEntityCount - 3);

    // Verify first instance transform & UUIDv7 ID match chunk 0 row 0
    const FMassChunk* chunk0 = ecs.GetChunk(0, 0);
    CHECK(chunk0 != nullptr && chunk0->Count > 0);
    FTransform inst0_xf;
    CHECK(ism->GetInstanceTransform(0, inst0_xf, true));
    CHECK(ism->GetInstanceId(0) == chunk0->EntityIds[0]);
    CHECK_NEAR(inst0_xf.GetLocation().X, chunk0->PosX[0], 1e-2);
    CHECK_NEAR(inst0_xf.GetLocation().Y, chunk0->PosY[0], 1e-2);
}
