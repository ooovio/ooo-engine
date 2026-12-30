#include "test_framework.h"
#include "ooovio/gc.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/umap_loader.h"
#include "ooovio/uht.h"
#include "ue/Delegates/Delegate.h"
#include "ue/TimerManager.h"
#include "ue/Engine/GameInstance.h"
#include "ue/Engine/DataTable.h"
#include "ue/Engine/GameplayStatics.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Misc/Paths.h"

#include <string>
#include <vector>

namespace {

class UTestNode : public UObject {
    OOOVIO_DECLARE_CLASS(UTestNode, UObject, Test)
public:
    UTestNode* Child = nullptr;
    int32 Value = 0;

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        UObject::AddReferencedObjects(Collector);
        if (Child) Collector.AddReferencedObject(Child);
    }
};

class UTestWorldSub : public UWorldSubsystem {
    OOOVIO_DECLARE_CLASS(UTestWorldSub, UWorldSubsystem, Test)
public:
    bool bInitialized = false;
    virtual void Initialize() override { bInitialized = true; }
};

class UTestGISub : public UGameInstanceSubsystem {
    OOOVIO_DECLARE_CLASS(UTestGISub, UGameInstanceSubsystem, Test)
public:
    int32 Counter = 0;
    virtual void Initialize() override { Counter = 7; }
};

} // namespace

OOOVIO_TEST(gc_mark_and_sweep_and_reflection) {
    auto* root = NewObject<UTestNode>();
    auto* child = NewObject<UTestNode>();
    auto* orphan = NewObject<UTestNode>();
    root->AddToRoot();
    root->Child = child;

    ooovio::Uuid7 root_id = root->GetObjectId();
    ooovio::Uuid7 child_id = child->GetObjectId();
    ooovio::Uuid7 orphan_id = orphan->GetObjectId();

    CHECK(IsValid(root));
    CHECK(IsValid(orphan));

    // Mark orphan explicitly and purge
    orphan->MarkAsGarbage();
    CHECK(!IsValid(orphan));
    auto pstats = ooovio::GarbageCollector::Get().PurgeGarbageMarked();
    CHECK(pstats.collected >= 1u);
    CHECK(ooovio::ObjectRegistry::Get().FindObjectById(orphan_id) == nullptr);
    CHECK(ooovio::ObjectRegistry::Get().FindObjectById(root_id) == root);
    CHECK(ooovio::ObjectRegistry::Get().FindObjectById(child_id) == child);

    // Detach child -> full mark-and-sweep collects unreachable child while preserving root
    root->Child = nullptr;
    auto gcstats = ooovio::GarbageCollector::Get().CollectGarbage();
    CHECK(gcstats.collected >= 1u);
    CHECK(ooovio::ObjectRegistry::Get().FindObjectById(child_id) == nullptr);
    CHECK(ooovio::ObjectRegistry::Get().FindObjectById(root_id) == root);

    // Property & function reflection on UClass
    UClass* cls = UTestNode::StaticClass();
    size_t val_off = static_cast<size_t>(reinterpret_cast<const uint8*>(&root->Value) - reinterpret_cast<const uint8*>(root));
    cls->AddProperty(FName(TEXT("Value")), EPropertyType::Int32, val_off, sizeof(int32), "int32");
    const FProperty* vp = cls->FindPropertyByName(FName(TEXT("Value")));
    CHECK(vp != nullptr);
    *static_cast<int32*>(vp->ContainerPtrToValuePtr(root)) = 1234;
    CHECK_EQ(root->Value, 1234);

    root->RemoveFromRoot();
    delete root;
}

OOOVIO_TEST(delegates_timers_subsystems_datatables_savegame) {
    // Delegates + Multicast Delegates
    DECLARE_DELEGATE_OneParam(FIntDel, int32);
    FIntDel single;
    int32 acc = 0;
    single.BindLambda([&](int32 v) { acc += v; });
    CHECK(single.ExecuteIfBound(15));
    CHECK_EQ(acc, 15);

    DECLARE_MULTICAST_DELEGATE_TwoParams(FPairMulti, int32, int32);
    FPairMulti multi;
    auto h1 = multi.AddLambda([&](int32 a, int32 b) { acc += a * b; });
    auto h2 = multi.AddLambda([&](int32 a, int32 b) { acc += a + b; });
    multi.Broadcast(3, 4); // +12 +7 = 34
    CHECK_EQ(acc, 34);
    CHECK(multi.Remove(h1));
    multi.Broadcast(2, 5); // +7 = 41
    CHECK_EQ(acc, 41);
    (void)h2;

    // TimerManager + WorldSubsystems + GameInstanceSubsystems
    UWorld* w = NewObject<UWorld>();
    auto* gi = NewObject<UGameInstance>();
    w->GameInstancePrivate = gi;

    auto* ws = w->GetSubsystem<UTestWorldSub>();
    CHECK(ws != nullptr && ws->bInitialized && ws->GetWorld() == w);
    auto* gis = gi->GetSubsystem<UTestGISub>();
    CHECK(gis != nullptr && gis->Counter == 7);

    int32 ticks_fired = 0;
    FTimerHandle th;
    w->GetTimerManager().SetTimer(th, [&]() { ticks_fired++; }, 0.1f, true);
    CHECK(w->GetTimerManager().IsTimerActive(th));
    w->Tick(0.05f);
    CHECK_EQ(ticks_fired, 0);
    w->Tick(0.06f);
    CHECK_EQ(ticks_fired, 1);
    w->GetTimerManager().PauseTimer(th);
    w->Tick(0.2f);
    CHECK_EQ(ticks_fired, 1);
    w->GetTimerManager().UnPauseTimer(th);
    w->Tick(0.11f);
    CHECK_EQ(ticks_fired, 2);
    w->GetTimerManager().ClearTimer(th);
    CHECK(!th.IsValid());

    // DataTable JSON + CSV + TSoftObjectPtr + SaveGame
    auto* dt = NewObject<UDataTable>();
    CHECK(dt->CreateTableFromCSVString(TEXT("Name,Speed,Habitat\nAcorn,2.4,Orchard\nMaple,3.1,Willow")));
    CHECK_EQ(dt->GetRowCount(), 2);
    auto row = dt->FindRowJson(FName(TEXT("Maple")));
    CHECK(row.IsValid());
    CHECK_NEAR(row->GetNumberField(TEXT("Speed")), 3.1, 1e-6);
    CHECK_EQ(row->GetStringField(TEXT("Habitat")).Std(), std::string("Willow"));

    TSoftObjectPtr<UStaticMesh> softSphere(TEXT("/Engine/BasicShapes/Sphere.Sphere"));
    CHECK(softSphere.LoadSynchronous() != nullptr);

    FPaths::SetProjectDir(FString(ooovio_test::TempFilePath("ooovio_save_test")));
    auto* sg = NewObject<USaveGame>();
    sg->StringFields.Add(TEXT("Player"), TEXT("Agent01"));
    sg->IntFields.Add(TEXT("Score"), 9001);
    CHECK(UGameplayStatics::SaveGameToSlot(sg, TEXT("SlotA"), 0));
    CHECK(UGameplayStatics::DoesSaveGameExist(TEXT("SlotA"), 0));
    auto* loaded = UGameplayStatics::LoadGameFromSlot(TEXT("SlotA"), 0);
    CHECK(loaded != nullptr);
    CHECK_EQ(loaded->StringFields.FindRef(TEXT("Player")).Std(), std::string("Agent01"));
    CHECK_EQ(loaded->IntFields.FindRef(TEXT("Score")), 9001);
}

OOOVIO_TEST(pak_vfs_and_umap_level_loader) {
    // Write a compressed ooovio-style .pak archive, mount it, and read via FFileHelper!
    const std::string pak_path = ooovio_test::TempFilePath("ooovio_test_archive.pak");
    std::string payload = "Hello from ooo-engine compressed ooovio PakVFS! ";
    for (int i = 0; i < 8; ++i) payload += payload; // compressible
    std::vector<uint8_t> raw(payload.begin(), payload.end());
    std::string err;
    CHECK(ooovio::PakVFS::WritePakArchive(pak_path, {{"Game/Config/TestPak.txt", raw}}, true, &err));
    CHECK(ooovio::PakVFS::Get().MountPak(pak_path, "", &err));
    CHECK(ooovio::PakVFS::Get().FileExists("Game/Config/TestPak.txt"));

    FString read_back;
    CHECK(FFileHelper::LoadFileToString(read_back, TEXT("Game/Config/TestPak.txt")));
    CHECK_EQ(read_back.Std(), payload);
    ooovio::PakVFS::Get().UnmountAll();

    // Load a level descriptor via umap_loader
    const std::string lvl_path = ooovio_test::TempFilePath("ooovio_test_level.json");
    FString lvl_json = TEXT(
        "{\"actors\":["
        "{\"type\":\"CameraActor\",\"location\":[0,0,200],\"rotation\":[-10,0,0]},"
        "{\"type\":\"DirectionalLight\",\"rotation\":[-45,-45,0],\"intensity\":4.0},"
        "{\"type\":\"StaticMeshActor\",\"location\":[100,0,50],\"mesh\":\"/Engine/BasicShapes/Sphere.Sphere\"}"
        "]}"
    );
    CHECK(FFileHelper::SaveStringToFile(lvl_json, lvl_path.c_str()));
    UWorld* w = NewObject<UWorld>();
    auto r = ooovio::LoadLevelIntoWorld(w, lvl_path);
    CHECK(r.ok);
    CHECK_EQ(r.actors_spawned, 3);
    CHECK(w->Actors.Num() == 3);
}
