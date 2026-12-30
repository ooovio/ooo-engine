#include "ooovio/gc.h"
#include "ooovio/telemetry.h"

#include <queue>
#include <unordered_set>

namespace ooovio {

namespace {

class MarkCollector final : public FReferenceCollector {
public:
    std::unordered_set<Uuid7> Visited;
    std::queue<UObject*> Worklist;

    void AddReferencedObject(UObject* Obj) override {
        if (!Obj || Obj->IsGarbage()) return;
        if (Visited.insert(Obj->GetObjectId()).second) {
            Worklist.push(Obj);
        }
    }
};

} // namespace

GarbageCollector& GarbageCollector::Get() {
    static GarbageCollector GC;
    return GC;
}

GCStats GarbageCollector::CollectGarbage(const std::vector<UObject*>& extra_roots) {
    double t0 = FPlatformTime::Seconds();
    GCStats stats{};

    std::vector<UObject*> all_objs;
    ObjectRegistry::Get().GetAllObjects(all_objs);
    stats.total_before = all_objs.size();

    MarkCollector collector;
    for (UObject* obj : all_objs) {
        if (obj && obj->IsRooted() && !obj->IsGarbage()) {
            collector.AddReferencedObject(obj);
        }
    }
    for (UObject* r : extra_roots) {
        collector.AddReferencedObject(r);
    }

    // BFS mark phase following AddReferencedObjects + reflected ObjectPtr properties
    while (!collector.Worklist.empty()) {
        UObject* cur = collector.Worklist.front();
        collector.Worklist.pop();
        cur->AddReferencedObjects(collector);

        if (const UClass* cls = cur->GetClass()) {
            for (const UClass* c = cls; c != nullptr; c = c->SuperClass) {
                for (const auto& prop : c->Properties) {
                    if (prop.Type == EPropertyType::ObjectPtr) {
                        UObject* const* ptr = static_cast<UObject* const*>(prop.ContainerPtrToValuePtr(cur));
                        if (ptr && *ptr) collector.AddReferencedObject(*ptr);
                    }
                }
            }
        }
    }

    stats.reachable = collector.Visited.size();

    // Sweep phase: collect unreachable or explicitly garbage-marked objects
    std::vector<UObject*> to_sweep;
    for (UObject* obj : all_objs) {
        if (!obj) continue;
        if (obj->IsGarbage() || collector.Visited.find(obj->GetObjectId()) == collector.Visited.end()) {
            to_sweep.push_back(obj);
        }
    }

    for (UObject* obj : to_sweep) {
        delete obj;
    }

    stats.collected = to_sweep.size();
    stats.elapsed_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
    return stats;
}

GCStats GarbageCollector::PurgeGarbageMarked() {
    double t0 = FPlatformTime::Seconds();
    GCStats stats{};
    std::vector<UObject*> all_objs;
    ObjectRegistry::Get().GetAllObjects(all_objs);
    stats.total_before = all_objs.size();

    std::vector<UObject*> to_sweep;
    for (UObject* obj : all_objs) {
        if (obj && obj->IsGarbage()) to_sweep.push_back(obj);
    }
    for (UObject* obj : to_sweep) delete obj;

    stats.collected = to_sweep.size();
    stats.reachable = stats.total_before - stats.collected;
    stats.elapsed_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
    return stats;
}

} // namespace ooovio
