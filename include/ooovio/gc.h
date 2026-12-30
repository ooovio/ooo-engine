#pragma once

#include "ue/CoreMinimal.h"
#include <cstddef>

namespace ooovio {

struct GCStats {
    size_t total_before = 0;
    size_t reachable = 0;
    size_t collected = 0;
    double elapsed_ms = 0.0;
};

class GarbageCollector {
public:
    static GarbageCollector& Get();

    // Mark from all RF_RootSet UObjects (plus optional extra roots) and sweep unreachable objects.
    GCStats CollectGarbage(const std::vector<UObject*>& extra_roots = {});

    // Sweep only explicitly MarkAsGarbage()-flagged objects (fast incremental purge).
    GCStats PurgeGarbageMarked();
};

} // namespace ooovio
