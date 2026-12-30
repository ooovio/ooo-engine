#pragma once

#include "ooovio/uuid7.h"
#include "ue/CoreMinimal.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

enum class EVioCellState : uint8 {
    Unloaded = 0,
    Loading  = 1,
    Loaded   = 2
};

struct FVioStreamCell {
    ooovio::Uuid7 cell_id;
    int32_t grid_x = 0;
    int32_t grid_y = 0;
    FBox bounds;
    EVioCellState state = EVioCellState::Unloaded;
    std::vector<ooovio::Uuid7> actor_ids;
    std::function<void(FVioStreamCell&)> on_load;
    std::function<void(FVioStreamCell&)> on_unload;
};

struct FVioStreamingResult {
    std::vector<ooovio::Uuid7> newly_loaded;
    std::vector<ooovio::Uuid7> newly_unloaded;
    size_t total_loaded = 0;
};

class UVioWorldStreamer : public UObject {
    OOOVIO_DECLARE_CLASS(UVioWorldStreamer, UObject, VioStream)
public:
    double CellSizeCm = 10000.0;
    double LoadRadiusCm = 25000.0;
    double UnloadRadiusCm = 32000.0;
    double MaxStreamStepMs = 2.0;

    ooovio::Uuid7 RegisterCell(int32_t gx,
                               int32_t gy,
                               std::function<void(FVioStreamCell&)> on_load = nullptr,
                               std::function<void(FVioStreamCell&)> on_unload = nullptr);

    FVioStreamingResult UpdateStreaming(const FVector& viewer_location);
    FVioStreamingResult UpdateStreamingPrioritized(const FVector& viewer_location,
                                                   const FVector& viewer_forward,
                                                   double budget_ms = -1.0);

    double GetLastStreamStepMs() const { return last_step_ms_; }
    double GetP99StreamStepMs() const;
    size_t GetPendingLoadCount() const { return pending_load_count_; }

    FVioStreamCell* FindCellById(const ooovio::Uuid7& cell_id);
    const FVioStreamCell* FindCellById(const ooovio::Uuid7& cell_id) const;

    size_t LoadedCellCount() const;
    std::string DumpStreamingJson() const;

private:
    static uint64_t MakeGridKey(int32_t gx, int32_t gy);
    FBox ComputeCellBounds(int32_t gx, int32_t gy) const;

    std::vector<std::unique_ptr<FVioStreamCell>> cells_;
    std::unordered_map<ooovio::Uuid7, FVioStreamCell*> cells_by_id_;
    std::unordered_map<uint64_t, ooovio::Uuid7> cell_id_by_grid_;
    std::vector<double> step_ms_history_;
    double last_step_ms_ = 0.0;
    size_t pending_load_count_ = 0;
};
