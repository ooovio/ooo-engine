#include "ooovio/vio_streaming.h"
#include "ooovio/job_system.h"
#include "ooovio/telemetry.h"

#include <algorithm>
#include <sstream>

namespace {

const char* CellStateToString(EVioCellState state) {
    switch (state) {
        case EVioCellState::Unloaded: return "Unloaded";
        case EVioCellState::Loading:  return "Loading";
        case EVioCellState::Loaded:   return "Loaded";
    }
    return "Unloaded";
}

} // namespace

uint64_t UVioWorldStreamer::MakeGridKey(int32_t gx, int32_t gy) {
    const uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(gx));
    const uint64_t uy = static_cast<uint64_t>(static_cast<uint32_t>(gy));
    return (ux << 32) | uy;
}

FBox UVioWorldStreamer::ComputeCellBounds(int32_t gx, int32_t gy) const {
    const double size = std::max(1.0, CellSizeCm);
    const double half = size * 0.5;
    const double cx = static_cast<double>(gx) * size;
    const double cy = static_cast<double>(gy) * size;
    constexpr double kHalfHeightCm = 100000.0;
    return FBox(FVector(cx - half, cy - half, -kHalfHeightCm),
                FVector(cx + half, cy + half, kHalfHeightCm));
}

ooovio::Uuid7 UVioWorldStreamer::RegisterCell(int32_t gx,
                                              int32_t gy,
                                              std::function<void(FVioStreamCell&)> on_load,
                                              std::function<void(FVioStreamCell&)> on_unload) {
    const uint64_t grid_key = MakeGridKey(gx, gy);
    auto existing_it = cell_id_by_grid_.find(grid_key);
    if (existing_it != cell_id_by_grid_.end()) {
        if (FVioStreamCell* existing = FindCellById(existing_it->second)) {
            existing->bounds = ComputeCellBounds(gx, gy);
            if (on_load) existing->on_load = std::move(on_load);
            if (on_unload) existing->on_unload = std::move(on_unload);
            return existing->cell_id;
        }
    }

    auto cell = std::make_unique<FVioStreamCell>();
    cell->cell_id = ooovio::Uuid7::New();
    cell->grid_x = gx;
    cell->grid_y = gy;
    cell->bounds = ComputeCellBounds(gx, gy);
    cell->state = EVioCellState::Unloaded;
    cell->on_load = std::move(on_load);
    cell->on_unload = std::move(on_unload);

    const ooovio::Uuid7 id = cell->cell_id;
    FVioStreamCell* raw = cell.get();
    cells_.push_back(std::move(cell));
    cells_by_id_.emplace(id, raw);
    cell_id_by_grid_.emplace(grid_key, id);
    return id;
}

FVioStreamingResult UVioWorldStreamer::UpdateStreaming(const FVector& viewer_location) {
    FVioStreamingResult result;

    const double effective_load = std::max(0.0, LoadRadiusCm);
    const double effective_unload = std::max(effective_load, UnloadRadiusCm);

    std::vector<FVioStreamCell*> to_load;
    std::vector<FVioStreamCell*> to_unload;
    to_load.reserve(cells_.size());
    to_unload.reserve(cells_.size());

    for (const auto& cell_ptr : cells_) {
        FVioStreamCell* cell = cell_ptr.get();
        if (!cell) continue;
        const FVector center = cell->bounds.GetCenter();
        const double dist_2d = FVector::Dist2D(viewer_location, center);

        if (cell->state == EVioCellState::Unloaded && dist_2d <= effective_load) {
            cell->state = EVioCellState::Loading;
            to_load.push_back(cell);
        } else if (cell->state == EVioCellState::Loaded && dist_2d > effective_unload) {
            to_unload.push_back(cell);
        }
    }

    if (!to_load.empty()) {
        ooovio::JobSystem::Get().ParallelFor(to_load.size(), 1, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                FVioStreamCell* cell = to_load[i];
                if (cell->on_load) {
                    cell->on_load(*cell);
                }
                cell->state = EVioCellState::Loaded;
            }
        });

        result.newly_loaded.reserve(to_load.size());
        for (FVioStreamCell* cell : to_load) {
            result.newly_loaded.push_back(cell->cell_id);
        }
    }

    if (!to_unload.empty()) {
        result.newly_unloaded.reserve(to_unload.size());
        for (FVioStreamCell* cell : to_unload) {
            if (cell->on_unload) {
                cell->on_unload(*cell);
            }
            cell->state = EVioCellState::Unloaded;
            result.newly_unloaded.push_back(cell->cell_id);
        }
    }

    result.total_loaded = LoadedCellCount();
    return result;
}

FVioStreamingResult UVioWorldStreamer::UpdateStreamingPrioritized(const FVector& viewer_location,
                                                                  const FVector& viewer_forward,
                                                                  double budget_ms) {
    const double t0 = FPlatformTime::Seconds();
    FVioStreamingResult result;
    const double eff_budget = (budget_ms > 0.0) ? budget_ms : std::max(0.05, MaxStreamStepMs);
    const double effective_load = std::max(0.0, LoadRadiusCm);
    const double effective_unload = std::max(effective_load, UnloadRadiusCm);

    FVector fwd2d(viewer_forward.X, viewer_forward.Y, 0.0);
    const double flen = fwd2d.Size2D();
    if (flen > 1e-6) fwd2d /= flen;
    else fwd2d = FVector(1.0, 0.0, 0.0);

    struct LoadCand {
        FVioStreamCell* cell = nullptr;
        double score = 0.0; // lower loads first
    };
    std::vector<LoadCand> to_load;
    std::vector<FVioStreamCell*> to_unload;
    for (const auto& cell_ptr : cells_) {
        FVioStreamCell* cell = cell_ptr.get();
        if (!cell) continue;
        const FVector center = cell->bounds.GetCenter();
        const double dist_2d = FVector::Dist2D(viewer_location, center);
        if (cell->state == EVioCellState::Unloaded && dist_2d <= effective_load) {
            FVector to_cell(center.X - viewer_location.X, center.Y - viewer_location.Y, 0.0);
            const double clen = to_cell.Size2D();
            double cos_ang = (clen > 1e-4) ? ((to_cell.X * fwd2d.X + to_cell.Y * fwd2d.Y) / clen) : 1.0;
            double cone_boost = 1.0 + 0.75 * std::max(0.0, cos_ang);
            to_load.push_back({cell, dist_2d / cone_boost});
        } else if (cell->state == EVioCellState::Loaded && dist_2d > effective_unload) {
            to_unload.push_back(cell);
        }
    }

    std::sort(to_load.begin(), to_load.end(), [](const LoadCand& a, const LoadCand& b) {
        return a.score < b.score;
    });

    size_t loaded_this_step = 0u;
    for (const auto& cand : to_load) {
        if (loaded_this_step > 0u) {
            const double elapsed_ms = (FPlatformTime::Seconds() - t0) * 1000.0;
            if (elapsed_ms >= eff_budget) break;
        }
        cand.cell->state = EVioCellState::Loading;
        if (cand.cell->on_load) cand.cell->on_load(*cand.cell);
        cand.cell->state = EVioCellState::Loaded;
        result.newly_loaded.push_back(cand.cell->cell_id);
        ++loaded_this_step;
    }
    pending_load_count_ = (to_load.size() > loaded_this_step) ? (to_load.size() - loaded_this_step) : 0u;

    for (FVioStreamCell* cell : to_unload) {
        if (cell->on_unload) cell->on_unload(*cell);
        cell->state = EVioCellState::Unloaded;
        result.newly_unloaded.push_back(cell->cell_id);
    }

    last_step_ms_ = (FPlatformTime::Seconds() - t0) * 1000.0;
    step_ms_history_.push_back(last_step_ms_);
    if (step_ms_history_.size() > 256u) step_ms_history_.erase(step_ms_history_.begin());
    result.total_loaded = LoadedCellCount();
    return result;
}

double UVioWorldStreamer::GetP99StreamStepMs() const {
    if (step_ms_history_.empty()) return 0.0;
    std::vector<double> sorted = step_ms_history_;
    std::sort(sorted.begin(), sorted.end());
    size_t idx = static_cast<size_t>(std::min<double>(static_cast<double>(sorted.size() - 1u),
                                                      std::ceil(static_cast<double>(sorted.size()) * 0.99) - 1.0));
    return sorted[idx];
}

FVioStreamCell* UVioWorldStreamer::FindCellById(const ooovio::Uuid7& cell_id) {
    auto it = cells_by_id_.find(cell_id);
    return it != cells_by_id_.end() ? it->second : nullptr;
}

const FVioStreamCell* UVioWorldStreamer::FindCellById(const ooovio::Uuid7& cell_id) const {
    auto it = cells_by_id_.find(cell_id);
    return it != cells_by_id_.end() ? it->second : nullptr;
}

size_t UVioWorldStreamer::LoadedCellCount() const {
    size_t count = 0;
    for (const auto& cell_ptr : cells_) {
        if (cell_ptr && cell_ptr->state == EVioCellState::Loaded) {
            ++count;
        }
    }
    return count;
}

std::string UVioWorldStreamer::DumpStreamingJson() const {
    std::ostringstream oss;
    oss << "{"
        << "\"streamer_id\":\"" << ObjectId.ToString() << "\","
        << "\"cell_size_cm\":" << CellSizeCm << ","
        << "\"load_radius_cm\":" << LoadRadiusCm << ","
        << "\"unload_radius_cm\":" << UnloadRadiusCm << ","
        << "\"total_cells\":" << cells_.size() << ","
        << "\"loaded_cells\":" << LoadedCellCount() << ","
        << "\"cells\":[";
    for (size_t i = 0; i < cells_.size(); ++i) {
        const FVioStreamCell* cell = cells_[i].get();
        if (i > 0) oss << ",";
        const FVector center = cell->bounds.GetCenter();
        oss << "{"
            << "\"cell_id\":\"" << cell->cell_id.ToString() << "\","
            << "\"grid_x\":" << cell->grid_x << ","
            << "\"grid_y\":" << cell->grid_y << ","
            << "\"state\":\"" << ooovio::Telemetry::EscapeJson(CellStateToString(cell->state)) << "\","
            << "\"actor_count\":" << cell->actor_ids.size() << ","
            << "\"center\":[" << center.X << "," << center.Y << "," << center.Z << "]"
            << "}";
    }
    oss << "]}";
    return oss.str();
}
