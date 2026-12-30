#pragma once

#include "ue/Engine/World.h"
#include <string>

namespace ooovio {

struct UMapLoadResult {
    bool ok = false;
    int actors_spawned = 0;
    int components_created = 0;
    int meshes_bound = 0;
    int lights_spawned = 0;
    int external_actors_found = 0;
    int external_actors_spawned = 0;
    int streamed_cells_registered = 0;
    bool has_player_start = false;
    FVector player_start_location = FVector::ZeroVector;
    FRotator player_start_rotation = FRotator::ZeroRotator;
    FBox world_bounds;
    std::string world_settings_game_mode;
    std::string error;
};

// Loads a binary .umap level package OR an AI-agent JSON level file into UWorld
UMapLoadResult LoadLevelIntoWorld(UWorld* world, const std::string& level_path);

} // namespace ooovio
