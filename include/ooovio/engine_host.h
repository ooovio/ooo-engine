#pragma once

#include "ooovio/ooo_namespace.h"
#include "ooovio/rhi.h"
#include "ooovio/umap_loader.h"
#include <string>
#include <utility>
#include <vector>

class UWorld;
class AGameModeBase;
class APlayerController;
class AHUD;
class ACameraActor;
class APawn;

namespace ooovio {

struct RunOptions {
    std::string uproject_path;
    std::string engine_root;
    std::string map_override;
    std::string module_dir_override;
    bool headless = false;
    bool json_log = false;
    std::string json_log_path;
    std::string dump_scene_path;
    std::string screenshot_path;
    RHIBackendPreference rhi_backend = RHIBackendPreference::Auto;
    int width = 1280;
    int height = 720;
    int window_width = 0;     // 0 = match render width; >0 = fixed internal render res scaled to window
    int window_height = 0;    // 0 = match render height
    std::vector<std::pair<std::string, std::string>> cvar_overrides;
    std::string camera_path_json;
    double max_duration_s = 0.0;      // 0 = unlimited; >0 = stop loop after wall-clock seconds
    bool capture_rgba_stdout = false; // stream raw RGBA8 frames to binary stdout (logs -> stderr)
    int max_frames = 0;               // 0 = run until RequestExit() or window close
    double fixed_dt = 0.0;    // 0 = real-time (clamped); >0 = deterministic fixed delta
    bool dedicated_server = false;
    uint16_t listen_port = 0;
    std::string connect_host;
    uint16_t connect_port = 0;
    std::string net_key_hex;
    std::vector<std::string> project_args;
};

struct ProjectBootstrapResult {
    bool ok = false;
    std::string error;
    std::string project_name;
    std::string game_mode_path;
    std::string loaded_map_path;
    UWorld* world = nullptr;
    AGameModeBase* game_mode = nullptr;
    APlayerController* player_controller = nullptr;
    AHUD* hud = nullptr;
    ACameraActor* main_camera = nullptr;
    APawn* player_pawn = nullptr;
    UMapLoadResult map_result{};
};

// Shared project loader used by both `ooovio run` and `ooovio mcp`
bool BootstrapProjectWorld(const std::string& uproject_path,
                           const std::string& map_override,
                           const std::vector<std::string>& project_args,
                           int viewport_width,
                           int viewport_height,
                           ProjectBootstrapResult& out,
                           const std::string& module_dir_override = "");

int RunProject(const RunOptions& opts);

struct HotReloadResult {
    bool ok = false;
    std::string loaded_copy_path;
    int classes_refreshed = 0;
    int actors_migrated = 0;
    std::string error;
};

// Live C++ game-module hot-reload: copies library to a UUIDv7-stamped path, dlopen/LoadLibraryA's it,
// refreshes UClass factories, and migrates live actors while preserving each actor's UUIDv7 ObjectId.
HotReloadResult ReloadGameModule(UWorld* world,
                                 const std::string& module_lib_path,
                                 bool migrate_actors = true);

// Inspect a .uproject file as JSON for AI agents
std::string InspectUProjectJson(const std::string& uproject_path);

} // namespace ooovio
