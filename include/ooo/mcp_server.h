#pragma once

#include "ooo/uuid7.h"
#include "ooo/rhi.h"
#include "ooo/renderer.h"
#include "ooo/vio_capture.h"
#include "ooo/window.h"
#include "ooo/agent_api.h"
#include "ooo/material_compiler.h"
#include "ooo/vio_joints.h"
#include "ooo/vio_cloth_fracture.h"
#include "ooo/vio_physics_wave6.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_sequencer.h"
#include "ooo/vio_mass_ecs.h"
#include "ooo/vio_audio_ext.h"
#include "ooo/vio_framework_ext.h"
#include "ooo/vio_net.h"
#include "ooo/vio_net_advanced.h"
#include "ooo/vio_net_replay.h"
#include "ooo/vio_sdf_gi.h"
#include "ooo/vio_control_rig.h"
#include "ooo/vio_world_checkpoint.h"
#include "ooo/hot_reload.h"
#include "ue/Engine/World.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/GameFramework/HUD.h"
#include "ue/UI/UserWidget.h"

#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

class FJsonObject;

namespace ooo {

struct McpDecodedFrame {
    std::string payload;
    bool content_length_framed = false;
};

// Bounded, incremental MCP stdio/socket frame decoder supporting both
// Content-Length header framing and newline-delimited JSON-RPC 2.0.
class McpFrameDecoder {
public:
    static constexpr size_t kMaxHeaderBytes = 16 * 1024;
    static constexpr size_t kMaxMessageBytes = 16 * 1024 * 1024;

    enum class PollStatus : uint8_t {
        NeedMoreData = 0,
        Frame,
        ProtocolError
    };

    explicit McpFrameDecoder(size_t max_message_bytes = kMaxMessageBytes,
                             size_t max_header_bytes = kMaxHeaderBytes);

    void Feed(const char* data, size_t len);
    PollStatus NextFrame(bool eof, McpDecodedFrame& out_frame, std::string& out_error);
    void Clear();

private:
    size_t max_message_bytes_ = kMaxMessageBytes;
    size_t max_header_bytes_ = kMaxHeaderBytes;
    std::string buf_;
    bool discard_until_newline_ = false;
};

struct McpServerConfig {
    std::string uproject_path;
    std::string map_override;
    std::string module_dir_override;
    std::vector<std::string> project_args;
    int width = 1280;
    int height = 720;
    bool headless = true;
    bool require_initialize = true;
    RHIBackendPreference rhi_backend = RHIBackendPreference::Auto;
};

// Native Model Context Protocol (MCP) JSON-RPC 2.0 server exposing full programmatic
// engine control to AI agents (scene, actors, camera, live Metal/DX12/CUDA rendering,
// physics, joints, assets, material graphs, meshlets, navmesh, sequencer, VioScript, RDG profiler).
class McpServer {
public:
    McpServer();
    ~McpServer();

    bool Initialize(const McpServerConfig& config);
    void Shutdown();

    // Blocking JSON-RPC 2.0 stdio loop (auto-detects both Content-Length and newline framing).
    // Returns 0 on clean EOF.
    int RunStdioLoop(std::istream& in = std::cin, std::ostream& out = std::cout);

    // Live Unix-domain socket JSON-RPC server loop (used by `ooo play --mcp --mcp-socket <path>`).
    // Pumps the interactive window & renderer on the main thread while accepting/serving MCP clients.
    int RunUnixSocketLoop(const std::string& socket_path, int max_frames = 0);

    // Process one raw JSON-RPC 2.0 request string and return the serialized JSON-RPC response
    // (empty string for notifications that require no reply).
    std::string HandleJsonRpcMessage(const std::string& request_json);

    UWorld* World() const { return world_; }
    Renderer* GetRenderer() const { return renderer_.get(); }
    Uuid7 ServerId() const { return server_id_; }

private:
    void SetupDefaultScene();
    void StepWorldTicks(int steps, double dt);
    bool LoadProjectIntoSession(const std::string& uproject_path,
                                const std::vector<std::string>& project_args,
                                std::string& out_info,
                                std::string& out_error,
                                const std::string& map_override = "",
                                const std::string& module_dir_override = "",
                                const std::vector<std::string>& selected_modules = {},
                                const std::string& preflight_json = "");
    std::string FormatSessionCompletenessFieldsJson() const;
    std::string InjectSessionCompletenessIntoObjectJson(const std::string& obj_json) const;
    UStaticMesh* CreatePrimitiveMesh(const std::string& shape, double size_cm);

    std::string DispatchToolCall(const std::string& tool_name, const std::string& args_json,
                                 bool& out_is_error, std::string& out_image_base64);
    std::string DispatchToolCallObject(const std::string& tool_name,
                                       const TSharedPtr<FJsonObject>& args_obj,
                                       bool& out_is_error,
                                       std::string& out_image_base64);
    std::string ReadResourceUri(const std::string& uri, bool& out_ok);
    std::string BuildToolsListJson() const;
    std::string BuildResourcesListJson() const;
    std::string BuildPromptsListJson() const;

    Uuid7 server_id_;
    McpServerConfig config_{};
    bool initialized_ = false;
    bool mcp_protocol_initialized_ = false;
    bool renderer_ready_ = false;

    UWorld* world_ = nullptr;
    ACameraActor* main_camera_ = nullptr;
    AHUD* hud_ = nullptr;
    std::unique_ptr<PlatformWindow> window_;
    std::unique_ptr<Renderer> renderer_;
    FrameMetrics last_metrics_{};
    FVioCaptureSequenceManager capture_sequence_;

    VioArticulatedWorld articulated_physics_;
    std::unordered_map<Uuid7, FVioClothSim> cloth_sims_;
    std::unordered_map<Uuid7, FVioVehicleSim> vehicle_sims_;
    std::unordered_map<Uuid7, FVioTetSoftBody> softbody_sims_;
    std::unordered_map<Uuid7, FVioFeatherstoneChain> featherstone_chains_;
    UVioLevelSequence* active_sequence_ = nullptr;
    UVioSequencePlayer* sequence_player_ = nullptr;

    std::unordered_map<Uuid7, AgentWorldSnapshot> snapshots_;
    Uuid7 last_snapshot_id_;
    std::unordered_map<Uuid7, UMaterialGraph> material_graphs_;
    std::unordered_map<Uuid7, bool> material_translucent_;
    std::unordered_map<Uuid7, std::string> compiled_material_sources_;
    std::unordered_map<Uuid7, Uuid7> actor_custom_shaders_;
    std::unordered_map<Uuid7, FVioMeshletMesh> meshlet_meshes_;
    std::unordered_map<Uuid7, UStaticMesh*> imported_meshes_;

    FVioMassEntityManager mass_ecs_;
    FVioAudioSubmixGraph audio_submix_;
    UVioLocalizationManager* localization_ = nullptr;
    UVioReplayDriver* replay_driver_ = nullptr;
    UVioNetDriver* net_driver_ = nullptr;
    FVioAuthoritativeMovementSession auth_move_session_;
    FVioAuthoritativeCombatSession auth_combat_session_;
    uint32_t auth_shot_seq_ = 1;
    std::vector<Uuid7> data_layer_ids_;
    std::unordered_map<Uuid7, UUserWidget*> ui_widgets_;
    FVioHotReloader hot_reloader_;
    FVioModuleHotReloader module_hot_reloader_;
    FVioWorldCheckpointManager checkpoint_mgr_;
    std::unordered_map<Uuid7, UWorld*> forked_worlds_;
    FVioSparseSdfBrickGrid sparse_sdf_grid_;
    FVioRadianceCache radiance_cache_{50.0f};
    FVioSpatialInterestGrid spatial_interest_grid_{1000.0};
    struct FProjectSessionState {
        bool has_loaded_project = false;
        std::string uproject_path;
        std::string project_name;
        bool project_complete = true;
        bool partial_load = false;
        std::vector<std::string> loaded_modules;
        std::vector<std::string> excluded_modules;
        std::vector<std::string> missing_capabilities;
    } project_session_state_;

    FVioLagCompensatedHitscan lag_comp_hitscan_{0.5};
};

} // namespace ooo
