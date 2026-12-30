#pragma once

#include "ooovio/audio.h"
#include "ooovio/uuid7.h"
#include "ooovio/vio_audio_ext.h"
#include "ooovio/vio_particles.h"
#include "ue/UI/UserWidget.h"

#include <string>
#include <vector>

namespace ooovio {

struct FVioVfxDecodeReport {
    Uuid7 report_id;
    std::string source_class;
    int32_t emitter_count = 0;
    std::vector<std::string> emitter_names;
    bool has_gpu_sim_flag = false;
    std::vector<std::string> referenced_materials;
};

struct FVioWidgetDecodeReport {
    Uuid7 report_id;
    std::string root_widget_class;
    int32_t total_widget_count = 0;
    int32_t layout_slot_count = 0;
    std::vector<std::string> child_widget_names;
    std::vector<std::string> decoded_texts;
};

struct FVioAudioGraphDecodeReport {
    Uuid7 report_id;
    std::string source_class;
    int32_t wave_ref_count = 0;
    int32_t cue_node_count = 0;
    int32_t dsp_node_count = 0;
    bool looping = false;
    float base_volume = 1.0f;
    float base_pitch = 1.0f;
};

// Decodes binary VFX graph or ParticleSystem .uasset packages into a live UVioParticleSystem.
bool ExtractUAssetVfxSystem(const std::string& file_path,
                            UVioParticleSystem*& out_system,
                            std::string* out_error = nullptr,
                            FVioVfxDecodeReport* out_report = nullptr);

// Decodes binary WidgetBlueprint .uasset packages (WidgetTree, CanvasPanel, slots, leaves,
// nested UserWidgets) into a live UUserWidget with an FVioWidget hierarchy.
bool ExtractUAssetWidgetBlueprint(const std::string& file_path,
                                  UUserWidget*& out_widget,
                                  std::string* out_error = nullptr,
                                  FVioWidgetDecodeReport* out_report = nullptr);

// Decodes binary procedural audio graph or SoundCue .uasset packages into a live USoundCue
// and optional AudioDSPGraph.
bool ExtractUAssetAudioGraph(const std::string& file_path,
                             USoundCue*& out_cue,
                             AudioDSPGraph* out_dsp_graph = nullptr,
                             std::string* out_error = nullptr,
                             FVioAudioGraphDecodeReport* out_report = nullptr);

} // namespace ooovio
