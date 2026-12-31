#include "test_framework.h"
#include "ooovio/telemetry.h"
#include "ooovio/mcp_server.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Serialization/JsonSerializer.h"

#include <filesystem>
#include <sstream>
#include <string>

namespace fs = std::filesystem;

namespace {

static TSharedPtr<FJsonObject> ParseObj(const std::string& s) {
    TSharedPtr<FJsonObject> o;
    auto r = TJsonReaderFactory<>::Create(FString(s));
    FJsonSerializer::Deserialize(r, o);
    return o;
}

static TSharedPtr<FJsonObject> CallToolAndParseText(ooovio::McpServer& srv, int id,
                                                    const std::string& name,
                                                    const std::string& args_json,
                                                    bool* out_has_image = nullptr) {
    std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
                      ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + name +
                      "\",\"arguments\":" + args_json + "}}";
    std::string resp = srv.HandleJsonRpcMessage(req);
    auto root = ParseObj(resp);
    if (!root.IsValid()) return nullptr;
    const TSharedPtr<FJsonObject>* res_ptr = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), res_ptr) || !res_ptr || !res_ptr->IsValid()) return nullptr;
    auto res = *res_ptr;
    bool is_err = false;
    res->TryGetBoolField(TEXT("isError"), is_err);
    if (is_err) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!res->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) return nullptr;
    if (out_has_image) {
        *out_has_image = false;
        for (const auto& item : *content) {
            if (item.IsValid() && item->Type == EJson::Object) {
                FString tp;
                if (item->AsObject()->TryGetStringField(TEXT("type"), tp) && tp == TEXT("image")) {
                    FString data;
                    if (item->AsObject()->TryGetStringField(TEXT("data"), data) && data.Len() > 128) {
                        *out_has_image = true;
                    }
                }
            }
        }
    }
    FString txt;
    (*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt);
    return ParseObj(txt.Std());
}

} // namespace

OOOVIO_TEST(mcp_server_stdio_framing_and_live_engine_control) {
    ooovio::McpServer srv;
    ooovio::McpServerConfig cfg;
    cfg.width = 320;
    cfg.height = 180;
    cfg.headless = true;
    CHECK(srv.Initialize(cfg));
    CHECK(srv.ServerId().IsValid());

    // 1. Test BOTH Content-Length framing and newline-delimited JSON-RPC through RunStdioLoop
    {
        std::string init_req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}";
        std::string notif = "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}";
        std::string ping_req = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}";

        std::ostringstream cl_in;
        cl_in << "Content-Length: " << init_req.size() << "\r\n\r\n" << init_req
              << "Content-Length: " << notif.size() << "\r\n\r\n" << notif
              << "Content-Length: " << ping_req.size() << "\r\n\r\n" << ping_req;
        std::istringstream in1(cl_in.str());
        std::ostringstream out1;
        CHECK_EQ(srv.RunStdioLoop(in1, out1), 0);
        std::string s1 = out1.str();
        CHECK(s1.find("Content-Length:") != std::string::npos);
        CHECK(s1.find("ooo-engine") != std::string::npos);
        CHECK(s1.find("\"id\":2") != std::string::npos);

        // Newline-delimited JSON-RPC
        std::istringstream in2(init_req + "\n" + ping_req + "\n");
        std::ostringstream out2;
        CHECK_EQ(srv.RunStdioLoop(in2, out2), 0);
        std::string s2 = out2.str();
        CHECK(s2.find("Content-Length:") == std::string::npos);
        CHECK(s2.find("2024-11-05") != std::string::npos);
    }

    // 2. Verify tools/list exposes >= 24 live engine tools and resources/list & prompts/list respond
    {
        auto tl = ParseObj(srv.HandleJsonRpcMessage("{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}"));
        CHECK(tl.IsValid());
        const TSharedPtr<FJsonObject>* res_obj = nullptr;
        CHECK(tl->TryGetObjectField(TEXT("result"), res_obj) && res_obj && res_obj->IsValid());
        const TArray<TSharedPtr<FJsonValue>>* tools = nullptr;
        CHECK((*res_obj)->TryGetArrayField(TEXT("tools"), tools));
        CHECK_EQ(tools->Num(), 120);
        bool has_mat_edit = false, has_anim_bp = false, has_bt = false, has_input = false, has_montage = false, has_level = false;
        for (int32 ti = 0; ti < tools->Num(); ++ti) {
            if ((*tools)[ti] && (*tools)[ti]->Type == EJson::Object) {
                FString tn;
                if ((*tools)[ti]->AsObject()->TryGetStringField(TEXT("name"), tn)) {
                    if (tn == TEXT("material_graph_edit")) has_mat_edit = true;
                    if (tn == TEXT("anim_bp_create")) has_anim_bp = true;
                    if (tn == TEXT("behavior_tree_create")) has_bt = true;
                    if (tn == TEXT("input_mapping_create")) has_input = true;
                    if (tn == TEXT("anim_montage_create")) has_montage = true;
                    if (tn == TEXT("level_author")) has_level = true;
                }
            }
        }
        CHECK(has_mat_edit);
        CHECK(has_anim_bp);
        CHECK(has_bt);
        CHECK(has_input);
        CHECK(has_montage);
        CHECK(has_level);

        auto rl = ParseObj(srv.HandleJsonRpcMessage("{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"resources/list\"}"));
        CHECK(rl.IsValid());
        const TSharedPtr<FJsonObject>* rres_obj = nullptr;
        CHECK(rl->TryGetObjectField(TEXT("result"), rres_obj) && rres_obj && rres_obj->IsValid());
        const TArray<TSharedPtr<FJsonValue>>* res_arr = nullptr;
        CHECK((*rres_obj)->TryGetArrayField(TEXT("resources"), res_arr));
        CHECK_EQ(res_arr->Num(), 8);
        auto rr = ParseObj(srv.HandleJsonRpcMessage(
            "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"resources/read\",\"params\":{\"uri\":\"ooovio://rhi/info\"}}"));
        CHECK(rr.IsValid());
        CHECK(rr->HasField(TEXT("result")));

        auto pl = ParseObj(srv.HandleJsonRpcMessage("{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"prompts/list\"}"));
        CHECK(pl.IsValid());
    }

    // 3. Snapshot -> Spawn Actors (Box, Sphere, Decal, PointLight) -> Diff -> Transform -> Property
    auto snap = CallToolAndParseText(srv, 10, "world_get_snapshot", "{}");
    CHECK(snap.IsValid());
    FString snap_id;
    CHECK(snap->TryGetStringField(TEXT("snapshot_id"), snap_id));

    auto box_res = CallToolAndParseText(srv, 11, "actor_spawn",
        "{\"kind\":\"static_mesh\",\"shape\":\"box\",\"size_cm\":140,\"location\":[0,0,70],\"color\":[0.9,0.35,0.2,1.0],\"roughness\":0.3}");
    CHECK(box_res.IsValid());
    FString box_id;
    CHECK(box_res->TryGetStringField(TEXT("actor_id"), box_id));
    ooovio::Uuid7 parsed_box_id;
    CHECK(ooovio::Uuid7::FromString(box_id.Std(), parsed_box_id));

    auto decal_res = CallToolAndParseText(srv, 12, "actor_spawn",
        "{\"kind\":\"decal\",\"location\":[0,0,5],\"decal_size\":[180,180,40],\"color\":[0.2,0.5,0.9,0.75]}");
    CHECK(decal_res.IsValid());

    auto diff = CallToolAndParseText(srv, 13, "world_diff",
        "{\"from_snapshot_id\":\"" + snap_id.Std() + "\"}");
    CHECK(diff.IsValid());
    const TArray<TSharedPtr<FJsonValue>>* spawned_arr = nullptr;
    CHECK(diff->TryGetArrayField(TEXT("spawned"), spawned_arr));
    CHECK(spawned_arr->Num() >= 2);

    auto xf_res = CallToolAndParseText(srv, 14, "actor_set_transform",
        "{\"actor_id\":\"" + box_id.Std() + "\",\"location\":[20,0,75],\"rotation\":[0,25,0]}");
    CHECK(xf_res.IsValid());

    // 4. Create PBR Material Graph -> Live Compile GPU PSO -> Apply to Box -> Render & Capture PNG+Base64!
    auto mat_res = CallToolAndParseText(srv, 15, "material_create_graph",
        "{\"name\":\"McpGold\",\"base_color\":[0.95,0.75,0.25,1.0],\"roughness\":0.22,\"metallic\":0.85,\"emissive\":[0.08,0.04,0.0,1.0]}");
    CHECK(mat_res.IsValid());
    FString mat_id;
    CHECK(mat_res->TryGetStringField(TEXT("material_id"), mat_id));

    auto comp_res = CallToolAndParseText(srv, 16, "material_compile",
        "{\"material_id\":\"" + mat_id.Std() + "\",\"target\":\"metal\"}");
    CHECK(comp_res.IsValid());
    bool gpu_pso = false;
    comp_res->TryGetBoolField(TEXT("gpu_pso_compiled"), gpu_pso);
    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        CHECK(gpu_pso);
    }

    auto prop_res = CallToolAndParseText(srv, 17, "actor_set_property",
        "{\"actor_id\":\"" + box_id.Std() + "\",\"custom_shader_id\":\"" + mat_id.Std() + "\"}");
    CHECK(prop_res.IsValid());

    auto cam_res = CallToolAndParseText(srv, 18, "camera_set_view",
        "{\"location\":[-380,-120,190],\"look_at\":[20,0,75],\"fov\":65,\"bloom\":0.5}");
    CHECK(cam_res.IsValid());

    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        std::string out_png = ooovio_test::TempFilePath("ooovio_mcp_unit_test.png");
        bool has_img = false;
        auto ren = CallToolAndParseText(srv, 19, "render_frame_and_capture",
            "{\"output_path\":\"" + ooovio::Telemetry::EscapeJson(out_png) + "\",\"return_base64\":true}", &has_img);
        CHECK(ren.IsValid());
        CHECK(has_img);
        CHECK(fs::exists(out_png) && fs::file_size(out_png) > 1000);
        if (ren.IsValid()) {
            const TArray<TSharedPtr<FJsonValue>>* passes = nullptr;
            CHECK(ren->TryGetArrayField(TEXT("rdg_passes"), passes));
            CHECK(passes && passes->Num() >= 5);
        }
        std::error_code ec;
        fs::remove(out_png, ec);
    }

    // 5. Physics Raycast, Rigid Body + Joint + Impulse + Tick, Meshlet DAG, NavMesh, Sequencer, VioScript, Profiler
    auto ray = CallToolAndParseText(srv, 20, "physics_raycast",
        "{\"start\":[20,0,500],\"end\":[20,0,-200]}");
    CHECK(ray.IsValid());
    bool hit = false;
    CHECK(ray->TryGetBoolField(TEXT("hit"), hit) && hit);

    auto rb1 = CallToolAndParseText(srv, 21, "physics_add_rigid_body",
        "{\"shape\":\"sphere\",\"radius\":25,\"position\":[0,0,300],\"dynamic\":false}");
    auto rb2 = CallToolAndParseText(srv, 22, "physics_add_rigid_body",
        "{\"shape\":\"box\",\"half_extents\":[20,20,20],\"position\":[0,0,200],\"mass\":5,\"dynamic\":true}");
    CHECK(rb1.IsValid() && rb2.IsValid());
    FString bid1, bid2;
    rb1->TryGetStringField(TEXT("body_id"), bid1);
    rb2->TryGetStringField(TEXT("body_id"), bid2);

    auto jnt = CallToolAndParseText(srv, 23, "physics_add_joint",
        "{\"body_a\":\"" + bid1.Std() + "\",\"body_b\":\"" + bid2.Std() + "\",\"joint_type\":\"ball_socket\"}");
    CHECK(jnt.IsValid());

    auto imp = CallToolAndParseText(srv, 24, "physics_apply_impulse",
        "{\"body_id\":\"" + bid2.Std() + "\",\"impulse\":[500,0,0]}");
    CHECK(imp.IsValid());

    auto tick = CallToolAndParseText(srv, 25, "world_tick", "{\"dt\":0.016,\"steps\":5}");
    CHECK(tick.IsValid());

    auto ml = CallToolAndParseText(srv, 26, "meshlet_build", "{\"max_lods\":3}");
    CHECK(ml.IsValid());

    auto nav = CallToolAndParseText(srv, 27, "navmesh_build_and_path",
        "{\"start\":[-400,200,0],\"end\":[400,200,0],\"cell_size\":100}");
    CHECK(nav.IsValid());
    bool path_found = false;
    CHECK(nav->TryGetBoolField(TEXT("path_found"), path_found) && path_found);

    auto seq = CallToolAndParseText(srv, 28, "sequencer_scrub",
        "{\"target_actor_id\":\"" + box_id.Std() + "\",\"key_time\":1.0,\"key_location\":[100,0,75],\"time\":0.5}");
    CHECK(seq.IsValid());

    auto vs = CallToolAndParseText(srv, 29, "vioscript_eval", "{\"op\":\"mul\",\"a\":6,\"b\":7}");
    CHECK(vs.IsValid());
    double vs_res = 0.0;
    CHECK(vs->TryGetNumberField(TEXT("result"), vs_res));
    CHECK_NEAR(vs_res, 42.0, 1e-6);

    auto prof = CallToolAndParseText(srv, 30, "profiler_get_metrics", "{}");
    CHECK(prof.IsValid());

    // 6. Test the 8 expanded tools: input_inject, console_set_cvar, audio_play_dsp, particles_spawn_emitter, physics_create_cloth, physics_fracture_box
    auto inp = CallToolAndParseText(srv, 31, "input_inject",
        "{\"key_tap\":\"W\",\"mouse_delta\":[12.5,-4.0],\"steps\":2,\"dt\":0.016}");
    CHECK(inp.IsValid());
    auto inp_t = CallToolAndParseText(srv, 310, "input_inject",
        "{\"key_tap\":\"T\",\"steps\":1,\"dt\":0.016}");
    CHECK(inp_t.IsValid());

    auto cvar = CallToolAndParseText(srv, 32, "console_set_cvar",
        "{\"name\":\"r.GTAO\",\"int_val\":1}");
    CHECK(cvar.IsValid());
    double cvar_v = 0.0;
    CHECK(cvar->TryGetNumberField(TEXT("int_val"), cvar_v));
    CHECK_EQ(static_cast<int>(cvar_v), 1);

    auto aud = CallToolAndParseText(srv, 33, "audio_play_dsp",
        "{\"waveform\":\"sine\",\"freq_hz\":440,\"cutoff_hz\":2000,\"gain\":0.5,\"duration_s\":0.1,\"location\":[100,0,50]}");
    CHECK(aud.IsValid());
    double rms = 0.0;
    CHECK(aud->TryGetNumberField(TEXT("rms"), rms) && rms > 0.05);

    auto part = CallToolAndParseText(srv, 34, "particles_spawn_emitter",
        "{\"location\":[0,0,150],\"spawn_rate\":80,\"max_particles\":128,\"curl_strength\":30}");
    CHECK(part.IsValid());

    auto cloth = CallToolAndParseText(srv, 35, "physics_create_cloth",
        "{\"nx\":6,\"ny\":6,\"spacing_cm\":15,\"origin\":[0,0,250],\"wind\":[80,0,0]}");
    CHECK(cloth.IsValid());

    auto frac = CallToolAndParseText(srv, 36, "physics_fracture_box",
        "{\"half_extents\":[50,50,50],\"origin\":[150,0,100],\"num_cells\":6,\"seed\":77,\"spawn_actors\":true}");
    CHECK(frac.IsValid());
    double total_vol = 0.0;
    CHECK(frac->TryGetNumberField(TEXT("total_volume"), total_vol));
    CHECK_NEAR(total_vol, 1000000.0, 2000.0);

    auto tick2 = CallToolAndParseText(srv, 37, "world_tick", "{\"dt\":0.016,\"steps\":2}");
    CHECK(tick2.IsValid());

    // 7. Test all 19 new modern runtime MCP tools (35..53) + 4 new MCP resources
    auto pcg = CallToolAndParseText(srv, 40, "pcg_execute_graph",
        "{\"bounds_min\":[-400,-400,-50],\"bounds_max\":[400,400,200],\"grid_spacing_cm\":150,\"self_prune_cm\":80,\"min_density\":0.1,\"spawn_ism\":true}");
    CHECK(pcg.IsValid());
    double pcg_pts = 0.0;
    CHECK(pcg->TryGetNumberField(TEXT("point_count"), pcg_pts) && pcg_pts > 0.0);

    auto eqs = CallToolAndParseText(srv, 41, "ai_run_eqs",
        "{\"generator\":\"donut\",\"origin\":[0,0,50],\"target_pos\":[300,0,50],\"radius_cm\":300}");
    CHECK(eqs.IsValid());
    double eqs_cands = 0.0;
    CHECK(eqs->TryGetNumberField(TEXT("candidate_count"), eqs_cands) && eqs_cands > 0.0);

    auto st = CallToolAndParseText(srv, 42, "ai_statetree_create_and_tick",
        "{\"ticks\":4,\"trigger_alert_event\":true}");
    CHECK(st.IsValid());
    bool st_alert = false;
    CHECK(st->TryGetBoolField(TEXT("transitioned_to_alert"), st_alert) && st_alert);

    auto perc = CallToolAndParseText(srv, 43, "ai_perception_update",
        "{\"listener_pos\":[0,0,80],\"source_pos\":[300,0,80],\"noise_loudness\":1.0}");
    CHECK(perc.IsValid());

    auto so = CallToolAndParseText(srv, 44, "ai_smart_object_manage",
        "{\"location\":[150,150,0],\"tag\":\"Activity.Forage\",\"claim_first\":true}");
    CHECK(so.IsValid());
    bool so_claimed = false;
    CHECK(so->TryGetBoolField(TEXT("claimed"), so_claimed) && so_claimed);

    auto mass = CallToolAndParseText(srv, 45, "mass_ecs_spawn_and_tick",
        "{\"count\":2000,\"steps\":2,\"dt\":0.016}");
    CHECK(mass.IsValid());
    double mass_tot = 0.0;
    CHECK(mass->TryGetNumberField(TEXT("total_entities"), mass_tot) && mass_tot >= 2000.0);

    auto sp = CallToolAndParseText(srv, 46, "spline_create",
        "{\"points\":[[-200,0,40],[0,120,80],[200,0,40]],\"build_spline_mesh\":true}");
    CHECK(sp.IsValid());
    double sp_len = 0.0;
    CHECK(sp->TryGetNumberField(TEXT("spline_length_cm"), sp_len) && sp_len > 350.0);

    auto ppv = CallToolAndParseText(srv, 47, "postprocess_configure",
        "{\"saturation\":1.05,\"contrast\":1.02,\"sss_strength\":0.2,\"spawn_height_fog\":true}");
    CHECK(ppv.IsValid());

    auto rl_res = CallToolAndParseText(srv, 48, "light_spawn_rect",
        "{\"location\":[0,-200,180],\"width_cm\":160,\"height_cm\":80,\"intensity\":6000}");
    CHECK(rl_res.IsValid());

    auto shk = CallToolAndParseText(srv, 49, "camera_shake",
        "{\"duration_s\":0.6,\"amplitude_cm\":10,\"trauma\":0.4}");
    CHECK(shk.IsValid());

    auto mm = CallToolAndParseText(srv, 50, "anim_motion_match_and_ragdoll",
        "{\"desired_speed_cm_s\":440}");
    CHECK(mm.IsValid());
    bool matched_run = false;
    CHECK(mm->TryGetBoolField(TEXT("matched_run"), matched_run) && matched_run);

    auto dest = CallToolAndParseText(srv, 51, "physics_destructible_damage",
        "{\"origin\":[0,200,100],\"half_extents\":[50,50,50],\"num_cells\":6,\"damage\":150,\"impulse\":400}");
    CHECK(dest.IsValid());
    double detached = 0.0;
    CHECK(dest->TryGetNumberField(TEXT("detached_chunks"), detached) && detached > 0.0);

    auto wat = CallToolAndParseText(srv, 52, "physics_water_buoyancy",
        "{\"origin\":[0,0,-20],\"nx\":12,\"ny\":12,\"cell_size_cm\":60,\"splash_cm\":20}");
    CHECK(wat.IsValid());

    auto aud2 = CallToolAndParseText(srv, 53, "audio_configure_scene",
        "{\"reverb_wet\":0.5,\"reverb_rt60\":2.0,\"freq_hz\":330}");
    CHECK(aud2.IsValid());
    double mix_rms = 0.0;
    CHECK(aud2->TryGetNumberField(TEXT("mixed_rms"), mix_rms) && mix_rms > 0.01);

    auto rep = CallToolAndParseText(srv, 54, "net_replay_control",
        "{\"action\":\"record_and_seek\"}");
    CHECK(rep.IsValid());
    double rep_frames = 0.0;
    CHECK(rep->TryGetNumberField(TEXT("frames"), rep_frames) && rep_frames >= 2.0);

    auto dl = CallToolAndParseText(srv, 55, "world_data_layer_set",
        "{\"label\":\"NightProps\",\"actor_id\":\"" + box_id.Std() + "\",\"state\":\"unloaded\"}");
    CHECK(dl.IsValid());

    const std::string sg_dir = ooovio_test::TempFilePath("ooovio_mcp_test_saves");
    const std::string sg_dir_j = ooovio::Telemetry::EscapeJson(sg_dir);
    auto sg_save = CallToolAndParseText(srv, 56, "savegame_slot",
        "{\"action\":\"save\",\"directory\":\"" + sg_dir_j + "\",\"slot\":\"mcp_slot\",\"value\":\"VioVerified\",\"score\":999}");
    CHECK(sg_save.IsValid());
    auto sg_load = CallToolAndParseText(srv, 57, "savegame_slot",
        "{\"action\":\"load\",\"directory\":\"" + sg_dir_j + "\",\"slot\":\"mcp_slot\"}");
    CHECK(sg_load.IsValid());
    FString sg_val;
    CHECK(sg_load->TryGetStringField(TEXT("value"), sg_val) && sg_val == TEXT("VioVerified"));

    auto loc = CallToolAndParseText(srv, 58, "localization_set",
        "{\"culture\":\"es\",\"en_text\":\"Hello {0}\",\"es_text\":\"Hola {0}\",\"arg0\":\"ooovio\"}");
    CHECK(loc.IsValid());
    FString loc_fmt;
    CHECK(loc->TryGetStringField(TEXT("formatted"), loc_fmt) && loc_fmt == TEXT("Hola ooovio"));

    auto uiw = CallToolAndParseText(srv, 59, "ui_create_widget",
        "{\"title\":\"OOOVIO SDF UI\",\"rich_text\":\"Mode: <color=#55FF99>READY</>\",\"slider_value\":0.75,\"checked\":true}");
    CHECK(uiw.IsValid());

    // Track 10 new MCP tools (73-78): profile_gpu_passes, profile_memory_breakdown, replay_record/play/assert_visual, project_hot_reload
    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        auto gp = CallToolAndParseText(srv, 61, "profile_gpu_passes", "{\"render_fresh_frame\":true}");
        CHECK(gp.IsValid());
    }
    auto pm = CallToolAndParseText(srv, 62, "profile_memory_breakdown", "{}");
    CHECK(pm.IsValid());
    auto rr_start = CallToolAndParseText(srv, 63, "replay_record", "{\"action\":\"start\"}");
    CHECK(rr_start.IsValid());
    auto rr_step = CallToolAndParseText(srv, 64, "replay_record", "{\"action\":\"step\",\"dt\":0.05}");
    CHECK(rr_step.IsValid());
    auto rr_stop = CallToolAndParseText(srv, 65, "replay_record", "{\"action\":\"stop\"}");
    CHECK(rr_stop.IsValid());
    auto rp_play = CallToolAndParseText(srv, 66, "replay_play", "{\"seek_time_s\":0.02}");
    CHECK(rp_play.IsValid());
    auto hr_res = CallToolAndParseText(srv, 67, "project_hot_reload", "{}");
    CHECK(hr_res.IsValid());

    // Read new MCP resources
    for (const char* uri : {"ooovio://world/datalayers", "ooovio://ai/perception", "ooovio://audio/submix", "ooovio://net/session"}) {
        auto r = ParseObj(srv.HandleJsonRpcMessage(
            std::string("{\"jsonrpc\":\"2.0\",\"id\":60,\"method\":\"resources/read\",\"params\":{\"uri\":\"") + uri + "\"}}"));
        CHECK(r.IsValid() && r->HasField(TEXT("result")));
    }

    auto del = CallToolAndParseText(srv, 38, "actor_destroy", "{\"actor_id\":\"" + box_id.Std() + "\"}");
    CHECK(del.IsValid());

    std::error_code ec_clean;
    fs::remove_all(sg_dir, ec_clean);
    srv.Shutdown();
}

OOOVIO_TEST(mcp_framing_and_jsonrpc_conformance) {
    // 1. Bounded incremental decoder: chunked byte-by-byte + concatenated frames
    {
        ooovio::McpFrameDecoder dec(1024u, 256u);
        const std::string m1 = R"({"jsonrpc":"2.0","id":1,"method":"ping"})";
        const std::string m2 = R"({"jsonrpc":"2.0","id":"two","method":"ping"})";
        const std::string stream =
            "Content-Length: " + std::to_string(m1.size()) + "\r\n\r\n" + m1 +
            m2 + "\n";

        std::vector<ooovio::McpDecodedFrame> frames;
        for (char c : stream) {
            dec.Feed(&c, 1u);
            ooovio::McpDecodedFrame f;
            std::string err;
            const auto st = dec.NextFrame(false, f, err);
            CHECK(st != ooovio::McpFrameDecoder::PollStatus::ProtocolError);
            if (st == ooovio::McpFrameDecoder::PollStatus::Frame) {
                frames.push_back(std::move(f));
            }
        }
        CHECK_EQ(frames.size(), 2u);
        if (frames.size() == 2u) {
            CHECK(frames[0].content_length_framed);
            CHECK_EQ(frames[0].payload, m1);
            CHECK(!frames[1].content_length_framed);
            CHECK_EQ(frames[1].payload, m2);
        }
    }

    // 2. Malformed headers recover cleanly to the next valid frame
    {
        ooovio::McpFrameDecoder dec(512u, 128u);
        const std::string ok = R"({"jsonrpc":"2.0","id":9,"method":"ping"})";
        const std::string bad_stream =
            "Content-Length: abc\r\n\r\n"
            "Content-Length: -5\r\n\r\n"
            "Content-Length: 0\r\n\r\n"
            "Content-Length: 9999\r\n\r\n"
            "BadHeaderNoColon\r\n\r\n"
            "Content-Length: 10\r\nContent-Length: 12\r\n\r\n"
            "Content-Length: " + std::to_string(ok.size()) + "\r\n\r\n" + ok;
        dec.Feed(bad_stream.data(), bad_stream.size());
        int errs = 0;
        std::vector<std::string> good;
        while (true) {
            ooovio::McpDecodedFrame f;
            std::string err;
            const auto st = dec.NextFrame(true, f, err);
            if (st == ooovio::McpFrameDecoder::PollStatus::NeedMoreData) break;
            if (st == ooovio::McpFrameDecoder::PollStatus::ProtocolError) ++errs;
            else good.push_back(f.payload);
        }
        CHECK_EQ(errs, 6);
        CHECK_EQ(good.size(), 1u);
        if (good.size() == 1u) CHECK_EQ(good[0], ok);
    }

    // 3. Truncated body at EOF yields ProtocolError and NEVER dispatches a partial frame
    {
        ooovio::McpFrameDecoder dec(1024u, 256u);
        const std::string trunc = "Content-Length: 50\r\n\r\n{\"jsonrpc\":\"2.0\"";
        dec.Feed(trunc.data(), trunc.size());
        ooovio::McpDecodedFrame f;
        std::string err;
        CHECK(dec.NextFrame(true, f, err) == ooovio::McpFrameDecoder::PollStatus::ProtocolError);
        CHECK(f.payload.empty());
    }

    // 4. Envelope validation, notification semantics, lifecycle gating, params validation, Unicode
    ooovio::McpServer srv;
    ooovio::McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 64;
    cfg.height = 64;
    CHECK(srv.Initialize(cfg));

    auto ErrCode = [&](const std::string& resp) -> int {
        auto o = ParseObj(resp);
        if (!o.IsValid()) return 0;
        const TSharedPtr<FJsonObject>* e = nullptr;
        if (!o->TryGetObjectField(TEXT("error"), e) || !e || !e->IsValid()) return 0;
        return static_cast<int>((*e)->GetIntegerField(TEXT("code")));
    };

    // Parse & envelope errors
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage("{not json")), -32700);
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage("[]")), -32600);
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage(R"({"id":1,"method":"ping"})")), -32600);
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage(R"({"jsonrpc":"1.0","id":1,"method":"ping"})")), -32600);
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":true,"method":"ping"})")), -32600);
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":1})")), -32600);

    // Notifications (no id) NEVER receive a response
    CHECK_EQ(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","method":"notifications/initialized"})"), std::string(""));
    CHECK_EQ(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","method":"ping"})"), std::string(""));
    CHECK_EQ(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","method":"tools/list"})"), std::string(""));
    CHECK_EQ(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","method":"unknown/notification"})"), std::string(""));

    // Before initialize: ping succeeds (id echoed for int, string, null); tools/list & tools/call rejected
    {
        auto p_int = ParseObj(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":7,"method":"ping"})"));
        CHECK(p_int.IsValid() && p_int->GetIntegerField(TEXT("id")) == 7);
        auto p_str = ParseObj(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":"req-42","method":"ping"})"));
        CHECK(p_str.IsValid() && p_str->GetStringField(TEXT("id")).Std() == "req-42");
        auto p_null = ParseObj(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":null,"method":"ping"})"));
        CHECK(p_null.IsValid() && p_null->HasField(TEXT("id")));
    }
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":2,"method":"tools/list"})")), -32002);
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"world_get_snapshot"}})")), -32002);

    // Initialize unlocks tools/list & tools/call
    {
        auto init_r = ParseObj(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":4,"method":"initialize","params":{}})"));
        CHECK(init_r.IsValid() && init_r->HasField(TEXT("result")));
        auto tl = ParseObj(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":5,"method":"tools/list"})"));
        CHECK(tl.IsValid() && tl->HasField(TEXT("result")));
    }

    // Params validation & unknown method
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":6,"method":"tools/list","params":[]})")), -32602);
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"world_get_snapshot","arguments":"bad"}})")), -32602);
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"world_get_snapshot","arguments":[1,2]}})")), -32602);
    CHECK_EQ(ErrCode(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":9,"method":"nonexistent/method"})")), -32601);

    // Unicode surrogate pair round-trip through MCP HandleJsonRpcMessage
    {
        auto uni = ParseObj(srv.HandleJsonRpcMessage(
            R"({"jsonrpc":"2.0","id":"\uD83D\uDE00","method":"ping"})"));
        CHECK(uni.IsValid());
        const std::string id_str = uni->GetStringField(TEXT("id")).Std();
        CHECK_EQ(id_str.size(), 4u);
        CHECK_EQ(static_cast<uint8_t>(id_str[0]), 0xF0u);
        CHECK_EQ(static_cast<uint8_t>(id_str[1]), 0x9Fu);
        CHECK_EQ(static_cast<uint8_t>(id_str[2]), 0x98u);
        CHECK_EQ(static_cast<uint8_t>(id_str[3]), 0x80u);
    }

    // RunStdioLoop recovers from malformed mid-stream header and serves valid frame
    {
        const std::string ok_init = R"({"jsonrpc":"2.0","id":10,"method":"initialize","params":{}})";
        const std::string raw_in = "Content-Length: nope\r\n\r\n" + ok_init + "\n";
        std::istringstream iss(raw_in);
        std::ostringstream oss;
        CHECK_EQ(srv.RunStdioLoop(iss, oss), 0);
        const std::string out = oss.str();
        CHECK(out.find("-32700") != std::string::npos);
        CHECK(out.find("\"id\":10") != std::string::npos);
    }

    srv.Shutdown();
}
