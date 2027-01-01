"""Build shared Amazon Lumberyard Bistro (CC BY 4.0) showcase map and flythrough sequence in Unreal Engine 5.x."""
import json
import math
import os
from pathlib import Path
import unreal


def log(msg: str) -> None:
    unreal.log(f"[BistroBuild] {msg}")


def project_root() -> Path:
    env_dir = os.environ.get("BISTRO_PROJECT_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())).resolve()


def glb_path(root: Path) -> Path:
    env_glb = os.environ.get("BISTRO_GLB")
    if env_glb:
        return Path(env_glb).resolve()
    return root / "SourceAssets" / "lumberyard_bistro.glb"


def import_bistro_glb(src_glb: Path, dest_path: str) -> int:
    log(f"Importing scene from {src_glb} -> {dest_path}")
    # Preferred UE 5.x path: Interchange import_scene
    try:
        ic_mgr = unreal.InterchangeManager.get_interchange_manager_scripted()
        source_data = unreal.InterchangeManager.create_source_data(str(src_glb))
        params = unreal.ImportAssetParameters()
        params.is_automated = True
        params.replace_existing = True
        if ic_mgr.import_scene(dest_path, source_data, params):
            log("Interchange import_scene returned True")
            return 1
        log("Interchange import_scene returned False; falling back to AssetImportTask")
    except Exception as exc:
        log(f"Interchange import_scene raised {exc}; falling back to AssetImportTask")

    task = unreal.AssetImportTask()
    task.filename = str(src_glb)
    task.destination_path = dest_path
    task.automated = True
    task.replace_existing = True
    task.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    return len(task.get_editor_property("imported_object_paths") or [])


def count_assets_by_class(folder: str):
    reg = unreal.AssetRegistryHelpers.get_asset_registry()
    reg.scan_paths_synchronous([folder], force_rescan=True)
    assets = reg.get_assets_by_path(folder, recursive=True) or []
    counts = {}
    static_meshes = []
    for a in assets:
        cls_name = str(a.asset_class_path.asset_name)
        counts[cls_name] = counts.get(cls_name, 0) + 1
        if cls_name == "StaticMesh":
            static_meshes.append(a)
    return counts, static_meshes


def enable_nanite_on_meshes(mesh_assets) -> int:
    enabled = 0
    for ad in mesh_assets:
        sm = ad.get_asset()
        if not isinstance(sm, unreal.StaticMesh):
            continue
        try:
            num_tris = sm.get_num_triangles(0)
        except Exception:
            num_tris = 0
        if num_tris >= 2000:
            try:
                ns = sm.get_editor_property("nanite_settings")
                if not ns.enabled:
                    ns.enabled = True
                    sm.set_editor_property("nanite_settings", ns)
                    sm.modify()
                    enabled += 1
            except Exception as exc:
                log(f"Nanite skip on {sm.get_name()}: {exc}")
    return enabled


def compute_scene_bounds(actor_subsys):
    actors = actor_subsys.get_all_level_actors() or []
    sm_actors = [a for a in actors if isinstance(a, unreal.StaticMeshActor)]
    if not sm_actors:
        return [], (0, 0, 0), (0, 0, 0), (0, 0, 0)
    bmin = [1e18, 1e18, 1e18]
    bmax = [-1e18, -1e18, -1e18]
    for a in sm_actors:
        origin, extent = a.get_actor_bounds(False)
        for i, (o, e) in enumerate([(origin.x, extent.x), (origin.y, extent.y), (origin.z, extent.z)]):
            bmin[i] = min(bmin[i], o - e)
            bmax[i] = max(bmax[i], o + e)
    center = tuple((bmin[i] + bmax[i]) * 0.5 for i in range(3))
    return sm_actors, tuple(bmin), tuple(bmax), center


def spawn_lighting(actor_subsys, bmin, bmax, center):
    # Remove any default lights that might exist
    for a in actor_subsys.get_all_level_actors() or []:
        if isinstance(a, (unreal.DirectionalLight, unreal.PointLight, unreal.SkyLight, unreal.SkyAtmosphere, unreal.ExponentialHeightFog, unreal.PostProcessVolume)):
            actor_subsys.destroy_actor(a)

    # Golden-hour sun shining cleanly down the open Parisian street corridor
    sun = actor_subsys.spawn_actor_from_class(unreal.DirectionalLight, unreal.Vector(0, 0, 2000), unreal.Rotator(roll=0, pitch=-52, yaw=-48))
    sun.set_actor_label("Bistro_GoldenHourSun")
    sc = sun.light_component
    sc.set_mobility(unreal.ComponentMobility.MOVABLE)
    sc.set_intensity(8.0)
    sc.set_light_color(unreal.LinearColor(1.0, 0.90, 0.76, 1.0))
    try:
        pc_props = ("atmosphere_sun_light",)
        sc.set_editor_property(pc_props[0], True)
    except Exception:
        pass
    try:
        sc.set_editor_property("cast_shadows", True)
    except Exception:
        pass

    # Sky atmosphere & SkyLight
    atmo = actor_subsys.spawn_actor_from_class(unreal.SkyAtmosphere, unreal.Vector(0, 0, 0), unreal.Rotator())
    atmo.set_actor_label("Bistro_SkyAtmosphere")

    sky = actor_subsys.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0, 0, 1500), unreal.Rotator())
    sky.set_actor_label("Bistro_SkyLight")
    slc = sky.light_component
    slc.set_mobility(unreal.ComponentMobility.MOVABLE)
    slc.set_intensity(1.8)
    slc.set_light_color(unreal.LinearColor(1.0, 0.95, 0.88, 1.0))
    slc.set_editor_property("real_time_capture", True)

    # Subtle golden volumetric haze
    # Estimate ground Z from Street meshes (fallback center[2]-400)
    street_z = []
    for a in actor_subsys.get_all_level_actors() or []:
        if isinstance(a, unreal.StaticMeshActor) and "Street" in a.get_actor_label() and "Light" not in a.get_actor_label():
            o, e = a.get_actor_bounds(False)
            if e.z < 50.0:
                street_z.append(o.z + e.z)
    gz = sorted(street_z)[len(street_z) // 2] if street_z else (bmin[2] + 450.0)
    log(f"Estimated street ground Z={gz:.1f} (from {len(street_z)} street slabs)")

    fog = actor_subsys.spawn_actor_from_class(unreal.ExponentialHeightFog, unreal.Vector(0, 0, gz + 50.0), unreal.Rotator())
    fog.set_actor_label("Bistro_VolumetricFog")
    fc = fog.component
    fc.set_editor_property("fog_density", 0.008)
    for prop in ("enable_volumetric_fog", "bEnableVolumetricFog"):
        try:
            fc.set_editor_property(prop, True)
            break
        except Exception:
            pass
    for prop in ("fog_inscattering_luminance", "fog_inscattering_color"):
        try:
            fc.set_editor_property(prop, unreal.LinearColor(0.85, 0.76, 0.65, 1.0))
            break
        except Exception:
            pass

    # PostProcessVolume (clean exposure + subtle bloom)
    ppv = actor_subsys.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(center[0], center[1], gz + 200.0), unreal.Rotator())
    ppv.set_actor_label("Bistro_PostProcess")
    ppv.unbound = True
    s = ppv.settings
    s.override_bloom_intensity = True
    s.bloom_intensity = 0.45
    s.override_auto_exposure_min_brightness = True
    s.auto_exposure_min_brightness = 0.25
    s.override_auto_exposure_max_brightness = True
    s.auto_exposure_max_brightness = 2.0
    s.override_auto_exposure_bias = True
    s.auto_exposure_bias = 0.35
    ppv.settings = s

    # Find real streetlamp locations if present, else space 8 warm PointLights down main street
    lamp_locs = []
    for a in actor_subsys.get_all_level_actors() or []:
        if isinstance(a, unreal.StaticMeshActor) and "StreetLight_Glass" in a.get_actor_label():
            o, _ = a.get_actor_bounds(False)
            lamp_locs.append((o.x, o.y, o.z - 20.0))
    if len(lamp_locs) >= 4:
        # Take up to 10 evenly spaced streetlamps
        step = max(1, len(lamp_locs) // 10)
        lamp_locs = lamp_locs[::step][:10]
        log(f"Placing {len(lamp_locs)} warm PointLights at real Bistro streetlamps")
    else:
        sx = bmax[0] - bmin[0]
        sy = bmax[1] - bmin[1]
        for i in range(8):
            u = -0.35 + (i / 7.0) * 0.70
            if sx >= sy:
                lamp_locs.append((center[0] + u * sx, center[1] + (180.0 if i % 2 == 0 else -180.0), gz + 380.0))
            else:
                lamp_locs.append((center[0] + (180.0 if i % 2 == 0 else -180.0), center[1] + u * sy, gz + 380.0))
    for i, (lx, ly, lz) in enumerate(lamp_locs):
        pl = actor_subsys.spawn_actor_from_class(unreal.PointLight, unreal.Vector(lx, ly, lz), unreal.Rotator())
        pl.set_actor_label(f"Bistro_CafeLamp_{i}")
        pc = pl.light_component
        pc.set_mobility(unreal.ComponentMobility.MOVABLE)
        pc.set_intensity(3200.0)
        pc.set_light_color(unreal.LinearColor(1.0, 0.72, 0.40, 1.0))
        pc.set_attenuation_radius(1100.0)
        pc.set_editor_property("cast_shadows", True)
    return gz


def look_rot(src, dst):
    dx = dst[0] - src[0]
    dy = dst[1] - src[1]
    dz = dst[2] - src[2]
    horiz = max(math.hypot(dx, dy), 1e-4)
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = math.degrees(math.atan2(dz, horiz))
    return pitch, yaw, 0.0


def sample_catmull_rom_path(control_pts, dur=36.0, hz=10, fov=65.0):
    # control_pts: [(t, x, y, z, pitch, yaw), ...]
    unwrapped = []
    prev_yaw = None
    for t, x, y, z, pitch, yaw in control_pts:
        yw = float(yaw)
        if prev_yaw is not None:
            while yw - prev_yaw > 180.0:
                yw -= 360.0
            while yw - prev_yaw < -180.0:
                yw += 360.0
        prev_yaw = yw
        unwrapped.append((float(t), float(x), float(y), float(z), float(pitch), yw))

    def cr(p0, p1, p2, p3, u):
        u2 = u * u
        u3 = u2 * u
        return 0.5 * ((2.0 * p1) + (-p0 + p2) * u +
                      (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2 +
                      (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)

    n = int(round(dur * hz)) + 1
    out = []
    for k in range(n):
        tc = (k / (n - 1)) * dur
        i1 = 1
        while i1 + 1 < len(unwrapped) and unwrapped[i1][0] < tc:
            i1 += 1
        i0 = i1 - 1
        im = max(0, i0 - 1)
        i2 = min(len(unwrapped) - 1, i1 + 1)
        span = max(1e-6, unwrapped[i1][0] - unwrapped[i0][0])
        u = max(0.0, min(1.0, (tc - unwrapped[i0][0]) / span))
        a, b, c, d = unwrapped[im], unwrapped[i0], unwrapped[i1], unwrapped[i2]
        out.append({
            "t": round(tc, 4),
            "x": round(cr(a[1], b[1], c[1], d[1], u), 2),
            "y": round(cr(a[2], b[2], c[2], d[2], u), 2),
            "z": round(cr(a[3], b[3], c[3], d[3], u), 2),
            "pitch": round(cr(a[4], b[4], c[4], d[4], u), 3),
            "yaw": round(cr(a[5], b[5], c[5], d[5], u), 3),
            "roll": 0.0,
            "fov": round(float(fov), 2),
        })
    return out


def build_camera_keyframes(bmin, bmax, center, gz, dur=36.0, fov=65.0):
    custom_json = os.environ.get("BISTRO_CAMERA_JSON")
    if custom_json and Path(custom_json).exists():
        log(f"Using custom camera keyframes from {custom_json}")
        raw = json.loads(Path(custom_json).read_text(encoding="utf-8"))
        if len(raw) >= 50:
            return raw
        pts = [(k["t"], k["x"], k["y"], k["z"], k["pitch"], k["yaw"]) for k in raw]
        return sample_catmull_rom_path(pts, dur=float(raw[-1]["t"]), hz=10, fov=float(raw[0].get("fov", fov)))

    # Unobstructed hero Parisian Bistro street & cafe plaza flythrough (clear of cypress, lamps, awnings)
    pts = [
        (0.0,  -1020, -440,  295, -4.0,  24.0),
        (5.5,  -780,  -520,  255, -2.0,  18.0),
        (11.0, -560,  -720,  265, -2.0,   8.0),
        (16.5, -460,  -900,  340, -5.0,  -4.0),
        (22.0, -760,  -980,  600, -18.0, 26.0),
        (27.5, -1080, -340,  510, -14.0, 14.0),
        (32.0, -960,  -480,  330, -6.0,  20.0),
        (dur,  -1020, -440,  295, -4.0,  24.0),
    ]
    return sample_catmull_rom_path(pts, dur=dur, hz=10, fov=fov)


def validate_camera_path_clearance(actor_subsys, kfs, min_clear_cm=65.0):
    obstacles = []
    for a in actor_subsys.get_all_level_actors() or []:
        if not isinstance(a, unreal.StaticMeshActor):
            continue
        o, e = a.get_actor_bounds(False)
        if max(e.x, e.y, e.z) < 700.0:
            obstacles.append((a.get_actor_label(), o.x, o.y, o.z, e.x, e.y, e.z))
    global_min = 1e9
    global_info = None
    low_hits = []
    for kf in kfs:
        cx, cy, cz = kf["x"], kf["y"], kf["z"]
        best_d = 1e9
        best_lbl = ""
        best_oe = None
        for lbl, ox, oy, oz, ex, ey, ez in obstacles:
            dx = max(0.0, abs(cx - ox) - ex)
            dy = max(0.0, abs(cy - oy) - ey)
            dz = max(0.0, abs(cz - oz) - ez)
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < best_d:
                best_d = d
                best_lbl = lbl
                best_oe = (ox, oy, oz, ex, ey, ez)
        if best_d < global_min:
            global_min = best_d
            global_info = (kf["t"], best_lbl, best_oe)
        if best_d < min_clear_cm:
            low_hits.append((kf["t"], round(best_d, 1), best_lbl, tuple(round(v) for v in best_oe)))
    log(f"Clearance check ({len(kfs)} poses vs {len(obstacles)} actors): min={global_min:.1f} cm at t={global_info[0]} ({global_info[1]})")
    for h in low_hits[:20]:
        log(f"  Clearance LOW: t={h[0]} d={h[1]}cm actor={h[2]} oe={h[3]}")
    return global_min, low_hits


def create_flythrough_sequence(actor_subsys, keyframes, seq_pkg="/Game/Maps/BistroFlythrough", fps=60):
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    if unreal.EditorAssetLibrary.does_asset_exist(seq_pkg):
        unreal.EditorAssetLibrary.delete_asset(seq_pkg)

    pkg_path, asset_name = seq_pkg.rsplit("/", 1)
    factory = unreal.LevelSequenceFactoryNew()
    seq = asset_tools.create_asset(asset_name, pkg_path, unreal.LevelSequence, factory)
    seq.set_display_rate(unreal.FrameRate(numerator=fps, denominator=1))
    dur_s = keyframes[-1]["t"]
    end_frame = int(round(dur_s * fps))
    seq.set_playback_start(0)
    seq.set_playback_end(end_frame)

    k0 = keyframes[0]
    cam = actor_subsys.spawn_actor_from_class(
        unreal.CameraActor,
        unreal.Vector(k0["x"], k0["y"], k0["z"]),
        unreal.Rotator(roll=k0["roll"], pitch=k0["pitch"], yaw=k0["yaw"]),
    )
    cam.set_actor_label("Bistro_FlythroughCamera")
    cam.camera_component.set_editor_property("field_of_view", float(k0["fov"]))
    cam_path = cam.get_path_name()
    log(f"Bound flythrough camera actor: {cam_path}")
    if "/Temp/" in cam_path:
        raise RuntimeError(f"Flythrough camera spawned in transient map ({cam_path}); save map before creating sequence")

    binding = seq.add_possessable(cam)
    xform_track = binding.add_track(unreal.MovieScene3DTransformTrack)
    xform_sec = xform_track.add_section()
    xform_sec.set_range(0, end_frame)

    channels = xform_sec.get_all_channels()
    # Standard order: loc X,Y,Z, rot X(roll),Y(pitch),Z(yaw), scale X,Y,Z
    prev_yaw = None
    for kf in keyframes:
        fn = unreal.FrameNumber(int(round(kf["t"] * fps)))
        yaw = float(kf["yaw"])
        if prev_yaw is not None:
            while yaw - prev_yaw > 180.0:
                yaw -= 360.0
            while yaw - prev_yaw < -180.0:
                yaw += 360.0
        prev_yaw = yaw
        vals = [kf["x"], kf["y"], kf["z"], kf["roll"], kf["pitch"], yaw, 1.0, 1.0, 1.0]
        for ch, v in zip(channels, vals):
            ch.add_key(fn, float(v), interpolation=unreal.MovieSceneKeyInterpolation.LINEAR)

    cut_track = seq.add_track(unreal.MovieSceneCameraCutTrack)
    cut_sec = cut_track.add_section()
    cut_sec.set_range(0, end_frame)
    cam_binding_id = seq.get_binding_id(binding)
    cut_sec.set_camera_binding_id(cam_binding_id)

    unreal.EditorAssetLibrary.save_asset(seq_pkg, only_if_is_dirty=False)

    lsa = actor_subsys.spawn_actor_from_class(unreal.LevelSequenceActor, unreal.Vector(0, 0, 0), unreal.Rotator())
    lsa.set_actor_label("Bistro_FlythroughPlayer")
    lsa.set_sequence(seq)
    ps = lsa.get_editor_property("playback_settings")
    ps.set_editor_property("auto_play", True)
    try:
        ps.set_editor_property("loop_count", unreal.MovieSceneSequenceLoopCount(value=-1))
    except Exception:
        pass
    lsa.set_editor_property("playback_settings", ps)
    return cam, seq


def main():
    root = project_root()
    src_glb = glb_path(root)
    if not src_glb.exists():
        raise FileNotFoundError(f"Missing Bistro GLB: {src_glb}")

    actor_subsys = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    lvl_subsys = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    unreal.EditorLoadingAndSavingUtils.new_blank_map(False)

    map_pkg = "/Game/Maps/BistroPlaza"
    existing_counts, existing_meshes = count_assets_by_class("/Game/Bistro")
    force_reimport = os.environ.get("BISTRO_FORCE_REIMPORT", "0") == "1"
    if unreal.EditorAssetLibrary.does_asset_exist(map_pkg) and existing_meshes and not force_reimport:
        log(f"Opening existing map {map_pkg}")
        unreal.EditorLoadingAndSavingUtils.load_map(map_pkg)
    else:
        unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        import_bistro_glb(src_glb, "/Game/Bistro")
        existing_counts, existing_meshes = count_assets_by_class("/Game/Bistro")
        log(f"Imported /Game/Bistro asset counts: {existing_counts}")

    nanite_n = enable_nanite_on_meshes(existing_meshes)
    log(f"Enabled Nanite on {nanite_n}/{len(existing_meshes)} StaticMeshes")

    # Save imported /Game/Bistro assets
    unreal.EditorAssetLibrary.save_directory("/Game/Bistro", only_if_is_dirty=False, recursive=True)

    sm_actors, bmin, bmax, center = compute_scene_bounds(actor_subsys)
    log(f"Spawned StaticMeshActors in level: {len(sm_actors)}")
    log(f"Scene bounds min={tuple(round(v,1) for v in bmin)} max={tuple(round(v,1) for v in bmax)} center={tuple(round(v,1) for v in center)}")

    if not sm_actors and existing_meshes:
        log("No actors spawned by importer; placing imported meshes at origin")
        for idx, ad in enumerate(existing_meshes):
            sm = ad.get_asset()
            if isinstance(sm, unreal.StaticMesh):
                a = actor_subsys.spawn_actor_from_object(sm, unreal.Vector(0, 0, 0), unreal.Rotator())
                if a:
                    a.set_actor_label(f"BistroMesh_{idx}_{sm.get_name()}")
        sm_actors, bmin, bmax, center = compute_scene_bounds(actor_subsys)
        log(f"After fallback placement: actors={len(sm_actors)} min={bmin} max={bmax}")

    for a in sm_actors[:15]:
        o, e = a.get_actor_bounds(False)
        log(f"  Actor sample: {a.get_actor_label()} origin=({o.x:.0f},{o.y:.0f},{o.z:.0f}) extent=({e.x:.0f},{e.y:.0f},{e.z:.0f})")

    gz = spawn_lighting(actor_subsys, bmin, bmax, center)

    kfs = build_camera_keyframes(bmin, bmax, center, gz, dur=36.0, fov=65.0)
    validate_camera_path_clearance(actor_subsys, kfs, min_clear_cm=65.0)
    cam_json_path = root / "camera_path.json"
    cam_json_path.write_text(json.dumps(kfs, indent=2), encoding="utf-8")
    log(f"Wrote {len(kfs)} keyframes -> {cam_json_path}")

    # Ensure the world is saved & loaded at map_pkg before binding LevelSequence possessables
    # so the camera actor path resolves to /Game/Maps/BistroPlaza instead of /Temp/Untitled_*.
    cur_world = unreal.EditorLevelLibrary.get_editor_world()
    if cur_world is None or "/Temp/" in cur_world.get_path_name() or map_pkg not in cur_world.get_path_name():
        unreal.EditorLoadingAndSavingUtils.save_map(cur_world, map_pkg)
        unreal.EditorLoadingAndSavingUtils.load_map(map_pkg)

    # Remove old flythrough actors if rebuilding on an existing map
    for a in actor_subsys.get_all_level_actors() or []:
        if a.get_actor_label() in ("Bistro_FlythroughCamera", "Bistro_FlythroughPlayer"):
            actor_subsys.destroy_actor(a)
    create_flythrough_sequence(actor_subsys, kfs, "/Game/Maps/BistroFlythrough", fps=60)

    unreal.EditorLoadingAndSavingUtils.save_map(
        unreal.EditorLevelLibrary.get_editor_world(),
        map_pkg,
    )
    log(f"Saved map {map_pkg}")


if __name__ == "__main__":
    main()
