"""Headless/offscreen Unreal Engine 5.x Movie Render Queue runner for BistroFlythrough."""
import os
from pathlib import Path
import unreal


def log(msg: str) -> None:
    unreal.log(f"[BistroMRQ] {msg}")


def main():
    proj_dir = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())).resolve()
    out_dir = Path(os.environ.get("MRQ_OUT_DIR", str(proj_dir / "Saved" / "MovieRenders"))).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_w = int(os.environ.get("MRQ_WIDTH", "1920"))
    res_h = int(os.environ.get("MRQ_HEIGHT", "1080"))
    fps = int(os.environ.get("MRQ_FPS", "60"))
    start_f = int(os.environ.get("MRQ_START_FRAME", "0"))
    end_f = int(os.environ.get("MRQ_END_FRAME", "2160"))
    map_pkg = os.environ.get("MRQ_MAP", "/Game/Maps/BistroPlaza")
    seq_pkg = os.environ.get("MRQ_SEQ", "/Game/Maps/BistroFlythrough")
    scalability = int(os.environ.get("MRQ_SCALABILITY", "3"))

    subsys = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
    queue = subsys.get_queue()
    queue.delete_all_jobs()

    job = queue.allocate_new_job(unreal.MoviePipelineExecutorJob)
    job.job_name = "BistroFlythrough"
    job.map = unreal.SoftObjectPath(map_pkg)
    job.sequence = unreal.SoftObjectPath(seq_pkg)

    cfg = job.get_configuration()
    # Deferred rendering pass (matches real-time Lumen/Nanite/VSM pipeline)
    cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)

    # Output settings
    out = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
    out.output_directory = unreal.DirectoryPath(str(out_dir))
    out.file_name_format = "frame_{frame_number}"
    out.output_resolution = unreal.IntPoint(res_w, res_h)
    out.use_custom_frame_rate = True
    out.output_frame_rate = unreal.FrameRate(numerator=fps, denominator=1)
    out.use_custom_playback_range = True
    out.custom_start_frame = start_f
    out.custom_end_frame = end_f
    out.zero_pad_frame_numbers = 5
    out.override_existing_output = True

    # JPG image sequence (fast write, crisp quality, lossless encode step after)
    cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_JPG)

    # Keep exact real-time game rendering settings (no slow offline path tracer)
    aa = cfg.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
    aa.spatial_sample_count = 1
    aa.temporal_sample_count = 1
    aa.override_anti_aliasing = False
    aa.engine_warm_up_count = 16
    aa.render_warm_up_frames = True
    aa.render_warm_up_count = 8

    # Apply requested scalability + RT CVars
    cvar_set = cfg.find_or_add_setting_by_class(unreal.MoviePipelineConsoleVariableSetting)
    cvars = {
        "r.Lumen.HardwareRayTracing": 1.0,
        "r.RayTracing.Shadows": 1.0,
        "r.RayTracing.Skylight": 1.0,
        "sg.ViewDistanceQuality": float(scalability),
        "sg.ShadowQuality": float(scalability),
        "sg.GlobalIlluminationQuality": float(scalability),
        "sg.ReflectionQuality": float(scalability),
        "sg.PostProcessQuality": float(scalability),
        "sg.TextureQuality": float(scalability),
        "sg.EffectsQuality": float(scalability),
        "sg.FoliageQuality": float(scalability),
        "sg.ShadingQuality": float(scalability),
    }
    try:
        cvar_set.console_variables = cvars
    except Exception:
        for k, v in cvars.items():
            unreal.SystemLibrary.execute_console_command(None, f"{k} {v}")

    # Disable burn-in / metadata overlays if any
    log(f"Starting MRQ render: {res_w}x{res_h} @{fps}fps frames [{start_f},{end_f}) -> {out_dir}")

    global _executor
    _executor = unreal.MoviePipelinePIEExecutor()
    def _on_finished(exec_obj, success):
        log(f"MRQ finished: success={success}")
        unreal.SystemLibrary.quit_editor()
    _executor.on_executor_finished_delegate.add_callable_unique(_on_finished)
    subsys.render_queue_with_executor_instance(_executor)


if __name__ == "__main__":
    main()
