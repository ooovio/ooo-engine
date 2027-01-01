import functools, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile
from scipy.signal import butter, lfilter

W, H, FPS, DUR = 1920, 1080, 60, 45
N_FRAMES = int(round(DUR * FPS))
SR = 44100
N_SAMPLES = int(round(DUR * SR))
TAU = 2.0 * np.pi
rng = np.random.default_rng(7)
ROOT = Path(__file__).resolve().parent
CAP = ROOT / 'captures'
D = json.loads((CAP / 'telemetry_bundle.json').read_text(encoding='utf-8'))
HOST, BLD, UE, OOO, SCN = D['host'], D['build'], D['ue5'], D['ooo'], D['scene']

ease = lambda x: (lambda u: u * u * (3.0 - 2.0 * u))(max(0.0, min(1.0, x)))
lerp = lambda a, b, u: a + (b - a) * u

BG = (9, 12, 18)
CARD = (16, 22, 33)
CARD2 = (22, 30, 45)
BORDER = (38, 52, 74)
TXT = (238, 243, 250)
MUTED = (148, 163, 184)
UE_C = (245, 158, 11)
OOO_C = (34, 211, 238)
OK_C = (52, 211, 153)

def find_ff():
    ff = shutil.which('ffmpeg')
    if ff: return ff
    if sys.platform == 'win32':
        wg = Path.home() / 'AppData/Local/Microsoft/WinGet/Packages'
        for p in wg.glob('Gyan.FFmpeg*/*/bin/ffmpeg.exe'): return str(p)
        if Path('C:/ffmpeg/bin/ffmpeg.exe').is_file(): return 'C:/ffmpeg/bin/ffmpeg.exe'
    for base in ('/opt/homebrew/bin', '/usr/local/bin', '/usr/bin'):
        p = Path(base) / 'ffmpeg'
        if p.is_file(): return str(p)
    raise RuntimeError('ffmpeg not found')

def find_font(mono=False, bold=True):
    if mono:
        cands = ['C:/Windows/Fonts/consolab.ttf', 'C:/Windows/Fonts/consola.ttf',
                 '/System/Library/Fonts/Menlo.ttc',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf']
    elif bold:
        cands = ['C:/Windows/Fonts/segoeuib.ttf', 'C:/Windows/Fonts/arialbd.ttf',
                 '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf']
    else:
        cands = ['C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/arial.ttf',
                 '/System/Library/Fonts/Supplemental/Arial.ttf',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for c in cands:
        if Path(c).is_file(): return c
    return None

@functools.lru_cache(None)
def fnt(sz, mono=False, bold=True):
    p = find_font(mono=mono, bold=bold)
    return ImageFont.truetype(p, sz) if p else ImageFont.load_default()

def txt_w(d, s, f): return d.textbbox((0, 0), s, font=f)[2]

def sample_series(series, key, u):
    arr = series.get(key) or [0.0]
    if len(arr) == 1: return float(arr[0])
    pos = max(0.0, min(1.0, u)) * (len(arr) - 1)
    i = int(pos); j = min(i + 1, len(arr) - 1)
    return float(lerp(arr[i], arr[j], pos - i))

def synth_audio(wav_path):
    Path(wav_path).parent.mkdir(parents=True, exist_ok=True)
    span = lambda d: np.arange(int(round(d * SR)), dtype=np.float64) / SR
    filt = lambda x, fc, bt='low': lfilter(*butter(2, fc / (0.5 * SR), btype=bt), x)
    def pad(m, d):
        t = span(d); f = 440.0 * 2.0 ** ((m - 69.0) / 12.0)
        env = np.minimum(1.0, t / 0.35) * np.minimum(1.0, (d - t) / 0.5)
        s = (np.sin(TAU * f * t) + 0.45 * np.sin(TAU * f * 1.003 * t) + 0.25 * np.sin(TAU * f * 2.0 * t)) * env
        return filt(s, 950.0)
    def pulse(m, d):
        t = span(d); f = 440.0 * 2.0 ** ((m - 69.0) / 12.0)
        return filt(np.sin(TAU * f * t) * np.exp(-9.0 * t), 1200.0)
    def swell(d):
        t = span(d); n = filt(rng.standard_normal(len(t)), 1600.0)
        return n * np.sin(np.pi * np.clip(t / d, 0.0, 1.0)) ** 2 * 0.45
    mix = np.zeros((2, N_SAMPLES), dtype=np.float64)
    def put(x, t0, g=1.0, pan=0.5):
        i = max(0, int(round(t0 * SR))); n = max(0, min(len(x), N_SAMPLES - i))
        if n:
            mix[0, i:i+n] += x[:n] * g * (1.0 - pan)
            mix[1, i:i+n] += x[:n] * g * pan
    chords = [[45, 52, 57, 60], [41, 48, 53, 57], [43, 50, 55, 59], [40, 47, 52, 55]]
    for bi in range(12):
        t0 = bi * 4.0
        for j, m in enumerate(chords[bi % 4]):
            put(pad(m, 4.4), t0, 0.16, 0.28 + 0.15 * j)
    for k in range(int(DUR * 2)):
        tk = k * 0.5
        if 4.0 <= tk < 40.0:
            ch = chords[int(tk // 4) % 4]
            put(pulse(ch[k % len(ch)] + 12, 0.45), tk, 0.12 if (k % 2 == 0) else 0.07, 0.35 if (k % 2 == 0) else 0.65)
            if k % 4 == 0:
                t = span(0.22); kick = np.sin(TAU * (46.0 + 95.0 * np.exp(-26.0 * t)) * t) * np.exp(-14.0 * t)
                put(kick, tk, 0.28, 0.5)
    put(swell(1.6), 2.8, 0.22, 0.5)
    put(swell(1.8), 38.8, 0.26, 0.5)
    put(pad(57, 5.0), 40.0, 0.22, 0.4)
    put(pad(64, 5.0), 40.0, 0.18, 0.6)
    peak = float(np.max(np.abs(mix)))
    assert np.isfinite(peak) and peak > 1e-3 and mix.shape == (2, N_SAMPLES)
    wavfile.write(str(wav_path), SR, (mix.T / max(peak, 1.0) * 0.85 * 32767.0).astype(np.int16))

def draw_pill(d, x, y, text, color, bg=CARD2, size=18):
    f = fnt(size, bold=True); w = txt_w(d, text, f) + 26
    d.rounded_rectangle((x, y, x + w, y + size + 16), radius=10, fill=bg, outline=color, width=2)
    d.text((x + 13, y + 6), text, font=f, fill=color)
    return w

def rratio(a, b, inv=False):
    if a <= 0 or b <= 0: return '—'
    r = (b / a) if inv else (a / b)
    return f'{r:.1f}x'

def draw_title(im, d, t, u):
    alpha_in = ease(min(1.0, t / 0.9))
    d.rounded_rectangle((70, 58, W - 70, H - 58), radius=24, fill=CARD, outline=BORDER, width=2)
    d.rectangle((70, 58, W - 70, 68), fill=OOO_C)
    draw_pill(d, 130, 125, 'HEAD-TO-HEAD BENCHMARK', OOO_C, (12, 34, 48), 20)
    draw_pill(d, 465, 125, f"{SCN['license']}  •  {SCN['attribution']}", OK_C, (12, 38, 30), 20)
    d.text((130, 200), 'ooo-engine', font=fnt(78), fill=OOO_C)
    vs_x = 130 + txt_w(d, 'ooo-engine', fnt(78)) + 26
    d.text((vs_x, 224), 'vs', font=fnt(48, bold=False), fill=MUTED)
    d.text((vs_x + 80, 200), f"Unreal Engine {HOST['ue_version']}", font=fnt(78), fill=UE_C)
    d.text((130, 308), f"Amazon Lumberyard Bistro  •  Identical Flythrough  •  {SCN['resolution']} Offscreen Uncapped",
           font=fnt(30, bold=False), fill=TXT)

    specs = [
        ('GPU & RHI', f"{HOST['gpu']}  ({HOST['rhi']})", f"{HOST['vram_total_mb']/1024:.1f} GB VRAM  •  Driver {HOST['driver'] or 'native'}"),
        ('CPU & HOST', f"{HOST['cpu']}", f"{HOST['cores_physical']}C / {HOST['cores_logical']}T  •  {HOST['ram_total_gb']} GB RAM  •  {HOST['os']}"),
        ('METHODOLOGY', 'Uncapped FPS (VSync OFF)', f"Offscreen {SCN['resolution']}  •  Identical 36s / 2160-frame camera path"),
        ('COOK / BUILD', f"ooo {BLD['ooo_cook_s']:.2f}s  vs  UE {BLD['ue_cook_s']:.1f}s", f"Fresh cook/package on the same Bistro project"),
    ]
    for idx, (k, v, s) in enumerate(specs):
        cx = 130 + (idx % 2) * 845; cy = 415 + (idx // 2) * 145
        d.rounded_rectangle((cx, cy, cx + 805, cy + 120), radius=14, fill=CARD2, outline=BORDER, width=2)
        d.text((cx + 26, cy + 18), k, font=fnt(18, mono=True), fill=OOO_C if idx % 2 == 0 else UE_C)
        d.text((cx + 26, cy + 46), v, font=fnt(28), fill=TXT)
        d.text((cx + 26, cy + 84), s, font=fnt(19, bold=False), fill=MUTED)

    feats = [
        (UE_C, f"Unreal Engine {HOST['ue_version']} (Epic / Max)", '  •  '.join(UE['features'][:5])),
        (OOO_C, 'ooo-engine (All AAA Features ON)', '  •  '.join(OOO['features'][:5])),
    ]
    for i, (col, title, desc) in enumerate(feats):
        fy = 735 + i * 96
        d.rounded_rectangle((130, fy, W - 130, fy + 76), radius=12, fill=(13, 18, 28), outline=col, width=2)
        d.text((160, fy + 12), title, font=fnt(22), fill=col)
        d.text((160, fy + 42), desc, font=fnt(19, bold=False), fill=MUTED)

    d.text((130, 956), 'Reproducible script: benchmarks/ue5_comparison/reproduce.py  •  Windows DX12/CUDA  •  macOS Metal 3  •  Linux Vulkan',
           font=fnt(20, mono=True, bold=False), fill=MUTED)
    if alpha_in < 1.0:
        im.paste(Image.blend(Image.new('RGB', (W, H), BG), im, alpha_in))

def draw_spark(d, x, y, w, h, ue_s, ooo_s, prog, label):
    d.rounded_rectangle((x, y, x + w, y + h), radius=12, fill=CARD2, outline=BORDER, width=1)
    d.text((x + 14, y + 8), label, font=fnt(16, mono=True), fill=MUTED)
    px0, py0, pw, ph = x + 14, y + 32, w - 28, h - 44
    vmax = max(10.0, max(ue_s or [1]), max(ooo_s or [1])) * 1.12
    for gi in range(3):
        gy = py0 + ph * gi / 2
        d.line((px0, gy, px0 + pw, gy), fill=(35, 46, 66), width=1)
    d.text((x + w - 72, y + 8), f'{vmax/1.12:.0f} max', font=fnt(14, mono=True, bold=False), fill=MUTED)
    n = max(2, int(round(prog * (len(ooo_s) - 1))) + 1)
    for arr, col in ((ue_s, UE_C), (ooo_s, OOO_C)):
        pts = [(px0 + (i / max(1, len(arr) - 1)) * pw, py0 + ph - (min(vmax, arr[i]) / vmax) * ph) for i in range(min(n, len(arr)))]
        if len(pts) >= 2:
            d.line(pts, fill=col, width=3)
            d.ellipse((pts[-1][0] - 4, pts[-1][1] - 4, pts[-1][0] + 4, pts[-1][1] + 4), fill=col)

def draw_compare(im, d, t, u, ue_im, ooo_im):
    # Top header bar
    d.rectangle((0, 0, W, 56), fill=(11, 16, 25))
    d.line((0, 56, W, 56), fill=BORDER, width=2)
    d.text((20, 14), f"ooo-engine vs Unreal Engine {HOST['ue_version']}  •  Amazon Lumberyard Bistro ({SCN['license']})",
           font=fnt(23), fill=TXT)
    clk = f"FLYTHROUGH {u*SCN['flythrough_seconds']:04.1f}s / {SCN['flythrough_seconds']:02d}.0s  •  {HOST['gpu']} ({HOST['rhi']})  •  {SCN['resolution']} UNCAPPED"
    cw = txt_w(d, clk, fnt(18, mono=True, bold=False))
    d.text((W - cw - 20, 17), clk, font=fnt(18, mono=True, bold=False), fill=OOO_C)

    # Synchronized side-by-side 16:9 viewports (948x533 each)
    vw, vh, vy = 948, 533, 66
    im.paste(ue_im, (8, vy))
    im.paste(ooo_im, (964, vy))
    d.rectangle((8, vy, 8 + vw, vy + vh), outline=UE_C, width=3)
    d.rectangle((964, vy, 964 + vw, vy + vh), outline=OOO_C, width=3)

    # Live viewport corner pills
    ue_fps = sample_series(UE['series'], 'fps', u)
    ooo_fps = sample_series(OOO['series'], 'fps', u)
    draw_pill(d, 20, vy + 12, f"UNREAL ENGINE {HOST['ue_version']}  •  {ue_fps:.1f} FPS ({1000/max(ue_fps,0.1):.2f} ms)", UE_C, (18, 16, 12), 18)
    draw_pill(d, 976, vy + 12, f"ooo-engine  •  {ooo_fps:.1f} FPS ({1000/max(ooo_fps,0.1):.2f} ms)", OOO_C, (8, 22, 30), 18)

    # Bottom Telemetry Dashboard
    dy = 609
    d.rounded_rectangle((8, dy, W - 8, H - 8), radius=14, fill=CARD, outline=BORDER, width=2)

    # Left column: 2-column full metrics table (UE vs ooo vs Delta)
    tx, ty, tw = 24, dy + 12, 1188
    d.text((tx, ty), 'LIVE TELEMETRY  (Uncapped Offscreen 1080p Benchmark + Build/Cook Telemetry)', font=fnt(18, mono=True), fill=TXT)
    ue_ram = sample_series(UE['series'], 'ram_mb', u) or UE['ram_peak_mb']
    ooo_ram = sample_series(OOO['series'], 'ram_mb', u) or OOO['ram_peak_mb']
    ue_vram = sample_series(UE['series'], 'vram_mb', u) or UE['vram_peak_mb']
    ooo_vram = sample_series(OOO['series'], 'vram_mb', u) or OOO['vram_peak_mb']
    ue_cpu = sample_series(UE['series'], 'cpu_pct', u) or UE['cpu_pct_avg']
    ooo_cpu = sample_series(OOO['series'], 'cpu_pct', u) or OOO['cpu_pct_avg']
    ue_gpu = sample_series(UE['series'], 'gpu_pct', u) or UE['gpu_pct_avg']
    ooo_gpu = sample_series(OOO['series'], 'gpu_pct', u) or OOO['gpu_pct_avg']
    ue_pwr = sample_series(UE['series'], 'power_w', u) or UE['power_w_avg']
    ooo_pwr = sample_series(OOO['series'], 'power_w', u) or OOO['power_w_avg']

    rows = [
        ('FPS (Avg / Live)', f"{UE['fps_avg']:.1f} / {ue_fps:.0f}", f"{OOO['fps_avg']:.1f} / {ooo_fps:.0f}", rratio(OOO['fps_avg'], UE['fps_avg'])),
        ('1% Low FPS', f"{UE['fps_1pct_low']:.1f}", f"{OOO['fps_1pct_low']:.1f}", rratio(OOO['fps_1pct_low'], UE['fps_1pct_low'])),
        ('Frame Time (Avg / P95)', f"{UE['frame_ms_avg']:.2f} / {UE['frame_ms_p95']:.1f} ms", f"{OOO['frame_ms_avg']:.2f} / {OOO['frame_ms_p95']:.1f} ms", rratio(UE['frame_ms_avg'], OOO['frame_ms_avg'])),
        ('RAM RSS (Live / Peak)', f"{ue_ram:.0f} / {UE['ram_peak_mb']:.0f} MB", f"{ooo_ram:.0f} / {OOO['ram_peak_mb']:.0f} MB", rratio(UE['ram_peak_mb'], OOO['ram_peak_mb'])),
        ('VRAM Used (Live / Peak)', f"{ue_vram:.0f} / {UE['vram_peak_mb']:.0f} MB", f"{ooo_vram:.0f} / {OOO['vram_peak_mb']:.0f} MB", rratio(UE['vram_peak_mb'], OOO['vram_peak_mb'])),
        ('CPU %  •  GPU %', f"{ue_cpu:.0f}%  •  {ue_gpu:.0f}%", f"{ooo_cpu:.0f}%  •  {ooo_gpu:.0f}%", 'live'),
        ('Power W  •  Temp C', f"{ue_pwr:.0f}W  •  {UE['temp_c_avg']:.0f}C", f"{ooo_pwr:.0f}W  •  {OOO['temp_c_avg']:.0f}C", 'live'),
        ('Threads  •  Draws', f"{UE['threads_avg']}  •  {UE['draws_avg'] or 'n/a'}", f"{OOO['threads_avg']}  •  {OOO['draws_avg']}", '—'),
        ('Cook / Build Time', f"{BLD['ue_cook_s']:.1f}s ({BLD['ue_cooked_mb']:.0f}MB)", f"{BLD['ooo_cook_s']:.2f}s ({BLD['ooo_packaged_mb']:.0f}MB)", rratio(BLD['ue_cook_s'], BLD['ooo_cook_s'])),
        ('Startup (Launch->F1)', f"{UE['startup_s']:.2f} s", f"{OOO['startup_s']:.2f} s", rratio(UE['startup_s'], OOO['startup_s'])),
        ('Engine Disk Footprint', f"{BLD['ue_disk_gb']:.2f} GB", f"{BLD['ooo_disk_mb']:.1f} MB", rratio(BLD['ue_disk_gb']*1024, BLD['ooo_disk_mb'])),
        ('Tris / Frame', f"{UE['tris_avg']:,}" if UE['tris_avg'] > 0 else 'n/a (CSV)', f"{OOO['tris_avg']:,}", '—'),
    ]
    cw0, cw1, cw2, cw3 = 222, 158, 152, 66
    half = 6
    for col_blk in range(2):
        bx = tx + col_blk * 604
        by = ty + 32
        d.text((bx, by), 'METRIC', font=fnt(15, mono=True), fill=MUTED)
        d.text((bx + cw0, by), f"UE {'.'.join(HOST['ue_version'].split('.')[:2])}", font=fnt(15, mono=True), fill=UE_C)
        d.text((bx + cw0 + cw1, by), 'ooo-engine', font=fnt(15, mono=True), fill=OOO_C)
        d.text((bx + cw0 + cw1 + cw2 - 4, by), 'Δ', font=fnt(15, mono=True), fill=OK_C)
        for ri in range(half):
            idx = col_blk * half + ri
            mk, uv, ov, dv = rows[idx]
            ry = by + 26 + ri * 53
            d.rounded_rectangle((bx, ry, bx + 592, ry + 45), radius=8, fill=CARD2 if ri % 2 == 0 else (18, 25, 38))
            d.text((bx + 10, ry + 12), mk, font=fnt(16, bold=False), fill=TXT)
            d.text((bx + cw0 - 6, ry + 13), uv, font=fnt(15, mono=True), fill=UE_C)
            d.text((bx + cw0 + cw1 - 6, ry + 13), ov, font=fnt(15, mono=True), fill=OOO_C)
            d.text((bx + cw0 + cw1 + cw2 - 14, ry + 13), dv, font=fnt(15, mono=True), fill=OK_C if dv.endswith('x') else MUTED)

    # Right column: live sparklines + feature badges
    sx = 1236; sw = W - sx - 22
    draw_spark(d, sx, dy + 14, sw, 148, UE['series']['fps'], OOO['series']['fps'], u, 'UNCAPPED FPS TRACE')
    draw_spark(d, sx, dy + 174, sw, 148, UE['series']['ram_mb'], OOO['series']['ram_mb'], u, 'RAM RSS TRACE (MB)')
    fy = dy + 334
    d.rounded_rectangle((sx, fy, sx + sw, H - 24), radius=12, fill=(13, 18, 28), outline=BORDER, width=1)
    d.text((sx + 14, fy + 10), 'FEATURES ENABLED (NO FPS CAP)', font=fnt(15, mono=True), fill=TXT)
    d.text((sx + 14, fy + 36), 'UE: ' + ', '.join(UE['features'][:3]), font=fnt(13, bold=False), fill=UE_C)
    d.text((sx + 14, fy + 60), 'ooo: ' + ', '.join(OOO['features'][:3]), font=fnt(13, bold=False), fill=OOO_C)
    d.text((sx + 14, fy + 88), f"Scene: Bistro ({SCN['license']}, {SCN['attribution']})", font=fnt(14, mono=True, bold=False), fill=MUTED)

    # Bottom progress bar
    d.rectangle((8, H - 14, 8 + int((W - 16) * u), H - 8), fill=OOO_C)

def draw_end(im, d, t, u):
    d.rounded_rectangle((70, 58, W - 70, H - 58), radius=24, fill=CARD, outline=BORDER, width=2)
    d.rectangle((70, 58, W - 70, 68), fill=OK_C)
    draw_pill(d, 130, 118, 'FINAL SCORECARD', OK_C, (12, 38, 30), 20)
    d.text((130, 178), f"ooo-engine vs Unreal Engine {HOST['ue_version']}", font=fnt(64), fill=TXT)
    d.text((130, 260), f"{HOST['gpu']} ({HOST['rhi']})  •  {SCN['resolution']} Offscreen Uncapped  •  Amazon Lumberyard Bistro ({SCN['license']})",
           font=fnt(25, bold=False), fill=MUTED)

    cards = [
        ('UNCAPPED AVG FPS', f"{OOO['fps_avg']:.1f}", f"vs UE {UE['fps_avg']:.1f}  ({rratio(OOO['fps_avg'], UE['fps_avg'])})", OOO_C),
        ('COOK / BUILD TIME', f"{BLD['ooo_cook_s']:.2f}s", f"vs UE {BLD['ue_cook_s']:.1f}s  ({rratio(BLD['ue_cook_s'], BLD['ooo_cook_s'])})", OK_C),
        ('LAUNCH TO FRAME 1', f"{OOO['startup_s']:.2f}s", f"vs UE {UE['startup_s']:.2f}s  ({rratio(UE['startup_s'], OOO['startup_s'])})", OOO_C),
        ('ENGINE FOOTPRINT', f"{BLD['ooo_disk_mb']:.1f} MB", f"vs UE {BLD['ue_disk_gb']:.2f} GB  ({rratio(BLD['ue_disk_gb']*1024, BLD['ooo_disk_mb'])})", OK_C),
        ('PEAK RAM RSS', f"{OOO['ram_peak_mb']:.0f} MB", f"vs UE {UE['ram_peak_mb']:.0f} MB  ({rratio(UE['ram_peak_mb'], OOO['ram_peak_mb'])})", OOO_C),
        ('PEAK GPU VRAM', f"{OOO['vram_peak_mb']:.0f} MB", f"vs UE {UE['vram_peak_mb']:.0f} MB  ({rratio(UE['vram_peak_mb'], OOO['vram_peak_mb'])})", OK_C),
    ]
    for i, (k, big, sub, col) in enumerate(cards):
        cx = 130 + (i % 3) * 560; cy = 340 + (i // 3) * 240
        d.rounded_rectangle((cx, cy, cx + 528, cy + 205), radius=16, fill=CARD2, outline=col, width=2)
        d.text((cx + 28, cy + 24), k, font=fnt(19, mono=True), fill=MUTED)
        d.text((cx + 28, cy + 62), big, font=fnt(62), fill=col)
        d.text((cx + 28, cy + 148), sub, font=fnt(23, bold=False), fill=TXT)

    d.text((130, 862), 'Reproduce on any GPU (Windows DX12/CUDA • macOS Metal 3 • Linux Vulkan):', font=fnt(24), fill=TXT)
    d.text((130, 902), 'python benchmarks/ue5_comparison/reproduce.py --work-dir <bistro_dir> --video-dir <out_dir>',
           font=fnt(22, mono=True, bold=False), fill=OOO_C)
    d.text((130, 954), f"Asset Attribution: Amazon Lumberyard Bistro ({SCN['license']}) — {SCN['attribution']}",
           font=fnt(20, bold=False), fill=MUTED)

SHOTS = [
    (0.0, 4.0, draw_title),
    (4.0, 40.0, draw_compare),
    (40.0, 45.0, draw_end),
]

def open_decoder(ff, mp4):
    return subprocess.Popen(
        [ff, '-v', 'error', '-i', str(mp4), '-vf', 'scale=948:533:flags=lanczos',
         '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )

def read_frame(proc, fallback):
    n = 948 * 533 * 3
    buf = proc.stdout.read(n)
    if len(buf) == n:
        return Image.frombytes('RGB', (948, 533), buf)
    return fallback

def frame(t, ue_im=None, ooo_im=None):
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    for t0, t1, fn in SHOTS:
        if t0 <= t < t1:
            u = (t - t0) / (t1 - t0)
            if fn is draw_compare:
                fn(im, d, t, u, ue_im, ooo_im)
            else:
                fn(im, d, t, u)
            break
    return im

if __name__ == '__main__':
    if '--audio-only' in sys.argv:
        synth_audio(ROOT / 'build' / 'audio.wav')
        sys.exit(0)
    if not (ROOT / 'build' / 'audio.wav').is_file():
        synth_audio(ROOT / 'build' / 'audio.wav')
    ff = find_ff()
    p_ue = open_decoder(ff, CAP / 'ue_raw.mp4')
    p_ooo = open_decoder(ff, CAP / 'ooo_raw.mp4')
    last_ue = Image.new('RGB', (948, 533), BG)
    last_ooo = Image.new('RGB', (948, 533), BG)
    for i in range(N_FRAMES):
        t = i / FPS
        if 4.0 <= t < 40.0:
            last_ue = read_frame(p_ue, last_ue)
            last_ooo = read_frame(p_ooo, last_ooo)
        sys.stdout.buffer.write(frame(t, last_ue, last_ooo).tobytes())
        if (i + 1) % 180 == 0:
            print(f'frame {i+1}/{N_FRAMES}', file=sys.stderr, flush=True)
    p_ue.wait(); p_ooo.wait()
