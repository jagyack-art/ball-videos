"""ASMR macro videos for TikTok: real 3D simulation, shading and sound, all made in code (no third-party audio or images).

Usage:  python3 scripts/asmr.py FORMAT SEED OUT.mp4 [--palette N] [--keep]
        python3 scripts/asmr.py FORMAT SEED OUT.png --frames 30,1200,3600     (quick stills, no video)
        python3 scripts/asmr.py --check OUT.mp4                               (specs, loudness, peaks, stills)
FORMAT: kinetic_sand | soap_cubes | zen_garden
Prints one line when finished, like shorts.py:  done: <seconds>s format=<f> title=<title> result=<what the end shows>

How it works
  1. BAKE    the C simulation runs once at 60 fps, writes every contact event (blade through grain, cube popping, tine
             pushing sand, landings) with its exact time and position, and saves its state every 8 s.
  2. RENDER  two processes render 8 s chunks from those saved states (finished chunks are kept, so a stopped run resumes).
             Each chunk is encoded with shorts.Video, so export settings are the same as the ball videos.
  3. SOUND   each event becomes its own tiny sound (low thump / main crunch / fine crackle), panned to where it happened.
             Mastered to about -16 LUFS with true peaks under -1 dB.
  4. MUX     chunks are joined without re-encoding, then audio is added with shorts.py's audio settings.
Picture and sound: frame k shows the simulation at (k + 0.5) / 60 s and all sounds are shifted by the same half frame, so a
sound is never more than 8.3 ms from the frame that shows its cause.

Needs numpy, scipy, opencv-python(-headless), cairocffi, ffmpeg and gcc. Takes about 20-30 minutes per video on 2 cores.
Layout follows the Playbook safe zones: text between 12% and 27% of the height, nothing that matters in the bottom 22%.
"""
import ctypes as C, hashlib, json, math, os, re, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2, cairocffi as cairo
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shorts import Video, FPS, SR, SCALE, PW, PH, TITLE_Y, INFO_Y

DUR = 63.5                      # seconds; the action finishes at 1:00
NF = int(DUR * FPS)
CHUNK, WARM = 480, 20           # frames per chunk; frames rendered before a chunk so anti-aliasing has settled
FMT = {"kinetic_sand": 1, "soap_cubes": 2, "zen_garden": 3}
EV = dict(CUT=1, THUMP=2, CRK=3, LAND=4, SLIDE=5, TICK=6, SNAP=7, SCRAPE=8, TOK=9, RAKE=10, DIG=11, LIFT=12, FINAL=13, BLADE=14)

# ------------------------------------------------ looks ------------------------------------------------
def srgb(h, k=1.0):
    h = h.lstrip("#"); c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [k * (x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4) for x in c]
def nrm(v):
    v = np.array(v, float); return [float(x) for x in v / np.linalg.norm(v)]

# kinetic sand: four layers from the bottom up, ring and heart of the hidden core | table, table edge, table chips, plinth, grip
SAND = [
    dict(name="sorbet", c=["#1f8f8a", "#f2ead8", "#f0785a", "#5b2a86", "#f6c445", "#e8437a"], bg=["#3b3350", "#14111f", "#b9a7d6"], plinth="#d9cfc0", grip="#7a4526"),
    dict(name="reef", c=["#0f3f78", "#23a7b8", "#f6ead0", "#ff6f5e", "#ffd35c", "#ffffff"], bg=["#1d4a52", "#08191f", "#7fc4c0"], plinth="#ded6c8", grip="#5a3320"),
    dict(name="orchard", c=["#1d5a3f", "#9fc25f", "#f5efd6", "#e08a2c", "#c23b2c", "#ffe08a"], bg=["#4a3a2c", "#17110c", "#cdb58e"], plinth="#cfd3c4", grip="#6b3d22"),
    dict(name="candy", c=["#e8509c", "#ffc9de", "#59c3f0", "#fff0a8", "#7d4fe0", "#ffffff"], bg=["#2c4675", "#0c1530", "#9db6e6"], plinth="#e4dce4", grip="#80503a"),
    dict(name="ember", c=["#35101f", "#a3243b", "#f2762e", "#ffcf87", "#ffffff", "#2b1a4a"], bg=["#33404a", "#0d1216", "#93a7b3"], plinth="#d2c8bd", grip="#4d2a1a"),
]
# soap: base, second swirl, vein | how far red, green and blue light travel inside (cm) | table, table edge, chips, plinth, handle
SOAP = [
    dict(name="blood orange", c=["#ee4a35", "#ff8a5e", "#ffdcb8"], l=[.75, .34, .24], bg=["#1f5a57", "#071d1f", "#5fa39a"], plinth="#2b3436", grip="#c98d55"),
    dict(name="jade", c=["#1f9a6c", "#7fd3a2", "#f1f5dc"], l=[.26, .75, .42], bg=["#5a2f52", "#1c0b1b", "#b582ab"], plinth="#3a2a3a", grip="#b97a4a"),
    dict(name="lavender", c=["#7c55c9", "#b99be8", "#fbeaf6"], l=[.48, .32, .80], bg=["#6a5a2a", "#1f190a", "#cfc08a"], plinth="#3a3524", grip="#8a5a3a"),
    dict(name="honey", c=["#e08a12", "#ffbf4d", "#fff1c9"], l=[.85, .46, .16], bg=["#23406e", "#081225", "#7f9fd2"], plinth="#26303f", grip="#9a6238"),
    dict(name="rose", c=["#d93a6e", "#ff93b2", "#ffe9ee"], l=[.78, .28, .40], bg=["#2f5d46", "#0b1f16", "#86b79b"], plinth="#28352e", grip="#c08a58"),
]
# zen sand: main grain, light grain, dark grain, pale quartz, flecks | rake metal, handle, big stone, small stone
ZEN = [
    dict(name="lagoon", c=["#1c5fa8", "#3d8fd0", "#0d2f66", "#a9d3ee", "#f2b93e"], metal="#d8a648", grip="#6b3a22", st=["#23262b", "#c9c2b8"]),
    dict(name="dusk rose", c=["#c4566c", "#e88f96", "#7d2747", "#f8d9d2", "#ffd27a"], metal="#d0a050", grip="#3f2a2a", st=["#2c2a35", "#d9cfc6"]),
    dict(name="matcha", c=["#6f9440", "#a6c46a", "#3a5a22", "#e9efc6", "#fff0b0"], metal="#c98a50", grip="#5a3320", st=["#35302c", "#e2dccf"]),
    dict(name="terracotta", c=["#c25a2c", "#e98d52", "#7a2a14", "#fbd7b0", "#ffe9a0"], metal="#b9bcc4", grip="#2f2622", st=["#20343a", "#dfd8cc"]),
    dict(name="amethyst", c=["#6a45b0", "#9c78dc", "#351a70", "#dccdf5", "#ffd36a"], metal="#d8a648", grip="#50291c", st=["#1f2230", "#cfc8d2"]),
]
LOOK = ["L:3", "Lc:3", "L2:3", "L2c:3", "sky:3", "gnd:3", "shadow_c:3", "shadow_ext", "lsize", "ztab", "tabc:3", "tabc2:3", "bg:3", "tabrough", "tabspec", "pool:3",
        "poolr", "gmix", "gvar", "gspec", "gspark", "grough", "gsss:3", "focus", "aper", "aorad", "aostr", "expo", "sat", "contrast", "vig", "tintlo:3", "tinthi:3",
        "softboxdir:3", "fog", "soap_l:3", "soap", "bloom", "tabtex", "L3:3", "aniso", "chip:3"]

def config(fmt, seed, palette=None):
    """Everything that changes from video to video: palette, camera, counts. Returns a plain dict."""
    import random
    rng = random.Random(seed * 101 + FMT[fmt]); prm = [0.0] * 64; mats = {}
    base = dict(shadow_ext=1, tabrough=.55, tabspec=.04, expo=.9, sat=1.07, vig=.24, bloom=.03, soap_l=[1, 1, 1], gsss=[0, 0, 0])
    wood = lambda c, r=.38, p=(1, 0, 0, 0): (srgb(c), r, .05, 0, 0, 0, 3, p)
    if fmt == "kinetic_sand":
        P = SAND[seed % len(SAND) if palette is None else palette]; n = rng.randint(23, 27)
        prm[0:8] = [n, 230, 70, .012, .20, 1.65, .50, .03]
        prm[10:18] = [.40 + rng.uniform(-.05, .05), .10, .50 + rng.uniform(-.03, .03), .05, 122, .12, -1.0, -.15]; prm[20] = .8
        look = dict(base, L=nrm([-.62, -.42, .78]), Lc=[3.3, 3.0, 2.6], L2=nrm([.75, .5, .45]), L2c=[.55, .62, .85], sky=[.42, .47, .60], gnd=[.20, .16, .15], lsize=.5, ztab=-4.3, poolr=9,
                    gmix=.42, gvar=.22, gspec=.035, gspark=1.4, grough=.6, aper=44, aorad=.6, aostr=1.5, tintlo=[.97, .98, 1.06], tinthi=[1.03, 1.0, .96], softboxdir=nrm([-.3, -.75, .55]),
                    tabtex=.32, L3=nrm([-.40, -.75, .5]), aniso=.5)
        mats = {1: ([.62, .64, .68], .28, .6, 1, 0, 0, 1), 2: ([.78, .79, .82], .16, .7, 1, 0, 0, 1), 3: (srgb(P["plinth"]), .75, .03, 0, 0, 0, 2), 4: wood("#8a5a34", .5), 5: wood(P["grip"])}
        title = rng.choice(["Count the slices", "How many slices?", "Wait for the last slice"]); result = f"{n} slices"
    elif fmt == "soap_cubes":
        P = SOAP[seed % len(SOAP) if palette is None else palette]; k, m = 5, 6
        prm[0:3] = [k, m, 300]; prm[10:18] = [-.34 + rng.uniform(-.04, .04), .10, .62 + rng.uniform(-.03, .03), -.05, 150, 0, -1.0, -.35]
        look = dict(base, L=nrm([.58, .10, .80]), Lc=[2.55, 2.35, 2.1], L2=nrm([-.6, -.7, .45]), L2c=[.75, .85, 1.05], sky=[.40, .46, .55], gnd=[.16, .17, .16], lsize=.5, ztab=-2.5, tabrough=.5, poolr=6,
                    gmix=.8, gvar=.15, gspec=.03, grough=.5, gsss=[.55, .42, .34], aper=34, aorad=.35, aostr=1.3, tintlo=[.96, 1.0, 1.05], tinthi=[1.03, 1.0, .96], softboxdir=nrm([.35, -.55, .75]),
                    soap_l=P["l"], soap=1, tabtex=.25, L3=nrm([.3, -.6, .7]), aniso=.6)
        mats = {1: ([.8, .4, .3], .34, .045, 0, 2, 0, 4), 2: ([.72, .73, .76], .22, .7, 1), 3: (srgb("#d9a441"), .25, .6, 1), 4: wood(P["grip"], .42, (0, 0, 1, 0)), 5: (srgb(P["plinth"]), .55, .05, 0, 0, 0, 2),
                6: (srgb(P["plinth"], 1.5), .5, .04, 0, 0, 0, 2)}
        title = rng.choice(["Every last cube", "Wait for the last cube", "Shaving soap to nothing"]); result = f"{15 * k * m} cubes"
    else:
        P = ZEN[seed % len(ZEN) if palette is None else palette]; par = 0; rows = 8; waves = sum(3 if (j + par) & 1 else 2 for j in range(rows))
        prm[0:9] = [2.12, .135, .115, 1.50, 5.6, rows, par, .62, 260]; prm[10:20] = [.10 * rng.choice([-1, 1]), -.12, .92, .98, 124, 118, 4.3, -2.9, .65, 107]; prm[20:26] = [.60, .84, .965, .990, -2.4, 9.1]
        mid = [.6 * a + .4 * b for a, b in zip(srgb(P["c"][0]), srgb(P["c"][1]))]
        look = dict(base, L=nrm([-.80, .28, .56]), Lc=[3.6, 3.3, 2.8], L2=nrm([.6, -.5, .6]), L2c=[.30, .38, .55], sky=[.34, .42, .58], gnd=[.14, .14, .18], lsize=.35, ztab=-.6, tabc=mid, tabc2=srgb(P["c"][2]),
                    tabrough=.7, tabspec=.03, poolr=11, gmix=.55, gvar=.16, gspec=.04, gspark=2.2, grough=.55, aper=26, aorad=.35, aostr=1.3, expo=.95, sat=1.05, vig=.28, tintlo=[.96, .99, 1.05], tinthi=[1.04, 1.0, .95],
                    softboxdir=nrm([-.45, -.35, .82]), L3=nrm([-.5, -.2, .85]))
        mats = {1: (srgb(P["metal"]), .24, .6, 1), 2: (srgb(P["metal"], 1.1), .20, .6, 1), 3: wood(P["grip"], .36, (0, 0, 1, 1)), 4: (srgb(P["st"][0]), .30, .05, 0, 0, 0, 2), 5: (srgb(P["st"][1]), .34, .05, 0, 0, 0, 2)}
        title = rng.choice(["Wait for the full pattern", "Watch the waves fill in", "How many waves?"]); result = f"{waves} waves"
    if "bg" in P:
        look.update(tabc=srgb(P["bg"][0]), tabc2=srgb(P["bg"][1]), chip=srgb(P["bg"][2]))
    return dict(fmt=fmt, seed=seed, palette=P["name"], colours=[srgb(c) for c in P["c"]], prm=prm, look=look, mats={str(k): v for k, v in mats.items()}, title=title, result=result,
                mirror=bool(rng.getrandbits(1)))

# ------------------------------------------------ C engine ------------------------------------------------
_lib = None
def engine():
    global _lib
    if _lib is None:
        key = hashlib.sha1((CSRC + open("/proc/cpuinfo").read().split("flags", 1)[-1][:2000]).encode()).hexdigest()[:16]
        so = os.path.join(tempfile.gettempdir(), f"asmr_{key}.so")
        if not os.path.exists(so):
            src = so[:-3] + f"_{os.getpid()}.c"; tmp = so + f".{os.getpid()}"; open(src, "w").write(CSRC)
            subprocess.run(["gcc", "-O3", "-march=native", "-mprefer-vector-width=256", "-ffast-math", "-fno-math-errno", "-w", "-shared", "-fPIC", "-o", tmp, src, "-lm"], check=True)
            os.replace(tmp, so); os.remove(src)
        _lib = C.CDLL(so)
    return _lib
def fptr(a): return a.ctypes.data_as(C.c_void_p)
def start(cfg):
    lib = engine(); prm = np.array(cfg["prm"], np.float32); pal = np.zeros((16, 3), np.float32); pal[:len(cfg["colours"])] = cfg["colours"]
    lib.asmr_init(FMT[cfg["fmt"]], cfg["seed"], FPS, fptr(prm), fptr(pal))
    v = []
    for f in LOOK:
        n, _, k = f.partition(":"); x = cfg["look"].get(n, [0.0] * 3 if k else 0.0); v += list(x) if k else [x]
    assert len(v) == lib.asmr_look_size(); a = np.array(v, np.float32); lib.asmr_look(fptr(a), len(v))
    for i, m in cfg["mats"].items():
        m = list(m); p = list(m[7]) if len(m) > 7 else [0] * 4; m = m[:7] + [0] * (7 - len(m[:7])); a = np.array(list(m[0]) + m[1:7] + p, np.float32); lib.asmr_mat(int(i), fptr(a))
    return lib
def events(lib):
    p = C.c_void_p(); n = lib.asmr_events(C.byref(p)); dt = np.dtype([("t", "f4"), ("type", "i4"), ("x", "f4"), ("inten", "f4"), ("p1", "f4"), ("p2", "f4")])
    return np.frombuffer(C.string_at(p.value, n * dt.itemsize), dt).copy() if n else np.zeros(0, dt)

# ------------------------------------------------ text ------------------------------------------------
def overlay(v, lines):
    """Draw text with shorts.Video.text on a clear layer, add a soft shadow; returns premultiplied BGRA."""
    v.surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, PW, PH); v.ctx = cairo.Context(v.surf); v.ctx.scale(SCALE, SCALE)
    for s, y, size, rgb in lines: v.text(s, y, size, rgb)
    v.surf.flush(); o = np.ndarray((PH, PW, 4), np.uint8, v.surf.get_data()).copy(); a = o[:, :, 3]
    sh = cv2.addWeighted(cv2.GaussianBlur(a, (0, 0), 5), .55, cv2.GaussianBlur(a, (0, 0), 22), .85, 0).astype(np.float32) * (1 - a / 255.0)
    o[:, :, 3] = np.clip(a + sh * .62, 0, 255).astype(np.uint8); return o
def overlays(v, cfg):
    t = (cfg["title"], TITLE_Y, 50, (1, 1, 1)); a = overlay(v, [t])
    b = overlay(v, [t, (cfg["result"], INFO_Y, 44, (1, .87, .42)), ("follow for a new one every day", 338, 25, (.95, .95, .95))])
    if cfg["mirror"]: a, b = a[:, ::-1].copy(), b[:, ::-1].copy()
    return a, b
def overlay_at(ov, k):
    u = min(1.0, max(0.0, (k / FPS - (DUR - 3.0)) / .30))
    return ov[0] if u == 0 else ov[1] if u == 1 else cv2.addWeighted(ov[0], 1 - u, ov[1], u, 0)

# ------------------------------------------------ bake / render ------------------------------------------------
def bake(cfg, wd):
    lib = start(cfg); starts = set(max(0, c - WARM) for c in range(0, NF, CHUNK))
    for k in range(NF):
        if k in starts and lib.asmr_save(f"{wd}/state_{k}.bin".encode()): raise SystemExit("cannot write state")
        lib.asmr_step()
    e = events(lib); np.save(f"{wd}/events.npy", e); return e
def render_chunk(cfg, wd, c0):
    out = f"{wd}/chunk_{c0:05d}.mp4"
    if os.path.exists(out): return
    lib = start(cfg); lib.asmr_log(0); s0 = max(0, c0 - WARM)
    if lib.asmr_load(f"{wd}/state_{s0}.bin".encode()): raise SystemExit("cannot read state")
    v = Video(f"{wd}/tmp_{c0:05d}", cfg["seed"]); ov = overlays(v, cfg); buf = np.zeros((PH, PW, 3), np.uint8)
    for k in range(s0, min(NF, c0 + CHUNK)):
        lib.asmr_step()
        if k == 0:                       # settle the anti-aliasing on the opening frame so the grain does not visibly sharpen up
            for _ in range(WARM): lib.asmr_render(None, None, 0, 0)
        if k < c0: lib.asmr_render(None, None, 0, 0); continue
        lib.asmr_render(fptr(buf), fptr(overlay_at(ov, k)), 180, 560)
        v.ff.stdin.write((cv2.flip(buf, 1) if cfg["mirror"] else buf).tobytes())
    v.ff.stdin.close()
    if v.ff.wait(): raise SystemExit("encode failed")
    os.replace(v.tmp, out)
def stills(cfg, frames, out):
    lib = start(cfg); lib.asmr_log(0); v = Video("/tmp/asmr_still", 1); v.ff.stdin.close(); v.ff.wait(); ov = overlays(v, cfg); buf = np.zeros((PH, PW, 3), np.uint8); k = 0; names = []
    if os.path.exists(v.tmp): os.remove(v.tmp)
    for f in sorted(frames):
        while k < max(0, f - 10): lib.asmr_step(); k += 1
        lib.asmr_reset_history()
        while k <= f:
            lib.asmr_step(); lib.asmr_render(fptr(buf) if k == f else None, fptr(overlay_at(ov, k)) if k == f else None, 180, 560); k += 1
        n = out[:-4] + f"_{f:04d}.png"; cv2.imwrite(n, cv2.flip(buf, 1) if cfg["mirror"] else buf); names.append(n)
    return names

# ------------------------------------------------ sound ------------------------------------------------
def kweight(x):
    from scipy.signal import lfilter
    y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585], x); return lfilter([1, -2, 1], [1, -1.99004745483398, .99007225036621], y)
def lufs(a):
    k = np.stack([kweight(c) for c in a]); n, h = int(.4 * SR), int(.1 * SR); cs = np.concatenate([[0], np.cumsum((k ** 2).sum(0))]); i = np.arange(0, a.shape[1] - n, h); z = (cs[i + n] - cs[i]) / n + 1e-12
    l = -.691 + 10 * np.log10(z); z = z[l > -70]; g = -.691 + 10 * np.log10(z.mean()) - 10; return -.691 + 10 * np.log10(z[-.691 + 10 * np.log10(z) > g].mean())
def true_peak(a):
    from scipy.signal import resample_poly
    return 20 * math.log10(max(np.abs(resample_poly(c, 4, 1)).max() for c in a) + 1e-12)
def limiter(a, ceil):
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    from scipy.signal import resample_poly
    up = np.max([np.abs(resample_poly(c, 4, 1)).reshape(-1, 4).max(1) for c in a], axis=0); g = np.minimum(1, ceil / np.maximum(up, 1e-9)); w = int(.0045 * SR) | 1
    g = minimum_filter1d(g, 2 * w + 1); g = uniform_filter1d(g, w); g = uniform_filter1d(g, w); return a * g
LAYERS = {  # loudness of each layer against the main crunch (LU), and the friction bed that follows how fast grains are breaking
    "kinetic_sand": dict(low=-11, fine=-5, bed=-9, beds=[("CUT", 170, 520, .7), ("CUT", 520, 1600, 1), ("SLIDE", 150, 600, 1.4), ("LAND", 170, 700, .8)], halfw=3.0, room=.12),
    "soap_cubes": dict(low=-12, fine=-5, bed=-12, beds=[("SCRAPE", 300, 900, .8), ("SCRAPE", 900, 2400, 1), ("SLIDE", 150, 600, 1.6)], halfw=2.9, room=.16),
    "zen_garden": dict(low=-13, fine=-6, bed=-8, beds=[("RAKE", 170, 480, .6), ("RAKE", 480, 1800, 1)], halfw=4.6, room=.10),
}
def sound(cfg, e, wav):
    from scipy.signal import butter, sosfilt, sosfiltfilt, fftconvolve, lfilter
    lib = engine(); L = LAYERS[cfg["fmt"]]; ns = int(DUR * SR); bus = np.zeros((6, ns), np.float32); ptr = (C.c_void_p * 6)(*[b.ctypes.data for b in bus])
    off = .5 / FPS; hw = L["halfw"] * (-1 if cfg["mirror"] else 1); e = e[np.argsort(e["t"], kind="stable")].copy()
    if cfg["mirror"]: e["x"] *= -1
    lib.asmr_mix(e.ctypes.data_as(C.c_void_p), len(e), FMT[cfg["fmt"]], ptr, ns, cfg["seed"], C.c_float(off), C.c_float(abs(hw)))
    rng = np.random.default_rng(cfg["seed"]); low, main, fine = bus[0:2].astype(np.float64), bus[2:4].astype(np.float64), bus[4:6].astype(np.float64)
    # friction bed: band noise whose level is the measured rate of contact, so it starts, stops and leans exactly with the action
    cr = 1000; nc = int(DUR * cr) + 2
    bed = np.zeros_like(main)
    for kind, f0, f1, g in L["beds"]:
        q = e[e["type"] == EV[kind]]
        if not len(q): continue
        t = np.clip(((q["t"] - off) * cr).astype(int), 0, nc - 1); rate = np.bincount(t, weights=q["inten"], minlength=nc); px = np.bincount(t, weights=q["inten"] * np.clip(q["x"] / abs(hw), -1, 1), minlength=nc)
        a = math.exp(-1 / (cr * .007)); rs = lfilter([1 - a], [1, -a], rate); ps = lfilter([1 - a], [1, -a], px); env = np.sqrt(rs * cr / 100); pan = np.where(rs > 1e-6, ps / np.maximum(rs, 1e-6), 0)
        tt = np.arange(ns) / SR * cr; env = np.interp(tt, np.arange(nc), env); pan = np.interp(tt, np.arange(nc), pan); sos = butter(2, [f0, f1], "band", fs=SR, output="sos")
        for ch in (0, 1):
            nz = sosfilt(sos, rng.standard_normal(ns)); nz /= nz.std(); bed[ch] += nz * env * g * np.sqrt(1 + (pan if ch else -pan) * .75)
    ref = lufs(main); lvl = lambda x, d: x * 10 ** ((ref + d - lufs(x)) / 20); dry = main + lvl(low, L["low"]) + lvl(fine, L["fine"]) + lvl(bed, L["bed"])
    # small treated room: short, dark, different in each ear
    n_ir = int(.16 * SR); ti = np.arange(n_ir) / SR; lp = butter(2, 3200, "low", fs=SR, output="sos"); wet = np.zeros_like(dry)
    for ch in (0, 1):
        ir = rng.standard_normal(n_ir) * np.exp(-ti * 38); ir[:int(.004 * SR)] = 0; ir = sosfilt(lp, ir); ir /= np.sqrt((ir ** 2).sum()); wet[ch] = fftconvolve(.75 * dry[ch] + .25 * dry[1 - ch], ir)[:ns]
    mix = dry + L["room"] * wet
    # tone: remove rumble, add close-mic warmth, take the edge off 5-9 kHz, gently roll off hiss
    mix = sosfilt(butter(2, 38, "high", fs=SR, output="sos"), mix, axis=1); warm = sosfilt(butter(1, [90, 320], "band", fs=SR, output="sos"), mix, axis=1); edge = sosfiltfilt(butter(1, [4800, 9500], "band", fs=SR, output="sos"), mix, axis=1)
    mix = mix + .25 * warm - .30 * edge; mix = sosfilt(butter(2, 11500, "low", fs=SR, output="sos"), mix, axis=1)
    # slow, gentle levelling so quiet details stay audible next to thumps
    p = np.sqrt(lfilter([1 - math.exp(-1 / (.030 * SR))], [1, -math.exp(-1 / (.030 * SR))], (mix ** 2).mean(0)) + 1e-12); thr = np.percentile(p, 75); g = np.where(p > thr, (np.maximum(p, 1e-9) / thr) ** -.38, 1.0)
    a = math.exp(-1 / (.012 * SR)); g = lfilter([1 - a], [1, -a], g, zi=[a * 1.0])[0]; mix = mix * g
    tone = np.zeros_like(mix)   # room tone at about -62 dBFS
    for ch in (0, 1):
        r = sosfilt(butter(1, [45, 700], "band", fs=SR, output="sos"), rng.standard_normal(ns)); tone[ch] = r / r.std() * 10 ** (-60 / 20)
    # master to -16 LUFS. AAC can overshoot on sharp clicks, so the ceiling is lowered until the ENCODED sound peaks under -1.3 dB
    ceil_db = -2.2
    for _ in range(5):
        out = mix
        for _ in range(6): out = limiter(out * 10 ** ((-16.0 - lufs(out)) / 20), 10 ** (ceil_db / 20))
        out = out + tone; out[:, :48] *= np.linspace(0, 1, 48); out[:, -int(.35 * SR):] *= np.linspace(1, 0, int(.35 * SR)) ** 1.5; save_wav(wav, out, rng)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-c:a", "aac", "-b:a", "256k", wav + ".m4a"], check=True); lu, tp = loudness(wav + ".m4a"); os.remove(wav + ".m4a")
        if tp <= -1.3: break
        ceil_db -= tp + 1.6
    return dict(lufs=lu, true_peak=tp, ceiling=round(ceil_db, 2), events=len(e))

def save_wav(wav, out, rng):
    import wave
    with wave.open(wav, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); d = rng.uniform(-.5, .5, out.shape) + rng.uniform(-.5, .5, out.shape); w.writeframes((np.clip(out * 32767 + d * .5, -32767, 32767)).astype(np.int16).T.tobytes())
def loudness(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr.split("Summary:")[-1]
    return tuple(float(re.search(k + r":\s+(-?[\d.]+)", r).group(1)) for k in ("I", "Peak"))

def mux(wd, wav, out):
    lst = f"{wd}/list.txt"; open(lst, "w").write("".join(f"file '{os.path.abspath(wd)}/chunk_{c:05d}.mp4'\n" for c in range(0, NF, CHUNK)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", str(SR), "-ac", "2",
                    "-movflags", "+faststart", "-shortest", out], check=True)

def make(fmt, seed, out, palette=None, keep=False):
    t0 = time.time(); cfg = config(fmt, seed, palette); wd = out + ".work"; os.makedirs(wd, exist_ok=True); json.dump(cfg, open(f"{wd}/cfg.json", "w"))
    engine(); last = f"{wd}/events.npy"
    e = np.load(last) if os.path.exists(last) else bake(cfg, wd); print(f"baked: {len(e)} contact events in {time.time() - t0:.0f}s", flush=True)
    snd = sound(cfg, e, f"{wd}/audio.wav"); print("sound:", snd, flush=True)
    def job(c):
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--chunk", wd, str(c)])
        if r.returncode: raise SystemExit(f"chunk {c} failed")
        print(f"chunk {c // CHUNK + 1}/{math.ceil(NF / CHUNK)} done at {time.time() - t0:.0f}s", flush=True)
    with ThreadPoolExecutor(max(1, min(4, os.cpu_count() or 2))) as ex: list(ex.map(job, range(0, NF, CHUNK)))
    mux(wd, f"{wd}/audio.wav", out)
    if not keep: shutil.rmtree(wd)
    print(f"done: {DUR:.1f}s format={fmt} title={cfg['title']} result={cfg['result']} palette={cfg['palette']} took={time.time() - t0:.0f}s")

def check(path):
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path], capture_output=True, text=True).stdout); v = [s for s in p["streams"] if s["codec_type"] == "video"][0]; a = [s for s in p["streams"] if s["codec_type"] == "audio"][0]
    lu, tp = loudness(path); mb = os.path.getsize(path) / 1e6; dur = float(p["format"]["duration"])
    rep = dict(size=f"{v['width']}x{v['height']}", fps=v["r_frame_rate"], seconds=round(dur, 2), audio=f"{a['sample_rate']} Hz {a['channels']} ch", MB=round(mb, 1), lufs=lu, true_peak=tp)
    rep["ok"] = rep["size"] == "1080x1920" and rep["fps"] == "60/1" and 61 <= dur <= 75 and a["sample_rate"] == "48000" and a["channels"] == 2 and mb < 100 and abs(rep["lufs"] + 16) <= 1 and rep["true_peak"] <= -1
    for t in (0, .5, 20, 40, 60, 62.5): subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", path, "-frames:v", "1", f"{path[:-4]}_check_{t}.png"])
    print(json.dumps(rep)); return rep

# ------------------------------------------------ C source ------------------------------------------------
CSRC = r'''
// ASMR macro renderer: visibility buffer of millions of sphere grains + smooth triangles, soft area shadows,
// ambient occlusion, light through soap/honey, temporal anti-aliasing, depth of field, filmic grade.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <immintrin.h>
#define W 1080
#define H 1920
#define BW (W+24)
#define HW (W/2)
#define HH (H/2)
#define INF 1e9f
#define PI 3.14159265f
typedef struct{float x,y,z;}V3;
typedef uint32_t u32;
static inline V3 v3(float x,float y,float z){V3 r={x,y,z};return r;}
static inline V3 add(V3 a,V3 b){return v3(a.x+b.x,a.y+b.y,a.z+b.z);}
static inline V3 sub(V3 a,V3 b){return v3(a.x-b.x,a.y-b.y,a.z-b.z);}
static inline V3 mul(V3 a,float s){return v3(a.x*s,a.y*s,a.z*s);}
static inline V3 mad(V3 a,V3 b,float s){return v3(a.x+b.x*s,a.y+b.y*s,a.z+b.z*s);}
static inline float dot(V3 a,V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V3 cross(V3 a,V3 b){return v3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
static inline float len(V3 a){return sqrtf(dot(a,a));}
static inline V3 norm(V3 a){float l=len(a);return l>1e-12f?mul(a,1/l):v3(0,0,1);}
static inline float clampf(float x,float a,float b){return x<a?a:x>b?b:x;}
static inline float mixf(float a,float b,float t){return a+(b-a)*t;}
static inline float sstep(float a,float b,float x){float t=clampf((x-a)/(b-a),0,1);return t*t*(3-2*t);}
static inline float fmaxz(float x){return x>0?x:0;}
static inline u32 hash1(u32 x){x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;x^=x>>16;return x;}
static inline u32 hash3(int x,int y,int z){return hash1((u32)x*73856093u^hash1((u32)y*19349663u^hash1((u32)z*83492791u)));}
static inline float h01(u32 h){return (h>>8)*(1.f/16777216.f);}
typedef struct{uint64_t s;}Rng;
static inline u32 rnd(Rng*r){r->s=r->s*6364136223846793005ULL+1442695040888963407ULL;uint64_t x=r->s;u32 v=(u32)(((x>>18)^x)>>27);int k=x>>59;return (v>>k)|(v<<((-k)&31));}
static inline float rf(Rng*r){return (rnd(r)>>8)*(1.f/16777216.f);}
static inline float rr(Rng*r,float a,float b){return a+(b-a)*rf(r);}
static inline float rgauss(Rng*r){float u=rf(r)+1e-7f,v=rf(r);return sqrtf(-2*logf(u))*cosf(2*PI*v);}
// value noise ---------------------------------------------------------------
static float vnoise(float x,float y,float z){
  int xi=(int)floorf(x),yi=(int)floorf(y),zi=(int)floorf(z);float a=x-xi,b=y-yi,c=z-zi;a=a*a*(3-2*a);b=b*b*(3-2*b);c=c*c*(3-2*c);
  float r=0;for(int k=0;k<2;k++)for(int j=0;j<2;j++)for(int i=0;i<2;i++)r+=(i?a:1-a)*(j?b:1-b)*(k?c:1-c)*h01(hash3(xi+i,yi+j,zi+k));return r*2-1;}
static float fbm(float x,float y,float z,int o){float s=0,a=.5f;for(int i=0;i<o;i++){s+=a*vnoise(x,y,z);x=x*2.03f+11.3f;y=y*2.03f+5.7f;z=z*2.03f+8.1f;a*=.5f;}return s;}

// camera & buffers -----------------------------------------------------------
typedef struct{V3 C,R,U,F;float f,cx,cy;int ortho;}Cam;
static Cam cam,pcam,lcam;
static float *zb;static u32*ib;static float*sm;
#define SMN 2048
#define SMW (SMN+24)
static float *cr,*cg,*cb,*hr,*hg,*hb,*tr_,*tg_,*tb_,*mvx,*mvy;static float*ao,*ao2,*zh;
static float *mvz,*zprev;static float *er,*eg,*ebb;static uint8_t*sssm;      // soap irradiance + mask
static int have_hist=0;
// grains
#define MAXG 5200000
static float *gx,*gy,*gz,*gox,*goy,*goz;static u32*gn,*gc;static int ng;
typedef struct{int a,n;float r;int dyn,shadow;}Batch;
static Batch bat[4096];static int nbat;
// triangles
typedef struct{V3 p[3],q[3],n[3],t[3];int obj;}Tri;
#define MAXT 400000
static Tri*tri;static int nt;
typedef struct{V3 e1,e2,qe1,qe2,m1,m2;}TriX;static TriX*trx;
typedef struct{float r,g,b,rough,spec,metal,sss,clear;int tex;float p0,p1,p2,p3;}Mat;
static Mat mat[1024];
#define ID_TRI 0x40000000u
#define ID_TAB 0x80000000u
#define ID_BG  0xC0000000u
// scene look
typedef struct{
  V3 L,Lc,L2,L2c,sky,gnd;float shadow_c[3],shadow_ext,lsize;
  float ztab;V3 tabc,tabc2,bg;float tabrough,tabspec;V3 pool;float poolr;
  float gmix,gvar,gspec,gspark,grough;V3 gsss;
  float focus,aper,aorad,aostr,expo,sat,contrast,vig;V3 tintlo,tinthi;
  V3 softboxdir;float fog;
  float soap_l[3];float soap;float bloom;float tabtex;V3 L3;float aniso;V3 chip;
}Look;
static Look K;static V3 steelT={1,0,0};static float belt=0,pbelt=0;   // how far the table surface has moved towards the camera

static void*al(size_t n){void*p=NULL;if(posix_memalign(&p,64,n+256)){fprintf(stderr,"oom\n");exit(1);}memset(p,0,n+256);return p;}
static void render_alloc(void){
  if(zb)return;size_t n=(size_t)BW*(H+4)*4;
  zb=al(n);ib=al(n);cr=al(n);cg=al(n);cb=al(n);hr=al(n);hg=al(n);hb=al(n);tr_=al(n);tg_=al(n);tb_=al(n);mvx=al(n);mvy=al(n);mvz=al(n);zprev=al(n);
  er=al(n);eg=al(n);ebb=al(n);sssm=al(n/4);
  sm=al((size_t)SMW*(SMN+4)*4);size_t h=(size_t)(HW+24)*(HH+4)*4;ao=al(h);ao2=al(h);zh=al(h);
  gx=al(MAXG*4ul);gy=al(MAXG*4ul);gz=al(MAXG*4ul);gox=al(MAXG*4ul);goy=al(MAXG*4ul);goz=al(MAXG*4ul);gn=al(MAXG*4ul);gc=al(MAXG*4ul);
  tri=al(sizeof(Tri)*(size_t)MAXT);trx=al(sizeof(TriX)*(size_t)MAXT);
}
static inline u32 packn(V3 n,u32 rnd8){int a=(int)lrintf(n.x*127),b=(int)lrintf(n.y*127),c=(int)lrintf(n.z*127);return (a&255)|((b&255)<<8)|((c&255)<<16)|((rnd8&255u)<<24);}
static inline u32 packc(float r,float g,float b,int flag){ // sqrt-coded linear colour
  int R=(int)(sqrtf(clampf(r,0,1))*255+.5f),G=(int)(sqrtf(clampf(g,0,1))*255+.5f),B=(int)(sqrtf(clampf(b,0,1))*255+.5f);return R|(G<<8)|(B<<16)|((u32)flag<<24);}
static Cam lookat(V3 C,V3 T,float f,float cx,float cy){Cam c;c.C=C;c.F=norm(sub(T,C));c.R=norm(cross(c.F,v3(0,0,1)));c.U=cross(c.R,c.F);c.f=f;c.cx=cx;c.cy=cy;c.ortho=0;return c;}

static void splat(const Batch*b,const Cam*c,float*restrict Z,u32*restrict I,int bw,int w,int h){
  enum{BL=256};float sx[BL],sy[BL],zv[BL],rp[BL];const __m256 idx=_mm256_setr_ps(0,1,2,3,4,5,6,7);
  float rw=b->r;V3 C=c->C,R=c->R,U=c->U,F=c->F;float f=c->f,cx=c->cx-.5f,cy=c->cy-.5f;int ortho=c->ortho;
  const float*X=gx+b->a,*Y=gy+b->a,*Zp=gz+b->a;
  for(int s=0;s<b->n;s+=BL){int m=b->n-s<BL?b->n-s:BL;
    if(ortho){for(int i=0;i<m;i++){float x=X[s+i]-C.x,y=Y[s+i]-C.y,z=Zp[s+i]-C.z;sx[i]=cx+f*(x*R.x+y*R.y+z*R.z);sy[i]=cy-f*(x*U.x+y*U.y+z*U.z);zv[i]=x*F.x+y*F.y+z*F.z;rp[i]=f*rw;}}
    else for(int i=0;i<m;i++){float x=X[s+i]-C.x,y=Y[s+i]-C.y,z=Zp[s+i]-C.z;float d=x*F.x+y*F.y+z*F.z,q=f/d;sx[i]=cx+q*(x*R.x+y*R.y+z*R.z);sy[i]=cy-q*(x*U.x+y*U.y+z*U.z);zv[i]=d;rp[i]=q*rw;}
    for(int i=0;i<m;i++){float r=rp[i];if(!(sx[i]>-r&&sx[i]<w+r&&sy[i]>-r&&sy[i]<h+r)||zv[i]<1)continue;
      int x0=(int)ceilf(sx[i]-r),x1=(int)floorf(sx[i]+r),y0=(int)ceilf(sy[i]-r),y1=(int)floorf(sy[i]+r);
      if(x0<0)x0=0;if(y0<0)y0=0;if(x1>w-1)x1=w-1;if(y1>h-1)y1=h-1;
      __m256 k=_mm256_set1_ps(rw/r),zc=_mm256_set1_ps(zv[i]);__m256i id=_mm256_set1_epi32(b->a+s+i);
      for(int y=y0;y<=y1;y++){float dy=y-sy[i],rem=r*r-dy*dy;if(rem<=0)continue;__m256 vr=_mm256_set1_ps(rem);
        for(int x=x0;x<=x1;x+=8){__m256 dx=_mm256_add_ps(_mm256_set1_ps(x-sx[i]),idx);__m256 d2=_mm256_fnmadd_ps(dx,dx,vr);
          __m256 hh=_mm256_mul_ps(_mm256_sqrt_ps(_mm256_max_ps(d2,_mm256_setzero_ps())),k);__m256 z=_mm256_sub_ps(zc,hh);
          float*zp=Z+(size_t)y*bw+x;__m256 cur=_mm256_loadu_ps(zp);__m256 mk=_mm256_and_ps(_mm256_cmp_ps(d2,_mm256_setzero_ps(),_CMP_GT_OQ),_mm256_cmp_ps(z,cur,_CMP_LT_OQ));
          if(_mm256_testz_ps(mk,mk))continue;
          _mm256_storeu_ps(zp,_mm256_blendv_ps(cur,z,mk));
          if(I){__m256i*ip=(__m256i*)(I+(size_t)y*bw+x);_mm256_storeu_si256(ip,_mm256_blendv_epi8(_mm256_loadu_si256(ip),id,_mm256_castps_si256(mk)));}
        }}}}
}
static void rast(const Cam*c,float*restrict Z,u32*restrict I,int bw,int w,int h){
  for(int t=0;t<nt;t++){const Tri*T=&tri[t];if(c->ortho&&mat[T->obj].p3>0)continue;float sx[3],sy[3],iz[3];int ok=1;
    for(int k=0;k<3;k++){V3 d=sub(T->p[k],c->C);float x=dot(d,c->R),y=dot(d,c->U),z=dot(d,c->F);
      if(c->ortho){sx[k]=c->cx-.5f+c->f*x;sy[k]=c->cy-.5f-c->f*y;iz[k]=z;}else{if(z<1){ok=0;break;}sx[k]=c->cx-.5f+c->f*x/z;sy[k]=c->cy-.5f-c->f*y/z;iz[k]=1/z;}}
    if(!ok)continue;
    float A=(sx[1]-sx[0])*(sy[2]-sy[0])-(sx[2]-sx[0])*(sy[1]-sy[0]);if(fabsf(A)<1e-6f)continue;
    float mnx=fminf(sx[0],fminf(sx[1],sx[2])),mxx=fmaxf(sx[0],fmaxf(sx[1],sx[2])),mny=fminf(sy[0],fminf(sy[1],sy[2])),mxy=fmaxf(sy[0],fmaxf(sy[1],sy[2]));
    if(mxx<0||mnx>w-1||mxy<0||mny>h-1)continue;
    int y0=(int)ceilf(fmaxf(mny,0)),y1=(int)floorf(fminf(mxy,h-1));float ia=1/A;
    float dzx=((iz[1]-iz[0])*(sy[2]-sy[0])-(iz[2]-iz[0])*(sy[1]-sy[0]))*ia,dzy=((iz[2]-iz[0])*(sx[1]-sx[0])-(iz[1]-iz[0])*(sx[2]-sx[0]))*ia;
    for(int y=y0;y<=y1;y++){float xl=-INF,xr=INF;int bad=0;
      for(int e=0;e<3;e++){int f=(e+1)%3;float ax=sx[e],ay=sy[e],bx=sx[f],by=sy[f];float ex=bx-ax,ey=by-ay;if(A<0){ex=-ex;ey=-ey;}
        // inside: ex*(y-ay)-ey*(x-ax)>=0
        float k=ex*(y-ay);if(fabsf(ey)<1e-9f){if(k<0)bad=1;continue;}float xi=ax+k/ey;if(ey>0){if(xi<xr)xr=xi;}else if(xi>xl)xl=xi;}
      if(bad)continue;int x0=(int)ceilf(fmaxf(xl,0)),x1=(int)floorf(fminf(xr,w-1));if(x1<x0)continue;
      float*zp=Z+(size_t)y*bw;u32*ip=I?I+(size_t)y*bw:NULL;float b0=iz[0]+(y-sy[0])*dzy-sx[0]*dzx;u32 id=ID_TRI|t;
      if(c->ortho){for(int x=x0;x<=x1;x++){float z=b0+x*dzx;zp[x]=z<zp[x]?z:zp[x];}}
      else {
#pragma GCC ivdep
        for(int x=x0;x<=x1;x++){float z=1/(b0+x*dzx);int m=z<zp[x];zp[x]=m?z:zp[x];ip[x]=m?id:ip[x];}}
    }}
}
static void prep_tris(void){for(int t=0;t<nt;t++){Tri*T=&tri[t];TriX*X=&trx[t];X->e1=sub(T->p[1],T->p[0]);X->e2=sub(T->p[2],T->p[0]);X->qe1=sub(T->q[1],T->q[0]);X->qe2=sub(T->q[2],T->q[0]);
  float a=dot(X->e1,X->e1),b=dot(X->e1,X->e2),c=dot(X->e2,X->e2),d=a*c-b*b;d=fabsf(d)<1e-20f?0:1/d;X->m1=mul(sub(mul(X->e1,c),mul(X->e2,b)),d);X->m2=mul(sub(mul(X->e2,a),mul(X->e1,b)),d);}}

// studio environment seen in glossy surfaces ---------------------------------
static inline V3 env(V3 d,float rough){
  float up=d.z*.5f+.5f;float s=.12f+rough*.5f;V3 c=add(mul(K.gnd,1-up),mul(K.sky,up));
  float a=dot(d,K.softboxdir);float box=sstep(.93f-s*.9f,.96f+.02f*(1-rough)*0+s*.05f,a);
  V3 o=mul(K.Lc,box*(.9f-.55f*rough));
  float strip=sstep(.30f+s,.0f,fabsf(d.x*.8f+d.y*.3f+.45f))*sstep(-.1f,.5f,d.z);
  return add(add(c,o),mul(K.L2c,strip*.35f*(1-rough*.6f)));}
static void tex_mat(const Mat*m,V3 t,V3*al_,V3*n,float*rough,float*spec);   // defined per material below

static const float VOG[8][2]={{0.17678f,0},{-0.2257f,0.2070f},{0.0346f,-0.3938f},{0.2843f,0.3711f},{-0.5223f,-0.0923f},{0.4942f,-0.3139f},{-0.1684f,0.6155f},{-0.3156f,-0.6078f}};
static int frame_no=0;
static void build_shadow(void){
  size_t n=(size_t)SMW*SMN;for(size_t i=0;i<n;i++)sm[i]=INF;
  for(int i=0;i<nbat;i++)if(bat[i].shadow){Batch b=bat[i];b.r*=1.15f;splat(&b,&lcam,sm,NULL,SMW,SMN,SMN);}
  rast(&lcam,sm,NULL,SMW,SMN,SMN);
  for(int i=0;i<SMN;i++)for(int j=0;j<2;j++){sm[j*SMW+i]=INF;sm[(size_t)(SMN-1-j)*SMW+i]=INF;sm[(size_t)i*SMW+j]=INF;sm[(size_t)i*SMW+SMN-1-j]=INF;}   // outside the map counts as lit
}
static void half_ao(void){
  int hw=HW+24;for(int y=0;y<HH;y++)for(int x=0;x<HW;x++)zh[y*hw+x]=zb[(size_t)(y*2)*BW+x*2];
  float f=cam.f*.5f,cx=cam.cx*.5f,cy=cam.cy*.5f,R=K.aorad,iR2=1/(R*R),inf=1/f;
  static const float dirs[8][2]={{1,0},{-.7071f,.7071f},{0,-1},{.7071f,.7071f},{-1,0},{.7071f,-.7071f},{0,1},{-.7071f,-.7071f}};
  for(int y=0;y<HH;y++){float acc[HW];memset(acc,0,sizeof acc);float X[HW],Y[HW],Z[HW],nx[HW],ny[HW],nz[HW],ca[HW],sa[HW],ra[HW];
    const float*z0=zh+y*hw;int yu=y>=2?y-2:0,yd=y<HH-2?y+2:HH-1;const float*zu=zh+yu*hw,*zd=zh+yd*hw;
    for(int x=0;x<HW;x++){Z[x]=z0[x];X[x]=(x-cx)*Z[x]*inf;Y[x]=(y-cy)*Z[x]*inf;}
    for(int x=0;x<HW;x++){int xl=x>=2?x-2:0,xr=x<HW-2?x+2:HW-1;
      float dl=Z[x]-z0[xl],dr=z0[xr]-Z[x],du=Z[x]-zu[x],dd=zd[x]-Z[x];
      float ax=fabsf(dl)<fabsf(dr)?dl:dr,ay=fabsf(du)<fabsf(dd)?du:dd;float w=2*Z[x]*inf;
      float n0=-ax/w,n1=-ay/w,n2=1;float l=1/sqrtf(n0*n0+n1*n1+n2*n2);nx[x]=-n0*l;ny[x]=-n1*l;nz[x]=-n2*l; // toward camera (-z)
      u32 h=((x&3)*4+(y&3))*2654435761u+frame_no*1640531527u;h^=h>>15;float a=(h&255)*(6.2831853f/256);ca[x]=cosf(a);sa[x]=sinf(a);ra[x]=((h>>8)&255)*(1/256.f);}
    for(int k=0;k<8;k++){float dx=dirs[k][0],dy=dirs[k][1];
#pragma GCC ivdep
      for(int x=0;x<HW;x++){float t=(k+ra[x])*.125f;float rad=R*(.06f+.94f*t*t)*f/Z[x];float ox=(dx*ca[x]-dy*sa[x])*rad,oy=(dx*sa[x]+dy*ca[x])*rad;
        int sx=(int)(x+ox+.5f),sy=(int)(y+oy+.5f);sx=sx<0?0:sx>HW-1?HW-1:sx;sy=sy<0?0:sy>HH-1?HH-1:sy;
        float z=zh[sy*hw+sx];float vx=(sx-cx)*z*inf-X[x],vy=(sy-cy)*z*inf-Y[x],vz=z-Z[x];float d2=vx*vx+vy*vy+vz*vz+1e-6f;
        float vn=(vx*nx[x]+vy*ny[x]+vz*nz[x])/sqrtf(d2)-.12f;float fo=1-d2*iR2;fo=fo>0?fo:0;vn=vn>0?vn:0;acc[x]+=vn*fo;}
    }
    for(int x=0;x<HW;x++){float a=1-acc[x]*(K.aostr*.25f);ao[y*hw+x]=a<0.05f?0.05f:a;}
  }
  // 4x4 box blur, depth aware
  for(int pass=0;pass<2;pass++){float*src=pass?ao2:ao,*dst=pass?ao:ao2;int st=pass?hw:1;
    for(int y=0;y<HH;y++){if(pass&&(y<2||y>HH-3)){memcpy(dst+y*hw,src+y*hw,HW*4);continue;}
#pragma GCC ivdep
      for(int x=2;x<HW-2;x++){int i=y*hw+x;float z=zh[i],s=src[i],w=1,tol=8/(.35f*K.aorad+.02f)*.25f;
        float a1=1-fabsf(zh[i-st]-z)*tol,a2=1-fabsf(zh[i+st]-z)*tol,a3=1-fabsf(zh[i-2*st]-z)*tol,a4=1-fabsf(zh[i+2*st]-z)*tol;
        a1=a1>0?a1:0;a2=a2>0?a2:0;a3=a3>0?a3*.6f:0;a4=a4>0?a4*.6f:0;s+=src[i-st]*a1+src[i+st]*a2+src[i-2*st]*a3+src[i+2*st]*a4;w+=a1+a2+a3+a4;dst[i]=s/w;}
      if(!pass){dst[y*hw]=src[y*hw];dst[y*hw+1]=src[y*hw+1];dst[y*hw+HW-1]=src[y*hw+HW-1];dst[y*hw+HW-2]=src[y*hw+HW-2];}}
  }
}
static void shade(void){
  float inf=1/cam.f;int hw=HW+24;V3 L=K.L,L2=K.L2;V3 Lx=lcam.R,Ly=lcam.U,Lz=lcam.F;float ls=lcam.f;
  memset(sssm,0,(size_t)BW*H);
  V3 PC=pcam.C;
  #pragma omp parallel for schedule(dynamic,16)
  for(int y=0;y<H;y++){
    float A[34][BW] __attribute__((aligned(64)));
    float *px=A[0],*py=A[1],*pz=A[2],*nx=A[3],*ny=A[4],*nz=A[5],*ar=A[6],*ag=A[7],*ab=A[8],*ro=A[9],*sp=A[10],*me=A[11],*ss=A[12],*qx=A[13],*qy=A[14],*qz=A[15],*sh=A[16],*th=A[17],*vx=A[18],*vy=A[19],*vz=A[20],*aa=A[21],*spk=A[22],*mxn=A[23],*myn=A[24],*mzn=A[25],*ca=A[26],*sa=A[27],*lx=A[28],*ly=A[29],*lz=A[30],*br=A[31],*cl=A[32];
    const float*z=zb+(size_t)y*BW;const u32*id=ib+(size_t)y*BW;
    float yv=-(y+.5f-cam.cy)*inf;
    for(int x=0;x<W;x++){float xv=(x+.5f-cam.cx)*inf;float dx=cam.F.x+cam.R.x*xv+cam.U.x*yv,dy=cam.F.y+cam.R.y*xv+cam.U.y*yv,dz=cam.F.z+cam.R.z*xv+cam.U.z*yv;
      px[x]=cam.C.x+dx*z[x];py[x]=cam.C.y+dy*z[x];pz[x]=cam.C.z+dz*z[x];float il=-1/sqrtf(dx*dx+dy*dy+dz*dz);vx[x]=dx*il;vy[x]=dy*il;vz[x]=dz*il;}
    memcpy(qx,px,W*4);memcpy(qy,py,W*4);memcpy(qz,pz,W*4);
    for(int x=0;x<W;x++){u32 i=id[x];spk[x]=0;cl[x]=0;
      if(i<ID_TRI){u32 n=gn[i],c=gc[i];float mx=(int8_t)n*(1/127.f),my=(int8_t)(n>>8)*(1/127.f),mz=(int8_t)(n>>16)*(1/127.f);u32 rn=n>>24;
        float ox=px[x]-gx[i],oy=py[x]-gy[i],oz=pz[x]-gz[i];float l=1/sqrtf(ox*ox+oy*oy+oz*oz+1e-12f);
        // slightly faceted grain: tilt the sphere normal by a per-grain random direction
        u32 h=hash1(i);float f0=((h&255)-127.5f)*(.45f/127),f1=(((h>>8)&255)-127.5f)*(.45f/127),f2=(((h>>16)&255)-127.5f)*(.45f/127);
        float g=K.gmix,ig=1-g;float a=mx*ig+(ox*l+f0)*g,b=my*ig+(oy*l+f1)*g,d=mz*ig+(oz*l+f2)*g;float m=1/sqrtf(a*a+b*b+d*d+1e-9f);
        nx[x]=a*m;ny[x]=b*m;nz[x]=d*m;mxn[x]=mx;myn[x]=my;mzn[x]=mz;
        float R=(c&255)*(1/255.f),G=((c>>8)&255)*(1/255.f),B=((c>>16)&255)*(1/255.f);float v=1+((rn&255)-127.5f)*(K.gvar/127.5f);
        ar[x]=R*R*v;ag[x]=G*G*v;ab[x]=B*B*v;ro[x]=K.grough;sp[x]=K.gspec;me[x]=0;ss[x]=1;
        if((h>>24)<10){V3 fn=norm(v3(mx*.8f+f0*3.2f,my*.8f+f1*3.2f,mz*.8f+f2*3.2f));V3 hv=norm(v3(L.x+vx[x],L.y+vy[x],L.z+vz[x]));float q=dot(fn,hv);spk[x]=sstep(.955f,.995f,q);}
        if((c>>24)&1){qx[x]+=gox[i]-gx[i];qy[x]+=goy[i]-gy[i];qz[x]+=goz[i]-gz[i];}
      }else if(i<ID_TAB){u32 t=i&0x3fffffff;const Tri*T=&tri[t];const TriX*X=&trx[t];const Mat*M=&mat[T->obj];
        V3 P=v3(px[x],py[x],pz[x]);V3 d=sub(P,T->p[0]);float b1=clampf(dot(d,X->m1),0,1),b2=clampf(dot(d,X->m2),0,1),b0=1-b1-b2;
        V3 n=norm(add(add(mul(T->n[0],b0),mul(T->n[1],b1)),mul(T->n[2],b2)));V3 uv=add(add(mul(T->t[0],b0),mul(T->t[1],b1)),mul(T->t[2],b2));
        V3 al_=v3(M->r,M->g,M->b);float rg=M->rough,spc=M->spec;V3 n0=n;if(M->tex)tex_mat(M,uv,&al_,&n,&rg,&spc);
        if(dot(n0,v3(vx[x],vy[x],vz[x]))<0&&0){n=mul(n,-1);}
        V3 q=add(T->q[0],add(mul(X->qe1,b1),mul(X->qe2,b2)));qx[x]=q.x;qy[x]=q.y;qz[x]=q.z;
        nx[x]=n.x;ny[x]=n.y;nz[x]=n.z;mxn[x]=n0.x;myn[x]=n0.y;mzn[x]=n0.z;ar[x]=al_.x;ag[x]=al_.y;ab[x]=al_.z;ro[x]=rg;sp[x]=spc;me[x]=M->metal;ss[x]=M->sss;cl[x]=M->clear;
        if(M->sss>1.5f)sssm[(size_t)y*BW+x]=255;
      }else{ // table
        nx[x]=ny[x]=mxn[x]=myn[x]=0;nz[x]=mzn[x]=1;float dx=px[x]-K.pool.x,dy=py[x]-K.pool.y;float r=sqrtf(dx*dx+dy*dy)/K.poolr;float t=1/(1+r*r);
        ar[x]=mixf(K.tabc2.x,K.tabc.x,t);ag[x]=mixf(K.tabc2.y,K.tabc.y,t);ab[x]=mixf(K.tabc2.z,K.tabc.z,t);ro[x]=K.tabrough;sp[x]=K.tabspec;me[x]=0;ss[x]=0;qy[x]+=belt-pbelt;
        if(K.tabtex>0&&r<3){float X=px[x],Y=py[x]+belt;float a=X*2.1f,b=Y*2.1f;int ia=(int)floorf(a),ib_=(int)floorf(b);u32 h=hash3(ia,ib_,17);float cxx=.22f+.56f*h01(h),cyy=.22f+.56f*h01(hash1(h+1)),R0=.04f+.17f*h01(hash1(h+2))*h01(hash1(h+3));float ex=a-ia-cxx,ey=b-ib_-cyy;float an=atan2f(ey,ex);float dd=sqrtf(ex*ex+ey*ey)*(1+.22f*cosf(3*an+h%7)+.12f*cosf(5*an+h%11));
          float m=(h>>5&7)<4?0:1-sstep(R0-.02f,R0+.02f,dd);float g=.5f*vnoise(X*9,Y*9,1)+.5f*vnoise(X*31,Y*31,4);float k=1+K.tabtex*.35f*g;ar[x]*=k;ag[x]*=k;ab[x]*=k;m*=K.tabtex*(.35f+.65f*h01(hash1(h+4)));ar[x]=mixf(ar[x],K.chip.x*(.25f+t),m);ag[x]=mixf(ag[x],K.chip.y*(.25f+t),m);ab[x]=mixf(ab[x],K.chip.z*(.25f+t),m);nx[x]+=g*.02f*K.tabtex;ro[x]-=.12f*m;}}
    }
    // shadow + thickness --------------------------------------------------
    for(int x=0;x<W;x++){float ofs=.012f;float X=px[x]+mxn[x]*ofs-lcam.C.x,Y=py[x]+myn[x]*ofs-lcam.C.y,Z=pz[x]+mzn[x]*ofs-lcam.C.z;
      lx[x]=lcam.cx+ls*(X*Lx.x+Y*Lx.y+Z*Lx.z);ly[x]=lcam.cy-ls*(X*Ly.x+Y*Ly.y+Z*Ly.z);lz[x]=X*Lz.x+Y*Lz.y+Z*Lz.z;
      // interleaved gradient noise, animated
      float a=.06711056f*(x+5.588238f*(frame_no&63))+.00583715f*(y+5.588238f*(frame_no&63));a-=floorf(a);a*=52.9829189f;a-=floorf(a);a*=6.2831853f;br[x]=a;}
    for(int x=0;x<W;x++){ca[x]=cosf(br[x]);sa[x]=sinf(br[x]);sh[x]=0;th[x]=0;br[x]=0;aa[x]=1e-4f;}
    float search=K.lsize*ls;
    for(int k=0;k<8;k+=2){float ox=VOG[k][0]*1.5f*search,oy=VOG[k][1]*1.5f*search;
#pragma GCC ivdep
      for(int x=0;x<W;x++){int sx=(int)(lx[x]+ox*ca[x]-oy*sa[x]),sy=(int)(ly[x]+ox*sa[x]+oy*ca[x]);sx=sx<0?0:sx>SMN-1?SMN-1:sx;sy=sy<0?0:sy>SMN-1?SMN-1:sy;
        float d=lz[x]-sm[sy*SMW+sx]-.03f;float m=d>0?1.f:0.f;br[x]+=m*d;aa[x]+=m;}}
    float pen=K.lsize*ls*.16f;
    for(int x=0;x<W;x++){float d=br[x]/aa[x];br[x]=1.1f+clampf(d*pen,0,search*1.3f);}
    for(int k=0;k<8;k++){float ox=VOG[k][0]*1.25f,oy=VOG[k][1]*1.25f;
#pragma GCC ivdep
      for(int x=0;x<W;x++){float r=br[x];int sx=(int)(lx[x]+(ox*ca[x]-oy*sa[x])*r),sy=(int)(ly[x]+(ox*sa[x]+oy*ca[x])*r);sx=sx<0?0:sx>SMN-1?SMN-1:sx;sy=sy<0?0:sy>SMN-1?SMN-1:sy;
        float d=lz[x]-sm[sy*SMW+sx];sh[x]+=d<.022f?1.f:0.f;th[x]+=d>0?(d<9?d:9):0;}}
    for(int x=0;x<W;x++){sh[x]*=.125f;th[x]*=.125f;}
    {int hy=y>>1;const float*a0=ao+hy*hw,*a1=ao+(hy<HH-1?hy+1:hy)*hw;float fy=(y&1)*.5f;for(int x=0;x<W;x++){int hx=x>>1,h1=hx<HW-1?hx+1:hx;float fx=(x&1)*.5f;aa[x]=(a0[hx]*(1-fx)+a0[h1]*fx)*(1-fy)+(a1[hx]*(1-fx)+a1[h1]*fx)*fy;}}
    // lighting ------------------------------------------------------------
    float*oR=cr+(size_t)y*BW,*oG=cg+(size_t)y*BW,*oB=cb+(size_t)y*BW,*eR=er+(size_t)y*BW,*eG=eg+(size_t)y*BW,*eB=ebb+(size_t)y*BW;
#pragma GCC ivdep
    for(int x=0;x<W;x++){
      float NL=nx[x]*L.x+ny[x]*L.y+nz[x]*L.z,NL2=nx[x]*L2.x+ny[x]*L2.y+nz[x]*L2.z;float wr=ss[x]>1.5f?.45f:ss[x]*.12f;
      float d=(NL+wr)/(1+wr);d=d>0?d:0;float s=sh[x];float a=aa[x];
      float d2=(NL2+.15f)/1.15f;d2=d2>0?d2*a*a:0;float up=nz[x]*.5f+.5f;
      float amr=(K.gnd.x+(K.sky.x-K.gnd.x)*up)*a,amg=(K.gnd.y+(K.sky.y-K.gnd.y)*up)*a,amb=(K.gnd.z+(K.sky.z-K.gnd.z)*up)*a;
      float k=d*s;
      // bounce of the surface's own colour inside crevices keeps saturated sand rich instead of grey
      float boost=(1-a)*.35f*ss[x];
      float iR=K.Lc.x*k+K.L2c.x*d2+amr,iG=K.Lc.y*k+K.L2c.y*d2+amg,iB=K.Lc.z*k+K.L2c.z*d2+amb;
      iR+=boost*ar[x]*K.Lc.x*.3f;iG+=boost*ag[x]*K.Lc.x*.3f;iB+=boost*ab[x]*K.Lc.x*.3f;
      // light travelling through translucent material
      float tm=ss[x]>1.5f?1.f:0.f;float back=.35f+.65f*(1-d);float te=K.shadow_ext;
      float T0=tm*back*expf(-th[x]*te/K.soap_l[0]),T1=tm*back*expf(-th[x]*te/K.soap_l[1]),T2=tm*back*expf(-th[x]*te/K.soap_l[2]);
      iR+=T0*K.Lc.x*K.gsss.x;iG+=T1*K.Lc.y*K.gsss.y;iB+=T2*K.Lc.z*K.gsss.z;
      float dm=1-me[x];eR[x]=iR*ar[x]*dm;eG[x]=iG*ag[x]*dm;eB[x]=iB*ab[x]*dm;
      // specular (GGX-ish)
      float hx=L.x+vx[x],hy=L.y+vy[x],hz=L.z+vz[x];float hl=1/sqrtf(hx*hx+hy*hy+hz*hz);float NH=(nx[x]*hx+ny[x]*hy+nz[x]*hz)*hl;NH=NH>0?NH:0;float NV=nx[x]*vx[x]+ny[x]*vy[x]+nz[x]*vz[x];NV=NV>0?NV:0;
      float al2=ro[x]*ro[x];al2=al2*al2+1e-4f;float q=NH*NH*(al2-1)+1;float D=al2/(q*q);float f1=1-NV;float f2=f1*f1;float Fr=sp[x]+(1-sp[x])*f2*f2*f1*(1-ro[x])*.8f;
      float S=D*.25f*Fr*(d>0?d:0)*s/(.25f+al2);S=S<6?S:6;S+=spk[x]*K.gspark*s;
      float mr=1-me[x]+me[x]*ar[x],mg=1-me[x]+me[x]*ag[x],mb=1-me[x]+me[x]*ab[x];
      oR[x]=S*K.Lc.x*mr;oG[x]=S*K.Lc.y*mg;oB[x]=S*K.Lc.z*mb;
    }
    // environment reflections for glossy things (blade, soap, stone)
    for(int x=0;x<W;x++)if(ro[x]<.62f){V3 V=v3(vx[x],vy[x],vz[x]),N=v3(nx[x],ny[x],nz[x]);float nv=dot(N,V);V3 Rf=sub(mul(N,2*nv),V);nv=fmaxz(nv);float f=1-nv,f2=f*f;float Fr=sp[x]+(fmaxf(1-ro[x],sp[x])-sp[x])*f2*f2*f;
      V3 e=env(Rf,ro[x]);
      if(Rf.z<-.02f){float tt=(K.ztab-pz[x])/Rf.z;float tx=px[x]+Rf.x*tt-K.pool.x,ty=py[x]+Rf.y*tt-K.pool.y;float q=1/(1+(tx*tx+ty*ty)/(K.poolr*K.poolr));float w=sstep(.02f,.2f,-Rf.z);V3 tc=v3(mixf(K.tabc2.x,K.tabc.x,q)*K.Lc.x,mixf(K.tabc2.y,K.tabc.y,q)*K.Lc.y,mixf(K.tabc2.z,K.tabc.z,q)*K.Lc.z);e=v3(mixf(e.x,tc.x*.75f,w),mixf(e.y,tc.y*.75f,w),mixf(e.z,tc.z*.75f,w));}
      if(me[x]>.5f){float lu=.3f*e.x+.55f*e.y+.15f*e.z;e=v3(mixf(e.x,lu,.75f),mixf(e.y,lu,.75f),mixf(e.z,lu,.75f));}
      if(me[x]>.5f&&K.aniso>0){V3 Tn=steelT;V3 h3=norm(add(K.L3,V));float ht=dot(h3,Tn);float b=expf(-ht*ht/.0016f)+.35f*expf(-ht*ht/.018f);float nh=fmaxz(dot(N,h3));b*=K.aniso*(.35f+.65f*nh);e=add(e,v3(b*K.Lc.x,b*K.Lc.y,b*K.Lc.z));}float a=aa[x]*(.35f+.65f*sh[x]);if(me[x]>.5f)a=.45f+.55f*aa[x];oR[x]+=e.x*Fr*a*mixf(1,ar[x],me[x]);oG[x]+=e.y*Fr*a*mixf(1,ag[x],me[x]);oB[x]+=e.z*Fr*a*mixf(1,ab[x],me[x]);}
    if(!K.soap)for(int x=0;x<W;x++){oR[x]+=eR[x];oG[x]+=eG[x];oB[x]+=eB[x];}
    // motion vectors (previous unjittered position)
    float*mX=mvx+(size_t)y*BW,*mY=mvy+(size_t)y*BW,*mZ=mvz+(size_t)y*BW;
    for(int x=0;x<W;x++){float X=qx[x]-PC.x,Y=qy[x]-PC.y,Z=qz[x]-PC.z;float zz=X*pcam.F.x+Y*pcam.F.y+Z*pcam.F.z;mZ[x]=zz;zz=1/zz;
      mX[x]=pcam.cx+pcam.f*(X*pcam.R.x+Y*pcam.R.y+Z*pcam.R.z)*zz-.5f;mY[x]=pcam.cy-pcam.f*(X*pcam.U.x+Y*pcam.U.y+Z*pcam.U.z)*zz-.5f;}
  }
}
// subsurface diffusion for soap: blur the irradiance inside the material only -----
static void boxrow(float*restrict d,const float*restrict s,int n,int r,int st){ // running box along x
  float a=0;int k=0;for(int i=0;i<=r&&i<n;i++){a+=s[i*st];k++;}for(int i=0;i<n;i++){d[i*st]=a/k;int o=i-r,q=i+r+1;if(q<n){a+=s[q*st];k++;}if(o>=0){a-=s[o*st];k--;}}}
static float*bt;
static void blur2(float*b,int w,int h,int bw,int r,int it){ // iterated box blur, in place
  if(!bt)bt=al((size_t)BW*(H+4)*4);
  for(int t=0;t<it;t++){for(int y=0;y<h;y++)boxrow(bt+y*bw,b+y*bw,w,r,1);
    // vertical: running sums over whole rows (vectorised)
    static float acc[BW];memset(acc,0,sizeof acc);int k=0;for(int y=0;y<=r&&y<h;y++){float*s=bt+y*bw;for(int x=0;x<w;x++)acc[x]+=s[x];k++;}
    for(int y=0;y<h;y++){float ik=1.f/k;float*d=b+y*bw;for(int x=0;x<w;x++)d[x]=acc[x]*ik;int q=y+r+1,o=y-r;if(q<h){float*s=bt+q*bw;for(int x=0;x<w;x++)acc[x]+=s[x];k++;}if(o>=0){float*s=bt+o*bw;for(int x=0;x<w;x++)acc[x]-=s[x];k--;}}}
}
static float*sR,*sG,*sB,*sM;
static void sss_pass(void){
  int hw=HW+24;if(!sR){size_t n=(size_t)hw*(HH+4)*4;sR=al(n);sG=al(n);sB=al(n);sM=al(n);}
  for(int y=0;y<HH;y++)for(int x=0;x<HW;x++){float r=0,g=0,b=0,m=0;for(int j=0;j<2;j++)for(int i=0;i<2;i++){size_t p=(size_t)(y*2+j)*BW+x*2+i;if(sssm[p]){r+=er[p];g+=eg[p];b+=ebb[p];m+=1;}}int q=y*hw+x;sR[q]=r;sG[q]=g;sB[q]=b;sM[q]=m;}
  static float*mR;if(!mR)mR=al((size_t)hw*(HH+4)*4);
  float*ch[3]={sR,sG,sB};float s=K.soap_l[0]>0?1:1;(void)s;
  for(int c=0;c<3;c++){int r=(int)lrintf(cam.f*.5f/len(sub(cam.C,K.pool))*K.soap_l[c]*.15f);if(r<1)r=1;memcpy(mR,sM,(size_t)hw*HH*4);blur2(ch[c],HW,HH,hw,r,2);blur2(mR,HW,HH,hw,r,2);for(int i=0;i<hw*HH;i++)ch[c][i]=mR[i]>1e-3f?ch[c][i]/mR[i]:0;}
  for(int y=0;y<H;y++){for(int x=0;x<W;x++){size_t p=(size_t)y*BW+x;if(!sssm[p]){cr[p]+=er[p];cg[p]+=eg[p];cb[p]+=ebb[p];continue;}
    float fx=x*.5f-.25f,fy=y*.5f-.25f;int x0=(int)floorf(fx),y0=(int)floorf(fy);fx-=x0;fy-=y0;int x1=x0+1,y1=y0+1;x0=x0<0?0:x0;y0=y0<0?0:y0;x1=x1>HW-1?HW-1:x1;y1=y1>HH-1?HH-1:y1;
    float w=.50f;float o[3];for(int c=0;c<3;c++){float*q=ch[c];o[c]=(q[y0*hw+x0]*(1-fx)+q[y0*hw+x1]*fx)*(1-fy)+(q[y1*hw+x0]*(1-fx)+q[y1*hw+x1]*fx)*fy;}
    cr[p]+=er[p]*(1-w)+o[0]*w;cg[p]+=eg[p]*(1-w)+o[1]*w;cb[p]+=ebb[p]*(1-w)+o[2]*w;}}
}
static void taa(void){ // reversible tone weight, variance clipping, Catmull-Rom history
  float a=.12f;size_t N=(size_t)BW*H;
  for(size_t i=0;i<N;i++){float r=cr[i]*K.expo,g=cg[i]*K.expo,b=cb[i]*K.expo;r=r>0?r:0;g=g>0?g:0;b=b>0?b:0;float m=r>g?r:g;m=m>b?m:b;float w=1/(1+m);cr[i]=r*w;cg[i]=g*w;cb[i]=b*w;}
  if(!have_hist){memcpy(hr,cr,N*4);memcpy(hg,cg,N*4);memcpy(hb,cb,N*4);have_hist=1;memcpy(zprev,zb,N*4);return;}
  float*cc[3]={cr,cg,cb},*hh[3]={hr,hg,hb},*tt[3]={tr_,tg_,tb_};
  for(int y=0;y<H;y++){float fx[W],fy[W],ok[W];int xi[W],yi[W];const float*mX=mvx+(size_t)y*BW,*mY=mvy+(size_t)y*BW;
    for(int x=0;x<W;x++){float X=mX[x],Y=mY[x];ok[x]=(X>1&&Y>1&&X<W-3&&Y<H-3)?1.f:0.f;X=X<1?1:X>W-3?W-3:X;Y=Y<1?1:Y>H-3?H-3:Y;xi[x]=(int)X;yi[x]=(int)Y;fx[x]=X-xi[x];fy[x]=Y-yi[x];}
    {const float*mZ=mvz+(size_t)y*BW;float tol=K.aorad*.45f;for(int x=0;x<W;x++){int i=yi[x]*BW+xi[x];float a_=zprev[i],b_=zprev[i+1],c_=zprev[i+BW],d_=zprev[i+BW+1];float mn=fminf(fminf(a_,b_),fminf(c_,d_)),mx=fmaxf(fmaxf(a_,b_),fmaxf(c_,d_));if(mn<mZ[x]-tol)ok[x]*=mx<mZ[x]-tol?.25f:.65f;else if(mn>mZ[x]+tol)ok[x]*=.5f;}}
    int yu=y?y-1:0,yd=y<H-1?y+1:y;
    float w0[W],w1[W],w2[W],w3[W],v0[W],v1[W],v2[W],v3_[W];
    for(int x=0;x<W;x++){float t=fx[x];w0[x]=t*(-.5f+t*(1-.5f*t));w1[x]=1+t*t*(-2.5f+1.5f*t);w2[x]=t*(.5f+t*(2-1.5f*t));w3[x]=t*t*(-.5f+.5f*t);t=fy[x];v0[x]=t*(-.5f+t*(1-.5f*t));v1[x]=1+t*t*(-2.5f+1.5f*t);v2[x]=t*(.5f+t*(2-1.5f*t));v3_[x]=t*t*(-.5f+.5f*t);}
    for(int c=0;c<3;c++){const float*p0=cc[c]+(size_t)yu*BW,*p1=cc[c]+(size_t)y*BW,*p2=cc[c]+(size_t)yd*BW;const float*h=hh[c];float*o=tt[c]+(size_t)y*BW;
#pragma GCC ivdep
      for(int x=1;x<W-1;x++){int i=yi[x]*BW+xi[x];
        #define HR(j) (h[i+(j)*BW-1]*w0[x]+h[i+(j)*BW]*w1[x]+h[i+(j)*BW+1]*w2[x]+h[i+(j)*BW+2]*w3[x])
        float hv=HR(-1)*v0[x]+HR(0)*v1[x]+HR(1)*v2[x]+HR(2)*v3_[x];
        float s=p0[x-1]+p0[x]+p0[x+1]+p1[x-1]+p1[x]+p1[x+1]+p2[x-1]+p2[x]+p2[x+1];
        float q=p0[x-1]*p0[x-1]+p0[x]*p0[x]+p0[x+1]*p0[x+1]+p1[x-1]*p1[x-1]+p1[x]*p1[x]+p1[x+1]*p1[x+1]+p2[x-1]*p2[x-1]+p2[x]*p2[x]+p2[x+1]*p2[x+1];
        float mu=s*(1/9.f),va=q*(1/9.f)-mu*mu;va=va>0?va:0;float sd=sqrtf(va)*1.35f+.002f;float lo=mu-sd,hi=mu+sd;hv=hv<lo?lo:hv>hi?hi:hv;
        float k=a+(1-ok[x])*(1-a);o[x]=hv+(p1[x]-hv)*k;}
      o[0]=p1[0];o[W-1]=p1[W-1];}
  }
  memcpy(zprev,zb,N*4);memcpy(hr,tr_,N*4);memcpy(hg,tg_,N*4);memcpy(hb,tb_,N*4);
}
static uint8_t lut[4096];static int lutok=0;
static float curve(float x){ // filmic shoulder/toe on linear input, returns display value 0..1
  float a=2.51f,b=.03f,c=2.43f,d=.59f,e=.14f;x*=.72f;float y=clampf((x*(a*x+b))/(x*(c*x+d)+e),0,1);return y<=.0031308f?12.92f*y:1.055f*powf(y,1/2.4f)-.055f;}
static float*dB[3][4];
static void post(uint8_t*out,const uint8_t*ov,int ovy0,int ovy1,float ovsh){
  if(!lutok){for(int i=0;i<4096;i++){float t=i/4095.f;lut[i]=(uint8_t)lrintf(255*curve(t*t*8));}lutok=1;}
  int hw=HW+24;if(!dB[0][0])for(int l=0;l<3;l++)for(int c=0;c<4;c++)dB[l][c]=al((size_t)hw*(HH+4)*4);
  // circle of confusion in half-res pixels
  float zf=K.focus,Af=K.aper;
  for(int y=0;y<HH;y++)
#pragma GCC ivdep
    for(int x=0;x<HW;x++){size_t p=(size_t)(y*2)*BW+x*2;int q=y*hw+x;float r=0,g=0,b=0;
      #define AC(o) {float R=hr[p+o],G=hg[p+o],B=hb[p+o];float m=R>G?R:G;m=m>B?m:B;m=m<.985f?m:.985f;float w=1/(1-m);r+=R*w;g+=G*w;b+=B*w;}
      AC(0) AC(1) AC(BW) AC(BW+1)
      float z=zh[q];float coc=fabsf(z-zf)/z*Af;float w=coc<.6f?.04f:coc>2?1:.04f+.96f*(coc-.6f)/1.4f;
      dB[0][0][q]=r*.25f*w;dB[0][1][q]=g*.25f*w;dB[0][2][q]=b*.25f*w;dB[0][3][q]=w;}
  for(int c=0;c<4;c++){blur2(dB[0][c],HW,HH,hw,1,2);memcpy(dB[1][c],dB[0][c],(size_t)hw*HH*4);blur2(dB[1][c],HW,HH,hw,3,2);memcpy(dB[2][c],dB[1][c],(size_t)hw*HH*4);blur2(dB[2][c],HW,HH,hw,8,2);}
  for(int l=0;l<3;l++)for(int i=0;i<hw*HH;i++){float w=1/(dB[l][3][i]+1e-6f);dB[l][0][i]*=w;dB[l][1][i]*=w;dB[l][2][i]*=w;}
  for(int y=0;y<H;y++){uint8_t*o=out+(size_t)y*W*3;float R[W],G[W],B[W];float vy=(y-H*.5f)/(H*.5f);
    int hy=(y-1)>>1;hy=hy<0?0:hy;int hy1=hy<HH-1?hy+1:hy;float fy=y*.5f-.25f-hy;fy=clampf(fy,0,1);
    size_t p0=(size_t)y*BW;int yu=y?-BW:0,yd=y<H-1?BW:0;
#pragma GCC ivdep
    for(int x=0;x<W;x++){size_t p=p0+x;
      // light sharpen before un-weighting
      int xl=x?-1:0,xr=x<W-1?1:0;float sr=hr[p]*1.8f-.2f*(hr[p+xl]+hr[p+xr]+hr[p+yu]+hr[p+yd]),sg=hg[p]*1.8f-.2f*(hg[p+xl]+hg[p+xr]+hg[p+yu]+hg[p+yd]),sb=hb[p]*1.8f-.2f*(hb[p+xl]+hb[p+xr]+hb[p+yu]+hb[p+yd]);
      sr=sr>0?sr:0;sg=sg>0?sg:0;sb=sb>0?sb:0;float m=sr>sg?sr:sg;m=m>sb?m:sb;m=m<.985f?m:.985f;float w=1/(1-m);
      R[x]=sr*w;G[x]=sg*w;B[x]=sb*w;}
#pragma GCC ivdep
    for(int x=0;x<W;x++){int hx=(x-1)>>1;hx=hx<0?0:hx;int hx1=hx<HW-1?hx+1:hx;float fx=x*.5f-.25f-hx;fx=fx<0?0:fx>1?1:fx;
      float w00=(1-fx)*(1-fy),w10=fx*(1-fy),w01=(1-fx)*fy,w11=fx*fy;int a=hy*hw+hx,b=hy*hw+hx1,c=hy1*hw+hx,d=hy1*hw+hx1;
      float z=zb[p0+x];float coc=fabsf(z-zf)/z*Af; // px half-res
      float t0=(coc-.45f)/.9f;t0=t0<0?0:t0>1?1:t0;float t1=(coc-1.6f)/2.6f;t1=t1<0?0:t1>1?1:t1;float t2=(coc-4.5f)/6;t2=t2<0?0:t2>1?1:t2;
      #define SM_(l,ch) (dB[l][ch][a]*w00+dB[l][ch][b]*w10+dB[l][ch][c]*w01+dB[l][ch][d]*w11)
      float r2=SM_(2,0),g2=SM_(2,1),b2=SM_(2,2);
      float r=R[x]+(SM_(0,0)-R[x])*t0,g=G[x]+(SM_(0,1)-G[x])*t0,bb=B[x]+(SM_(0,2)-B[x])*t0;
      r+=(SM_(1,0)-r)*t1;g+=(SM_(1,1)-g)*t1;bb+=(SM_(1,2)-bb)*t1;r+=(r2-r)*t2;g+=(g2-g)*t2;bb+=(b2-bb)*t2;
      r+=r2*K.bloom;g+=g2*K.bloom;bb+=b2*K.bloom;
      float vx=(x-W*.5f)/(W*.5f);float v=1-K.vig*(vx*vx*.45f+vy*vy*.55f);r*=v;g*=v;bb*=v;
      float l=.2126f*r+.7152f*g+.0722f*bb;r=l+(r-l)*K.sat;g=l+(g-l)*K.sat;bb=l+(bb-l)*K.sat;
      float hi=l/(l+.35f);r*=K.tintlo.x+(K.tinthi.x-K.tintlo.x)*hi;g*=K.tintlo.y+(K.tinthi.y-K.tintlo.y)*hi;bb*=K.tintlo.z+(K.tinthi.z-K.tintlo.z)*hi;
      R[x]=r>0?r:0;G[x]=g>0?g:0;B[x]=bb>0?bb:0;}
    u32 dn=hash1(y*7919u+(frame_no&7)*104729u);
    for(int x=0;x<W;x++){dn=dn*1664525u+1013904223u;float di=((dn>>24)*(1/255.f)-.5f)*1.1f;(void)di;
      #define TL(v) (int)(sqrtf(v<8?v*.125f:1)*4095+.5f)
      o[x*3]=lut[TL(B[x])];o[x*3+1]=lut[TL(G[x])];o[x*3+2]=lut[TL(R[x])];}
    if(ov&&y>=ovy0&&y<ovy1){const uint8_t*s=ov+(size_t)y*W*4;for(int x=0;x<W;x++){int a=s[x*4+3];if(!a)continue;int ia=255-a;for(int c=0;c<3;c++)o[x*3+c]=(uint8_t)(s[x*4+c]+(o[x*3+c]*ia+127)/255);}}
  }
  (void)ovsh;
}
static void fill_table(void){
  float inf=1/cam.f;for(int y=0;y<H;y++){float yv=-(y+.5f-cam.cy)*inf;float*z=zb+(size_t)y*BW;u32*i=ib+(size_t)y*BW;
#pragma GCC ivdep
    for(int x=0;x<W;x++){float xv=(x+.5f-cam.cx)*inf;float dz=cam.F.z+cam.R.z*xv+cam.U.z*yv;float t=dz<-1e-4f?(K.ztab-cam.C.z)/dz:400;t=t<400?t:400;int m=t<z[x];z[x]=m?t:z[x];i[x]=m?ID_TAB:i[x];}}
}
static float halton(int i,int b){float f=1,r=0;while(i>0){f/=b;r+=f*(i%b);i/=b;}return r;}
static double T_[8];
#include <time.h>
static double now_(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void render_frame(uint8_t*out,const uint8_t*ov,int oy0,int oy1){
  double t0=now_();
  float jx=halton((frame_no&15)+1,2)-.5f,jy=halton((frame_no&15)+1,3)-.5f;Cam uj=cam;cam.cx+=jx;cam.cy+=jy;
  for(size_t i=0;i<(size_t)BW*H;i++){zb[i]=INF;ib[i]=ID_BG;}
  prep_tris();rast(&cam,zb,ib,BW,W,H);for(int i=0;i<nbat;i++)splat(&bat[i],&cam,zb,ib,BW,W,H);fill_table();double t1=now_();
  build_shadow();double t2=now_();half_ao();double t3=now_();shade();if(K.soap)sss_pass();double t4=now_();taa();double t5=now_();
  // DOF uses the unjittered depth closely enough
  if(out)post(out,ov,oy0,oy1,0);double t6=now_();
  T_[0]+=t1-t0;T_[1]+=t2-t1;T_[2]+=t3-t2;T_[3]+=t4-t3;T_[4]+=t5-t4;T_[5]+=t6-t5;
  cam=uj;pcam=uj;frame_no++;
}
// mesh helpers ---------------------------------------------------------------
static inline Tri*newtri(int obj){if(nt>=MAXT){fprintf(stderr,"tri overflow\n");exit(1);}Tri*t=&tri[nt++];t->obj=obj;return t;}
typedef struct{V3 o;V3 a,b,c;}Fr;   // frame: origin + axes
static inline V3 fp(const Fr*f,V3 p){return add(f->o,add(add(mul(f->a,p.x),mul(f->b,p.y)),mul(f->c,p.z)));}
static inline V3 fd(const Fr*f,V3 p){return add(add(mul(f->a,p.x),mul(f->b,p.y)),mul(f->c,p.z));}
static void quad(const Fr*f,const Fr*g,V3 a,V3 b,V3 c,V3 d,V3 na,V3 nb,V3 nc,V3 nd,V3 tofs,int obj){
  V3 P[4]={a,b,c,d},N[4]={na,nb,nc,nd};static const int ix[2][3]={{0,1,2},{0,2,3}};
  for(int k=0;k<2;k++){Tri*t=newtri(obj);for(int j=0;j<3;j++){int i=ix[k][j];t->p[j]=fp(f,P[i]);t->q[j]=fp(g,P[i]);t->n[j]=fd(f,N[i]);t->t[j]=add(P[i],tofs);}}}
// box with bevelled edges; per-edge-group bevel: bv for vertical edges, bt for top, bb for bottom
static void bevbox(const Fr*f,const Fr*g,V3 lo,V3 hi,float bv,float bt_,float bb_,V3 tofs,int obj){
  float xs[4]={lo.x,lo.x+bv,hi.x-bv,hi.x},ys[4]={lo.y,lo.y+bv,hi.y-bv,hi.y},zs[4]={lo.z,lo.z+bb_,hi.z-bt_,hi.z};
  V3 X=v3(1,0,0),Y=v3(0,1,0),Z=v3(0,0,1),nX=v3(-1,0,0),nY=v3(0,-1,0),nZ=v3(0,0,-1);
  float x0=xs[0],x1=xs[1],x2=xs[2],x3=xs[3],y0=ys[0],y1=ys[1],y2=ys[2],y3=ys[3],z0=zs[0],z1=zs[1],z2=zs[2],z3=zs[3];
  quad(f,g,v3(x1,y1,z3),v3(x2,y1,z3),v3(x2,y2,z3),v3(x1,y2,z3),Z,Z,Z,Z,tofs,obj);quad(f,g,v3(x1,y1,z0),v3(x2,y1,z0),v3(x2,y2,z0),v3(x1,y2,z0),nZ,nZ,nZ,nZ,tofs,obj);
  quad(f,g,v3(x1,y0,z1),v3(x2,y0,z1),v3(x2,y0,z2),v3(x1,y0,z2),nY,nY,nY,nY,tofs,obj);quad(f,g,v3(x1,y3,z1),v3(x2,y3,z1),v3(x2,y3,z2),v3(x1,y3,z2),Y,Y,Y,Y,tofs,obj);
  quad(f,g,v3(x0,y1,z1),v3(x0,y2,z1),v3(x0,y2,z2),v3(x0,y1,z2),nX,nX,nX,nX,tofs,obj);quad(f,g,v3(x3,y1,z1),v3(x3,y2,z1),v3(x3,y2,z2),v3(x3,y1,z2),X,X,X,X,tofs,obj);
  if(bv>0){quad(f,g,v3(x0,y1,z1),v3(x1,y0,z1),v3(x1,y0,z2),v3(x0,y1,z2),nX,nY,nY,nX,tofs,obj);quad(f,g,v3(x2,y0,z1),v3(x3,y1,z1),v3(x3,y1,z2),v3(x2,y0,z2),nY,X,X,nY,tofs,obj);
    quad(f,g,v3(x3,y2,z1),v3(x2,y3,z1),v3(x2,y3,z2),v3(x3,y2,z2),X,Y,Y,X,tofs,obj);quad(f,g,v3(x1,y3,z1),v3(x0,y2,z1),v3(x0,y2,z2),v3(x1,y3,z2),Y,nX,nX,Y,tofs,obj);}
  for(int s=0;s<2;s++){float b=s?bb_:bt_;float za=s?z1:z2,zc=s?z0:z3;V3 N=s?nZ:Z;
    quad(f,g,v3(x1,y0,za),v3(x2,y0,za),v3(x2,y1,zc),v3(x1,y1,zc),b>0?nY:nY,b>0?nY:nY,N,N,tofs,obj);quad(f,g,v3(x1,y3,za),v3(x2,y3,za),v3(x2,y2,zc),v3(x1,y2,zc),Y,Y,N,N,tofs,obj);
    quad(f,g,v3(x0,y1,za),v3(x0,y2,za),v3(x1,y2,zc),v3(x1,y1,zc),nX,nX,N,N,tofs,obj);quad(f,g,v3(x3,y1,za),v3(x3,y2,za),v3(x2,y2,zc),v3(x2,y1,zc),X,X,N,N,tofs,obj);
    V3 cn[4][2]={{nX,nY},{nY,X},{X,Y},{Y,nX}};V3 ca[4]={v3(x0,y1,za),v3(x2,y0,za),v3(x3,y2,za),v3(x1,y3,za)},cb_[4]={v3(x1,y0,za),v3(x3,y1,za),v3(x2,y3,za),v3(x0,y2,za)},cc[4]={v3(x1,y1,zc),v3(x2,y1,zc),v3(x2,y2,zc),v3(x1,y2,zc)};
    if(bv>0)for(int k=0;k<4;k++){Tri*t=newtri(obj);V3 P[3]={ca[k],cb_[k],cc[k]},Nn[3]={cn[k][0],cn[k][1],N};for(int j=0;j<3;j++){t->p[j]=fp(f,P[j]);t->q[j]=fp(g,P[j]);t->n[j]=fd(f,Nn[j]);t->t[j]=add(P[j],tofs);}}}
}
static Fr ident(V3 o){Fr f={o,{1,0,0},{0,1,0},{0,0,1}};return f;}

// ---------------- simulation state shared by all formats ----------------
typedef struct{float t;int type;float x,inten,p1,p2;}Ev;
enum{E_CUT=1,E_THUMP,E_CRK,E_LAND,E_SLIDE,E_TICK,E_SNAP,E_SCRAPE,E_TOK,E_RAKE,E_DIG,E_LIFT,E_FINAL,E_BLADE};
#define MAXEV 3000000
static Ev*evs;static int nev;static int logev=1;
static inline void emit(float t,int type,float x,float i,float p1,float p2){if(!logev||nev>=MAXEV)return;if(!evs)evs=al(sizeof(Ev)*(size_t)MAXEV);Ev e={t,type,x,i,p1,p2};evs[nev++]=e;}
static float DT;                 // frame time
static int FMT;static float DUR; // seconds
static int fcount;               // frames stepped so far (part of the saved state)
static float pal[16][3];         // linear palette handed over by python
static float PRM[64];            // look/schedule parameters handed over by python
// loose crumbs: little clusters of grains (or soap flakes) with rolling motion
#define MAXCR 5000
typedef struct{V3 p,v,op;float r;V3 a,b,c;u32 seed;float cr,cg,cb;int n;float still;int alive;float land;}Crumb;
static struct{int n;Crumb c[MAXCR];int next;}CR;
static V3 rotv(V3 p,V3 ax,float s,float c){return add(add(mul(p,c),mul(cross(ax,p),s)),mul(ax,dot(ax,p)*(1-c)));}
static Crumb*add_crumb(V3 p,V3 v,float r,float cr_,float cg_,float cb_,u32 seed,float sp){
  Crumb*c;if(CR.n<MAXCR)c=&CR.c[CR.n++];else{c=&CR.c[CR.next];CR.next=(CR.next+1)%MAXCR;}
  c->p=c->op=p;c->v=v;c->r=r;c->a=v3(1,0,0);c->b=v3(0,1,0);c->c=v3(0,0,1);c->seed=seed;c->cr=cr_;c->cg=cg_;c->cb=cb_;c->still=0;c->alive=1;c->land=0;
  int n=(int)(4*PI*r*r/(sp*sp)*.95f);c->n=r<sp*1.05f?1:n<5?5:n>420?420:n;return c;}
static void roll_crumb(Crumb*c,float dt){float s=len(c->v);if(s<.2f)return;V3 ax=norm(cross(v3(0,0,1),c->v));float an=s*dt/fmaxf(c->r,.02f);if(an>1)an=1;float sn=sinf(an),cs=cosf(an);c->a=rotv(c->a,ax,sn,cs);c->b=rotv(c->b,ax,sn,cs);c->c=cross(c->a,c->b);}
// write a crumb's grains into slot base; returns count
static int crumb_grains(const Crumb*c,int base,float sp){
  if(c->n==1){gx[base]=c->p.x;gy[base]=c->p.y;gz[base]=c->p.z;gox[base]=c->op.x;goy[base]=c->op.y;goz[base]=c->op.z;gn[base]=packn(v3(0,-.35f,.93f),c->seed);gc[base]=packc(c->cr,c->cg,c->cb,1);return 1;}
  float k1=1.7f+(c->seed&7)*.13f;for(int i=0;i<c->n;i++){float z=1-2*(i+.5f)/c->n,ph=i*2.39996f+(c->seed&1023);float q=sqrtf(1-z*z);V3 d=v3(q*cosf(ph),q*sinf(ph),z);
    float lump=1+.34f*vnoise(d.x*k1+(c->seed&255),d.y*k1,d.z*k1)+.10f*(h01(hash1(c->seed+i))-.5f);V3 l=mul(d,(c->r-sp*.45f)*lump);l.z*=.86f;
    V3 w=add(add(mul(c->a,l.x),mul(c->b,l.y)),mul(c->c,l.z)),nn=add(add(mul(c->a,d.x),mul(c->b,d.y)),mul(c->c,d.z));int o=base+i;
    gx[o]=c->p.x+w.x;gy[o]=c->p.y+w.y;gz[o]=c->p.z+w.z;gox[o]=c->op.x+w.x;goy[o]=c->op.y+w.y;goz[o]=c->op.z+w.z;gn[o]=packn(nn,hash1(c->seed+i*31));gc[o]=packc(c->cr,c->cg,c->cb,1);}
  return c->n;}
static void ortho_light(V3 L,V3 centre,float halfsize){lcam.F=mul(L,-1);lcam.C=sub(centre,mul(lcam.F,40));lcam.R=norm(cross(lcam.F,v3(0,1,0.01f)));lcam.U=cross(lcam.R,lcam.F);lcam.f=SMN*.5f/halfsize;lcam.cx=lcam.cy=SMN*.5f;lcam.ortho=1;}
static float ease(float x){x=clampf(x,0,1);return x*x*(3-2*x);}
static float osc(float t,float a,float b){return sinf(t*a+b);}

// ---------------- format 1: kinetic sand block, sliced at the edge of a plinth ----------------
#define SNX 22
#define SNZ 19
#define SNY 2
#define SLP (SNX*SNZ*SNY)
#define MAXSL 32
#define SP .2f
#define WB (SNX*SP)
#define HB (SNZ*SP)
#define HP 4.3f          // plinth height; table is at -HP
#define PR .1f           // particle radius
#define GSP .0215f       // grain spacing on surfaces (cm)
typedef struct{float t0,down,dwell,rise,adv,dir,tilt,fr,ph;}Cut;
static struct{
  int n;float th[MAXSL],d[MAXSL+1];Cut cut[MAXSL];int state[MAXSL];float age[MAXSL];int thumped[MAXSL];
  V3 x[MAXSL*SLP],v[MAXSL*SLP];uint8_t fr[MAXSL*SLP];float con[MAXSL*SLP];float F[MAXSL*SLP][9];float L[MAXSL][12000];
  float adv,push,trel,belt;Rng r;int stuck;int landed;float lastz;
}S1;
static int nbond;static struct{short a,b;float dx,dy,dz;}bond[12000];
#define PI_(i,j,k) (((k)*SNX+(i))*SNY+(j))
static int sg0[MAXSL],sge[MAXSL],sgf[MAXSL],sgb[MAXSL],sgi[MAXSL];static float*ru,*rv,*rw;static u32*rn0;static int*ggrp[MAXSL];
static int sand_static[MAXSL];static float sand_lastadv[MAXSL];
static V3 q1[MAXSL*SLP];
static float zedge(const Cut*c,float t,float x,float*xoff){float zt=HB+.22f+fabsf(c->tilt)*WB*.5f,ze=-.12f-fabsf(c->tilt)*WB*.5f;float u=(t-c->t0),z;
  if(u<c->down){float s=clampf(u/c->down,-1,1);float q=s<=0?s*.6f:s*.72f+.28f*s*s+c->fr*sinf(s*c->ph+c->dir)*s*(1-s);z=zt+(ze-zt)*q;if(s<=0)z=zt-(zt-ze)*s*.25f;if(xoff)*xoff=c->dir*(q-.5f)*1.3f;}
  else if(u<c->down+c->dwell){z=ze;if(xoff)*xoff=c->dir*.65f;}
  else{float s=clampf((u-c->down-c->dwell)/c->rise,0,1);z=ze+(zt+.5f-ze)*ease(s);if(xoff)*xoff=c->dir*.65f*(1-ease(s));}
  return z+c->dir*c->tilt*x;}
static int curcut(float t){int k=0;while(k<S1.n-2&&t>=S1.cut[k+1].t0-.001f)k++;return k;}
static void sand_col(float u,float v,float dep,float*c){ // u across, v up, dep into the block: layered rind + a core that changes as you slice
  float e=fminf(fminf(u,WB-u),fminf(v,HB-v));float n=.09f*fbm(u*1.4f,v*1.4f,dep*1.1f,3);int a,b=-1;float mix=0;
  float D=S1.d[S1.n];if(e+n<.30f&&0){a=0;}
  float cy=HB*.5f+.25f*sinf(dep*.8f),cx=WB*.5f+.3f*cosf(dep*.63f);float rr_=sqrtf((u-cx)*(u-cx)+(v-cy)*(v-cy));float q=(dep-D*.52f)/(D*.27f);float rc=1-q*q;rc=rc>0?1.25f*sqrtf(rc):0;
  float s=v/HB+.055f*sinf(u*1.5f+dep*.9f)+n*.35f;float th[5]={.0f,.27f,.50f,.74f,2};
  a=0;for(int i=1;i<4;i++)if(s>th[i])a=i;if(rr_+n*.9f<rc)a=4;if(rr_+n*.9f<rc*.5f)a=5;(void)b;(void)mix;(void)e;
  float g=1+.05f*fbm(u*2,v*2,dep*2+7,2);for(int k=0;k<3;k++)c[k]=pal[a][k]*g;}
static int cmpg(const void*a,const void*b){long x=*(const long*)a,y=*(const long*)b;return x<y?-1:x>y;}
static void sand_grains(void){ // rest positions of every surface grain, sorted by lattice cell for fast skinning
  ru=al(MAXG*4ul);rv=al(MAXG*4ul);rw=al(MAXG*4ul);rn0=al(MAXG*4ul);ng=0;
  int cap=400000;float*tu=al(cap*4),*tv=al(cap*4),*tw=al(cap*4);u32*tn=al(cap*4);long*key=al(cap*8);
  for(int k=0;k<S1.n;k++){sg0[k]=ng;float T=S1.th[k];Rng r={k*7919+13};ggrp[k]=al(4*(SNX*SNZ*4+2)*4);
    for(int part=0;part<4;part++){int m=0;
      if(part==0){float per=2*(WB+HB);int nu=(int)(per/GSP),nw=(int)(T/GSP+1);for(int i=0;i<nu;i++)for(int j=0;j<nw;j++){float s=(i+rf(&r))*per/nu,w=(j+rf(&r))*T/nw;float u,v;V3 n;
            if(s<WB){u=s;v=HB;n=v3(0,0,1);}else if(s<WB+HB){u=WB;v=s-WB;n=v3(1,0,0);}else if(s<2*WB+HB){u=s-WB-HB;v=0;n=v3(0,0,-1);}else{u=0;v=s-2*WB-HB;n=v3(-1,0,0);}
            float dw=S1.d[k]+w;float bump=.022f*fbm(u*3.1f+n.x*9,v*3.1f+n.z*9,dw*3.1f,3)+.010f*(rf(&r)-.5f)-.012f;
            float eu=fminf(u,WB-u),ev=fminf(v,HB-v);float oth=n.x!=0?ev:eu;if(oth<.09f){float q=.09f-oth;bump-=.09f-sqrtf(fmaxz(.0081f-q*q));float t=q/.09f;V3 o=n.x!=0?v3(0,0,v>HB/2?1:-1):v3(u>WB/2?1:-1,0,0);n=norm(add(mul(n,1-t*.5f),mul(o,t*.7f)));}
            // pits where the mould pulled grains away
            float pit=vnoise(u*7+31,v*7,dw*7);if(pit>.55f)bump-=.05f*(pit-.55f);
            tu[m]=u+(n.x!=0&&fabsf(n.x)>.5f?(n.x>0?bump:-bump):0);tv[m]=v+(fabsf(n.z)>.5f?(n.z>0?bump:-bump):0);tw[m]=w;tn[m]=packn(v3(n.x,n.y,n.z),rnd(&r));m++;}}
      else if(part==3){float g3=GSP*1.75f,in=.035f;for(int s_=0;s_<2;s_++){int nu=(int)((WB-2*in)/g3),nv=(int)((HB-2*in)/g3);for(int i=0;i<nu;i++)for(int j=0;j<nv;j++){tu[m]=in+(i+rf(&r))*g3;tv[m]=in+(j+rf(&r))*g3;tw[m]=s_?T-in-.02f*rf(&r)-.01f:in+.02f*rf(&r)+.01f;tn[m]=packn(v3(0,s_?1:-1,0),rnd(&r));m++;}}
        int np=(int)(2*(WB+HB)*(T-2*in)/(g3*g3));for(int i=0;i<np;i++){float s=rf(&r)*2*(WB+HB),w=in+rf(&r)*(T-2*in);float u,v;V3 n;if(s<WB){u=s;v=HB-in;n=v3(0,0,1);}else if(s<WB+HB){u=WB-in;v=s-WB;n=v3(1,0,0);}else if(s<2*WB+HB){u=s-WB-HB;v=in;n=v3(0,0,-1);}else{u=in;v=s-2*WB-HB;n=v3(-1,0,0);}tu[m]=clampf(u,in,WB-in);tv[m]=clampf(v,in,HB-in);tw[m]=w;tn[m]=packn(n,rnd(&r));m++;}}
      else{int nu=(int)(WB/GSP),nv=(int)(HB/GSP);for(int i=0;i<nu;i++)for(int j=0;j<nv;j++){float u=(i+rf(&r))*WB/nu,v=(j+rf(&r))*HB/nv;int kk=part==1?k:k+1;
            // vertical drag streaks left by the blade + soft waves
            float st=.011f*fbm(u*9,v*.8f,kk*3.7f,3)+.014f*fbm(u*1.3f,v*1.6f,kk*5.1f+3,2);float gx_=(fbm((u+.04f)*9,v*.8f,kk*3.7f,3)-fbm((u-.04f)*9,v*.8f,kk*3.7f,3))*.011f/.08f;
            float e=fminf(fminf(u,WB-u),fminf(v,HB-v));float cr_=0;if(e<.11f){float q=(.11f-e)/.11f;cr_=q*q*(.05f+.05f*vnoise(u*6,v*6,kk*2.3f));}
            float w=part==1?-st+cr_+.007f*(rf(&r)-.5f):T-st-cr_+.007f*(rf(&r)-.5f);V3 n=part==1?norm(v3(-gx_*0-gx_*1.0f,-1,0)):norm(v3(gx_,1,0));tu[m]=u;tv[m]=v;tw[m]=w;tn[m]=packn(n,rnd(&r));m++;}}
      for(int i=0;i<m;i++){float a=tu[i]/SP-.5f,c=tv[i]/SP-.5f;int ix=(int)clampf(floorf(a),0,SNX-2),iz=(int)clampf(floorf(c),0,SNZ-2);int ox_=a-ix>.5f,oz_=c-iz>.5f;key[i]=((long)((iz*(SNX-1)+ix)*4+oz_*2+ox_)<<32)|i;}
      qsort(key,m,8,cmpg);int*G=ggrp[k]+part*((SNX-1)*(SNZ-1)*4+1);int nk=(SNX-1)*(SNZ-1)*4,g=0;
      for(int i=0;i<m;i++){int q=(int)(key[i]>>32);while(g<=q)G[g++]=i;}while(g<=nk)G[g++]=m;
      for(int i=0;i<m;i++){int s=(int)(key[i]&0xffffffff);int o=ng+i;ru[o]=tu[s];rv[o]=tv[s];rw[o]=tw[s];rn0[o]=tn[s];float c[3];sand_col(tu[s],tv[s],S1.d[k]+tw[s],c);float w=1;if(h01(hash1(o))>.965f)w=1.35f;gc[o]=packc(c[0]*w+(w>1?.03f:0),c[1]*w+(w>1?.03f:0),c[2]*w+(w>1?.03f:0),1);}
      ng+=m;if(part==0)sge[k]=m;else if(part==1)sgf[k]=m;else if(part==2)sgb[k]=m;else sgi[k]=m;}
    sand_static[k]=0;sand_lastadv[k]=1e9f;}
  free(tu);free(tv);free(tw);free(tn);free(key);
}
static void sand_init(int seed){
  memset(&S1,0,sizeof S1);memset(&CR,0,sizeof CR);S1.r.s=seed*1234567ull+99;Rng*r=&S1.r;for(int i=0;i<8;i++)rnd(r);
  S1.n=(int)PRM[0];S1.d[0]=0;for(int k=0;k<S1.n;k++){S1.th[k]=k==S1.n-1?.40f:rr(r,.33f,.45f);S1.d[k+1]=S1.d[k]+S1.th[k];S1.state[k]=0;}
  S1.adv=S1.d[1];S1.push=0;
  nbond=0;for(int k=0;k<SNZ;k++)for(int i=0;i<SNX;i++)for(int j=0;j<SNY;j++)for(int dk=0;dk<=1;dk++)for(int di=-1;di<=1;di++)for(int dj=-1;dj<=1;dj++){if(dk==0&&(di<0||(di==0&&dj<=0)))continue;int a=i+di,b=j+dj,c=k+dk;if(a<0||a>=SNX||b<0||b>=SNY||c>=SNZ)continue;bond[nbond].a=PI_(i,j,k);bond[nbond].b=PI_(a,b,c);bond[nbond].dx=di*SP;bond[nbond].dy=dj;bond[nbond].dz=dk*SP;nbond++;}
  for(int k=0;k<S1.n;k++){float hy=S1.th[k]/2;for(int b=0;b<nbond;b++){float dy=bond[b].dy*hy;S1.L[k][b]=sqrtf(bond[b].dx*bond[b].dx+dy*dy+bond[b].dz*bond[b].dz);}
    for(int c=0;c<SNZ;c++)for(int i=0;i<SNX;i++)for(int j=0;j<SNY;j++){int p=k*SLP+PI_(i,j,c);S1.x[p]=v3((i+.5f)*SP-WB/2,(j+.5f)*hy+S1.d[k]-S1.adv,(c+.5f)*SP);float*F=S1.F[p];F[0]=F[4]=F[8]=1;}}
  // rhythm: slow at first, a quick run in the middle, long last cuts; scaled so the final piece lands at 1:00
  float tot=0,w[MAXSL];int nc=S1.n-1;int fast=(int)rr(r,nc*.45f,nc*.6f);for(int k=0;k<nc;k++){w[k]=rr(r,.88f,1.12f);if(k>=fast&&k<fast+4)w[k]*=.62f;if(k<2)w[k]*=1.12f;if(k==nc-1)w[k]*=1.3f;tot+=w[k];}
  float t=-.06f;for(int k=0;k<nc;k++){float T=w[k]/tot*(59.35f-t);Cut*c=&S1.cut[k];c->t0=t;t+=0;c->down=T*.60f;c->dwell=T*.03f;c->rise=T*.20f;c->adv=T*.13f;c->dir=(k%3==2)?-1:1;if(rf(r)<.2f)c->dir=-c->dir;if(k==0)c->dir=1;c->tilt=rr(r,.10f,.17f);c->fr=rr(r,.02f,.07f);c->ph=rr(r,9,16);t+=T;}
  // total of T uses the remaining time, so recompute exactly
  {float span=59.35f+.06f,tt=-.06f;for(int k=0;k<nc;k++){float T=w[k]/tot*span;Cut*c=&S1.cut[k];c->t0=tt;c->down=T*.60f;c->dwell=T*.03f;c->rise=T*.20f;c->adv=T*.13f;tt+=T;}}
  S1.trel=59.62f;   // pushed off here, lands on 1:00
  sand_grains();
}
// neighbour grid
#define GX_ 68
#define GY_ 52
#define GZ_ 52
#define GC_ .22f
static int ghead[GX_*GY_*GZ_+1],glist[MAXSL*SLP];static int*pa_,*pb_;static int npair;
static inline int gcell(V3 p){int x=(int)((p.x+7.4f)/GC_),y=(int)((p.y+9.6f)/GC_),z=(int)((p.z+5.0f)/GC_);x=x<0?0:x>=GX_?GX_-1:x;y=y<0?0:y>=GY_?GY_-1:y;z=z<0?0:z>=GZ_?GZ_-1:z;return (z*GY_+y)*GX_+x;}
static int sactive(int k){return S1.state[k]==1||S1.state[k]==2;}
static void sand_pairs(void){
  if(!pa_){pa_=al(4*600000);pb_=al(4*600000);}
  memset(ghead,0,sizeof ghead);int N=S1.n*SLP;static int cell[MAXSL*SLP];
  for(int k=0;k<S1.n;k++)if(S1.state[k])for(int p=k*SLP;p<(k+1)*SLP;p++){cell[p]=gcell(S1.x[p]);ghead[cell[p]+1]++;}
  for(int i=0;i<GX_*GY_*GZ_;i++)ghead[i+1]+=ghead[i];static int fill[GX_*GY_*GZ_];memcpy(fill,ghead,sizeof fill);
  for(int k=0;k<S1.n;k++)if(S1.state[k])for(int p=k*SLP;p<(k+1)*SLP;p++)glist[fill[cell[p]]++]=p;(void)N;
  npair=0;float R=(2*PR+.05f);float R2=R*R;
  for(int k=0;k<S1.n;k++)if(sactive(k))for(int p=k*SLP;p<(k+1)*SLP;p++){if(!S1.fr[p])continue;V3 a=S1.x[p];int c=cell[p];int cx=c%GX_,cy=(c/GX_)%GY_,cz=c/(GX_*GY_);
    for(int z=cz-1;z<=cz+1;z++)for(int y=cy-1;y<=cy+1;y++)for(int x=cx-1;x<=cx+1;x++){if(x<0||y<0||z<0||x>=GX_||y>=GY_||z>=GZ_)continue;int q=(z*GY_+y)*GX_+x;
      for(int i=ghead[q];i<ghead[q+1];i++){int o=glist[i];int ko=o/SLP;int act=sactive(ko)&&S1.fr[o];if(act&&o<=p)continue;if(o==p)continue;V3 d=sub(S1.x[o],a);if(dot(d,d)>R2)continue;
        if(ko==k){int la=p%SLP,lb=o%SLP;int ja=la%SNY,jb=lb%SNY,ia=(la/SNY)%SNX,ib_=(lb/SNY)%SNX,ka=la/(SNY*SNX),kb=lb/(SNY*SNX);if(abs(ja-jb)<=1&&abs(ia-ib_)<=1&&abs(ka-kb)<=1)continue;}
        if(npair<600000){pa_[npair]=p;pb_[npair]=o;npair++;}}}}
}
static void sand_step(void){
  const int SUB=14;float dt=DT/SUB;Rng*r=&S1.r;float tf=fcount*DT;
  for(int k=0;k<S1.n;k++)if(sactive(k)){S1.age[k]+=DT;}
  float vb=PRM[20]*sstep(0,1.2f,tf)*(1-.0f*tf);float bd=vb*DT;S1.belt+=bd;
  for(int k=0;k<S1.n;k++)if(S1.state[k]==3)for(int p=k*SLP;p<(k+1)*SLP;p++)S1.x[p].y-=bd;
  for(int i=0;i<CR.n;i++)if(CR.c[i].still>.35f)CR.c[i].p.y-=bd;
  sand_pairs();
  float g=-PRM[1];int nc=S1.n-1;
  for(int s=0;s<SUB;s++){float t=tf+s*dt;int k=curcut(t);Cut*c=&S1.cut[k];float t1=t+dt;
    // block advance ------------------------------------------------------
    float ta=c->t0+c->down+c->dwell+c->rise*.9f;float adv0=S1.adv;
    if(k+2<=S1.n){float q=ease((t1-ta)/c->adv);S1.adv=mixf(S1.d[k+1],S1.d[k+2],t1>ta?q:0);if(t1<ta)S1.adv=S1.d[k+1];}
    if(k==nc-1&&t1>S1.trel){ // finale: the pusher shoves the last piece off the edge
      if(S1.state[S1.n-1]==0){S1.state[S1.n-1]=2;for(int p=(S1.n-1)*SLP;p<S1.n*SLP;p++){S1.fr[p]=1;S1.v[p]=v3(0,-2,0);}emit(t1,E_THUMP,0,.35f,0,0);}
      S1.push=.55f*ease((t1-S1.trel)/.5f);}
    float dadv=S1.adv-adv0;if(dadv>0){float rate=dadv*WB*60;int m=(int)(rate+rf(r));for(int i=0;i<m;i++)emit(t+rf(r)*dt,E_SLIDE,rr(r,-WB/2,WB/2),dadv/dt*.1f*rr(r,.5f,1.4f),0,0);}
    for(int j=0;j<S1.n;j++)if(S1.state[j]==0&&dadv!=0)for(int p=j*SLP;p<(j+1)*SLP;p++)S1.x[p].y-=dadv;
    // blade --------------------------------------------------------------
    float xo;float z0=zedge(c,t,0,&xo),z1=zedge(c,t1,0,&xo);float u=t1-c->t0;int cutting=u>0&&u<c->down+c->dwell;float vz=(z1-z0)/dt;
    if(cutting&&S1.state[k]==0&&z1-fabsf(c->tilt)*WB*.5f<HB){S1.state[k]=1;S1.age[k]=0;emit(t1,E_BLADE,-c->dir*WB*.5f*.8f,.5f,c->dir,k);}
    if(cutting&&S1.state[k]==1){
      // every little stretch of blade edge that passes through sand this sub-step breaks grains free
      float area=0;int nb=16;for(int b=0;b<nb;b++){float x=(-.5f+(b+.5f)/nb)*WB;float a=z0+c->dir*c->tilt*x,e=z1+c->dir*c->tilt*x;float hi=fminf(a,HB),lo=fmaxf(e,0);if(hi>lo)area+=(hi-lo)*WB/nb;}
      if(area>0){float dens=PRM[2];int m=(int)(area*dens+rf(r));for(int i=0;i<m;i++){for(int tr=0;tr<8;tr++){float x=rr(r,-WB/2,WB/2);float z=mixf(z0,z1,.5f)+c->dir*c->tilt*x;if(z<HB&&z>0){float body=1+.9f*fbm(x*1.7f,z*1.9f,k*2.7f,2);emit(t+rf(r)*dt,E_CUT,x,clampf(fabsf(vz)*.28f,.25f,1.6f)*body*rr(r,.55f,1.45f),z/HB,k);break;}}}
        if(rf(r)<area*9){float x=rr(r,-WB/2,WB/2);float z=z1+c->dir*c->tilt*x;if(z<HB&&z>0){float cc[3];sand_col(x+WB/2,z,S1.d[k+1],cc);int one=rf(r)<.72f;add_crumb(v3(x,-S1.th[k]-.04f*rf(r),z-.03f),v3(rr(r,-3,3),rr(r,-13,-3),rr(r,-4,6)),one?GSP*rr(r,.5f,.8f):rr(r,.028f,.065f),cc[0],cc[1],cc[2],rnd(r),GSP);}}}
      int base=k*SLP;int left=0;for(int p=base;p<base+SLP;p++){if(!S1.fr[p]){V3 a=S1.x[p];if(z1+c->dir*c->tilt*a.x<a.z)S1.fr[p]=1;else left++;}}
      if(!left){S1.state[k]=2;S1.age[k]=0;emit(t1,E_THUMP,c->dir*WB*.3f,.55f,1,k);
        for(int i=0;i<26;i++){float x=rr(r,-WB/2,WB/2);float cc[3];sand_col(x+WB/2,.1f,S1.d[k+1],cc);add_crumb(v3(x,-S1.th[k]*rf(r),rr(r,-.02f,.08f)),v3(rr(r,-5,5),rr(r,-16,-2),rr(r,-6,3)),i<14?GSP*.65f:rr(r,.03f,.085f),cc[0],cc[1],cc[2],rnd(r),GSP);}}
    }
    // predict --------------------------------------------------------------
    for(int j=0;j<S1.n;j++)if(sactive(j)){int base=j*SLP;float yf=-(S1.adv-S1.d[j+1]);int isc=(j==k&&u<c->down+c->dwell+c->rise);
      if(j==S1.n-1)yf=-S1.push;
      for(int p=base;p<base+SLP;p++){q1[p]=S1.x[p];if(!S1.fr[p])continue;V3*v=&S1.v[p];v->z+=g*dt;float dm=1-.9f*dt;v->x*=dm;v->y*=dm;v->z*=dm;S1.x[p]=mad(S1.x[p],*v,dt);
        V3*a=&S1.x[p];
        if(isc&&fabsf(a->x-xo)<3.9f){float ze=z1+c->dir*c->tilt*a->x;if(a->z>ze-.02f){float wdg=.045f+fminf(.11f,fmaxz(a->z-ze)*.16f);float lim=-wdg-PR*.55f;if(a->y>lim)a->y=lim;}}
        if(a->z>-.02f&&a->z<HB+.2f&&fabsf(a->x)<WB/2+.15f&&a->y>yf-PR*.5f)a->y=yf-PR*.5f;   // standing block behind the slice
      }}
    // cohesive, plastic, breakable bonds ------------------------------------
    float yld=PRM[3],creep=PRM[4],brk=PRM[5],stf=PRM[6];
    for(int it=0;it<2;it++)for(int j=0;j<S1.n;j++)if(sactive(j)){V3*X=S1.x+j*SLP;uint8_t*fr=S1.fr+j*SLP;float*L=S1.L[j];
      for(int b=0;b<nbond;b++){float l0=L[b];if(l0<=0)continue;int i=bond[b].a,o=bond[b].b;float wa=fr[i],wb=fr[o];if(wa+wb==0)continue;V3 d=sub(X[o],X[i]);float l=len(d);if(l<1e-5f)continue;
        float e=l/l0-1;if(it==1){if(e>yld)L[b]=l0*(1+(e-yld)*creep);else if(e<-yld*1.6f)L[b]=l0*(1+(e+yld*1.6f)*creep*.8f);
          float r0=sqrtf(bond[b].dx*bond[b].dx+bond[b].dz*bond[b].dz+bond[b].dy*bond[b].dy*S1.th[j]*S1.th[j]*.25f);if(l>r0*brk){L[b]=0;if(rf(r)<.5f)emit(t+rf(r)*dt,E_CRK,X[i].x,rr(r,.3f,1),0,j);continue;}if(L[b]<r0*.62f)L[b]=r0*.62f;}
        float m=stf*(l-l0)/(l*(wa+wb));X[i]=mad(X[i],d,m*wa);X[o]=mad(X[o],d,-m*wb);}}
    // contacts ---------------------------------------------------------------
    float D=2*PR*.96f;
    for(int i=0;i<npair;i++){int a=pa_[i],b=pb_[i];V3 d=sub(S1.x[b],S1.x[a]);float l2=dot(d,d);if(l2>=D*D)continue;int kb=b/SLP;float wb=(sactive(kb)&&S1.fr[b])?1:0;float l=sqrtf(l2)+1e-6f;float m=(D-l)/(l*(1+wb));
      V3 ra=sub(S1.x[a],q1[a]);V3 rb=wb?sub(S1.x[b],q1[b]):S1.state[b/SLP]==3?v3(0,-vb*dt,0):v3(0,0,0);V3 rel=sub(ra,rb);V3 n=mul(d,1/l);float vn=dot(rel,n)/dt;
      if(vn>9&&S1.con[a]<=0){float in=vn*.02f;emit(t+rf(r)*dt,E_LAND,S1.x[a].x,in*rr(r,.6f,1.3f),0,a/SLP);S1.con[a]=.12f;int j=a/SLP;if(!S1.thumped[j]&&S1.state[j]==2){S1.thumped[j]=1;emit(t,E_THUMP,S1.x[a].x*.5f,.9f,2,j);}}
      S1.x[a]=mad(S1.x[a],d,-m*.8f);if(wb)S1.x[b]=mad(S1.x[b],d,m*.8f);
      V3 tn=sub(rel,mul(n,dot(rel,n)));float fr=.55f/(1+wb);S1.x[a]=mad(S1.x[a],tn,-fr);if(wb)S1.x[b]=mad(S1.x[b],tn,fr);}
    for(int j=0;j<S1.n;j++)if(sactive(j))for(int p=j*SLP;p<(j+1)*SLP;p++){if(!S1.fr[p])continue;V3*a=&S1.x[p];if(S1.con[p]>0)S1.con[p]-=dt;
        if(a->z<-HP+PR*.6f){float vn=-S1.v[p].z;if(vn>9&&S1.con[p]<=0){emit(t+rf(r)*dt,E_LAND,a->x,vn*.02f*rr(r,.6f,1.3f),1,j);S1.con[p]=.12f;if(!S1.thumped[j]){S1.thumped[j]=1;emit(t,E_THUMP,a->x*.5f,1.f,2,j);}}a->z=-HP+PR*.6f;a->x+=(q1[p].x-a->x)*.8f;a->y+=(q1[p].y-vb*dt-a->y)*.8f;}
        if(a->z<-.0f&&a->y>-PR*.5f&&fabsf(a->x)<3.4f){a->y=-PR*.5f;a->z+=(q1[p].z-a->z)*.25f;}
        V3 v=mul(sub(*a,q1[p]),1/dt);float sp=len(v);if(sp>60)v=mul(v,60/sp);S1.v[p]=v;}
    // internal friction of the sand: neighbours drag each other along
    float vis=PRM[7];for(int j=0;j<S1.n;j++)if(sactive(j)){V3*V=S1.v+j*SLP;uint8_t*fr=S1.fr+j*SLP;float*L=S1.L[j];for(int b=0;b<nbond;b++)if(L[b]>0){int i=bond[b].a,o=bond[b].b;if(!fr[i]||!fr[o])continue;V3 d=mul(sub(V[o],V[i]),vis);V[i]=add(V[i],d);V[o]=sub(V[o],d);}}
  }
  // sleep, deformation gradients ------------------------------------------------
  int act=0;for(int j=0;j<S1.n;j++)if(S1.state[j]==2)act++;
  for(int j=0;j<S1.n;j++)if(S1.state[j]==2){float mx=0;for(int p=j*SLP;p<(j+1)*SLP;p++){float s=dot(S1.v[p],S1.v[p]);mx+=s;}mx=sqrtf(mx/SLP);if((S1.age[j]>2.2f&&mx<.35f+vb)||(act>4&&S1.age[j]>4)){S1.state[j]=3;act--;for(int p=j*SLP;p<(j+1)*SLP;p++)S1.v[p]=v3(0,0,0);}}
  for(int j=0;j<S1.n;j++)if(sactive(j)){static float A[SLP][9],B[SLP][6];memset(A,0,sizeof A);memset(B,0,sizeof B);float hy=S1.th[j]/2;V3*X=S1.x+j*SLP;
    for(int b=0;b<nbond;b++)if(S1.L[j][b]>0){int i=bond[b].a,o=bond[b].b;V3 d=sub(X[o],X[i]);float R[3]={bond[b].dx,bond[b].dy*hy,bond[b].dz};float D[3]={d.x,d.y,d.z};for(int e=0;e<2;e++){int q=e?o:i;for(int m=0;m<3;m++)for(int n=0;n<3;n++)A[q][m*3+n]+=D[m]*R[n];B[q][0]+=R[0]*R[0];B[q][1]+=R[0]*R[1];B[q][2]+=R[0]*R[2];B[q][3]+=R[1]*R[1];B[q][4]+=R[1]*R[2];B[q][5]+=R[2]*R[2];}}
    for(int p=0;p<SLP;p++){float*F=S1.F[j*SLP+p];float lam=.012f;for(int m=0;m<9;m++)A[p][m]+=lam*F[m];float a=B[p][0]+lam,b=B[p][1],c=B[p][2],d=B[p][3]+lam,e=B[p][4],f=B[p][5]+lam;float i0=d*f-e*e,i1=c*e-b*f,i2=b*e-c*d,det=1/(a*i0+b*i1+c*i2);float I[9]={i0*det,i1*det,i2*det,i1*det,(a*f-c*c)*det,(b*c-a*e)*det,i2*det,(b*c-a*e)*det,(a*d-b*b)*det};
      for(int m=0;m<3;m++)for(int n=0;n<3;n++){float v=A[p][m*3]*I[n]+A[p][m*3+1]*I[3+n]+A[p][m*3+2]*I[6+n];F[m*3+n]=clampf(v,-1.8f,1.8f);}}
  }
  // crumbs ------------------------------------------------------------------------
  float cd=DT/3;for(int i=0;i<CR.n;i++){Crumb*c=&CR.c[i];c->op=c->p;if(c->still>.35f){c->op.y+=bd;if(c->p.y<-15)c->alive=0;continue;}
    for(int s=0;s<3;s++){c->v.z+=g*cd;c->p=mad(c->p,c->v,cd);float rad=c->r*.85f;int hit=0;V3 n=v3(0,0,0);
      if(c->p.z<-HP+rad){c->p.z=-HP+rad;n=v3(0,0,1);hit=1;}
      if(c->p.y>-rad&&c->p.z<rad&&fabsf(c->p.x)<3.4f){if(c->p.z>-.12f){c->p.z=rad;n=v3(0,0,1);}else{c->p.y=-rad;n=v3(0,-1,0);}hit=1;}
      int q=gcell(c->p);int cx=q%GX_,cy=(q/GX_)%GY_,cz=q/(GX_*GY_);float R=PR+rad*.8f;
      for(int z=cz-1;z<=cz+1;z++)for(int y=cy-1;y<=cy+1;y++)for(int x=cx-1;x<=cx+1;x++){if(x<0||y<0||z<0||x>=GX_||y>=GY_||z>=GZ_)continue;int cc=(z*GY_+y)*GX_+x;for(int m=ghead[cc];m<ghead[cc+1];m++){int o=glist[m];if(!S1.fr[o])continue;V3 d=sub(c->p,S1.x[o]);float l2=dot(d,d);if(l2<R*R&&l2>1e-8f){float l=sqrtf(l2);n=mul(d,1/l);c->p=mad(S1.x[o],n,R);hit=1;V3 rel=S1.v[o];c->v=add(mul(c->v,.8f),mul(rel,.2f));}}}
      if(hit){if(n.z>.5f&&c->p.z<-HP+rad+.05f)c->v.y+=vb;float vn=dot(c->v,n);if(vn<0){if(vn<-14&&c->land<=0&&c->n>1){emit(fcount*DT+s*cd,E_TICK,c->p.x,-vn*c->r*.25f,0,0);c->land=.1f;}c->v=mad(c->v,n,-vn*1.12f);}V3 vt=sub(c->v,mul(n,dot(c->v,n)));c->v=mad(c->v,vt,-.22f);if(n.z>.5f&&c->p.z<-HP+rad+.05f)c->v.y-=vb;}
      if(c->land>0)c->land-=cd;}
    roll_crumb(c,DT);if(len(v3(c->v.x,c->v.y+(c->p.z<-HP+.3f?vb:0),c->v.z))<1.6f&&(c->p.z<-HP+.3f||c->p.y>0))c->still+=DT;else c->still=0;}
}
// ---- rendering side: skin the grains to the lattice ----
static float Fn[SLP][9];
static void skin_slab(int k,int part0,int part1){
  int base=k*SLP;float hy=S1.th[k]/2;for(int p=0;p<SLP;p++){float*F=S1.F[base+p],*G=Fn[p];G[0]=F[4]*F[8]-F[5]*F[7];G[1]=F[5]*F[6]-F[3]*F[8];G[2]=F[3]*F[7]-F[4]*F[6];G[3]=F[2]*F[7]-F[1]*F[8];G[4]=F[0]*F[8]-F[2]*F[6];G[5]=F[1]*F[6]-F[0]*F[7];G[6]=F[1]*F[5]-F[2]*F[4];G[7]=F[2]*F[3]-F[0]*F[5];G[8]=F[0]*F[4]-F[1]*F[3];}
  int cnt[4]={sge[k],sgf[k],sgb[k],sgi[k]};int o0=sg0[k];int nk=(SNX-1)*(SNZ-1)*4;
  for(int part=0;part<4;part++){if(part>=part0&&part<part1){int*G=ggrp[k]+part*(nk+1);
      for(int g=0;g<nk;g++){int a=G[g],b=G[g+1];if(a==b)continue;int ce=g>>2,ox_=g&1,oz_=(g>>1)&1;int ix=ce%(SNX-1),iz=ce/(SNX-1);int pc[8];V3 xc[8],Xr[8];for(int c=0;c<8;c++){int i=ix+(c&1),q=iz+((c>>1)&1),j=(c>>2)&1;pc[c]=PI_(i,j,q);xc[c]=S1.x[base+pc[c]];Xr[c]=v3((i+.5f)*SP,(j+.5f)*hy,(q+.5f)*SP);}
        float cn[2][8];for(int j=0;j<2;j++){int nn=ox_+oz_*2+j*4;for(int c=0;c<8;c++){float l=len(sub(xc[c],xc[nn])),l0=len(sub(Xr[c],Xr[nn]));cn[j][c]=c==nn?1:1-sstep(1.45f,1.95f,l/l0);}}
        int n=b-a;int s=o0+a;float X[n],Y[n],Z[n],Nx[n],Ny[n],Nz[n],Wt[n];memset(X,0,n*4);memset(Y,0,n*4);memset(Z,0,n*4);memset(Nx,0,n*4);memset(Ny,0,n*4);memset(Nz,0,n*4);memset(Wt,0,n*4);
        const float*U=ru+s,*V=rv+s,*Q=rw+s;
        for(int c=0;c<8;c++){const float*F=S1.F[base+pc[c]],*N=Fn[pc[c]];V3 x0=xc[c],R=Xr[c];int cu=c&1,cv=(c>>1)&1,cw=(c>>2)&1;float c0=cn[0][c],c1=cn[1][c];
#pragma GCC ivdep
          for(int i=0;i<n;i++){float a_=U[i]/SP-.5f-ix,b_=V[i]/SP-.5f-iz,d_=Q[i]/hy-.5f;a_=a_<0?0:a_>1?1:a_;b_=b_<0?0:b_>1?1:b_;d_=d_<0?0:d_>1?1:d_;float w=(cu?a_:1-a_)*(cv?b_:1-b_)*(cw?d_:1-d_)*(d_<.5f?c0:c1)+1e-7f;
            float dx=U[i]-R.x,dy=Q[i]-R.y,dz=V[i]-R.z;X[i]+=w*(x0.x+F[0]*dx+F[1]*dy+F[2]*dz);Y[i]+=w*(x0.y+F[3]*dx+F[4]*dy+F[5]*dz);Z[i]+=w*(x0.z+F[6]*dx+F[7]*dy+F[8]*dz);
            u32 q=rn0[s+i];float nx=(float)((int)(q<<24)>>24),ny=(float)((int)(q<<16)>>24),nz=(float)((int)(q<<8)>>24);
            Nx[i]+=w*(N[0]*nx+N[1]*ny+N[2]*nz);Ny[i]+=w*(N[3]*nx+N[4]*ny+N[5]*nz);Nz[i]+=w*(N[6]*nx+N[7]*ny+N[8]*nz);Wt[i]+=w;}}
#pragma GCC ivdep
        for(int i=0;i<n;i++){float iw=1/Wt[i];gx[s+i]=X[i]*iw;gy[s+i]=Y[i]*iw;gz[s+i]=Z[i]*iw;float l=127/sqrtf(Nx[i]*Nx[i]+Ny[i]*Ny[i]+Nz[i]*Nz[i]+1e-9f);int a_=(int)(Nx[i]*l),b_=(int)(Ny[i]*l),c_=(int)(Nz[i]*l);gn[s+i]=(a_&255)|((b_&255)<<8)|((c_&255)<<16)|(rn0[s+i]&0xff000000u);}
      }}
    o0+=cnt[part];}
}
static void rigid_slab(int k,int part0,int part1){float dy=S1.d[k]-S1.adv;int cnt[3]={sge[k],sgf[k],sgb[k]};int o=sg0[k];for(int p=0;p<3;p++){if(p>=part0&&p<part1){
#pragma GCC ivdep
  for(int i=o;i<o+cnt[p];i++){gx[i]=ru[i]-WB/2;gy[i]=rw[i]+dy;gz[i]=rv[i];gn[i]=rn0[i];}}o+=cnt[p];}}
static int warm_sand=1;static int crb0;
static V3 obx0;static float obz=1e9f,obt;
static void addbat(int a,int n,float r,int dyn){if(n>0&&nbat<4096){Batch b={a,n,r,dyn,1};bat[nbat++]=b;}}
static void setdyn(int a,int n,int on){if(on)for(int i=a;i<a+n;i++)gc[i]|=1u<<24;else for(int i=a;i<a+n;i++)gc[i]&=0xffffffu;}
static float sbelt[MAXSL],belt_d;
static void sand_scene(void){ // called after sand_step for the frame about to be drawn
  float t=(fcount-.5f)*DT;nbat=0;nt=0;int k=curcut(t);Cut*c=&S1.cut[k];float GR=GSP*.80f;static float lb;belt_d=warm_sand?0:S1.belt-lb;lb=S1.belt;belt=S1.belt;pbelt=belt-belt_d;
  for(int j=0;j<S1.n;j++){int n0=sge[j],n1=sgf[j],n2=sgb[j],fa=n0+n1+n2,all=fa+sgi[j],o=sg0[j];int st=S1.state[j];
    if(st==0){int front=(j==0)||(S1.state[j-1]!=0);int m=front?n0+n1:n0;if(j==S1.n-1&&0)m=all;
      if(sand_lastadv[j]!=S1.adv||warm_sand||sand_static[j]!=10+front){memcpy(gox+o,gx+o,m*4);memcpy(goy+o,gy+o,m*4);memcpy(goz+o,gz+o,m*4);rigid_slab(j,0,front?2:1);if(warm_sand||sand_static[j]!=10+front){memcpy(gox+o,gx+o,m*4);memcpy(goy+o,gy+o,m*4);memcpy(goz+o,gz+o,m*4);}setdyn(o,m,1);sand_static[j]=10+front;sand_lastadv[j]=S1.adv;}
      else if(sand_static[j]<20&&sand_static[j]>=10){memcpy(goy+o,gy+o,m*4);}
      addbat(o,m,GR,1);
    }else if(st==1||st==2){if(sand_static[j]!=2||warm_sand){skin_slab(j,0,4);memcpy(gox+o,gx+o,all*4);memcpy(goy+o,gy+o,all*4);memcpy(goz+o,gz+o,all*4);setdyn(o,all,1);sand_static[j]=2;}
      else{memcpy(gox+o,gx+o,all*4);memcpy(goy+o,gy+o,all*4);memcpy(goz+o,gz+o,all*4);skin_slab(j,0,4);}
      addbat(o,fa,GR,1);addbat(o+fa,all-fa,GR*2.0f,1);
    }else{float cy=S1.x[j*SLP+SLP/2].y;if(cy<-17)continue;if(sand_static[j]!=3){skin_slab(j,0,4);setdyn(o,all,1);sand_static[j]=3;sbelt[j]=S1.belt;}
      float d=S1.belt-sbelt[j];sbelt[j]=S1.belt;for(int i=o;i<o+all;i++)gy[i]-=d;memcpy(gox+o,gx+o,all*4);memcpy(goz+o,gz+o,all*4);float bs=belt_d;for(int i=o;i<o+all;i++)goy[i]=gy[i]+bs;addbat(o,fa,GR,1);addbat(o+fa,all-fa,GR*2.0f,1);}
  }
  // crumbs
  int b=ng;for(int i=0;i<CR.n;i++){Crumb*q=&CR.c[i];if(!q->alive)continue;int m=crumb_grains(q,b,GSP);b+=m;if(b>MAXG-40000)break;}addbat(ng,b-ng,GR,1);
  // blade with sand stuck to it
  float xo;float z=zedge(c,t,0,&xo);float ang=c->dir*c->tilt;if(k==S1.n-2){float lift=ease((t-c->t0-c->down-c->dwell-c->rise*.6f)/1.2f)*7;z+=lift;}
  // blend blade tilt between cuts so it swings smoothly
  {float u=(t-(c->t0+c->down+c->dwell))/(c->rise+c->adv+.05f);if(u>0&&k+1<S1.n-1){Cut*n=&S1.cut[k+1];float q=ease(u);ang=mixf(ang,n->dir*n->tilt,q);float xn=-n->dir*.65f;xo=mixf(c->dir*.65f,xn,q);
      float zn;float dum;zn=zedge(n,n->t0,0,&dum);float q2=ease((u-.55f)/.45f);z=mixf(z,zn,q2);}}
  float ca=cosf(ang),sa=sinf(ang);Fr f={v3(xo,-.005f,z),{ca,0,sa},{0,1,0},{-sa,0,ca}};static Fr g;if(warm_sand)g=f;steelT=f.a;
  {float hw=2.95f,bt=.055f,bh=.40f,top=5.1f;int o=1;V3 n0=norm(v3(0,-1,-.16f)),n1=norm(v3(0,1,-.16f)),Y=v3(0,1,0),mY=v3(0,-1,0);
    quad(&f,&g,v3(-hw,0,0),v3(hw,0,0),v3(hw,-bt,bh),v3(-hw,-bt,bh),n0,n0,n0,n0,v3(0,0,0),2);quad(&f,&g,v3(-hw,0,0),v3(hw,0,0),v3(hw,bt,bh),v3(-hw,bt,bh),n1,n1,n1,n1,v3(0,0,0),2);
    quad(&f,&g,v3(-hw,-bt,bh),v3(hw,-bt,bh),v3(hw,-bt,top),v3(-hw,-bt,top),mY,mY,mY,mY,v3(0,0,0),o);quad(&f,&g,v3(-hw,bt,bh),v3(hw,bt,bh),v3(hw,bt,top),v3(-hw,bt,top),Y,Y,Y,Y,v3(0,0,0),o);
    V3 X=v3(1,0,0),mX=v3(-1,0,0);quad(&f,&g,v3(hw,-bt,0),v3(hw,bt,0),v3(hw,bt,top),v3(hw,-bt,top),X,X,X,X,v3(0,0,0),o);quad(&f,&g,v3(-hw,-bt,0),v3(-hw,bt,0),v3(-hw,bt,top),v3(-hw,-bt,top),mX,mX,mX,mX,v3(0,0,0),o);
    // grip: a rounded bar (superellipse section) with domed ends
    int nr=28,nl=26;float gl=hw+.12f;for(int i=0;i<nl;i++)for(int j=0;j<nr;j++){V3 P[4],N[4];for(int q=0;q<4;q++){int a=i+(q==1||q==2),e=j+(q>=2);float u=-1+2.f*a/nl;float au=fabsf(u);float sc=sqrtf(sqrtf(fmaxz(1-powf(au,14))));if(a==0||a==nl)sc=0;float th=2*PI*e/nr;float cy=cosf(th),sy=sinf(th);float ry=.42f*sc*(1+.06f*cosf(u*PI)),rz=.60f*sc*(1+.05f*cosf(u*PI));float pw=.8f;float yy=copysignf(powf(fabsf(cy),pw),cy)*ry,zz=copysignf(powf(fabsf(sy),pw),sy)*rz;P[q]=v3(u*gl,yy,top+.38f+zz);float ex=au>.88f?copysignf((au-.88f)/.12f,u):0;N[q]=norm(v3(ex*1.4f,cy/.42f*.5f,sy/.60f*.5f));}
        quad(&f,&g,P[0],P[1],P[2],P[3],N[0],N[1],N[2],N[3],v3(0,0,0),5);}
    for(int s_=-1;s_<=1;s_+=2){Fr a=f,e=g;bevbox(&a,&e,v3(s_*1.5f-.16f,-.43f,top+.26f),v3(s_*1.5f+.16f,-.40f,top+.58f),.08f,.01f,.01f,v3(0,0,0),2);}}
  int done=k+(t>c->t0+c->down*.5f);int ns=700*done;if(ns>9000)ns=9000;int bb=b;for(int i=0;i<ns&&bb<MAXG-10;i++){u32 h=hash1(i*77+5),h2=hash1(h);float x=(h01(h)-.5f)*WB*1.02f;float e=h01(h2);float zz=e*e*e*2.6f+.02f+.5f*fmaxz(fbm(x*2.2f,1,3,2))*h01(hash1(h2+1));int side=(h2&1);float y=(side?1:-1)*(zz<.42f?.055f*zz/.42f:.055f);if(vnoise(x*4,zz*3,side)<.0f)continue;V3 p=fp(&f,v3(x,y,zz)),q=fp(&g,v3(x,y,zz));gx[bb]=p.x;gy[bb]=p.y;gz[bb]=p.z;gox[bb]=q.x;goy[bb]=q.y;goz[bb]=q.z;gn[bb]=packn(v3(0,side?1:-1,.1f),h);float cc[3];sand_col(x+WB/2,clampf(zz*.5f+h01(hash1(h+9))*HB*.6f,0,HB),S1.d[k]-.01f*(i&15),cc);gc[bb]=packc(cc[0],cc[1],cc[2],1);bb++;}
  addbat(b,bb-b,GSP*.6f,1);g=f;
  // grains scattered on plinth and table, more as cutting goes on
  static int scat0=0;if(!scat0||1){int m=0;int want=900;for(int i=0;i<want&&bb+m<MAXG-10;i++){u32 h=hash1(i*131+77),h2=hash1(h+3),h3=hash1(h2+5);float a=h01(h)*2*PI,rad=2.2f+4.5f*h01(h2)*h01(h3)*1.4f;float x=(h01(h)-.5f)*11*(.4f+.6f*h01(h3)),y=fmodf(h01(h2)*34-S1.belt,34);if(y<0)y+=34;y=-y;y=-34-y;if(y<-16||y>-.05f)continue;int o=bb+m;gx[o]=x;gy[o]=y;gz[o]=-HP+GSP*.5f;gn[o]=packn(v3(0,0,1),h);float cc[3];sand_col(h01(h2)*WB,h01(h3)*HB,S1.d[k],cc);gc[o]=packc(cc[0],cc[1],cc[2],1);gox[o]=x;goy[o]=y+belt_d;goz[o]=gz[o];m++;}addbat(bb,m,GSP*.72f,0);bb+=m;}
  // plinth, pusher
  Fr id=ident(v3(0,0,0));bevbox(&id,&id,v3(-3.4f,0,-HP-.2f),v3(3.4f,16,-.0f),.06f,.06f,0,v3(0,0,0),3);
  static float opy=0;float py=S1.d[S1.n]-S1.adv;if(S1.state[S1.n-1])py=-S1.push+.0f;Fr pf=ident(v3(0,py,0)),po=ident(v3(0,warm_sand?py:opy,0));bevbox(&pf,&po,v3(-WB/2-.25f,.01f,.02f),v3(WB/2+.25f,.62f,HB*.86f),.07f,.07f,.03f,v3(0,0,0),4);
  Fr rod=ident(v3(0,py,0)),ro=ident(v3(0,warm_sand?py:opy,0));bevbox(&rod,&ro,v3(-.3f,.62f,HB*.3f),v3(.3f,14,HB*.3f+.6f),.1f,.1f,.1f,v3(0,0,0),4);opy=py;
  warm_sand=0;
}
static void sand_camera(float t){
  float q=ease(t/60);float az=PRM[10]+PRM[11]*(q-.5f)+.018f*osc(t,.21f,1),el=PRM[12]+PRM[13]*(q-.5f)+.012f*osc(t,.17f,2);float D=33+.4f*osc(t,.13f,0)-1.2f*q;float px=PRM[14]*(1+.05f*sinf(q*PI));
  V3 T=v3(PRM[15]+.06f*osc(t,.23f,.5f),PRM[16],PRM[17]+.05f*osc(t,.19f,1.2f));V3 C=add(T,v3(D*cosf(el)*sinf(az),-D*cosf(el)*cosf(az),D*sinf(el)));cam=lookat(C,T,px*D,W/2.f,H/2.f);
  K.focus=dot(sub(v3(0,-.4f,1.0f),C),cam.F);K.pool=v3(0,-2,0);
}

// ---------------- format 2: scored soap, shaved off in tiny cubes with a ribbon tool ----------------
#define HAVE_SOAP 1
#define SN 15
#define SKMAX 6
#define SMMAX 8
#define MAXCB (SN*SKMAX*SMMAX)
#define SS .34f
#define SHP 2.5f
typedef struct{float a,b,c,d;}Q4;
typedef struct{V3 x,v,w,ox;Q4 q,oq;int st,land;float still,cool;float hit;}Cube;   // hit = seconds since it was cut free
typedef struct{float t0,dur,turn;int dir,row,lay;}Stroke;
static struct{int K,M,ns;Stroke s[64];Cube c[MAXCB];float adv;int done;Rng r;float freeT[MAXCB];float tool[6];}S2;
static int warm_soap=1;
static inline int cid(int i,int j,int k){return (j*S2.K+k)*SN+i;}   // column i, row j (0=front), layer k (0=top)
static inline V3 qrot(Q4 q,V3 v){V3 u=v3(q.b,q.c,q.d);V3 t=mul(cross(u,v),2);return add(add(v,mul(t,q.a)),cross(u,t));}
static inline V3 qinv(Q4 q,V3 v){Q4 r={q.a,-q.b,-q.c,-q.d};return qrot(r,v);}
static inline Q4 qnorm(Q4 q){float l=1/sqrtf(q.a*q.a+q.b*q.b+q.c*q.c+q.d*q.d);Q4 r={q.a*l,q.b*l,q.c*l,q.d*l};return r;}
static inline Q4 qadd(Q4 q,V3 w){Q4 r={q.a-.5f*(w.x*q.b+w.y*q.c+w.z*q.d),q.b+.5f*(w.x*q.a+w.y*q.d-w.z*q.c),q.c+.5f*(w.y*q.a+w.z*q.b-w.x*q.d),q.d+.5f*(w.z*q.a+w.x*q.c-w.y*q.b)};return qnorm(r);}
static V3 barpos(int i,int j,int k){return v3((i+.5f-SN*.5f)*SS,(j+.5f)*SS,(S2.K-k-.5f)*SS);}
// tool position along a stroke: eased run-in/out, steady middle with a little hand variation
static float toolx(const Stroke*s,float t){float u=(t-s->t0)/s->dur;float e=SN*SS*.5f+.34f;float q;if(u<0)q=0;else if(u>1)q=1;else q=.80f*u+.20f*(u*u*(3-2*u))+.006f*sinf(u*19+s->lay*1.7f+s->row)*u*(1-u)*4;return s->dir*(-e+2*e*q);}
static int curstroke(float t){int k=0;while(k<S2.ns-1&&t>=S2.s[k+1].t0)k++;return k;}
static void soap_init(int seed){
  memset(&S2,0,sizeof S2);memset(&CR,0,sizeof CR);S2.r.s=seed*7654321ull+5;Rng*r=&S2.r;for(int i=0;i<8;i++)rnd(r);S2.K=(int)PRM[0];S2.M=(int)PRM[1];S2.ns=S2.K*S2.M;
  float w[64],tw[64],tot=0;for(int s=0;s<S2.ns;s++){w[s]=rr(r,.92f,1.10f);if(s>=S2.ns*.42f&&s<S2.ns*.42f+3)w[s]*=.68f;if(s>=S2.ns-1)w[s]*=1.35f;tw[s]=.17f;if(s%S2.K==S2.K-1)tw[s]=.46f;if(s==S2.ns-1)tw[s]=0;tot+=w[s]+tw[s];}
  float span=60.05f,t=-.17f;float k=(span-t)/tot;for(int s=0;s<S2.ns;s++){Stroke*q=&S2.s[s];q->t0=t;q->dur=w[s]*k;q->turn=tw[s]*k;q->dir=s%2?-1:1;q->row=s/S2.K;q->lay=s%S2.K;t+=q->dur+q->turn;}
  for(int j=0;j<S2.M;j++)for(int l=0;l<S2.K;l++)for(int i=0;i<SN;i++){Cube*c=&S2.c[cid(i,j,l)];c->x=c->ox=barpos(i,j,l);c->q.a=c->oq.a=1;}
}
// box contact: point p (world) against cube b; returns depth, outward normal
static inline float boxpen(const Cube*b,V3 p,V3*n){V3 l=qinv(b->q,sub(p,b->x));float h=SS*.5f*.985f;float dx=h-fabsf(l.x),dy=h-fabsf(l.y),dz=h-fabsf(l.z);if(dx<=0||dy<=0||dz<=0)return 0;
  V3 m;float d;if(dx<dy&&dx<dz){d=dx;m=v3(l.x>0?1:-1,0,0);}else if(dy<dz){d=dy;m=v3(0,l.y>0?1:-1,0);}else{d=dz;m=v3(0,0,l.z>0?1:-1);}*n=qrot(b->q,m);return d;}
static V3 cp0[MAXCB];static Q4 cq0[MAXCB];
#define II (6.f/(SS*SS))
static void push_(Cube*a,V3 ra,V3 d){a->x=add(a->x,d);a->q=qadd(a->q,mul(cross(ra,d),II));}
static void contact(int ia,int ib_,V3 p,V3 n,float d,float dt,float t,float mu,int surf){ // a pushed along n by d; b (or world) along -n
  Cube*a=&S2.c[ia],*b=ib_>=0?&S2.c[ib_]:NULL;V3 ra=sub(p,a->x);V3 rn=cross(ra,n);float wa=1+dot(rn,rn)*II,wb=0;V3 rb=v3(0,0,0);if(b&&b->st==1){rb=sub(p,b->x);V3 q=cross(rb,n);wb=1+dot(q,q)*II;}
  // movement of the contact point over this sub-step
  V3 la=qinv(a->q,ra);V3 pa0=add(cp0[ia],qrot(cq0[ia],la));V3 mv=sub(p,pa0);if(b&&b->st==1){V3 lb=qinv(b->q,rb);V3 pb0=add(cp0[ib_],qrot(cq0[ib_],lb));mv=sub(mv,sub(p,pb0));}
  float vn=-dot(mv,n)/dt;if(vn>9&&a->cool<=0&&a->hit<1.6f){emit(t,E_TOK,a->x.x,vn*.03f,surf,0);a->land++;}
  a->cool=.035f;if(b&&b->st==2&&vn>22&&b->land<9){b->st=1;b->still=0;b->hit=.9f;b->land+=3;cp0[ib_]=b->x;cq0[ib_]=b->q;}
  float s=.75f*d/(wa+wb);V3 im=mul(n,s);V3 tn=sub(mv,mul(n,dot(mv,n)));float tl=len(tn);if(tl>1e-7f){V3 td=mul(tn,1/tl);V3 rt=cross(ra,td);float wt=1+dot(rt,rt)*II+(wb>0?1.5f:0);float f=fminf(tl/wt*.8f,mu*s+tl/wt*.12f);im=mad(im,td,-f);}
  push_(a,ra,im);if(b&&b->st==1)push_(b,rb,mul(im,-1));}
#define CGX 40
#define CGY 40
#define CGZ 26
static int chd[CGX*CGY*CGZ],cnx[MAXCB];
static inline int ccell(V3 p){int x=(int)((p.x+8)/.4f),y=(int)((p.y+11)/.4f),z=(int)((p.z+4)/.4f);x=x<0?0:x>=CGX?CGX-1:x;y=y<0?0:y>=CGY?CGY-1:y;z=z<0?0:z>=CGZ?CGZ-1:z;return (z*CGY+y)*CGX+x;}
static V3 corner_[20];
static void soap_step(void){
  static int init=0;if(!init){int n=0;for(int i=0;i<8;i++)corner_[n++]=v3(i&1?1:-1,i&2?1:-1,i&4?1:-1);for(int a=0;a<3;a++)for(int i=0;i<4;i++){float u=i&1?1:-1,v=i&2?1:-1;corner_[n++]=a==0?v3(0,u,v):a==1?v3(u,0,v):v3(u,v,0);}init=1;}
  const int SUB=10;float dt=DT/SUB;Rng*r=&S2.r;float tf=fcount*DT,g=PRM[2];int N=S2.M*S2.K*SN;
  for(int i=0;i<N;i++){S2.c[i].ox=S2.c[i].x;S2.c[i].oq=S2.c[i].q;}
  // broad phase
  memset(chd,-1,sizeof chd);for(int i=0;i<N;i++)if(S2.c[i].st){int q=ccell(S2.c[i].x);cnx[i]=chd[q];chd[q]=i;}
  static int pr[60000][2];int np=0;float R=SS*1.75f;for(int i=0;i<N;i++)if(S2.c[i].st==1){int q=ccell(S2.c[i].x);int cx=q%CGX,cy=(q/CGX)%CGY,cz=q/(CGX*CGY);for(int z=cz-2;z<=cz+2;z++)for(int y=cy-2;y<=cy+2;y++)for(int x=cx-2;x<=cx+2;x++){if(x<0||y<0||z<0||x>=CGX||y>=CGY||z>=CGZ)continue;for(int o=chd[(z*CGY+y)*CGX+x];o>=0;o=cnx[o]){if(o==i||(S2.c[o].st==1&&o<i))continue;V3 d=sub(S2.c[o].x,S2.c[i].x);if(dot(d,d)<R*R&&np<60000){pr[np][0]=i;pr[np][1]=o;np++;}}}}
  npair=np;
  for(int s=0;s<SUB;s++){float t=tf+s*dt,t1=t+dt;int k=curstroke(t);Stroke*q=&S2.s[k];
    // bar advances one row once its front wall is gone
    int row=q->row;float ad=row*SS;if(q->lay==S2.K-1&&row<S2.M-1){float u=(t1-q->t0-q->dur-.05f)/(q->turn*.75f);ad+=SS*ease(u);}
    float dadv=ad-S2.adv;S2.adv=ad;if(dadv>0){int m=(int)(dadv*260+rf(r));for(int i=0;i<m;i++)emit(t+rf(r)*dt,E_SLIDE,rr(r,-2.4f,2.4f),clampf(dadv/dt*.12f,0,1)*rr(r,.5f,1.4f),1,0);
      for(int i=0;i<N;i++)if(!S2.c[i].st)S2.c[i].x.y-=dadv;}
    // the ribbon pops cubes one by one
    float x0=toolx(q,t),x1=toolx(q,t1);float sp=fabsf(x1-x0)/dt;
    if(t1>q->t0&&t1<q->t0+q->dur){
      float edge=SN*SS*.5f;int in=fabsf(x1)<edge;if(in){int m=(int)(fabsf(x1-x0)*150+rf(r));for(int i=0;i<m;i++)emit(t+rf(r)*dt,E_SCRAPE,x1+rr(r,-.05f,.05f),clampf(sp*.18f,.2f,1.3f)*rr(r,.4f,1.5f)*(1+.6f*vnoise(x1*3,q->lay*3.1f,q->row*2.3f)),0,k);}
      for(int i=0;i<SN;i++){int id=cid(i,q->row,q->lay);Cube*c=&S2.c[id];if(c->st)continue;float cx=c->x.x-q->dir*SS*.12f;if((q->dir>0)?(x1>=cx):(x1<=cx)){float tt=x1!=x0?t+dt*clampf((cx-x0)/(x1-x0),0,1):t1;c->st=1;c->still=0;c->hit=0;S2.done++;S2.freeT[id]=tt;
          c->v=v3(q->dir*rr(r,.5f,5.f),-rr(r,7.f,13.f),rr(r,8.f,15.f));c->w=v3(rr(r,3.f,11.f),rr(r,-4,4),rr(r,-5,5));emit(tt,E_SNAP,c->x.x,rr(r,.65f,1.25f),(float)i/SN,k);if(S2.done==N)emit(tt,E_FINAL,c->x.x,1,0,0);
          int nf=2+(int)(rf(r)*4);for(int f=0;f<nf;f++){V3 p=add(c->x,v3(rr(r,-.5f,.5f)*SS,rr(r,-.5f,.2f)*SS,-SS*.5f));add_crumb(p,v3(rr(r,-7,7),-rr(r,3,15),rr(r,-3,12)),rf(r)<.7f?rr(r,.010f,.018f):rr(r,.022f,.045f),pal[0][0]*1.05f,pal[0][1]*1.05f,pal[0][2]*1.05f,rnd(r),.016f);}}}
    }
    for(int i=0;i<N;i++){Cube*c=&S2.c[i];if(c->st!=1)continue;c->cool-=dt;cp0[i]=c->x;cq0[i]=c->q;c->v.z-=g*dt;c->v=mul(c->v,1-.6f*dt);c->w=mul(c->w,1-1.2f*dt);c->x=mad(c->x,c->v,dt);c->q=qadd(c->q,mul(c->w,dt));}
    float h=SS*.5f*.97f;
    for(int it=0;it<2;it++){
      for(int p=0;p<np;p++){int a=pr[p][0],b=pr[p][1];Cube*A=&S2.c[a],*B=&S2.c[b];V3 d=sub(B->x,A->x);float dd=dot(d,d);if(dd>SS*SS*3)continue;
        {float mind=SS*.975f;if(dd<mind*mind){float l=sqrtf(dd)+1e-6f;int wb=B->st==1;V3 c_=mul(d,(mind-l)/(l*(1+wb))*.8f);A->x=sub(A->x,c_);cp0[a]=mad(cp0[a],c_,-.92f);if(wb){B->x=add(B->x,c_);cp0[b]=mad(cp0[b],c_,.92f);}d=sub(B->x,A->x);}}   // inscribed spheres never overlap, so cubes cannot merge
        for(int e=0;e<20;e++){V3 w=add(A->x,qrot(A->q,mul(corner_[e],h)));V3 n;float pe=boxpen(B,w,&n);if(pe>1e-5f)contact(a,b,w,n,pe,dt,t,.55f,0);}
        for(int e=0;e<20;e++){V3 w=add(B->x,qrot(B->q,mul(corner_[e],h)));V3 n;float pe=boxpen(A,w,&n);if(pe>1e-5f)contact(a,b,w,mul(n,-1),pe,dt,t,.55f,0);}}
      for(int i=0;i<N;i++){Cube*c=&S2.c[i];if(c->st!=1)continue;for(int e=0;e<8;e++){V3 w=add(c->x,qrot(c->q,mul(corner_[e],h)));
          if(w.z<-SHP)contact(i,-1,w,v3(0,0,1),-SHP-w.z,dt,t,.6f,1);
          if(w.y>0&&w.z<0&&fabsf(w.x)<3.3f){if(-w.z<w.y+.02f||w.z>-.1f)contact(i,-1,w,v3(0,0,1),-w.z,dt,t,.45f,2);else contact(i,-1,w,v3(0,-1,0),w.y,dt,t,.3f,2);}
          // standing bar behind the falling cube
          if(w.z>0&&w.z<S2.K*SS&&w.y>0&&fabsf(w.x)<SN*SS*.5f){int cj=(int)((w.y+S2.adv)/SS),ci=(int)((w.x+SN*SS*.5f)/SS),ck=S2.K-1-(int)(w.z/SS);if(cj>=0&&cj<S2.M&&ci>=0&&ci<SN&&ck>=0&&ck<S2.K){int o=cid(ci,cj,ck);if(!S2.c[o].st&&(cj>S2.s[k].row||ck!=S2.s[k].lay)){float ph=w.y-(cj*SS-S2.adv);if(ph>0&&ph<.14f)contact(i,-1,w,v3(0,-1,0),ph,dt,t,.12f,0);else{float pz=(S2.K-ck)*SS-w.z;if(pz>0&&pz<.12f)contact(i,-1,w,v3(0,0,1),pz,dt,t,.1f,0);}}}}
        }}
    }
    for(int i=0;i<N;i++){Cube*c=&S2.c[i];if(c->st!=1)continue;c->v=mul(sub(c->x,cp0[i]),1/dt);Q4 a=c->q,b=cq0[i];float s_=a.a*b.a+a.b*b.b+a.c*b.c+a.d*b.d<0?-1:1;
      V3 w=v3(-a.a*b.b+a.b*b.a-a.c*b.d+a.d*b.c,-a.a*b.c+a.b*b.d+a.c*b.a-a.d*b.b,-a.a*b.d-a.b*b.c+a.c*b.b+a.d*b.a);c->w=mul(w,2*s_/dt);float l=len(c->v);if(l>55)c->v=mul(c->v,55/l);if(c->v.z>16)c->v.z=16;l=len(c->w);if(l>40)c->w=mul(c->w,40/l);}
  }
  for(int i=0;i<N;i++){Cube*c=&S2.c[i];if(c->st!=1)continue;float e=len(c->v)+len(c->w)*SS*.5f;if(e<1.4f){c->still+=DT;c->v=mul(c->v,.7f);c->w=mul(c->w,.7f);}else c->still=0;c->hit+=DT;if(c->hit>1.8f){float dm=clampf(1-(c->hit-1.8f)*.35f,.55f,1);c->v=mul(c->v,dm);c->w=mul(c->w,dm);}if(c->cool>0&&(c->still>.22f||c->hit>4.2f)){c->st=2;c->v=c->w=v3(0,0,0);}}
  // a resting cube whose neighbour rolled away starts falling again
  if(fcount%12==0)for(int i=0;i<N;i++){Cube*c=&S2.c[i];if(c->st!=2)continue;int sup=0;V3 nn;for(int e=0;e<20&&!sup;e++){V3 w=add(c->x,qrot(c->q,mul(corner_[e],SS*.525f)));if(w.z<-SHP+.02f||(w.y>-.02f&&w.z<.02f&&w.z>-.1f))sup=1;}
    for(int j=0;j<N&&!sup;j++){Cube*b=&S2.c[j];if(j==i||!b->st)continue;V3 dd=sub(b->x,c->x);if(dot(dd,dd)>SS*SS*3.2f)continue;for(int e=0;e<20&&!sup;e++){V3 w=add(c->x,qrot(c->q,mul(corner_[e],SS*.525f)));if(w.z<c->x.z+.02f&&boxpen(b,w,&nn)>0)sup=1;w=add(b->x,qrot(b->q,mul(corner_[e],SS*.525f)));if(w.z<c->x.z+.02f&&boxpen(c,w,&nn)>0)sup=1;}}
    if(!sup){c->st=1;c->still=0;c->hit=.9f;}}
  // flakes
  float cd=DT/2;for(int i=0;i<CR.n;i++){Crumb*c=&CR.c[i];c->op=c->p;if(c->still>.3f)continue;
    for(int s=0;s<2;s++){c->v.z-=g*cd;c->p=mad(c->p,c->v,cd);V3 n=v3(0,0,1);int hit=0;if(c->p.z<-SHP+c->r){c->p.z=-SHP+c->r;hit=1;}if(c->p.y>-c->r&&c->p.z<c->r&&fabsf(c->p.x)<3.3f){if(c->p.z>-.15f)c->p.z=c->r;else{c->p.y=-c->r;n=v3(0,-1,0);}hit=1;}
      int q=ccell(c->p);int cx=q%CGX,cy=(q/CGX)%CGY,cz=q/(CGX*CGY);for(int z=cz-1;z<=cz+1&&!hit;z++)for(int y=cy-1;y<=cy+1;y++)for(int x=cx-1;x<=cx+1;x++){if(x<0||y<0||z<0||x>=CGX||y>=CGY||z>=CGZ)continue;for(int o=chd[(z*CGY+y)*CGX+x];o>=0;o=cnx[o]){V3 nn;float d=boxpen(&S2.c[o],c->p,&nn);if(d>0){c->p=mad(c->p,nn,d+c->r*.8f);n=nn;hit=1;}}}
      if(hit){float vn=dot(c->v,n);if(vn<0){if(vn<-12&&c->r>.02f&&c->land<=0){emit(fcount*DT+s*cd,E_TICK,c->p.x,-vn*c->r*.8f,1,0);c->land=.1f;}c->v=mad(c->v,n,-vn*1.15f);}V3 vt=sub(c->v,mul(n,dot(c->v,n)));c->v=mad(c->v,vt,-.35f);}if(c->land>0)c->land-=cd;}
    roll_crumb(c,DT);if(len(c->v)<2.f)c->still+=DT;else c->still=0;}
}
// marbled, waxy, translucent
static void soap_tex(const Mat*m,V3 t,V3*c,V3*n,float*rough,float*spec){
  float a=t.x*.62f,b=t.y*.62f,d=t.z*.62f;float w=fbm(a+3,b,d*1.4f,3);float s=sinf((t.x*.8f+t.z*1.9f+t.y*1.2f)+w*4.6f+1.3f*fbm(a*2.1f,b*2.1f,d*2.1f+9,2));float k=sstep(-.25f,.55f,s);float v=sstep(.70f,.97f,sinf((t.x*1.5f-t.z*1.1f+t.y*.9f)+w*6.2f+2));
  *c=v3(mixf(pal[0][0],pal[1][0],k),mixf(pal[0][1],pal[1][1],k),mixf(pal[0][2],pal[1][2],k));*c=v3(mixf(c->x,pal[2][0],v*.8f),mixf(c->y,pal[2][1],v*.8f),mixf(c->z,pal[2][2],v*.8f));
  // blade drag lines on cut faces, tiny pits
  float dr=vnoise(t.x*2.2f+t.y*3,t.y*46+t.z*46,2.f)*.6f+vnoise(t.x*30,t.y*30,t.z*30)*.4f;float up=fabsf(n->z);n->x+=dr*.045f*(1-fabsf(n->x));n->y+=dr*.045f*(1-fabsf(n->y));n->z+=dr*.045f*(1-up);*n=norm(*n);
  *rough=m->rough+.07f*dr+.05f*w;(void)spec;}
static Fr cfr(V3 x,Q4 q){Fr f;f.o=x;f.a=qrot(q,v3(1,0,0));f.b=qrot(q,v3(0,1,0));f.c=qrot(q,v3(0,0,1));return f;}
static void ribbon(const Fr*f,const Fr*g,V3 a,V3 b,float half,float th,int obj){ // flat strip from a to b (in y-z), chord along x
  V3 d=norm(sub(b,a));V3 n=norm(cross(v3(1,0,0),d));V3 o=mul(n,th);V3 X=v3(half,0,0);V3 e=v3(half+.05f,0,0);
  quad(f,g,sub(add(a,o),X),add(add(a,o),X),add(add(b,o),X),sub(add(b,o),X),n,n,n,n,v3(0,0,0),obj);V3 m=mul(n,-1);quad(f,g,sub(sub(a,o),X),add(sub(a,o),X),add(sub(b,o),X),sub(sub(b,o),X),m,m,m,m,v3(0,0,0),obj);
  V3 q=norm(add(v3(1,0,0),mul(n,.6f))),q2=norm(add(v3(1,0,0),mul(n,-.6f)));quad(f,g,add(add(a,o),X),add(a,e),add(b,e),add(add(b,o),X),q,q,q,q,v3(0,0,0),obj);quad(f,g,add(sub(a,o),X),add(a,e),add(b,e),add(sub(b,o),X),q2,q2,q2,q2,v3(0,0,0),obj);
  V3 p=norm(add(v3(-1,0,0),mul(n,.6f))),p2=norm(add(v3(-1,0,0),mul(n,-.6f)));quad(f,g,sub(add(a,o),X),sub(a,e),sub(b,e),sub(add(b,o),X),p,p,p,p,v3(0,0,0),obj);quad(f,g,sub(sub(a,o),X),sub(a,e),sub(b,e),sub(sub(b,o),X),p2,p2,p2,p2,v3(0,0,0),obj);}
static void lathe(const Fr*f,const Fr*g,const float(*pr)[2],int n,int seg,int obj){ // profile (radius, height) around local z
  for(int i=0;i<n-1;i++)for(int j=0;j<seg;j++){float a=2*PI*j/seg,b=2*PI*(j+1)/seg;float r0=pr[i][0],r1=pr[i+1][0],z0=pr[i][1],z1=pr[i+1][1];float dz=z1-z0,dr=r1-r0;float l=1/sqrtf(dz*dz+dr*dr+1e-9f);V3 na=v3(cosf(a)*dz*l,sinf(a)*dz*l,-dr*l),nb=v3(cosf(b)*dz*l,sinf(b)*dz*l,-dr*l);
    V3 n0=na,n1=nb,n2=nb,n3=na;if(i+2<n){float d2=pr[i+2][1]-z1,e2=pr[i+2][0]-r1,m=1/sqrtf(d2*d2+e2*e2+1e-9f);n3=norm(add(na,v3(cosf(a)*d2*m,sinf(a)*d2*m,-e2*m)));n2=norm(add(nb,v3(cosf(b)*d2*m,sinf(b)*d2*m,-e2*m)));}if(i>0){float d2=z0-pr[i-1][1],e2=r0-pr[i-1][0],m=1/sqrtf(d2*d2+e2*e2+1e-9f);n0=norm(add(na,v3(cosf(a)*d2*m,sinf(a)*d2*m,-e2*m)));n1=norm(add(nb,v3(cosf(b)*d2*m,sinf(b)*d2*m,-e2*m)));}
    quad(f,g,v3(cosf(a)*r0,sinf(a)*r0,z0),v3(cosf(b)*r0,sinf(b)*r0,z0),v3(cosf(b)*r1,sinf(b)*r1,z1),v3(cosf(a)*r1,sinf(a)*r1,z1),n0,n1,n2,n3,v3(0,0,0),obj);}}
static void tilt(Fr*f,float ax,float ay){ // small rotations about x then y
  float c=cosf(ax),s=sinf(ax);V3 b=add(mul(f->b,c),mul(f->c,s)),d=add(mul(f->c,c),mul(f->b,-s));f->b=b;f->c=d;c=cosf(ay);s=sinf(ay);V3 a=add(mul(f->a,c),mul(f->c,-s));d=add(mul(f->c,c),mul(f->a,s));f->a=a;f->c=d;}
static void soap_scene(void){
  float t=(fcount-.5f)*DT;nbat=0;nt=0;Fr id=ident(v3(0,0,0));static float oadv;if(warm_soap)oadv=S2.adv;Fr bar=ident(v3(0,-S2.adv,0)),obar=ident(v3(0,-oadv,0));oadv=S2.adv;
  float gp=.007f,bv=.024f;
  for(int j=0;j<S2.M;j++)for(int i=0;i<SN;i++){int top=0;while(top<S2.K&&S2.c[cid(i,j,top)].st)top++;if(top==S2.K)continue;float z1=(S2.K-top)*SS;V3 lo=v3((i-SN*.5f)*SS+gp,j*SS+gp,0),hi=v3((i+1-SN*.5f)*SS-gp,(j+1)*SS-gp,z1);bevbox(&bar,&obar,lo,hi,bv,top==0?.03f:.006f,.004f,v3(0,0,0),1);}
  int N=S2.M*S2.K*SN;for(int j=0;j<S2.M;j++)for(int l=0;l<S2.K;l++)for(int i=0;i<SN;i++){Cube*c=&S2.c[cid(i,j,l)];if(!c->st)continue;Fr f=cfr(c->x,c->q),g=cfr(c->ox,c->oq);if(warm_soap)g=f;float h=SS*.5f-gp;V3 b=barpos(i,j,l);bevbox(&f,&g,v3(-h,-h,-h-gp),v3(h,h,h+gp),bv,l==0?.03f:.006f,.006f,b,1);}(void)N;
  // ribbon tool: flat steel loop on a turned handle that leans into the stroke
  int k=curstroke(t);Stroke*q=&S2.s[k];float x=toolx(q,t);float zc=(S2.K-1-q->lay)*SS+.006f,yb=SS+.0f,lean=q->dir*.16f,lift=0,yo=0;float u=(t-q->t0-q->dur)/fmaxf(q->turn,.05f);
  if(u>0){if(k<S2.ns-1){Stroke*nq=&S2.s[k+1];float e=ease(u);float zn=(S2.K-1-nq->lay)*SS+.006f;if(nq->row!=q->row){lift=1.0f*sinf(PI*clampf(u,0,1));yo=-.9f*sinf(PI*clampf(u,0,1));}zc=mixf(zc,zn,e);lean=mixf(lean,nq->dir*.16f,e);x+=q->dir*.25f*sinf(PI*clampf(u,0,1));}else{float e=ease((t-q->t0-q->dur)/1.3f);lift=6*e;x+=q->dir*2.5f*e;}}
  static Fr og;Fr f=ident(v3(x,yo,zc+lift));tilt(&f,.0f,lean);if(warm_soap)og=f;Fr g=og;og=f;steelT=f.b;
  {float y0=-.62f,y1=yb+.012f,H1=2.35f,th=.012f,ch=.10f;V3 P[8]={v3(0,y1,0),v3(0,y0,0),v3(0,y0-.16f,.16f),v3(0,y0-.16f,H1*.62f),v3(0,(y0+y1)*.5f-.10f,H1),v3(0,(y0+y1)*.5f+.10f,H1),v3(0,y1,H1*.62f),v3(0,y1,0)};for(int i=0;i<7;i++)if(i!=4)ribbon(&f,&g,P[i],P[i+1],ch,th,2);
    Fr h=f,hg=g;h.o=fp(&f,v3(0,(y0+y1)*.5f,H1));hg.o=fp(&g,v3(0,(y0+y1)*.5f,H1));tilt(&h,-.42f,0);tilt(&hg,-.42f,0);static const float fer[7][2]={{.02f,-.12f},{.13f,-.10f},{.15f,0},{.155f,.55f},{.17f,.58f},{.17f,.66f},{.15f,.68f}};lathe(&h,&hg,fer,7,20,3);
    static const float han[12][2]={{.15f,.66f},{.21f,.72f},{.25f,1.0f},{.24f,1.5f},{.27f,2.3f},{.32f,3.4f},{.33f,4.6f},{.30f,6.0f},{.26f,7.2f},{.24f,8.0f},{.16f,8.3f},{.02f,8.36f}};lathe(&h,&hg,han,12,28,4);}
  bevbox(&id,&id,v3(-3.3f,0,-SHP-.2f),v3(3.3f,12,-.002f),.05f,.05f,0,v3(0,0,0),5);
  float py=S2.M*SS-S2.adv;static float opy;Fr pf=ident(v3(0,py,0)),po=ident(v3(0,warm_soap?py:opy,0));opy=py;bevbox(&pf,&po,v3(-SN*SS*.5f-.15f,.02f,.02f),v3(SN*SS*.5f+.15f,.5f,S2.K*SS*.8f),.06f,.06f,.03f,v3(0,0,0),6);
  Fr rod=pf,ro=po;bevbox(&rod,&ro,v3(-.2f,.5f,.4f),v3(.2f,11,.8f),.08f,.08f,.08f,v3(0,0,0),6);
  int b=0;for(int i=0;i<CR.n;i++){Crumb*q=&CR.c[i];if(!q->alive)continue;b+=crumb_grains(q,b,.016f);if(b>MAXG-2000)break;}ng=b;addbat(0,b,.0135f,1);
  belt=pbelt=0;warm_soap=0;}
static void soap_camera(float t){
  float q=ease(t/60);float az=PRM[10]+PRM[11]*(q-.5f)+.018f*osc(t,.21f,1),el=PRM[12]+PRM[13]*(q-.5f)+.012f*osc(t,.17f,2);float D=28+.3f*osc(t,.13f,0)-.8f*q;
  V3 T=v3(PRM[15]+.05f*osc(t,.23f,.5f),PRM[16],PRM[17]+.04f*osc(t,.19f,1.2f));V3 C=add(T,v3(D*cosf(el)*sinf(az),-D*cosf(el)*cosf(az),D*sinf(el)));cam=lookat(C,T,PRM[14]*D,W/2.f,H/2.f);
  K.focus=dot(sub(v3(0,-.1f,.6f),C),cam.F);K.pool=v3(0,-1.6f,-SHP);ortho_light(K.L,v3(0,-1.f,-.6f),6.4f);}

// ---------------- format 3: zen garden, a brass fan rake drawing overlapping waves ----------------
#define HAVE_ZEN 1
#define ZDX .0125f
#define ZNX 1440           // 18.0 cm
#define ZNY 2560           // 32.0 cm
#define ZX0 (-9.0f)
#define ZY0 (-13.0f)
#define ZG .0265f          // grain spacing
#define ZGX 679
#define ZGY 1208
#define NT_ 6
typedef struct{float t0,dur,move;float x,y,a0,a1;int last;}Sweep;
static struct{int ns;Sweep s[80];Rng r;float ang;int dug;V3 lagp[NT_][24];int lagn;}S3;
static float*zh_,*zox,*zoy;static int warm_zen=1;static float zR,zD,zA;
static float *ztmp;static u32*zrc;
static void zen_save(FILE*f){fwrite(&S3,sizeof S3,1,f);fwrite(zh_,4,ZNX*ZNY,f);fwrite(zox,4,ZGX*ZGY,f);fwrite(zoy,4,ZGX*ZGY,f);}
static void zen_load(FILE*f){size_t r=fread(&S3,sizeof S3,1,f);r+=fread(zh_,4,ZNX*ZNY,f);r+=fread(zox,4,ZGX*ZGY,f);r+=fread(zoy,4,ZGX*ZGY,f);(void)r;warm_zen=1;}
static inline float hat(float x,float y){float a=(x-ZX0)/ZDX,b=(y-ZY0)/ZDX;a=clampf(a,1,ZNX-3);b=clampf(b,1,ZNY-3);int i=(int)a,j=(int)b;a-=i;b-=j;const float*p=zh_+j*ZNX+i;return (p[0]*(1-a)+p[1]*a)*(1-b)+(p[ZNX]*(1-a)+p[ZNX+1]*a)*b;}
static int cursweep(float t){int k=0;while(k<S3.ns-1&&t>=S3.s[k+1].t0)k++;return k;}
static float sweepang(const Sweep*s,float t){float u=clampf((t-s->t0)/s->dur,0,1);float q=.55f*u+.45f*u*u*(3-2*u)+.010f*sinf(u*13+s->x)*u*(1-u)*4;return mixf(s->a0,s->a1,q);}
static float tiner(int i){return .42f+(zR-.42f)*i/(NT_-1);}
static void zen_init(int seed){
  if(!zh_){zh_=al(ZNX*ZNY*4);zox=al(ZGX*ZGY*4);zoy=al(ZGX*ZGY*4);ztmp=al(ZNX*ZNY*4);zrc=al(ZGX*ZGY*4);}
  memset(&S3,0,sizeof S3);memset(&CR,0,sizeof CR);S3.r.s=seed*998877ull+3;Rng*r=&S3.r;for(int i=0;i<8;i++)rnd(r);zR=PRM[0];zD=PRM[1];zA=PRM[2];float step=PRM[3],ytop=PRM[4];int rows=(int)PRM[5];
  float w[80],mv[80],tot=0;int n=0;for(int j=0;j<rows;j++){int odd=(j+(int)PRM[6])&1;int rl=j&1;float y=ytop-j*step;int m=odd?3:2;for(int q=0;q<m;q++){int c=rl?m-1-q:q;if(j==rows-1&&m==3){static const int fin[3]={2,0,1};c=fin[q];}   /* the last wave to close is the one in the middle */ Sweep*s=&S3.s[n];s->y=y;s->x=odd?(c-1)*2*zR:(c?zR:-zR);float a=0,b=PI;if(odd&&c==0){a=0;b=PI*.5f;}if(odd&&c==2){a=PI*.5f;b=PI;}
      // left to right: the bar starts on the left (angle pi) and swings over the far side to angle 0
      if(!rl){s->a0=b;s->a1=a;}else{s->a0=a;s->a1=b;}w[n]=(odd&&c!=1)?.62f:1.f;w[n]*=rr(r,.93f,1.08f);if(n>=6&&n<9)w[n]*=.8f;mv[n]=q==m-1?.42f:.33f;n++;}}
  S3.ns=n;w[n-1]*=1.25f;mv[n-1]=0;for(int i=0;i<n;i++)tot+=w[i]+mv[i];float t=-.12f,k=(60.f-t)/tot;for(int i=0;i<n;i++){S3.s[i].t0=t;S3.s[i].dur=w[i]*k;S3.s[i].move=mv[i]*k;t+=(w[i]+mv[i])*k;}
  for(int j=0;j<ZNY;j++)for(int i=0;i<ZNX;i++){float x=ZX0+i*ZDX,y=ZY0+j*ZDX;zh_[j*ZNX+i]=.030f*fbm(x*.5f+seed,y*.5f,0,3)+.010f*fbm(x*2.6f,y*2.6f,4,3)+.006f*vnoise(x*17,y*17,2);}
  memset(zox,0,ZGX*ZGY*4);memset(zoy,0,ZGX*ZGY*4);
  for(int i=0;i<ZGX*ZGY;i++){u32 h=hash1(i*2654435761u+seed);float q=h01(h);int c=q<PRM[20]?0:q<PRM[21]?1:q<PRM[22]?2:q<PRM[23]?3:4;float v=.82f+.36f*h01(hash1(h+1));zrc[i]=packc(pal[c][0]*v,pal[c][1]*v,pal[c][2]*v,0);}
}
static void relax(float x,float y,float rad,int it,Rng*r){int i0=(int)((x-rad-ZX0)/ZDX),i1=(int)((x+rad-ZX0)/ZDX),j0=(int)((y-rad-ZY0)/ZDX),j1=(int)((y+rad-ZY0)/ZDX);i0=i0<1?1:i0;j0=j0<1?1:j0;i1=i1>ZNX-2?ZNX-2:i1;j1=j1>ZNY-2?ZNY-2:j1;
  float lim=PRM[7]*ZDX;for(int k=0;k<it;k++)for(int j=j0;j<j1;j++){float*p=zh_+j*ZNX,*q=p+ZNX;int s=(j+k)&1;for(int i=i0;i<i1;i++){float l=lim*(1+.35f*(h01(hash1(j*4099+i))-.5f));float d=p[i]-p[i+1];float m=d>l?.24f*(d-l):d<-l?.24f*(d+l):0;p[i]-=m;p[i+1]+=m;d=p[i]-q[i];m=d>l?.24f*(d-l):d<-l?.24f*(d+l):0;p[i]-=m;q[i]+=m;d=p[i]-q[i+1-2*s];float l2=l*1.414f;m=d>l2?.12f*(d-l2):d<-l2?.12f*(d+l2):0;p[i]-=m;q[i+1-2*s]+=m;}}
}
static float zw[4096];
static void carve(float x,float y,float dx,float dy,float a,float D,float press){
  float R=a*2.3f;int i0=(int)((x-R-ZX0)/ZDX),i1=(int)((x+R-ZX0)/ZDX)+1,j0=(int)((y-R-ZY0)/ZDX),j1=(int)((y+R-ZY0)/ZDX)+1;if(i0<1||j0<1||i1>ZNX-2||j1>ZNY-2){i0=i0<1?1:i0;j0=j0<1?1:j0;i1=i1>ZNX-2?ZNX-2:i1;j1=j1>ZNY-2?ZNY-2:j1;}if(i1<=i0||j1<=j0)return;
  float V=0,S=0;int n=0;for(int j=j0;j<=j1;j++)for(int i=i0;i<=i1;i++){float ex=ZX0+i*ZDX-x,ey=ZY0+j*ZDX-y;float d=sqrtf(ex*ex+ey*ey)/a;float w=0;float*h=&zh_[j*ZNX+i];
      if(d<1){float t=-D*press+D*press*.95f*d*d*d;if(*h>t){V+=*h-t;*h=t;}}else if(d<2.2f){float q=(d-1.45f)/.75f;w=1-q*q;w=w>0?w:0;float c=(ex*dx+ey*dy)/(d*a);w*=1.f+.75f*c;}if(n<4096)zw[n]=w;S+=w;n++;}
  if(V<=0||S<=0)return;float k=V/S;n=0;for(int j=j0;j<=j1;j++)for(int i=i0;i<=i1;i++){if(n<4096)zh_[j*ZNX+i]+=zw[n]*k;n++;}
}
#define lagp S3.lagp
#define lagn S3.lagn
static void zen_step(void){
  const int SUB=8;float dt=DT/SUB;Rng*r=&S3.r;float tf=fcount*DT;
  for(int s=0;s<SUB;s++){float t=tf+s*dt;int k=cursweep(t);Sweep*q=&S3.s[k];if(t<q->t0)continue;
    if(t>q->t0+q->dur){ // the ridges go on slumping for a moment after the rake lifts
      float d=t-q->t0-q->dur;if(d<.7f){float n=170*expf(-d/.17f)*dt;int m=(int)(n+rf(r));for(int i=0;i<m;i++){int w=rnd(r)%NT_,l=rnd(r)%20;V3 p=lagp[w][l];if(fabsf(p.x)<6)emit(t+rf(r)*dt,E_CRK,p.x,rr(r,.10f,.42f),0,k);}if(s==0&&d<.35f)for(int i=0;i<NT_;i++)relax(lagp[i][0].x,lagp[i][0].y,zA*2.5f,2,r);}continue;}float a0=sweepang(q,t),a1=sweepang(q,t+dt);S3.ang=a1;float u=(t-q->t0)/q->dur;float press=ease(u/.06f)*(1-ease((u-.965f)/.035f));if(k==0)press=1;
    if(S3.dug!=k+1){S3.dug=k+1;emit(t,E_DIG,q->x+cosf(a0)*zR*.6f,1,0,k);}
    float sg=a1>a0?1:-1,om=fabsf(a1-a0)/dt;
    // levelling edge just ahead of the tines smooths what was there
    {float al_=a1+sg*.10f;int nr=(int)(zR/ZDX);for(int m=6;m<nr+10;m++){float rad=m*ZDX;float w=m>nr?1-(m-nr)/10.f:1;int na=(int)(fabsf(a1-a0)*rad/ZDX)+2;for(int e=-1;e<na;e++){float an=al_+sg*e*ZDX/rad*.8f;float x=q->x+cosf(an)*rad,y=q->y+sinf(an)*rad;int i=(int)((x-ZX0)/ZDX+.5f),j=(int)((y-ZY0)/ZDX+.5f);if(i<2||j<2||i>ZNX-3||j>ZNY-3)continue;float*p=&zh_[j*ZNX+i];float tg=.004f+.006f*vnoise(x*9,y*9,k);*p=mixf(*p,tg,.45f*w*press);}}}
    for(int i=0;i<NT_;i++){float rad=tiner(i);float x=q->x+cosf(a1)*rad,y=q->y+sinf(a1)*rad;float dx=-sinf(a1)*sg,dy=cosf(a1)*sg;float wob=1+.10f*vnoise(a1*rad*2.3f,i*3.7f,k);float gr=fmaxz(.75f+1.1f*vnoise(a1*rad*5.5f,i*2.9f,k*1.7f)+.55f*vnoise(a1*rad*1.4f,9,k*2.1f));carve(x,y,dx,dy,zA,zD*wob,press);
      if(s%2==0)relax(x-dx*.05f,y-dy*.05f,zA*2.6f,1,r);if(s==0){for(int l=22;l>0;l--)lagp[i][l]=lagp[i][l-1];lagp[i][0]=v3(x,y,k);if(lagn>6&&lagp[i][5].z==k)relax(lagp[i][5].x,lagp[i][5].y,zA*2.5f,3,r);if(lagn>13&&lagp[i][12].z==k)relax(lagp[i][12].x,lagp[i][12].y,zA*2.5f,3,r);}
      // each grain the tine shoves aside is one tiny sound
      float sp=om*rad;int m=(int)(sp*dt*PRM[8]*press*gr+rf(r));if(fabsf(x)<5.6f)for(int e=0;e<m;e++)emit(t+rf(r)*dt,E_RAKE,x+rr(r,-.1f,.1f),(.45f+.16f*sp)*rr(r,.35f,1.6f)*wob,(float)i/NT_,k);
      if(press>.3f&&rf(r)<sp*dt*7){V3 p=v3(x+dx*.06f,y+dy*.06f,.05f);add_crumb(p,v3(dx*sp*rr(r,.6f,1.6f)+rr(r,-3,3),dy*sp*rr(r,.6f,1.6f)+rr(r,-3,3),rr(r,5,16)),ZG*rr(r,.5f,.75f),pal[1][0],pal[1][1],pal[1][2],rnd(r),ZG);}
      // push surface grains
      int gi0=(int)((x-.25f-ZX0)/ZG),gi1=gi0+20,gj0=(int)((y-.25f-ZY0)/ZG),gj1=gj0+20;for(int j=gj0;j<gj1;j++)for(int i2=gi0;i2<gi1;i2++){if(i2<0||j<0||i2>=ZGX||j>=ZGY)continue;int o=j*ZGX+i2;u32 h=hash1(o);float X=ZX0+(i2+h01(h))*ZG+zox[o],Y=ZY0+(j+h01(hash1(h)))*ZG+zoy[o];float ex=X-x,ey=Y-y,d=sqrtf(ex*ex+ey*ey)+1e-4f;float w=1-d/(zA*1.5f);if(w<=0)continue;float mvv=sp*dt;zox[o]=clampf(zox[o]+(dx*.55f+ex/d*.8f)*mvv*w*1.3f*press,-.16f,.16f);zoy[o]=clampf(zoy[o]+(dy*.55f+ey/d*.8f)*mvv*w*1.3f*press,-.16f,.16f);}
    }
    if(s==0)lagn++;
    if(u+dt/q->dur>=1)emit(t+dt,k==S3.ns-1?E_FINAL:E_LIFT,q->x+cosf(a1)*zR*.6f,1,0,k);
  }
  // hopping grains
  float cd=DT/2;for(int i=0;i<CR.n;i++){Crumb*c=&CR.c[i];c->op=c->p;if(c->still>.2f)continue;for(int s=0;s<2;s++){c->v.z-=260*cd;c->p=mad(c->p,c->v,cd);float h=hat(c->p.x,c->p.y)+c->r*.7f;if(c->p.z<h){c->p.z=h;if(c->v.z<-10&&c->land<=0){emit(fcount*DT+s*cd,E_TICK,c->p.x,.25f+.02f*fabsf(c->v.z),2,0);c->land=.1f;}c->v=v3(c->v.x*.45f,c->v.y*.45f,-c->v.z*.18f);}if(c->land>0)c->land-=cd;}if(len(c->v)<3)c->still+=DT;else c->still=0;}
}
static void zen_grains(int i0,int i1,int j0,int j1){
  int N=ZGX*ZGY;i0=i0<0?0:i0;j0=j0<0?0:j0;i1=i1>ZGX?ZGX:i1;j1=j1>ZGY?ZGY:j1;
  for(int j=j0;j<j1;j++)for(int i=i0;i<i1;i++){int o=j*ZGX+i;u32 h=hash1(o),h2=hash1(h);float bx=ZX0+(i+h01(h))*ZG,by=ZY0+(j+h01(h2))*ZG;float x=bx+zox[o],y=by+zoy[o];float e=ZDX*1.6f;
    float z=hat(x,y);float gx_=(hat(x+e,y)-hat(x-e,y))/(2*e),gy_=(hat(x,y+e)-hat(x,y-e))/(2*e);V3 n=norm(v3(-gx_,-gy_,1));gx[o]=x;gy[o]=y;gz[o]=z+.004f*(h2&3);gn[o]=packn(n,h);
    int p=N+o;bx=ZX0+(i+.5f+.7f*(h01(h2)-.5f))*ZG;by=ZY0+(j+.5f+.7f*(h01(h)-.5f))*ZG;z=hat(bx,by);gx_=(hat(bx+e,by)-hat(bx-e,by))/(2*e);gy_=(hat(bx,by+e)-hat(bx,by-e))/(2*e);n=norm(v3(-gx_,-gy_,1));gx[p]=bx;gy[p]=by;gz[p]=z-.009f;gn[p]=packn(n,h2);}
}
static void pebble(V3 c,V3 s,float rot,int seed,int obj){int nu=48,nv=28;V3*P=al(sizeof(V3)*(nu+1)*(nv+1));V3*N=al(sizeof(V3)*(nu+1)*(nv+1));float cr_=cosf(rot),sr=sinf(rot);
  for(int j=0;j<=nv;j++)for(int i=0;i<=nu;i++){float a=2*PI*(i%nu)/nu,b=PI*j/nv;V3 d=v3(sinf(b)*cosf(a),sinf(b)*sinf(a),cosf(b));float k=1+.16f*vnoise(d.x*1.2f+seed,d.y*1.2f,d.z*1.2f)+.05f*vnoise(d.x*2.7f,d.y*2.7f+seed,d.z*2.7f);V3 q=v3(d.x*s.x*k,d.y*s.y*k,d.z*s.z*k);P[j*(nu+1)+i]=add(c,v3(q.x*cr_-q.y*sr,q.x*sr+q.y*cr_,q.z));V3 m=norm(v3(d.x/s.x,d.y/s.y,d.z/s.z));N[j*(nu+1)+i]=v3(m.x*cr_-m.y*sr,m.x*sr+m.y*cr_,m.z);}
  Fr id=ident(v3(0,0,0));for(int j=0;j<nv;j++)for(int i=0;i<nu;i++){int a=j*(nu+1)+i,b=a+1,e=a+nu+1,f=e+1;quad(&id,&id,P[a],P[e],P[f],P[b],N[a],N[e],N[f],N[b],v3(0,0,0),obj);}free(P);free(N);}
static void zen_scene(void){
  float t=(fcount-.5f)*DT;nt=0;nbat=0;int N=ZGX*ZGY;ng=2*N;int k=cursweep(t);Sweep*q=&S3.s[k];
  if(warm_zen){zen_grains(0,ZGX,0,ZGY);for(int i=0;i<N;i++){gc[i]=zrc[i];u32 h=zrc[(i*7+3)%N];gc[N+i]=h;}}
  else{float m=zR+.45f;int i0=(int)((q->x-m-ZX0)/ZG),i1=(int)((q->x+m-ZX0)/ZG)+1,j0=(int)((q->y-.6f-ZY0)/ZG),j1=(int)((q->y+m-ZY0)/ZG)+1;zen_grains(i0,i1,j0,j1);}
  addbat(0,N,ZG*.66f,0);addbat(N,N,ZG*.86f,0);
  int b=2*N;for(int i=0;i<CR.n;i++){Crumb*c=&CR.c[i];if(!c->alive||fabsf(c->p.x)>7)continue;b+=crumb_grains(c,b,ZG);}addbat(2*N,b-2*N,ZG*.62f,1);
  // rake pose: follows the sweep, lifts and glides to the next pivot
  float a=sweepang(q,t),x=q->x,y=q->y,z=0,u=(t-q->t0-q->dur)/fmaxf(q->move,.05f);float lean=.0f;
  if(u>0){if(k<S3.ns-1){Sweep*n=&S3.s[k+1];float e=ease(u);x=mixf(x,n->x,e);y=mixf(y,n->y,e);float b0=a,b1=n->a0;a=mixf(b0,b1,e);z=.75f*sinf(PI*clampf(u,0,1));z=fmaxf(z,0);}else{float e=clampf((t-q->t0-q->dur)/1.5f,0,1);e=e*e*(2.2f-1.2f*e);z=6.f*e;y+=7.f*e;x+=8.f*e;}}
  static Fr og;Fr f;f.o=v3(x,y,z);f.a=v3(cosf(a),sinf(a),0);f.c=v3(0,0,1);f.b=cross(f.c,f.a);float sg=q->a1>q->a0?1:-1;lean=sg*.10f*(1-ease(u*2));tilt(&f,-lean,0);if(warm_zen)og=f;Fr g=og;og=f;steelT=f.a;
  bevbox(&f,&g,v3(-.22f,-.10f,.50f),v3(zR+.20f,.10f,.86f),.045f,.045f,.045f,v3(0,0,0),1);
  for(int i=0;i<NT_;i++){Fr h=f,hg=g;h.o=fp(&f,v3(tiner(i),0,0));hg.o=fp(&g,v3(tiner(i),0,0));static const float pr[9][2]={{.004f,-.125f},{.034f,-.105f},{.055f,-.05f},{.068f,.05f},{.074f,.42f},{.105f,.44f},{.105f,.50f},{.09f,.51f},{.05f,.515f}};lathe(&h,&hg,pr,9,16,2);}
  {Fr h=f,hg=g;static const float pr[7][2]={{.002f,-.16f},{.02f,-.10f},{.03f,.2f},{.032f,.45f},{.07f,.47f},{.07f,.52f},{.03f,.525f}};lathe(&h,&hg,pr,7,14,2);}
  // levelling edge
  float sd=sg;bevbox(&f,&g,v3(.10f,sd>0?.10f:-.135f,.03f),v3(zR+.02f,sd>0?.135f:-.10f,.70f),.01f,.01f,.008f,v3(0,0,0),1);
  {Fr h=f,hg=g;h.o=fp(&f,v3(zR*.5f,0,.84f));hg.o=fp(&g,v3(zR*.5f,0,.84f));V3 up=norm(v3(.34f,.30f,1));h.c=up;h.a=norm(cross(v3(0,1,0),up));h.b=cross(h.c,h.a);hg.c=h.c;hg.a=h.a;hg.b=h.b;static const float fe[8][2]={{.05f,-.05f},{.20f,-.03f},{.22f,.02f},{.20f,.08f},{.15f,.14f},{.15f,.62f},{.185f,.66f},{.185f,.76f}};lathe(&h,&hg,fe,8,24,1);
   static const float ha[10][2]={{.17f,.76f},{.20f,.84f},{.215f,1.3f},{.20f,2.2f},{.21f,3.6f},{.235f,5.2f},{.25f,7.5f},{.25f,11.f},{.24f,16.f},{.02f,16.2f}};lathe(&h,&hg,ha,10,26,3);}
  pebble(v3(PRM[24],PRM[25],.15f),v3(1.25f,.95f,.62f),.5f,3,4);pebble(v3(PRM[24]+1.75f,PRM[25]-.35f,.08f),v3(.62f,.50f,.36f),-.4f,8,5);
  belt=pbelt=0;warm_zen=0;}
static void zen_camera(float t){
  float q=ease(t/59);float yr=mixf(PRM[16],PRM[17],q);float rev=ease((t-57.2f)/4.2f);yr=mixf(yr,PRM[18],rev);float px=mixf(mixf(PRM[14],PRM[15],q),PRM[19],rev);
  float az=PRM[10]+PRM[11]*(q-.5f)+.015f*osc(t,.21f,1),el=mixf(PRM[12]+.012f*osc(t,.17f,2),PRM[13],q);float D=30;
  V3 T=v3(.05f*osc(t,.23f,.5f),yr,0);V3 C=add(T,v3(D*cosf(el)*sinf(az),-D*cosf(el)*cosf(az),D*sinf(el)));cam=lookat(C,T,px*D,W/2.f,H/2.f);
  K.focus=dot(sub(v3(0,yr+.3f,.0f),C),cam.F);K.pool=v3(0,yr,0);ortho_light(K.L,v3(0,yr,0),9.5f);}

// ---------------- sound: every grain below is one contact event from the simulation ----------------
#define SR 48000
typedef struct{float*l,*r;}Bus;
static void ping(Bus b,int ns,double t,float f,float tau,float amp,float pan,float att,float nz,Rng*r){ // damped partial + a pinch of noise, with ear delay and head shadow
  pan=clampf(pan,-1,1);float a=(pan*.80f+1)*PI/4;float gl=1.41421f*cosf(a)*amp,gr=1.41421f*sinf(a)*amp;float sh=1/(1+fabsf(pan)*f*.00016f);if(pan>0)gl*=sh;else gr*=sh;
  int d=(int)(fabsf(pan)*20);int i0=(int)(t*SR);int n=(int)(tau*6.5f*SR)+8;int dl=pan>0?d:0,dr=pan>0?0:d;float w=2*PI*f/SR;float c=cosf(w),s=sinf(w);float ph=rf(r)*2*PI;float x=cosf(ph),y=sinf(ph);float k=expf(-1/(tau*SR)),e=1;int na=(int)(att*SR)+1;float lp=0;
  for(int i=0;i<n;i++){float x2=x*c-y*s;y=x*s+y*c;x=x2;float g=e*(i<na?(float)i/na:1);e*=k;float q=y;if(nz>0){lp+=.5f*((rf(r)*2-1)-lp);q=y*(1-nz)+lp*2.2f*nz;}q*=g;int p=i0+i+dl;if(p>=0&&p<ns)b.l[p]+=q*gl;p=i0+i+dr;if(p>=0&&p<ns)b.r[p]+=q*gr;}}
static void thump(Bus b,int ns,double t,float f0,float f1,float tau,float amp,float pan){float a=(pan*.35f+1)*PI/4;float gl=1.414f*cosf(a)*amp,gr=1.414f*sinf(a)*amp;int i0=(int)(t*SR),n=(int)(tau*7*SR);float ph=0;for(int i=0;i<n;i++){float s=(float)i/SR;float f=f1+(f0-f1)*expf(-s*28);ph+=2*PI*f/SR;float g=expf(-s/tau)*(1-expf(-s/.0014f));int p=i0+i;if(p>=0&&p<ns){float q=sinf(ph)*g;q+=.18f*sinf(2*ph)*g;b.l[p]+=q*gl;b.r[p]+=q*gr;}}}
static float lu(Rng*r,float a,float b){return a*powf(b/a,rf(r));}
static float ln(Rng*r,float s){return expf(s*rgauss(r)-.5f*s*s);}
// buses: 0 low, 1 main, 2 fine
void asmr_mix(const Ev*e,int n,int fmt,float**o,int ns,int seed,float off,float halfw){
  Rng R={seed*31ull+7},*r=&R;for(int i=0;i<8;i++)rnd(r);Bus lo={o[0],o[1]},mn={o[2],o[3]},fi={o[4],o[5]};
  for(int i=0;i<n;i++){double t=e[i].t-off;if(t<0)t=0;float p=clampf(e[i].x/halfw,-1,1),a=e[i].inten;
    switch(e[i].type){
      case E_CUT:{ // sand grains breaking apart along the blade
        float m=ln(r,1.10f);ping(mn,ns,t,lu(r,900,5200),lu(r,.0005f,.0018f),.056f*a*m,p,.00010f,.40f,r);if(rf(r)<.22f)ping(mn,ns,t,lu(r,380,900),lu(r,.0014f,.0034f),.042f*a*ln(r,.7f),p,.0003f,.25f,r);
        if(rf(r)<.085f)ping(fi,ns,t,lu(r,3200,7600),lu(r,.00035f,.0011f),.085f*a*ln(r,.7f),p,.00008f,.15f,r);break;}
      case E_BLADE:thump(lo,ns,t,120,62,.050f,.30f*a,p);for(int k=0;k<26;k++)ping(mn,ns,t+rf(r)*rf(r)*.014f,lu(r,420,3000),lu(r,.001f,.004f),.055f*ln(r,.7f),p,.0002f,.4f,r);break;
      case E_THUMP:{float f=e[i].p1>1.5f?lu(r,84,104):lu(r,118,150);thump(lo,ns,t,f*1.7f,f*.62f,e[i].p1>1.5f?.075f:.040f,(e[i].p1>1.5f?.62f:.34f)*a*rr(r,.85f,1.15f),p);
        for(int k=0;k<14;k++)ping(mn,ns,t+rf(r)*.012f,lu(r,180,900),lu(r,.003f,.010f),.050f*a*ln(r,.6f),p,.0005f,.5f,r);break;}
      case E_CRK:ping(mn,ns,t,lu(r,900,3600),lu(r,.0008f,.0026f),.130f*a*ln(r,.7f),p,.0002f,.3f,r);if(rf(r)<.4f)ping(fi,ns,t,lu(r,2600,6800),lu(r,.0005f,.0013f),.075f*a*ln(r,.6f),p,.00008f,.1f,r);break;
      case E_LAND:ping(mn,ns,t,lu(r,420,2800),lu(r,.0010f,.0036f),.170f*a*ln(r,.7f),p,.0003f,.45f,r);if(rf(r)<.22f)ping(fi,ns,t,lu(r,2600,6000),lu(r,.0005f,.0012f),.090f*a*ln(r,.6f),p,.0001f,.1f,r);break;
      case E_SLIDE:ping(mn,ns,t,lu(r,420,2200),lu(r,.0010f,.0030f),.026f*a*ln(r,.6f),p,.0006f,.6f,r);break;
      case E_TICK:{float q=fmt==2?1.5f:1;ping(fi,ns,t,lu(r,1700*q,4200*q),lu(r,.0008f,.0022f),.085f*fminf(a,1.6f)*ln(r,.4f),p,.0001f,.05f,r);break;}
      case E_SNAP:{ // one soap cube popping off the ribbon: dry click, waxy body, tiny crackle
        float f=lu(r,1250,1900),g=.30f*a;ping(mn,ns,t,f,lu(r,.0042f,.0068f),g*.80f,p,.00025f,.12f,r);ping(mn,ns,t,f*rr(r,1.52f,1.75f),lu(r,.0024f,.0040f),g*.55f,p,.00015f,.10f,r);ping(mn,ns,t,f*rr(r,.46f,.56f),lu(r,.008f,.013f),g*.50f,p,.0005f,.10f,r);
        ping(mn,ns,t,lu(r,2600,4200),.0013f,g*1.25f,p,.00006f,.45f,r);thump(lo,ns,t,230,118,.020f,g*.75f,p);int k=3+(int)(rf(r)*5);for(int j=0;j<k;j++)ping(fi,ns,t+rf(r)*.009f,lu(r,3400,7200),lu(r,.0004f,.0011f),g*.22f*ln(r,.6f),p,.00006f,.2f,r);break;}
      case E_SCRAPE:ping(mn,ns,t,lu(r,800,3800),lu(r,.0007f,.0024f),.030f*a*ln(r,.85f),p,.0002f,.35f,r);if(rf(r)<.05f)ping(fi,ns,t,lu(r,3000,6400),lu(r,.0004f,.0010f),.050f*a*ln(r,.6f),p,.00008f,.2f,r);break;
      case E_TOK:{float f=e[i].p1<.5f?lu(r,820,1500):lu(r,430,820);float g=.190f*fminf(a,1.7f);ping(mn,ns,t,f,lu(r,.0050f,.0095f),g,p,.0005f,.12f,r);ping(mn,ns,t,f*rr(r,1.9f,2.5f),lu(r,.0018f,.0035f),g*.42f,p,.0002f,.15f,r);if(e[i].p1>.5f)thump(lo,ns,t,190,96,.022f,g*.55f,p);break;}
      case E_RAKE:{float m=ln(r,1.10f);ping(mn,ns,t,lu(r,800,4600),lu(r,.0005f,.0020f),.030f*a*m,p,.00016f,.40f,r);if(rf(r)<.12f)ping(mn,ns,t,lu(r,320,800),lu(r,.0016f,.0042f),.030f*a*ln(r,.6f),p,.0006f,.3f,r);if(rf(r)<.022f)ping(fi,ns,t,lu(r,3000,7000),lu(r,.0004f,.0012f),.062f*a*ln(r,.7f),p,.00008f,.12f,r);break;}
      case E_DIG:thump(lo,ns,t,140,58,.060f,.38f*a*rr(r,.85f,1.15f),p);for(int k=0;k<70;k++)ping(mn,ns,t+rf(r)*rf(r)*rf(r)*.050f,lu(r,420,3400),lu(r,.0010f,.0040f),.060f*ln(r,.8f),clampf(p+rr(r,-.25f,.25f),-1,1),.0002f,.4f,r);break;
      case E_LIFT:for(int k=0;k<34;k++)ping(k%4?mn:fi,ns,t+rf(r)*.09f,lu(r,900,4200),lu(r,.0007f,.0022f),.034f*ln(r,.8f),clampf(p+rr(r,-.25f,.25f),-1,1),.0002f,.3f,r);break;
      case E_FINAL:thump(lo,ns,t,105,52,.11f,.55f*a,p*.4f);if(fmt==3)for(int k=0;k<60;k++)ping(k%5?mn:fi,ns,t+rf(r)*rf(r)*.16f,lu(r,600,4200),lu(r,.0007f,.0025f),.040f*ln(r,.8f),clampf(p+rr(r,-.3f,.3f),-1,1),.0002f,.3f,r);break;
    }}
}

// ---------------- materials ----------------
static void tex_mat(const Mat*m,V3 t,V3*c,V3*n,float*rough,float*spec){
  if(m->tex==1){ // brushed steel: fine horizontal brushing, faint smears
    float b=vnoise(t.x*1.3f,t.z*95,3)*.6f+vnoise(t.x*4,t.z*210,7)*.4f;float sm_=fbm(t.x*.7f,t.z*.6f,5,3);n->z+=b*.035f;n->x+=b*.004f+sm_*.012f;*n=norm(*n);*rough=m->rough+.06f*sm_+.03f*b;*c=mul(*c,1+.05f*b+.10f*sm_);}
  else if(m->tex==2){ // plaster / stone
    float a=fbm(t.x*1.1f,t.y*1.1f,t.z*1.1f,4),f=vnoise(t.x*42,t.y*42,t.z*42),g=vnoise(t.x*19,t.y*19,t.z*19);*c=mul(*c,1+.13f*a+.05f*f);n->x+=.05f*f+.05f*g;n->z+=.05f*g;n->y+=.03f*f;*n=norm(*n);*rough=m->rough+.1f*a;}
  else if(m->tex==3){ // wood, grain along local x or z
    float u=t.x*m->p0+t.y*m->p1+t.z*m->p2,v=t.x*(1-m->p0)+t.y*(1-m->p1)+t.z*(1-m->p2);float w=fbm(u*.22f,v*1.7f,1.3f,3);float ring=v*3.2f+w*3.4f;float s=ring-floorf(ring);s=s<.8f?s/.8f:(1-s)/.2f;float fib=vnoise(u*2.2f,v*48,2)*.5f+vnoise(u*5,v*90,9)*.5f;float k=.72f+.36f*s+.13f*fib;*c=v3(c->x*k,c->y*k*(.97f+.05f*s),c->z*k*(.92f+.1f*s));n->z+=fib*.05f;n->x+=fib*.02f;*n=norm(*n);*rough=m->rough+.08f*(1-s);}
#ifdef HAVE_SOAP
  else if(m->tex==4)soap_tex(m,t,c,n,rough,spec);
#endif
  (void)spec;
}
// ---------------- entry points for python ----------------
void asmr_look(const float*p,int n){memcpy(&K,p,n*4);lutok=0;}
int asmr_look_size(void){return sizeof(Look)/4;}
void asmr_mat(int i,const float*p){Mat*m=&mat[i];m->r=p[0];m->g=p[1];m->b=p[2];m->rough=p[3];m->spec=p[4];m->metal=p[5];m->sss=p[6];m->clear=p[7];m->tex=(int)p[8];m->p0=p[9];m->p1=p[10];m->p2=p[11];m->p3=p[12];}
void asmr_init(int fmt,int seed,int fps,const float*prm,const float*pl){render_alloc();FMT=fmt;DT=1.f/fps;fcount=0;nev=0;memcpy(PRM,prm,sizeof PRM);memcpy(pal,pl,sizeof pal);frame_no=0;have_hist=0;
  if(fmt==1)sand_init(seed);
#ifdef HAVE_SOAP
  if(fmt==2)soap_init(seed);
#endif
#ifdef HAVE_ZEN
  if(fmt==3)zen_init(seed);
#endif
}
void asmr_step(void){
  if(FMT==1)sand_step();
#ifdef HAVE_SOAP
  if(FMT==2)soap_step();
#endif
#ifdef HAVE_ZEN
  if(FMT==3)zen_step();
#endif
  fcount++;}
static void scene(void){float t=(fcount-.5f)*DT;Cam old=pcam;int first=!have_hist;(void)old;
  if(FMT==1){sand_scene();sand_camera(t);ortho_light(K.L,v3(0,-1.2f,-1.0f),8.2f);}
#ifdef HAVE_SOAP
  if(FMT==2){soap_scene();soap_camera(t);}
#endif
#ifdef HAVE_ZEN
  if(FMT==3){zen_scene();zen_camera(t);}
#endif
  if(first)pcam=cam;}
void asmr_render(uint8_t*out,const uint8_t*ov,int y0,int y1){scene();render_frame(out,ov,y0,y1);}
void asmr_reset_history(void){have_hist=0;warm_sand=1;
#ifdef HAVE_SOAP
  warm_soap=1;
#endif
#ifdef HAVE_ZEN
  warm_zen=1;
#endif
}
int asmr_frame(void){return fcount;}
int asmr_events(const Ev**p){*p=evs;return nev;}
void asmr_log(int on){logev=on;}
void asmr_times(double*o){for(int i=0;i<8;i++)o[i]=T_[i];}
void asmr_counts(int*o){o[0]=ng;o[1]=nt;o[2]=CR.n;o[3]=npair;int a=0;for(int i=0;i<nbat;i++)a+=bat[i].n;o[4]=a;}
int asmr_save(const char*path){FILE*f=fopen(path,"wb");if(!f)return 1;fwrite(&fcount,4,1,f);fwrite(&CR,sizeof CR,1,f);
  if(FMT==1)fwrite(&S1,sizeof S1,1,f);
#ifdef HAVE_SOAP
  if(FMT==2)fwrite(&S2,sizeof S2,1,f);
#endif
#ifdef HAVE_ZEN
  if(FMT==3)zen_save(f);
#endif
  fclose(f);return 0;}
int asmr_load(const char*path){FILE*f=fopen(path,"rb");if(!f)return 1;size_t r=fread(&fcount,4,1,f);r+=fread(&CR,sizeof CR,1,f);
  if(FMT==1){r+=fread(&S1,sizeof S1,1,f);warm_sand=1;for(int i=0;i<MAXSL;i++)sand_static[i]=-1;}
#ifdef HAVE_SOAP
  if(FMT==2){r+=fread(&S2,sizeof S2,1,f);warm_soap=1;}
#endif
#ifdef HAVE_ZEN
  if(FMT==3){zen_load(f);r++;}
#endif
  fclose(f);have_hist=0;frame_no=fcount;return r<3;}
'''

if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--chunk": render_chunk(json.load(open(f"{a[1]}/cfg.json")), a[1], int(a[2])); sys.exit(0)
    if a and a[0] == "--check": sys.exit(0 if check(a[1])["ok"] else 1)
    opt = {}
    for k in ("--palette", "--frames"):
        if k in a: i = a.index(k); opt[k] = a[i + 1]; del a[i:i + 2]
    keep = "--keep" in a; a = [x for x in a if x != "--keep"]
    if len(a) != 3 or a[0] not in FMT: sys.exit(__doc__)
    pal = int(opt["--palette"]) if "--palette" in opt else None
    if "--frames" in opt: print("\n".join(stills(config(a[0], int(a[1]), pal), [int(x) for x in opt["--frames"].split(",")], a[2])))
    else: make(a[0], int(a[1]), a[2], pal, keep)
