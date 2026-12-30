"""Satisfying physics shorts for TikTok, all drawn and voiced in code (no third-party audio or images).

Usage: python3 scripts/shorts.py FORMAT SEED OUT.mp4
FORMAT: pendulum_wave | orbit_sync | arc_sync | guess_tune | glass_smash | shape_pour (P26 test; SHAPE env picks the shape)
        (held back, still working: ring_rush | colour_war | marble_race | spiral_countdown)
Prints one line: done: <seconds>s format=<f> title=<title> result=<what happened>
Every format runs 61-66 s with something happening at least every second.

Quality (2026-12-21): 1080x1920 at 60 fps, x264 high profile with BT.709 colour, stereo 48 kHz AAC 256k with
panning and a soft reverb. Files stay under ~75 MB so the raw GitHub link keeps working.

Sync family (pendulum_wave, orbit_sync, arc_sync): every object starts together, drifts into patterns with a
note on every hit, forms 2-4 lines at labelled moments, and lines up again at exactly 1:00 with a riser from
0:55, a flash, a shockwave and a chord. The on-screen counts are worked out from the real positions.

Sync variety (Playbook P23): pendulum_wave, orbit_sync and arc_sync take a dot count from SYNC_COUNTS and a palette
from SYNC_PALETTES, as optional 4th/5th arguments (or SYNC_COUNT / SYNC_PALETTE env vars):
  python3 scripts/shorts.py pendulum_wave 143 out.mp4 18 fire
Without them the format's old look is used (pendulum/orbit 24, arc 21, rainbow). The result line names both.

Layout (TikTok safe zone, Playbook "Ball Escape" rule): drawing uses logical 720x1280 units, rendered at 1.5x to
1080x1920. All text sits in the top band (title at TITLE_Y, counters/results at INFO_Y); the play area stays
between y 335 and 1000, clear of TikTok's caption/username (bottom ~22%) and top tabs (top ~12%).
"""
import math, os, random, subprocess, sys, wave
import numpy as np, cairocffi as cairo, cv2

W, H, FPS, SR = 720, 1280, 60, 48000      # logical drawing units
SCALE = 1.5
PW, PH = int(W * SCALE), int(H * SCALE)    # output pixels: 1080x1920
CX, CY = W / 2, 665
TITLE_Y, INFO_Y = 215, 292                 # all on-screen text lives in this top band
SAFE_BOTTOM = 1000                         # nothing drawn that matters below this (TikTok caption area)

# ---------------- shared drawing / audio ----------------
def hsv(h, s=0.85, v=1.0):
    c = cv2.cvtColor(np.uint8([[[int((h % 1) * 179), int(s * 255), int(v * 255)]]]), cv2.COLOR_HSV2RGB)[0, 0]
    return tuple(c / 255.0)

PALETTE = {"RED": (1.0, 0.25, 0.3), "BLUE": (0.25, 0.55, 1.0), "GREEN": (0.25, 1.0, 0.45), "YELLOW": (1.0, 0.85, 0.2),
           "PINK": (1.0, 0.4, 0.85), "CYAN": (0.2, 0.95, 1.0), "ORANGE": (1.0, 0.55, 0.15), "PURPLE": (0.65, 0.4, 1.0)}

class Video:
    def __init__(self, out, seed):
        self.out, self.t, self.frame_no = out, 0.0, 0
        self.rng = random.Random(seed); np.random.seed(seed)
        self.surf = cairo.ImageSurface(cairo.FORMAT_RGB24, PW, PH)
        self.ctx = cairo.Context(self.surf)
        self.ctx.scale(SCALE, SCALE)
        self.ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        self.tmp = out + ".video.mp4"
        # BT.709 conversion and tags (ffmpeg's default RGB->YUV matrix is BT.601, which shifts colours on phones);
        # aq-mode 3 keeps dark glows free of banding; maxrate 9M keeps a 65 s file under ~75 MB for GitHub.
        self.ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{PW}x{PH}",
                                    "-r", str(FPS), "-i", "-",
                                    "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                                    "-c:v", "libx264", "-preset", os.environ.get("SHORTS_PRESET", "slow"), "-crf", "15",
                                    "-profile:v", "high", "-level", "4.2", "-maxrate", "9M", "-bufsize", "18M",
                                    "-g", str(FPS * 2), "-x264-params", "aq-mode=3",
                                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                                    "-color_range", "tv", self.tmp], stdin=subprocess.PIPE)
        self.events = []
        self.cache = {}
        self.sim = 0.0          # physics time of the current sub-step
        self.lead = 1.0 / FPS    # frames show the state one step ahead of their timestamp
        self.bg = (0, 0, 0)
        self.count = self.palette = None   # sync variety (P23), set from the command line

    def clear(self):
        c = self.ctx; c.new_path(); c.set_source_rgb(*self.bg); c.paint()

    def text(self, s, y, size, rgb=(1, 1, 1), x=None):
        c = self.ctx; c.new_path()
        c.select_font_face("Poppins", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        c.set_font_size(size)
        e = c.text_extents(s)
        while e[2] > W - 60 and size > 20:
            size -= 2; c.set_font_size(size); e = c.text_extents(s)
        c.move_to((CX if x is None else x) - e[2] / 2 - e[0], y)
        c.set_source_rgb(*rgb); c.show_text(s); c.new_path()

    def follow(self, y=338):
        # Playbook P15: follow ask, only in the last 3 s once the result is on screen, smaller than the result line
        self.text("FOLLOW FOR A NEW ONE EVERY DAY", y, 24, (0.92, 0.92, 0.92))

    def emit(self, glow=1.5, extra=None):
        img = np.ndarray((PH, PW, 4), np.uint8, self.surf.get_data())[:, :, :3]
        if extra is not None:
            img = cv2.add(img, extra)
        small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        g = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), (PW, PH), interpolation=cv2.INTER_LINEAR)
        out = cv2.addWeighted(img, 1.0, g, glow, 0)
        self.ff.stdin.write(out.tobytes())
        self.frame_no += 1
        self.t = self.frame_no / FPS

    # sounds -----------------------------------------------------
    def snd(self, kind, f=440.0):
        key = (kind, round(f, 1))
        if key in self.cache:
            return self.cache[key]
        if kind == "note":      # soft bell/marimba
            n = int(SR * 0.5); t = np.arange(n) / SR
            s = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) + 0.12 * np.sin(6.01 * np.pi * f * t)) * np.exp(-t * 8)
        elif kind == "piano":
            n = int(SR * 1.1); t = np.arange(n) / SR
            s = sum(np.sin(2 * np.pi * f * k * t) * np.exp(-t * (2.5 + k * 1.5)) / k ** 1.3 for k in range(1, 6))
        elif kind == "pluck":
            n = int(SR * 0.18); t = np.arange(n) / SR
            s = np.sin(2 * np.pi * f * t) * np.exp(-t * 28)
        elif kind == "tick":
            n = int(SR * 0.05); t = np.arange(n) / SR
            s = np.sin(2 * np.pi * f * t) * np.exp(-t * 90)
        elif kind == "glass":
            n = int(SR * 0.7); t = np.arange(n) / SR
            noise = np.diff(np.random.randn(n), prepend=0) * np.exp(-t * 16) * 0.5
            s = noise + 0.25 * sum(np.sin(2 * np.pi * f * m * t) * np.exp(-t * (7 + j * 3)) for j, m in enumerate([1, 1.34, 1.79, 2.41]))
        elif kind == "bell":    # sync-family note: rounder bell with a longer ring
            n = int(SR * 0.9); t = np.arange(n) / SR
            s = (np.sin(2 * np.pi * f * t) * np.exp(-t * 4) + 0.4 * np.sin(4 * np.pi * f * t) * np.exp(-t * 7)
                 + 0.16 * np.sin(2 * np.pi * 3.01 * f * t) * np.exp(-t * 11) + 0.08 * np.sin(2 * np.pi * 4.2 * f * t) * np.exp(-t * 16))
        elif kind == "chime":   # marks a pattern moment (2-4 lines)
            n = int(SR * 1.8); t = np.arange(n) / SR
            s = sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t * d) for a, m, d in [(1, 1, 2.2), (0.5, 1.5, 3), (0.35, 2, 3.5), (0.2, 3, 5)])
        elif kind == "riser":   # f = length in seconds; builds into the sync moment and stops dead on it
            n = int(SR * f); t = np.arange(n) / SR; x = t / f
            ph = 2 * np.pi * np.cumsum(140 * 2 ** (x * 3)) / SR
            nz = np.cumsum(np.random.randn(n)); nz = nz - np.convolve(nz, np.ones(200) / 200, "same")
            s = (np.sin(ph) * 0.55 + np.sin(ph * 1.5) * 0.25 + nz / (np.abs(nz).max() + 1e-9) * 0.5) * x ** 2.2
            s[-int(SR * 0.01):] *= np.linspace(1, 0, int(SR * 0.01))
        elif kind == "boom":
            n = int(SR * 0.8); t = np.arange(n) / SR
            s = np.sin(2 * np.pi * (60 + 40 * np.exp(-t * 10)) * t) * np.exp(-t * 5) + 0.3 * np.random.randn(n) * np.exp(-t * 20)
        else:
            raise ValueError(kind)
        s = s * np.minimum(1, np.arange(len(s)) / 60)
        self.cache[key] = s.astype(np.float32)
        return self.cache[key]

    def play(self, kind, f=440.0, gain=0.2, at=None, pan=0.0):
        if at is None:
            # start the sound on the exact frame where the event first appears on screen
            at = max(0.0, math.ceil((self.sim - self.lead) * FPS - 1e-6) / FPS)
        self.events.append((at, kind, f, gain, max(-1.0, min(1.0, pan))))

    def finish(self, result, title, fmt):
        self.ff.stdin.close(); self.ff.wait()
        dur = self.frame_no / FPS
        aud = np.zeros((2, int(SR * (dur + 2))), np.float32)
        for (et, kind, f, g, pan) in self.events:
            if et >= dur: continue
            s = self.snd(kind, f) * g; i0 = int(et * SR)
            m = min(len(s), aud.shape[1] - i0)
            a = (pan + 1) * math.pi / 4          # equal-power pan, centre = full level in both ears
            aud[0, i0:i0 + m] += s[:m] * math.sqrt(2) * math.cos(a)
            aud[1, i0:i0 + m] += s[:m] * math.sqrt(2) * math.sin(a)
        # soft room reverb: decorrelated decaying noise per ear, mixed low
        rng = np.random.default_rng(7); n_ir = int(SR * 1.4); ti = np.arange(n_ir) / SR
        nfft = 1 << int(np.ceil(np.log2(aud.shape[1] + n_ir)))
        for ch in range(2):
            ir = (rng.standard_normal(n_ir) * np.exp(-ti * 4.5)).astype(np.float32); ir[: int(SR * 0.012)] = 0
            ir /= np.sqrt((ir ** 2).sum())
            wet = np.fft.irfft(np.fft.rfft(aud[ch], nfft) * np.fft.rfft(ir, nfft), nfft)[: aud.shape[1]]
            aud[ch] = aud[ch] + 0.22 * wet.astype(np.float32)
        # gentle compressor + limiter
        # ceiling 0.66 (-3.6 dBFS) leaves room for AAC overshoot (0.75 still peaked at 0.0 dB on dense glass_smash runs)
        aud = np.tanh(aud * 1.3) * 0.66
        aud = aud[:, : int(SR * dur)]
        wav = self.out + ".wav"
        with wave.open(wav, "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((aud.T * 32767).astype(np.int16).tobytes())
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", self.tmp, "-i", wav, "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "256k", "-ar", str(SR), "-ac", "2", "-movflags", "+faststart", "-shortest", self.out], check=True)
        os.remove(self.tmp); os.remove(wav)
        print(f"done: {dur:.1f}s format={fmt} title={title} result={result}")

PENTA = [0, 2, 4, 7, 9]
def penta(i, base=261.63):
    return base * 2 ** ((PENTA[i % 5] + 12 * (i // 5)) / 12)

def note(name):
    names = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
    p, o = name[:-1], int(name[-1])
    return 440 * 2 ** ((names[p] + 12 * (o + 1) - 69) / 12)

def shards(v, cx, cy, col, n, speed=(80, 360), spread=(0, 2 * math.pi)):
    for _ in range(n):
        a = v.rng.uniform(*spread); sp = v.rng.uniform(*speed)
        v.parts.append([cx, cy, math.cos(a) * sp, math.sin(a) * sp - 80, v.rng.uniform(0.7, 1.5), col,
                        v.rng.uniform(0, 6.3), v.rng.uniform(-9, 9), v.rng.uniform(4, 9)])

def step_draw_shards(v, g=700):
    c = v.ctx; dt = 1 / FPS
    for s in v.parts:
        s[3] += g * dt; s[0] += s[2] * dt; s[1] += s[3] * dt; s[4] -= dt; s[6] += s[7] * dt
        c.save(); c.translate(s[0], s[1]); c.rotate(s[6]); c.set_source_rgba(*s[5], max(0, min(1, s[4])))
        k = s[8]; c.move_to(-k, -k / 2); c.line_to(k, -k / 4); c.line_to(-k / 4, k); c.close_path(); c.fill(); c.restore()
    v.parts[:] = [s for s in v.parts if s[4] > 0]

def ball(c, x, y, r, col, shine=True):
    c.new_sub_path(); c.set_source_rgb(*col); c.arc(x, y, r, 0, 2 * math.pi); c.fill()
    if shine and r > 4:
        c.new_sub_path(); c.set_source_rgba(1, 1, 1, 0.8); c.arc(x - r * 0.3, y - r * 0.3, r * 0.33, 0, 2 * math.pi); c.fill()

# ---------------- 1. Ring Rush ----------------
def ring_rush(v):
    titles = ["CAN THE BALLS ESCAPE 20 RINGS?", "20 RINGS. HOW MANY BALLS?", "EVERY ESCAPE DOUBLES THE BALLS"]
    title = titles[v.rng.randrange(len(titles))]
    N, BR, G = 20, 5.5, 600.0
    R = [72 + i * 13.5 for i in range(N)]   # outer ring 328: spans y 337-993
    hue0 = v.rng.random()
    col = [hsv(hue0 + i / N * 0.9) for i in range(N)]
    alive = [True] * N
    ang = [v.rng.uniform(0, 6.28) for _ in range(N)]
    spin = [(1.1 + 0.05 * i) * (1 if i % 2 else -1) for i in range(N)]
    pos = np.array([[CX, CY - 20.0]]); vel = np.array([[v.rng.uniform(-200, 200), -150.0]])
    hues = np.array([v.rng.random()])
    v.parts = []
    SPACING, open_t, k = 3.05, 1.0, 0
    last_note, note_i, done_t = -1, 0, None
    sub = 6; dt = 1 / FPS / sub
    while True:
        t = v.t; v.sim = t
        for _ in range(sub):
            v.sim += dt
            for i in range(N): ang[i] += spin[i] * dt
            vel[:, 1] += G * dt; pos += vel * dt
            if k < N:
                r = R[k]
                gap = 0.0 if t < open_t else min(math.radians(150), math.radians(50) + (t - open_t) * math.radians(70))
                d = np.hypot(*(pos - [CX, CY]).T)
                a = (np.arctan2(pos[:, 1] - CY, pos[:, 0] - CX) - ang[k]) % (2 * math.pi)
                ingap = a < gap
                hit = (d + BR > r) & ~ingap
                if hit.any():
                    n = (pos[hit] - [CX, CY]) / d[hit, None]
                    vn = (vel[hit] * n).sum(1)
                    out = vn > 0
                    vv = vel[hit]; vv[out] -= 2 * vn[out, None] * n[out]
                    sp = np.hypot(*vv.T); vv *= np.maximum(1, 560 / np.maximum(sp, 1))[:, None]
                    vel[hit] = vv; pos[hit] = [CX, CY] + n * (r - BR)
                    if out.any() and v.sim - last_note > 0.045:
                        v.play("note", penta(note_i % 12, 392), 0.16); note_i += 1; last_note = v.sim
                if (ingap & (d - BR > r + 1)).any():
                    alive[k] = False
                    v.play("glass", 1400 + k * 60, 0.45); v.play("note", penta(k, 523), 0.3)
                    for j in range(0, 360, 6):
                        a2 = math.radians(j); shards(v, CX + math.cos(a2) * r, CY + math.sin(a2) * r, col[k], 1, (60, 260))
                    k += 1
                    open_t = max(1.0 + k * SPACING, t + 0.6)
                    if k < N:
                        lim = R[k] - BR - 1
                        dd = np.hypot(*(pos - [CX, CY]).T); far = dd > lim
                        pos[far] = [CX, CY] + (pos[far] - [CX, CY]) / dd[far, None] * lim
                        if len(pos) < 320:
                            add = min(len(pos), 320 - len(pos))
                            nv = vel[:add].copy(); nv[:, 0] *= -0.9; nv += np.random.uniform(-60, 60, nv.shape)
                            pos = np.vstack([pos, pos[:add]]); vel = np.vstack([vel, nv])
                            hues = np.concatenate([hues, (hues[:add] + 0.37) % 1])
                    else:
                        done_t = t
                        v.play("boom", 60, 0.7)
                        dirs = pos - [CX, CY]; dirs /= np.maximum(np.hypot(*dirs.T), 1)[:, None]
                        vel = dirs * np.random.uniform(500, 1100, (len(pos), 1)) + [0, -200]
        v.clear(); c = v.ctx
        for i in range(N):
            if not alive[i]: continue
            gap = 0.0 if (i != k or t < open_t) else min(math.radians(150), math.radians(50) + (t - open_t) * math.radians(70))
            c.set_line_width(3.6); c.set_source_rgb(*col[i]); c.new_sub_path()
            if gap > 0: c.arc(CX, CY, R[i], ang[i] + gap, ang[i] + 2 * math.pi)
            else: c.arc(CX, CY, R[i], 0, 2 * math.pi)
            c.stroke()
        step_draw_shards(v)
        for p, h in zip(pos, hues): ball(c, p[0], p[1], BR, hsv(h), False)
        v.text(title, TITLE_Y, 46)
        left = N - k
        v.text(f"{left} RINGS LEFT  ·  x{len(pos)}" if left else f"ESCAPED!  x{len(pos)} BALLS", INFO_Y, 40,
               hsv(v.t * 0.15) if left else (1, 0.85, 0.2))
        if done_t is not None and t >= max(done_t + 3.0, 61.5) - 3.0:
            v.follow(338)
        v.emit()
        if done_t is not None and v.t > max(done_t + 3.0, 61.5):
            return title, f"all {N} rings, {len(pos)} balls"
        if v.t > 75:
            return title, f"timeout at ring {k}"

# ---------------- 2. Colour War ----------------
def colour_war(v):
    title = v.rng.choice(["WHICH COLOUR WINS?", "PICK A COLOUR BEFORE IT STARTS", "4 BALLS. 1 WINNER."])
    names = v.rng.sample(["RED", "BLUE", "GREEN", "YELLOW", "PINK", "CYAN", "ORANGE", "PURPLE"], 4)
    cols = [PALETTE[n] for n in names]
    dark = [tuple(x * 0.32 for x in c) for c in cols]
    GN, CS = 22, 29  # cells
    x0, y0 = CX - GN * CS / 2, CY - GN * CS / 2
    grid = np.zeros((GN, GN), int)
    h = GN // 2
    grid[:h, :h], grid[:h, h:], grid[h:, :h], grid[h:, h:] = 0, 1, 2, 3
    balls = []
    for i, (gy, gx) in enumerate([(h // 2, h // 2), (h // 2, h + h // 2), (h + h // 2, h // 2), (h + h // 2, h + h // 2)]):
        a = v.rng.uniform(0, 2 * math.pi)
        a = a if abs(math.cos(a)) > 0.3 and abs(math.sin(a)) > 0.3 else a + 0.6
        balls.append([x0 + (gx + 0.5) * CS, y0 + (gy + 0.5) * CS, math.cos(a), math.sin(a), i])
    BR = 10; last = [-1] * 4; flips = 0
    for i in range(4): v.play("pluck", penta(i * 3, 330), 0.2, at=0.0)   # P14: sound with the first movement
    sub = 10
    while True:
        t = v.t; v.sim = t
        speed = 430 if t < 31 else 620
        if 30.9 < t <= 30.9 + 1 / FPS: v.play("boom", 60, 0.5)
        dt = 1 / FPS / sub
        if t < 61.5:
            for _ in range(sub):
                v.sim += dt
                for b in balls:
                    b[0] += b[2] * speed * dt; b[1] += b[3] * speed * dt
                    for axis in (0, 1):
                        sgn = 1 if b[2 + axis] > 0 else -1
                        px = b[0] + (sgn * BR if axis == 0 else 0); py = b[1] + (sgn * BR if axis == 1 else 0)
                        gx, gy = int((px - x0) // CS), int((py - y0) // CS)
                        if not (0 <= gx < GN and 0 <= gy < GN):
                            b[2 + axis] *= -1; continue
                        if grid[gy, gx] != b[4]:
                            grid[gy, gx] = b[4]; b[2 + axis] *= -1; flips += 1
                            if v.sim - last[b[4]] > 0.035:
                                v.play("pluck", penta(b[4] * 3 + v.rng.randrange(4), 330), 0.2); last[b[4]] = v.sim
                # tiny jitter so no ball locks into a loop
                for b in balls:
                    a = math.atan2(b[3], b[2]) + v.rng.uniform(-0.002, 0.002); b[2], b[3] = math.cos(a), math.sin(a)
        v.clear(); c = v.ctx
        for gy in range(GN):
            for gx in range(GN):
                c.set_source_rgb(*dark[grid[gy, gx]]); c.rectangle(x0 + gx * CS + 1, y0 + gy * CS + 1, CS - 2, CS - 2); c.fill()
        for b in balls: ball(c, b[0], b[1], BR, cols[b[4]])
        v.text(title, TITLE_Y, 48)
        counts = [(grid == i).sum() for i in range(4)]
        bw = W - 140; xx = 70
        for i in range(4):
            wdt = bw * counts[i] / grid.size
            c.set_source_rgb(*cols[i]); c.rectangle(xx, 302, wdt, 18); c.fill(); xx += wdt
        lead = int(np.argmax(counts))
        if t >= 30.5 and t < 33:
            v.text("ROUND 2: DOUBLE SPEED!", 282, 34, (1, 0.85, 0.2))
        elif t < 61.5:
            v.text(f"{names[lead]} LEADS  {100 * counts[lead] // grid.size}%", 282, 34, cols[lead])
        else:
            v.text(f"{names[lead]} WINS!", 286, 44, cols[lead])
            v.follow(342)
        v.emit(1.2)
        if t > 61.5 and t < 61.5 + 1 / FPS: v.play("boom", 60, 0.6); v.play("piano", note("C5"), 0.4)
        if t > 64.0:
            return title, f"{names[lead]} won with {100 * counts[lead] // grid.size}%"

# ---------------- 3. Guess the Tune ----------------
TUNES = {
    "FUR ELISE - BEETHOVEN": "E5 D#5 E5 D#5 E5 B4 D5 C5 A4 C4 E4 A4 B4 E4 G#4 B4 C5 E4 E5 D#5 E5 D#5 E5 B4 D5 C5 A4 C4 E4 A4 B4 E4 C5 B4 A4",
    "ODE TO JOY - BEETHOVEN": "E4 E4 F4 G4 G4 F4 E4 D4 C4 C4 D4 E4 E4 D4 D4 E4 E4 F4 G4 G4 F4 E4 D4 C4 C4 D4 E4 D4 C4 C4 D4 D4 E4 C4 D4 E4 F4 E4 C4 D4 E4 F4 E4 D4 C4 D4 G3",
    "TWINKLE TWINKLE LITTLE STAR": "C4 C4 G4 G4 A4 A4 G4 F4 F4 E4 E4 D4 D4 C4 G4 G4 F4 F4 E4 E4 D4 G4 G4 F4 F4 E4 E4 D4",
    "JINGLE BELLS": "E4 E4 E4 E4 E4 E4 E4 G4 C4 D4 E4 F4 F4 F4 F4 F4 E4 E4 E4 E4 D4 D4 E4 D4 G4 "
                    "E4 E4 E4 E4 E4 E4 E4 G4 C4 D4 E4 F4 F4 F4 F4 F4 E4 E4 E4 G4 G4 F4 D4 C4",
    "IN THE HALL OF THE MOUNTAIN KING - GRIEG": "A3 B3 C4 D4 E4 C4 E4 D#4 B3 D#4 D4 A#3 D4 A3 B3 C4 D4 E4 C4 E4 A4 G4 E4 C4 E4 G4",
}
# Playbook P22: a tune must not repeat within 7 days, so the Studio can pick it: GUESS_TUNE=<start of the name>

def guess_tune(v):
    name = v.rng.choice(list(TUNES))
    want = os.environ.get("GUESS_TUNE", "").upper()
    if want: name = next(n for n in TUNES if n.startswith(want))
    notes = [note(n) for n in TUNES[name].split()]
    title = v.rng.choice(["DO YOU RECOGNISE THE TUNE?", "NAME THIS SONG BEFORE THE END", "EVERY BOUNCE PLAYS A NOTE"])
    R, G = 300.0, 1100.0
    x, y, vx, vy = CX + 40, CY + 150, v.rng.uniform(-260, 260), 400.0   # P14: first bounce by ~0.25 s
    r0, rf = 14.0, R * 0.93
    tsurf = cairo.ImageSurface(cairo.FORMAT_RGB24, PW, PH); tctx = cairo.Context(tsurf); tctx.scale(SCALE, SCALE)
    hue, ni, sub = v.rng.random(), 0, 8
    last_note = -1.0
    while True:
        t = v.t; v.sim = t
        r = r0 + (rf - r0) * min(1, t / 60) ** 1.6
        if t < 60:
            for _ in range(sub):
                dt = 1 / FPS / sub; v.sim += dt
                vy += G * dt; x += vx * dt; y += vy * dt
                dx, dy = x - CX, y - CY; d = math.hypot(dx, dy) or 1
                if d + r > R:
                    nx, ny = dx / d, dy / d; vn = vx * nx + vy * ny
                    if vn > 0:
                        vx -= 2 * vn * nx; vy -= 2 * vn * ny
                        # no skimming round the wall: every bounce leaves with real inward speed
                        vn2 = vx * nx + vy * ny
                        if vn2 > -480: vx += (-480 - vn2) * nx; vy += (-480 - vn2) * ny
                        sp = math.hypot(vx, vy)
                        if sp < 700: vx *= 700 / sp; vy *= 700 / sp
                        if v.sim - last_note >= 0.11:   # the tune never plays faster than ~9 notes a second
                            v.play("piano", notes[ni % len(notes)], 0.33); ni += 1; hue += 0.047; last_note = v.sim
                            tctx.new_path(); tctx.set_line_width(2); tctx.set_source_rgb(*hsv(hue, 0.8, 0.55))
                            tctx.arc(x, y, r, 0, 2 * math.pi); tctx.stroke()
                    x, y = CX + nx * (R - r), CY + ny * (R - r)
        tarr = np.ndarray((PH, PW, 4), np.uint8, tsurf.get_data())[:, :, :3]
        if v.frame_no % max(1, FPS // 15) == 0:   # same fade speed at any frame rate
            tarr[:] = cv2.addWeighted(tarr, 0.985, tarr, 0, 0)
        v.clear(); c = v.ctx
        c.set_line_width(6); c.set_source_rgb(*hsv(hue + 0.5)); c.new_sub_path(); c.arc(CX, CY, R + 4, 0, 2 * math.pi); c.stroke()
        ball(c, x, y, r, hsv(hue))
        v.text(title, TITLE_Y, 46)
        if t < 60:
            v.text(f"NOTE {ni}", INFO_Y, 40, hsv(hue))
        else:
            v.text("IT WAS...", 268, 30)
            v.text(name, 318, 40, (1, 0.85, 0.2))
            if t >= 61.5: v.follow(344)
        v.emit(1.3, tarr)
        if 60 <= t < 60 + 1 / FPS: v.play("boom", 60, 0.5)
        if t > 64.5:
            return title, name

# ---------------- 4. Sync family: pendulum_wave, orbit_sync, arc_sync ----------------
# Shared engine. Each object i completes k[i] cycles in exactly 60 s, so all of them are back where they
# started at 1:00. At t = 60*p/q they share only a few positions: those moments are found from the real
# positions (phase keys) and labelled "N LINES" on screen, so every label is true.
SYNC_T, HOLD = 60.0, 0.8      # at 1:00 the picture holds still for 0.8 s so the line-up is plain to see
SYNC_END = 64.8
SYNC_COUNTS = [15, 18, 21, 24, 30]
SYNC_PALETTES = ["rainbow", "neon", "pastel", "fire", "ocean", "navy"]   # navy = white on navy

def sync_setup(v, default_n):
    """Playbook P23: dot count and palette for a sync video. Returns N, cols (one RGB per dot), accent(t), hue0."""
    N = v.count or default_n
    pal = v.palette or "rainbow"
    assert N in SYNC_COUNTS, f"count must be one of {SYNC_COUNTS}"
    assert pal in SYNC_PALETTES, f"palette must be one of {SYNC_PALETTES}"
    hue0 = v.rng.random()
    f = [i / (N - 1) for i in range(N)]
    if pal == "rainbow":
        cols = [hsv(hue0 + i / N) for i in range(N)]
        accent = lambda t, o=0.0, s=0.85: hsv(hue0 + o + t * 0.02, s, 1)
    elif pal == "neon":
        neon = [(1.0, 0.1, 0.85), (0.1, 0.95, 1.0), (0.55, 1.0, 0.1), (1.0, 0.95, 0.15), (0.6, 0.3, 1.0)]
        cols = [neon[i % 5] for i in range(N)]
        accent = lambda t, o=0.0, s=0.85: neon[int(t * 0.4 + o * 5) % 5]
    elif pal == "pastel":
        cols = [hsv(hue0 + i / N, 0.38, 1) for i in range(N)]
        accent = lambda t, o=0.0, s=0.85: hsv(hue0 + o + t * 0.02, 0.3, 1)
    elif pal == "fire":
        cols = [hsv(0.97 + 0.14 * x, 0.92, 1) for x in f]          # deep red -> orange -> amber
        accent = lambda t, o=0.0, s=0.85: hsv(0.06 + 0.04 * math.sin(t * 0.3 + o * 6), 0.7, 1)
    elif pal == "ocean":
        cols = [hsv(0.44 + 0.2 * x, 0.8, 1) for x in f]            # green -> teal -> blue
        accent = lambda t, o=0.0, s=0.85: hsv(0.52 + 0.06 * math.sin(t * 0.3 + o * 6), 0.55, 1)
    else:   # navy: white dots on a deep navy background
        v.bg = (0.03, 0.05, 0.17)
        cols = [(0.86 + 0.14 * x, 0.9 + 0.1 * x, 1.0) for x in f]
        accent = lambda t, o=0.0, s=0.85: (0.62, 0.78, 1.0)
    v.used = f"count {N}, palette {'white on navy' if pal == 'navy' else pal}"
    return N, cols, accent, hue0

def sync_pitches(N, base):
    # the same pitch range as the original 24 dots, however many dots there are
    return [penta(round(i * 23 / (N - 1)) if N > 24 else i, base) for i in range(N)]

def sync_tau(t):
    """Motion time: runs with the clock, stops for HOLD seconds at 1:00, then carries on."""
    return t if t < SYNC_T else (SYNC_T if t < SYNC_T + HOLD else t - HOLD)

def find_pattern_moments(keyfn, lo=8.0, hi=52.0, gap=3.5):
    cands = sorted({60.0 * p / q for q in range(2, 7) for p in range(1, q) if math.gcd(p, q) == 1})
    out = []
    for ts in cands:
        if not (lo <= ts <= hi): continue
        n = len(set(np.round(keyfn(ts), 2).tolist()))
        if 2 <= n <= 4 and all(abs(ts - o[0]) >= gap for o in out):
            out.append((ts, n))
    return out

def sync_hud(v, t, title, moments, hue0, accent=None, label_fn=None):
    acc = accent or (lambda tt, o=0.0, s=0.85: hsv(hue0 + o + tt * 0.02, s, 1))
    c = v.ctx
    v.text(title, TITLE_Y, 44)
    # timer: counts up, gold and pulsing for the last 5 s, then the result
    if t < SYNC_T:
        sec = int(t); pulse = math.exp(-(t % 1) * 6) if t >= SYNC_T - 5 else 0
        v.text(f"0:{sec:02d}", 290, 50 + 10 * pulse, (1, 0.85, 0.2) if t >= SYNC_T - 5 else (1, 1, 1))
    else:
        v.text("1:00  ALL IN SYNC!", 290, 46 + 10 * math.exp(-(t - SYNC_T) * 5), (1, 0.85, 0.2))
    # progress bar to 1:00 with a notch at every pattern moment
    x0, x1, yb = 190, 530, 308
    c.new_path(); c.set_source_rgba(1, 1, 1, 0.16); c.rectangle(x0, yb, x1 - x0, 4); c.fill()
    fr = min(1.0, t / SYNC_T)
    c.set_source_rgba(*(acc(t * 0.5, 0.0, 0.6) if t < SYNC_T else (1, 0.85, 0.2)), 0.9)
    c.rectangle(x0, yb, (x1 - x0) * fr, 4); c.fill()
    for ts, n in moments:
        xx = x0 + (x1 - x0) * ts / SYNC_T; done = t >= ts
        c.set_source_rgba(1, 1, 1, 0.9 if done else 0.4); c.rectangle(xx - 1.5, yb - 4, 3, 12); c.fill()
    c.new_sub_path(); c.set_source_rgba(1, 0.85, 0.2, 1 if t >= SYNC_T else 0.6); c.arc(x1, yb + 2, 6, 0, 2 * math.pi); c.fill()
    # pattern label for 1.5 s after each moment; follow line once the result is up (P15)
    extra = label_fn(t) if label_fn else None   # Playbook P24: a labelled mid-video moment (pendulum_wave only)
    shown = False
    for ts, n in moments:
        if ts <= t < ts + 1.5:
            a = min(1, (ts + 1.5 - t) * 3)
            txt = f"{extra}  {n} LINES" if extra else f"{n} LINES"
            col = acc(ts, 0.0, 0.5)
            if extra: a = 1.0; col = (0.55, 1.0, 0.85)
            v.text(txt, 340, 28, tuple(x * a for x in col)); shown = True
    if extra and not shown:
        v.text(extra, 340, 26, (0.55, 1.0, 0.85))
    if t >= SYNC_END - 3:
        v.follow(340)

def run_sync(v, title, k, pitches, pans_fn, pos, key, draw, hue0, gain=0.08, cols=None, accent=None, label_fn=None,
             label_chimes=()):
    """k: cycles per minute for each object; pos(t)->(xs, ys); key(t)->phase keys (equal key = same line);
    draw(c, t, xs, ys, glow, boost) draws the scene; pans_fn(i, m) gives the stereo pan of hit m of object i."""
    N = len(k); v.lead = 0.0
    moments = find_pattern_moments(key)
    for i in range(N):
        per = 60.0 / k[i]
        for m in range(int(SYNC_END / per) + 2):
            ht = m * per
            if ht > SYNC_T + 1e-6: ht += HOLD     # hits after the hold come later by the hold
            if ht <= SYNC_END + 0.5:
                v.play("bell", pitches[i], gain * (0.55 if m == 0 or abs(ht - SYNC_T) < 1e-6 else 1), at=ht, pan=pans_fn(i, m))
    for ts, n in moments:
        v.play("chime", pitches[min(N - 1, N // 2 + 5)] * 2, 0.11, at=ts)
    for lt in label_chimes:   # P24: a soft chime when the mid-video label changes
        v.play("chime", pitches[min(N - 1, N // 2 + 2)] * 3, 0.07, at=lt, pan=0.2)
    v.play("riser", 5.0, 0.2, at=SYNC_T - 5.0)
    for s in range(int(SYNC_T) - 5, int(SYNC_T)):
        v.play("tick", 2200, 0.16, at=float(s))
    v.play("boom", 55, 0.55, at=SYNC_T)
    for j, f in enumerate([pitches[0], pitches[0] * 1.5, pitches[0] * 2, pitches[0] * 2.52, pitches[0] * 3]):
        v.play("piano", f, 0.14, at=SYNC_T, pan=-0.4 + 0.2 * j)
    v.parts = []; burst = False
    kk = np.array(k, float)
    while True:
        t = v.t; tau = sync_tau(t)
        xs, ys = pos(tau)
        since = (tau * kk / 60.0 % 1.0) * 60.0 / kk
        if SYNC_T <= t < SYNC_T + HOLD: since = since * 0 + (t - SYNC_T)
        glow = np.exp(-since * 9.0)
        boost = 0.0
        for ts, n in moments:
            if ts <= t < ts + 1.0: boost = max(boost, math.exp(-(t - ts) * 4) * 0.6)
        if t >= SYNC_T: boost = max(boost, math.exp(-(t - SYNC_T) * 3) * 1.2)
        v.clear(); c = v.ctx
        draw(c, tau, xs, ys, glow, boost)
        c.save(); c.rectangle(0, 352, W, SAFE_BOTTOM - 352); c.clip()   # burst stays in the play area, off the text
        if t >= SYNC_T:
            if not burst:
                burst = True
                for i in range(N): shards(v, xs[i], ys[i], cols[i] if cols else hsv(hue0 + i / N), 5, (120, 520))
            dt = t - SYNC_T
            cx, cy = float(np.mean(xs)), float(np.mean(ys))
            for d0 in (0.0, 0.18):
                u = (dt - d0) / 1.4
                if 0 <= u < 1:
                    c.new_sub_path(); c.set_line_width(7 * (1 - u) + 1); c.set_source_rgba(1, 0.9, 0.5, 0.7 * (1 - u))
                    c.arc(cx, cy, 20 + 820 * u ** 0.7, 0, 2 * math.pi); c.stroke()
        step_draw_shards(v, 260)
        c.restore()
        if t >= SYNC_T:   # one soft flash (no strobing)
            c.set_source_rgba(1, 1, 1, 0.17 * math.exp(-(t - SYNC_T) * 6)); c.paint()
        sync_hud(v, t, title, moments, hue0, accent, label_fn)
        v.emit(1.45)
        if t >= SYNC_END:
            return moments

def trail_pts(pos, t, K=9, dt=0.011):
    return [pos(max(0.0, t - j * dt)) for j in range(K)]

def pendulum_wave(v):
    title = v.rng.choice(["WAIT FOR THE 60 SECOND MARK"])  # Playbook P21
    base, A, L = v.rng.choice([28, 30, 32]), 0.55, 280
    N, cols, accent, hue0 = sync_setup(v, 24)
    rows = np.array([352 + i * 621 / (N - 1) for i in range(N)], float)   # 352-973
    BR = 10 * min(1.0, 621 / (N - 1) / 27 * 1.05)                         # dots shrink a little when packed tighter
    k = [base + i for i in range(N)]; kk = np.array(k, float)
    edge = CX + L * math.sin(A)
    def pos(t): return CX + L * np.sin(A * np.cos(2 * np.pi * kk * t / 60)), rows
    def key(t): return np.round(pos(t)[0])
    def draw(c, t, xs, ys, glow, boost):
        c.set_line_width(1); c.set_source_rgba(1, 1, 1, 0.1)
        for i in range(N): c.move_to(CX - L * 0.56, rows[i]); c.line_to(CX + L * 0.56, rows[i])
        c.stroke()
        for i in range(N):   # bells flash on each tap
            c.new_sub_path(); c.set_source_rgba(*cols[i], 0.22 + 0.78 * glow[i]); c.rectangle(edge + 14, rows[i] - 9, 6 + 6 * glow[i], 18); c.fill()
        tp = trail_pts(pos, t)
        for j in range(len(tp) - 1, 0, -1):
            a = 0.32 * (1 - j / len(tp))
            for i in range(N):
                c.new_sub_path(); c.set_source_rgba(*cols[i], a); c.arc(tp[j][0][i], rows[i], BR * (1 - 0.5 * j / len(tp)), 0, 2 * math.pi); c.fill()
        c.set_line_width(2.5 + 3 * boost); c.set_source_rgba(*accent(t), 0.55 + 0.4 * min(1, boost))
        for i in range(N): (c.move_to if i == 0 else c.line_to)(xs[i], rows[i])
        c.stroke()
        for i in range(N): ball(c, xs[i], rows[i], BR * (1 + 0.35 * glow[i] + 0.4 * boost), cols[i])
    def dna(t):   # Playbook P24: 'LOOKS LIKE DNA...' 0:24-0:30, then 'DOUBLE HELIX!' for 1.5 s at the two-line halfway moment
        if 24.0 <= t < 30.0: return "LOOKS LIKE DNA..."
        if 30.0 <= t < 31.5: return "DOUBLE HELIX!"
        return None
    run_sync(v, title, k, sync_pitches(N, 196), lambda i, m: -0.6 + 1.2 * i / (N - 1), pos, key, draw, hue0,
             0.075 * math.sqrt(24 / N), cols, accent, dna, (30.0,))
    return title, f"aligned at 60s; {v.used}"

def orbit_sync(v):
    title = v.rng.choice(["WAIT FOR THE 60 SECOND MARK"])  # Playbook P21
    base = v.rng.choice([14, 15, 16, 18])
    N, cols, accent, hue0 = sync_setup(v, 24)
    rad = np.array([44 + i * 246 / (N - 1) for i in range(N)])   # up to 290: clear of the right-hand buttons
    DR = 7.5 * min(1.0, 246 / (N - 1) / 10.7 * 1.1)
    k = [base + i for i in range(N)]; kk = np.array(k, float)
    def ang(t): return -math.pi / 2 + 2 * np.pi * kk * t / 60
    def pos(t):
        a = ang(t); return CX + rad * np.cos(a), CY + rad * np.sin(a)
    def key(t): return np.round(np.degrees(ang(t)) % 360, 1) % 360
    def draw(c, t, xs, ys, glow, boost):
        for i in range(N):   # ring guides light up when their dot passes the top
            c.new_sub_path(); c.set_line_width(1.2 + 2 * glow[i]); c.set_source_rgba(*cols[i], 0.08 + 0.5 * glow[i])
            c.arc(CX, CY, rad[i], 0, 2 * math.pi); c.stroke()
        c.set_line_width(2); c.set_source_rgba(1, 1, 1, 0.18); c.move_to(CX, CY - 20); c.line_to(CX, CY - rad[-1] - 14); c.stroke()
        a = ang(t)
        for i in range(N):   # comet tails
            tail = min(1.1, 2 * math.pi * kk[i] / 60 * 0.16); segs = 10
            for j in range(segs):
                a1 = a[i] - tail * j / segs; a2 = a[i] - tail * (j + 1) / segs
                c.new_sub_path(); c.set_line_width(9 * (1 - j / segs) + 1); c.set_source_rgba(*cols[i], 0.42 * (1 - j / segs))
                c.arc(CX, CY, rad[i], a2, a1); c.stroke()
        c.set_line_width(2.2 + 3 * boost); c.set_source_rgba(*accent(t, 0.5, 0.5), 0.5 + 0.4 * min(1, boost))
        c.move_to(CX, CY)
        for i in range(N): c.line_to(xs[i], ys[i])
        c.stroke()
        for i in range(N): ball(c, xs[i], ys[i], DR * (1 + 0.45 * glow[i] + 0.4 * boost), cols[i])
        ball(c, CX, CY, 6, (1, 1, 1), False)
    run_sync(v, title, k, sync_pitches(N, 130.81), lambda i, m: -0.5 + 1.0 * i / (N - 1), pos, key, draw, hue0,
             0.085 * math.sqrt(24 / N), cols, accent)
    return title, f"aligned at 60s; {v.used}"

def arc_sync(v):
    title = v.rng.choice(["WAIT FOR THE 60 SECOND MARK"])  # Playbook P21
    base = v.rng.choice([6, 7, 8])
    N, cols, accent, hue0 = sync_setup(v, 21)
    AX, FY = 350.0, 930.0
    rx = np.array([44 + i * 216 / (N - 1) for i in range(N)])
    DR = 8.5 * min(1.0, 216 / (N - 1) / 10.8 * 1.1)   # 44-260: ends at x 90-610, clear of the right-hand buttons
    ry = rx * 1.55                                     # tall arches fill the play area (top at y ~527)
    k = [2 * (base + i) for i in range(N)]; kk = np.array(k, float)   # even: every dot is back on the left at 1:00
    def u_of(t):
        s = kk * t / 60; seg = np.floor(s); f = s - seg
        return np.where(seg % 2 == 0, f, 1 - f)
    def pos(t):
        ph = np.pi * (1 - u_of(t)); return AX + rx * np.cos(ph), FY - ry * np.sin(ph)
    def key(t): return np.round(u_of(t), 3)
    def draw(c, t, xs, ys, glow, boost):
        for i in range(N):
            c.save(); c.translate(AX, FY); c.scale(rx[i], ry[i]); c.new_sub_path(); c.arc(0, 0, 1, math.pi, 2 * math.pi); c.restore()
            c.set_line_width(1.2 + 2.2 * glow[i]); c.set_source_rgba(*cols[i], 0.09 + 0.55 * glow[i]); c.stroke()
        c.set_line_width(3); c.set_source_rgba(1, 1, 1, 0.35); c.move_to(AX - rx[-1] - 16, FY); c.line_to(AX + rx[-1] + 16, FY); c.stroke()
        u = u_of(t)
        for i in range(N):   # floor sparks where each dot lands
            if glow[i] > 0.05:
                side = -1 if u[i] < 0.5 else 1
                c.new_sub_path(); c.set_source_rgba(*cols[i], 0.8 * glow[i]); c.arc(AX + side * rx[i], FY, 4 + 10 * glow[i], 0, 2 * math.pi); c.fill()
        tp = trail_pts(pos, t)
        for j in range(len(tp) - 1, 0, -1):
            a = 0.34 * (1 - j / len(tp))
            for i in range(N):
                c.new_sub_path(); c.set_source_rgba(*cols[i], a); c.arc(tp[j][0][i], tp[j][1][i], DR * (1 - 0.5 * j / len(tp)), 0, 2 * math.pi); c.fill()
        c.set_line_width(2.2 + 3 * boost); c.set_source_rgba(*accent(t, 0.5, 0.5), 0.5 + 0.4 * min(1, boost))
        for i in range(N): (c.move_to if i == 0 else c.line_to)(xs[i], ys[i])
        c.stroke()
        for i in range(N): ball(c, xs[i], ys[i], DR * (1 + 0.45 * glow[i] + 0.4 * boost), cols[i])
    run_sync(v, title, k, sync_pitches(N, 146.83), lambda i, m: -0.65 if m % 2 == 0 else 0.65, pos, key, draw, hue0,
             0.09 * math.sqrt(21 / N), cols, accent)
    return title, f"aligned at 60s; {v.used}"

# ---------------- 5. Marble Race ----------------
def marble_race(v):
    title = v.rng.choice(["PICK A MARBLE AND WATCH", "WHO WINS THE MOST HEATS?", "MARBLE RACE: CHOOSE YOUR COLOUR"])
    names = ["RED", "BLUE", "GREEN", "YELLOW", "PINK", "CYAN", "ORANGE", "PURPLE"]
    cols = [PALETTE[n] for n in names]
    pegs = []
    for row in range(12):
        y = 420 + row * 44
        off = 0 if row % 2 else 24
        for x in range(98 + off, 630, 48): pegs.append((x, y))
    pegs = np.array(pegs, float)
    PR, MR, G = 5, 10, 260.0
    points = [0] * 8; heat = 0; standings_t = None
    def new_heat():
        xs = v.rng.sample(range(120, 600, 12), 8)
        return np.array([[x, 362.0] for x in xs]), np.tile([0.0, 160.0], (8, 1)), [None] * 8, []   # P14: dropping from 0.0 s
    pos, vel, fin, order = new_heat(); heat = 1; heat_start = 0.0; last_tick = -1
    sub = 8
    while True:
        t = v.t
        v.sim = t
        if standings_t is None:
            for _ in range(sub):
                dt = 1 / FPS / sub; v.sim += dt
                act = np.array([f is None for f in fin])
                vel[act, 1] += G * dt; pos[act] += vel[act] * dt
                for i in np.where(act)[0]:
                    dp = pegs - pos[i]; d2 = (dp ** 2).sum(1); j = np.argmin(d2)
                    if d2[j] < (PR + MR) ** 2:
                        d = math.sqrt(d2[j]) or 1; n = -dp[j] / d
                        vn = vel[i] @ n
                        if vn < 0:
                            vel[i] -= 1.55 * vn * n; vel[i, 0] += v.rng.uniform(-25, 25)
                            if v.sim - last_tick > 0.03: v.play("tick", 1800 + i * 90, 0.16); last_tick = v.sim
                        pos[i] = pegs[j] + n * (PR + MR)
                    if pos[i, 0] < 50 + MR: pos[i, 0] = 50 + MR; vel[i, 0] = abs(vel[i, 0])
                    if pos[i, 0] > 670 - MR: pos[i, 0] = 670 - MR; vel[i, 0] = -abs(vel[i, 0])
                    sp = math.hypot(*vel[i])
                    if sp > 380: vel[i] *= 380 / sp
                    if sp < 25: vel[i] += [v.rng.uniform(-120, 120), 60]
                    if pos[i, 1] > 950:
                        fin[i] = len(order); order.append(i); points[i] += 8 - fin[i]
                        v.play("note", penta(8 - fin[i], 392), 0.3)
                for i in range(8):
                    for j in range(i + 1, 8):
                        if fin[i] is None and fin[j] is None:
                            dp = pos[j] - pos[i]; d = math.hypot(*dp)
                            if 0 < d < 2 * MR:
                                n = dp / d; rv = (vel[j] - vel[i]) @ n
                                if rv < 0: vel[i] += rv * n; vel[j] -= rv * n
                                pos[i] -= n * (2 * MR - d) / 2; pos[j] += n * (2 * MR - d) / 2
            if 5 <= len(order) < 8:
                # no waiting for stragglers: the rest are placed by how far down they are
                rest = sorted([i for i in range(8) if fin[i] is None], key=lambda i: -pos[i, 1])
                for i in rest:
                    fin[i] = len(order); order.append(i); points[i] += 8 - fin[i]
            if len(order) == 8:
                if t > 58:
                    standings_t = t; v.play("boom", 60, 0.5); v.play("piano", note("C5"), 0.4)
                else:
                    v.play("boom", 70, 0.35)
                    pos, vel, fin, order = new_heat(); heat += 1; heat_start = t
        v.clear(); c = v.ctx
        c.set_line_width(3); c.set_source_rgb(0.4, 0.4, 0.5); c.rectangle(50, 350, 620, 635); c.stroke()
        for (px, py) in pegs:
            c.new_sub_path(); c.set_source_rgb(0.55, 0.6, 0.9); c.arc(px, py, PR, 0, 2 * math.pi); c.fill()
        c.set_source_rgb(1, 1, 1); c.rectangle(50, 950, 620, 3); c.fill()
        for i in range(8):
            if fin[i] is None: ball(c, pos[i, 0], pos[i, 1], MR, cols[i])
        v.text(title, 200, 42)
        if standings_t is None:
            v.text(f"HEAT {heat}  ·  POINTS", 246, 28, (1, 0.85, 0.2))
            rank = sorted(range(8), key=lambda i: -points[i])
            for k, i in enumerate(rank):
                bx = 108 + k * 72
                ball(c, bx, 278, 12, cols[i]); v.text(f"{points[i]}", 334, 24, (1, 1, 1), x=bx)
        else:
            best = int(np.argmax(points))
            pulse = 70 + 8 * math.sin((t - standings_t) * 6)
            ball(c, CX, CY, pulse, cols[best])
            v.text(f"{points[best]} POINTS", CY + 140, 40, (1, 1, 1))
            v.text(f"{names[best]} WINS OVERALL!", 290, 46, cols[best])
            if t >= standings_t + 0.5: v.follow(334)
        # softer glow on the finale so the big winner ball keeps its true colour (orange read as yellow at 1.2)
        v.emit(1.2 if standings_t is None else 0.35)
        if standings_t is not None and t > standings_t + 3.5:
            return title, f"{heat} heats, {names[int(np.argmax(points))]} won"
        if t > 80:
            return title, "timeout"

# ---------------- 6. Glass Smash ----------------
def glass_smash(v):
    title = v.rng.choice(["CAN IT BREAK ALL 100?", "100 PANES OF GLASS. 1 BALL.", "IT GETS FASTER EVERY 10 PANES"])
    NP, top, bot = 100, 520, 990
    th = (bot - top) / NP
    hue0 = v.rng.random()
    G = 1600.0; BR = 14   # bounce apex stays below the counter
    x, y, vx, vy = CX, 380.0, v.rng.choice([-1, 1]) * 240.0, 300.0   # P14: first pane breaks by ~0.26 s
    broken = 0; v.parts = []; done_t = None
    sub = 8
    while True:
        t = v.t; v.sim = t
        for _ in range(sub):
            dt = 1 / FPS / sub; v.sim += dt
            vy += G * dt; x += vx * dt; y += vy * dt
            if x < 60 + BR: x = 60 + BR; vx = abs(vx)
            if x > 660 - BR: x = 660 - BR; vx = -abs(vx)
            surface = top + broken * th
            if broken < NP and y + BR >= surface and vy > 0:
                Tn = 0.88 - 0.5 * broken / (NP - 1)
                vy = -G * Tn / 2; y = surface - BR
                cl = hsv(hue0 + broken / NP * 0.8, 0.5, 1)
                shards(v, x, surface, cl, 14, (120, 420), (-math.pi, 0))
                for _k in range(10): shards(v, v.rng.uniform(70, 650), surface, cl, 1, (40, 200), (-math.pi, 0))
                broken += 1
                v.play("glass", 1200 + broken * 18, 0.42)
                if broken % 10 == 0:
                    v.play("boom", 60, 0.45); vx *= 1.06
                if broken == NP: done_t = v.sim
        v.clear(); c = v.ctx
        for i in range(broken, NP):
            yy = top + i * th; cl = hsv(hue0 + i / NP * 0.8, 0.45, 0.9)
            c.set_source_rgba(*cl, 0.6); c.rectangle(60, yy + 0.6, 600, th - 1.4); c.fill()
            c.set_source_rgba(1, 1, 1, 0.45); c.rectangle(60, yy + 0.6, 600, 0.8); c.fill()   # soft edge: no shimmer after TikTok's compression
        step_draw_shards(v, 900)
        ball(c, x, y, BR, (1, 1, 1))
        v.text(title, TITLE_Y, 46)
        v.text(f"{NP - broken} LEFT" if broken < NP else "ALL 100 BROKEN!", INFO_Y, 44 if broken < NP else 50,
               (1, 0.85, 0.2) if broken == NP else hsv(hue0 + broken / NP))
        if done_t is not None and t >= max(done_t + 2.5, 61.5) - 3.0:
            v.follow(338)
        v.emit(1.3)
        if done_t is not None and v.t > max(done_t + 2.5, 61.5):
            return title, "all 100 broken"
        if t > 80:
            return title, f"timeout at {broken}"

# ---------------- 7. Spiral Countdown ----------------
def spiral_countdown(v):
    title = v.rng.choice(["WATCH IT HIT ZERO", "1000 TO 0 IN ONE MINUTE", "WAIT FOR ZERO"])
    N = 1000; hue0 = v.rng.random()
    k = np.arange(N); th = np.sqrt(k / N) * 2 * math.pi * 11; rr = 30 + 290 * np.sqrt(k / N)  # max 320 px: whole spiral inside the 720 px width
    px, py = CX + rr * np.cos(th), CY + rr * np.sin(th)
    rate = N / 59.0; eaten = 0; v.parts = []; last_tick = -1; end = None
    v.lead = 0.0
    while True:
        t = v.t; v.sim = t
        target = min(N, int((t + 1 / FPS) * rate))   # P14: eating from the first frame
        while eaten < target:
            i = N - 1 - eaten; eaten += 1
            if t - last_tick > 0.03: v.play("tick", 900 + eaten * 1.4, 0.2); last_tick = t
            if eaten % 100 == 0:
                v.play("note", penta(eaten // 100 + 3, 330), 0.35)
                shards(v, px[i], py[i], hsv(hue0 + i / N), 18, (60, 300))
        rem = N - eaten
        v.clear(); c = v.ctx
        for b in range(0, rem, 50):
            c.set_source_rgb(*hsv(hue0 + b / N * 1.5 + t * 0.03))
            for i in range(b, min(rem, b + 50)):
                c.new_sub_path(); c.arc(px[i], py[i], 3.6, 0, 2 * math.pi)
            c.fill()
        if rem:
            ball(c, px[rem - 1], py[rem - 1], 11, (1, 1, 1))
        step_draw_shards(v, 500)
        v.text(title, TITLE_Y, 48)
        v.text(f"{rem}", 305, 60 if rem else 70, (1, 0.85, 0.2) if rem == 0 else (1, 1, 1))
        if end is not None: v.follow(340)
        v.emit(1.5)
        if rem == 0 and end is None:
            end = t; v.play("boom", 60, 0.6); v.play("piano", note("C5"), 0.4)
            for j in range(0, 360, 4):
                a = math.radians(j); shards(v, CX + math.cos(a) * 60, CY + math.sin(a) * 60, hsv(j / 360), 1, (200, 600))
        if end is not None and t > end + 3:
            return title, "reached zero"

# ---------------- 8. Shape Pour (Playbook P26 test) ----------------
# Coloured sand pours from a moving spout and settles only inside a hidden outline, bottom row first, so the
# shape appears bit by bit. Grain i lands at exactly 60*(i+1)/N s: half full at 0:30, completely full at 1:00,
# when the outline flashes and the name is revealed. Shapes: SHAPE env var picks one, else random.
SHAPES = ["STAR", "HEART", "FISH", "HOUSE", "ROCKET", "CAT", "TREE", "ANCHOR", "UMBRELLA", "BELL"]

def shape_path(c, name):
    """Fill the shape into context c (logical units). Holes are cut with OPERATOR_CLEAR."""
    def fill(): c.set_operator(cairo.OPERATOR_OVER); c.set_source_rgb(1, 1, 1); c.fill()
    def hole(): c.set_operator(cairo.OPERATOR_CLEAR); c.fill(); c.set_operator(cairo.OPERATOR_OVER)
    def poly(pts):
        c.new_path(); c.move_to(*pts[0])
        for p in pts[1:]: c.line_to(*p)
        c.close_path()
    def ell(x, y, rx, ry, a0=0, a1=2 * math.pi):
        c.new_path(); c.save(); c.translate(x, y); c.scale(rx, ry); c.arc(0, 0, 1, a0, a1); c.restore(); c.close_path()
    def stroke(w):
        c.set_operator(cairo.OPERATOR_OVER); c.set_source_rgb(1, 1, 1); c.set_line_width(w)
        c.set_line_cap(cairo.LINE_CAP_ROUND); c.stroke()
    if name == "STAR":
        pts = []
        for k in range(10):
            r = 255 if k % 2 == 0 else 105; a = -math.pi / 2 + k * math.pi / 5
            pts.append((CX + r * math.cos(a), 720 + r * math.sin(a)))
        poly(pts); fill()
    elif name == "HEART":
        ts = np.linspace(0, 2 * math.pi, 200)
        pts = [(CX + 15 * 16 * math.sin(t) ** 3, 690 - 15 * (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))) for t in ts]
        poly(pts); fill()
    elif name == "FISH":
        ell(330, 710, 190, 120); fill()
        poly([(480, 710), (600, 600), (600, 820)]); fill()       # tail
        poly([(300, 595), (380, 545), (410, 600)]); fill()       # top fin
        ell(220, 680, 20, 20); hole()                             # eye
    elif name == "HOUSE":
        poly([(140, 660), (CX, 465), (580, 660)]); fill()         # roof
        c.new_path(); c.rectangle(185, 650, 350, 300); fill()     # walls
        c.new_path(); c.rectangle(460, 500, 55, 110); fill()      # chimney
        c.new_path(); c.rectangle(320, 820, 80, 130); hole()      # door
        c.new_path(); c.rectangle(220, 700, 70, 70); hole()       # windows
        c.new_path(); c.rectangle(430, 700, 70, 70); hole()
    elif name == "ROCKET":
        c.new_path(); c.move_to(CX, 455); c.curve_to(450, 540, 450, 640, 445, 820); c.line_to(275, 820)
        c.curve_to(270, 640, 270, 540, CX, 455); c.close_path(); fill()        # body and nose
        poly([(285, 700), (200, 860), (285, 820)]); fill()        # fins
        poly([(435, 700), (520, 860), (435, 820)]); fill()
        poly([(320, 820), (400, 820), (385, 870), (335, 870)]); fill()        # nozzle
        poly([(330, 880), (390, 880), (CX, 960)]); fill()         # flame
        ell(CX, 620, 42, 42); hole()                              # window
    elif name == "CAT":
        ell(CX, 750, 205, 180); fill()                            # head
        poly([(180, 680), (195, 490), (320, 590)]); fill()       # ears
        poly([(540, 680), (525, 490), (400, 590)]); fill()
        ell(285, 720, 34, 22); hole(); ell(435, 720, 34, 22); hole()          # eyes
        poly([(335, 790), (385, 790), (CX, 820)]); hole()         # nose
        for s in (-1, 1):                                         # whisker gaps
            for dy in (-12, 14):
                c.new_path(); c.move_to(CX + s * 70, 815); c.line_to(CX + s * 200, 815 + dy * 2)
                c.set_operator(cairo.OPERATOR_CLEAR); c.set_line_width(9); c.stroke(); c.set_operator(cairo.OPERATOR_OVER)
    elif name == "TREE":
        poly([(CX, 455), (470, 600), (250, 600)]); fill()
        poly([(CX, 540), (530, 740), (190, 740)]); fill()
        poly([(CX, 650), (590, 880), (130, 880)]); fill()
        c.new_path(); c.rectangle(325, 875, 70, 85); fill()       # trunk
    elif name == "ANCHOR":
        c.new_path(); c.arc(CX, 500, 38, 0, 2 * math.pi); c.set_operator(cairo.OPERATOR_OVER); c.set_source_rgb(1, 1, 1)
        c.set_line_width(26); c.stroke()                          # ring
        c.new_path(); c.move_to(CX, 538); c.line_to(CX, 925); stroke(40)                  # shank
        c.new_path(); c.move_to(250, 610); c.line_to(470, 610); stroke(34)               # stock
        c.new_path(); c.arc(CX, 720, 210, math.radians(10), math.radians(170)); stroke(38)  # arms
        poly([(135, 720), (120, 640), (205, 700)]); fill()        # flukes
        poly([(585, 720), (600, 640), (515, 700)]); fill()
    elif name == "UMBRELLA":
        c.new_path(); c.arc(CX, 690, 250, math.pi, 2 * math.pi)  # canopy with scalloped edge
        c.close_path(); fill()
        for k in range(5):
            ell(CX - 200 + 100 * k, 690, 50, 32, 0, math.pi); hole()
        c.new_path(); c.move_to(CX, 450); c.line_to(CX, 420); stroke(14)                 # tip
        c.new_path(); c.move_to(CX, 690); c.line_to(CX, 900); stroke(22)                 # shaft
        c.new_path(); c.arc(CX - 45, 900, 45, 0, math.pi); stroke(22)                     # hook
    elif name == "BELL":
        c.new_path(); c.move_to(170, 870); c.curve_to(250, 820, 250, 760, 255, 640)
        c.curve_to(262, 520, 300, 485, CX, 485); c.curve_to(420, 485, 458, 520, 465, 640)
        c.curve_to(470, 760, 470, 820, 550, 870); c.close_path(); fill()                  # bell
        c.new_path(); c.rectangle(170, 865, 380, 30); fill()                              # lip
        ell(CX, 935, 40, 32); fill()                                                      # clapper
        c.new_path(); c.arc(CX, 470, 26, 0, 2 * math.pi); fill()                          # crown
    else:
        raise ValueError(name)

def shape_pour(v):
    title = "GUESS THE SHAPE BEFORE 1:00"   # Playbook P26, word for word
    want = os.environ.get("SHAPE", "").upper()
    name = want if want in SHAPES else v.rng.choice(SHAPES)
    # mask of the hidden shape, in logical units
    ms = cairo.ImageSurface(cairo.FORMAT_A8, W, H); mc = cairo.Context(ms)
    shape_path(mc, name); ms.flush()
    stride = ms.get_stride()
    mask = np.ndarray((H, stride), np.uint8, ms.get_data())[:, :W].copy()
    CELL = 7
    ys_, xs_ = np.mgrid[CELL // 2:H:CELL, CELL // 2:W:CELL]
    ins = mask[ys_, xs_] > 127
    tx, ty = xs_[ins].astype(float), ys_[ins].astype(float)
    N = len(tx)
    pri = ty + np.array([v.rng.uniform(0, CELL * 2.2) for _ in range(N)])     # bottom rows first, a little loose
    order = np.argsort(-pri); tx, ty = tx[order], ty[order]
    land = 60.0 * (np.arange(N) + 1) / N
    SY, G = 388.0, 1500.0
    # spout follows where the sand is landing (smoothed), so the stream pours down onto the pile
    win = 70
    csum = np.concatenate([[0], np.cumsum(tx)])
    ahead = np.array([(csum[min(N, i + win)] - csum[i]) / (min(N, i + win) - i) for i in range(N)])
    sx = np.copy(ahead)
    for i in range(1, N): sx[i] = sx[i - 1] * 0.96 + ahead[i] * 0.04
    sx = np.clip(sx, 150, 570)
    fl = np.sqrt(2 * (ty - SY) / G)
    launch = land - fl
    hue0 = v.rng.random()
    band = (np.arange(N) * 10 // N)
    cols = [hsv(hue0 + 0.09 * b + v.rng.uniform(-0.01, 0.01), 0.62, v.rng.uniform(0.82, 1.0)) for b in band]
    # sound: sand patter, a rising note every 2% and a chime every 10%, riser and chord into 1:00
    last = -1
    for i in range(N):
        if land[i] - last >= 0.07:
            v.play("tick", v.rng.uniform(2400, 3800), 0.07, at=float(land[i]), pan=(tx[i] - CX) / 360); last = land[i]
    for j in range(1, 50):
        v.play("note", penta(j % 15, 262), 0.2, at=60.0 * j / 50, pan=0.3 * math.sin(j))
    for j in range(1, 10):
        v.play("chime", penta(10 + j % 5, 262), 0.08, at=6.0 * j)
    v.play("riser", 5.0, 0.18, at=55.0)
    for s in range(55, 60): v.play("tick", 2200, 0.15, at=float(s))
    v.play("boom", 55, 0.55, at=60.0)
    for j, f in enumerate([note("C4"), note("G4"), note("C5"), note("E5"), note("G5")]):
        v.play("piano", f, 0.14, at=60.0, pan=-0.4 + 0.2 * j)
    # outline for the reveal only
    cnts, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    layer = cairo.ImageSurface(cairo.FORMAT_ARGB32, PW, PH); lc = cairo.Context(layer); lc.scale(SCALE, SCALE)
    drawn = 0; v.parts = []; burst = False; v.lead = 0.0
    GR = CELL * 0.66
    while True:
        t = v.t
        while drawn < N and land[drawn] <= t + 1e-9:
            lc.new_sub_path(); lc.set_source_rgb(*cols[drawn]); lc.arc(tx[drawn], ty[drawn], GR, 0, 2 * math.pi); lc.fill()
            drawn += 1
        v.clear(); c = v.ctx
        c.save(); c.identity_matrix(); c.set_source_surface(layer, 0, 0); c.paint(); c.restore()
        # grains in the air
        if t < 60:
            # launch times are not strictly in order (different drops), so scan a window
            lo = max(0, drawn); hi = min(N, drawn + 400)
            for i in range(lo, hi):
                if launch[i] <= t < land[i]:
                    u = (t - launch[i]) / fl[i]
                    x = sx[i] + (tx[i] - sx[i]) * u; y = SY + (ty[i] - SY) * u * u
                    c.new_sub_path(); c.set_source_rgb(*cols[i]); c.arc(x, y, GR * 0.8, 0, 2 * math.pi); c.fill()
            spx = float(np.interp(t, launch, sx)) if t > launch[0] else float(sx[0])
            c.set_source_rgb(0.75, 0.75, 0.8)
            c.new_path(); c.move_to(spx - 34, 352); c.line_to(spx + 34, 352); c.line_to(spx + 8, 384); c.line_to(spx - 8, 384); c.close_path(); c.fill()
            c.set_source_rgb(*cols[min(drawn, N - 1)])
            c.new_path(); c.move_to(spx - 26, 356); c.line_to(spx + 26, 356); c.line_to(spx + 18, 366); c.line_to(spx - 18, 366); c.close_path(); c.fill()
        else:
            dt = t - 60
            if not burst:
                burst = True
                for cn in cnts:
                    for p in cn[:: max(1, len(cn) // 30)]:
                        shards(v, float(p[0][0]), float(p[0][1]), (1, 0.85, 0.3), 2, (100, 400))
            a = math.exp(-dt * 1.5) * 0.9 + 0.35
            c.set_source_rgba(1, 0.85, 0.3, min(1, a)); c.set_line_width(4)
            for cn in cnts:
                c.new_path(); c.move_to(float(cn[0][0][0]), float(cn[0][0][1]))
                for p in cn[1:]: c.line_to(float(p[0][0]), float(p[0][1]))
                c.close_path(); c.stroke()
            c.save(); c.identity_matrix()
            c.set_source_rgba(1, 1, 1, 0.35 * math.exp(-dt * 4)); c.mask_surface(layer, 0, 0); c.restore()
        c.save(); c.rectangle(0, 352, W, SAFE_BOTTOM - 352); c.clip(); step_draw_shards(v, 300); c.restore()
        v.text(title, TITLE_Y, 44)
        if t < 60:
            sec = int(t); gold = t >= 55
            v.text(f"0:{sec:02d}", 290, 50 + (10 * math.exp(-(t % 1) * 6) if gold else 0), (1, 0.85, 0.2) if gold else (1, 1, 1))
            v.text(f"{int(100 * drawn / N)}% FILLED", 336, 24, (0.8, 0.8, 0.85))
        else:
            v.text(f"IT WAS... {name}!", 296, 48 + 10 * math.exp(-(t - 60) * 5), (1, 0.85, 0.2))
            if t >= 61.5: v.follow(342)
        v.emit(0.7)
        if t >= 64.5:
            return title, f"filled at 60s; shape {name}; {N} grains"

FORMATS = {f.__name__: f for f in [pendulum_wave, orbit_sync, arc_sync, guess_tune, glass_smash, shape_pour,
                                   ring_rush, colour_war, marble_race, spiral_countdown]}

if __name__ == "__main__":
    fmt, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    v = Video(out, seed)
    v.parts = []
    cnt = sys.argv[4] if len(sys.argv) > 4 else os.environ.get("SYNC_COUNT")
    pal = sys.argv[5] if len(sys.argv) > 5 else os.environ.get("SYNC_PALETTE")
    v.count = int(cnt) if cnt else None
    v.palette = pal or None
    title, result = FORMATS[fmt](v)
    v.finish(result, title, fmt)
