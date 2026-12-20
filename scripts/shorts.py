"""Satisfying physics shorts for TikTok, all drawn and voiced in code (no third-party audio or images).

Usage: python3 scripts/shorts.py FORMAT SEED OUT.mp4
FORMAT: ring_rush | colour_war | guess_tune | pendulum_wave | marble_race | glass_smash | spiral_countdown
Prints one line: done: <seconds>s format=<f> title=<title> result=<what happened>
Every format runs 61-66 s with something happening at least every second.

Layout (TikTok safe zone, Playbook "Ball Escape" rule): drawing uses logical 720x1280 units, rendered at 1.5x to
1080x1920. All text sits in the top band (title at TITLE_Y, counters/results at INFO_Y); the play area stays
between y 335 and 1000, clear of TikTok's caption/username (bottom ~22%) and top tabs (top ~12%).
"""
import math, os, random, subprocess, sys, wave
import numpy as np, cairocffi as cairo, cv2

W, H, FPS, SR = 720, 1280, 30, 44100      # logical drawing units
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
        self.ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{PW}x{PH}",
                                    "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                                    "-profile:v", "high", "-maxrate", "18M", "-bufsize", "36M",
                                    "-pix_fmt", "yuv420p", self.tmp], stdin=subprocess.PIPE)
        self.events = []
        self.cache = {}
        self.sim = 0.0          # physics time of the current sub-step
        self.lead = 1.0 / FPS    # frames show the state one step ahead of their timestamp

    def clear(self):
        c = self.ctx; c.new_path(); c.set_source_rgb(0, 0, 0); c.paint()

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
        elif kind == "boom":
            n = int(SR * 0.8); t = np.arange(n) / SR
            s = np.sin(2 * np.pi * (60 + 40 * np.exp(-t * 10)) * t) * np.exp(-t * 5) + 0.3 * np.random.randn(n) * np.exp(-t * 20)
        else:
            raise ValueError(kind)
        s = s * np.minimum(1, np.arange(len(s)) / 60)
        self.cache[key] = s.astype(np.float32)
        return self.cache[key]

    def play(self, kind, f=440.0, gain=0.2, at=None):
        if at is None:
            # start the sound on the exact frame where the event first appears on screen
            at = max(0.0, math.ceil((self.sim - self.lead) * FPS - 1e-6) / FPS)
        self.events.append((at, kind, f, gain))

    def finish(self, result, title, fmt):
        self.ff.stdin.close(); self.ff.wait()
        dur = self.frame_no / FPS
        aud = np.zeros(int(SR * (dur + 2)), np.float32)
        for (et, kind, f, g) in self.events:
            if et >= dur: continue
            s = self.snd(kind, f) * g; i0 = int(et * SR)
            m = min(len(s), len(aud) - i0); aud[i0:i0 + m] += s[:m]
        # gentle compressor + limiter
        # ceiling 0.66 (-3.6 dBFS) leaves room for AAC overshoot (0.75 still peaked at 0.0 dB on dense glass_smash runs)
        aud = np.tanh(aud * 1.3) * 0.66
        aud = aud[: int(SR * dur)]
        wav = self.out + ".wav"
        with wave.open(wav, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((aud * 32767).astype(np.int16).tobytes())
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", self.tmp, "-i", wav, "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "192k", "-movflags", "+faststart", "-shortest", self.out], check=True)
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
}
def guess_tune(v):
    name = v.rng.choice(list(TUNES)); notes = [note(n) for n in TUNES[name].split()]
    title = v.rng.choice(["DO YOU RECOGNISE THE TUNE?", "NAME THIS SONG BEFORE THE END", "EVERY BOUNCE PLAYS A NOTE"])
    R, G = 300.0, 1100.0
    x, y, vx, vy = CX + 40, CY + 150, v.rng.uniform(-260, 260), 400.0   # P14: first bounce by ~0.25 s
    r0, rf = 14.0, R * 0.93
    tsurf = cairo.ImageSurface(cairo.FORMAT_RGB24, PW, PH); tctx = cairo.Context(tsurf); tctx.scale(SCALE, SCALE)
    hue, ni, sub = v.rng.random(), 0, 8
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
                        sp = math.hypot(vx, vy)
                        if sp < 700: vx *= 700 / sp; vy *= 700 / sp
                        v.play("piano", notes[ni % len(notes)], 0.33); ni += 1; hue += 0.047
                        tctx.new_path(); tctx.set_line_width(2); tctx.set_source_rgb(*hsv(hue, 0.8, 0.55))
                        tctx.arc(x, y, r, 0, 2 * math.pi); tctx.stroke()
                    x, y = CX + nx * (R - r), CY + ny * (R - r)
        tarr = np.ndarray((PH, PW, 4), np.uint8, tsurf.get_data())[:, :, :3]
        if v.frame_no % 2 == 0:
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

# ---------------- 4. Pendulum Wave ----------------
def pendulum_wave(v):
    title = v.rng.choice(["WAIT FOR THE 60 SECOND MARK", "THEY ALL LINE UP AT 0:60", "24 PENDULUMS. 1 PERFECT MOMENT."])
    N, base, A, L = 24, 30, 0.55, 280
    hue0 = v.rng.random()
    rows = [352 + i * 27 for i in range(N)]   # 352-973
    v.lead = 0.0  # positions are worked out exactly for each frame's own time
    edge = CX + L * math.sin(A)
    # each pendulum taps its bell at the right-hand end of every swing: exactly at t = k * period
    hits = [[k * 60 / (base + i) for k in range(int(62 * (base + i) / 60) + 1)] for i in range(N)]
    for i in range(N):
        for ht in hits[i]:
            v.play("note", penta(i, 196), 0.075, at=ht)
    v.play("boom", 60, 0.4, at=60.0); v.play("piano", note("C5"), 0.35, at=60.0)
    while True:
        t = v.t
        v.clear(); c = v.ctx
        xs = []
        for i in range(N):
            th = A * math.cos(2 * math.pi * (base + i) * t / 60)
            xs.append(CX + L * math.sin(th))
        # bells flash on each tap
        for i in range(N):
            ph = (t * (base + i) / 60) % 1.0
            since = ph * 60 / (base + i)
            glow = math.exp(-since * 14) if t < 62.2 else 0.15
            c.new_sub_path(); c.set_source_rgba(*hsv(hue0 + i / N), 0.25 + 0.75 * glow)
            c.rectangle(edge + 14, rows[i] - 9, 6, 18); c.fill()
        c.set_line_width(1); c.set_source_rgba(1, 1, 1, 0.12)
        for i in range(N): c.move_to(CX - L * 0.56, rows[i]); c.line_to(CX + L * 0.56, rows[i])
        c.stroke()
        c.set_line_width(2.5); c.set_source_rgba(*hsv(hue0 + t * 0.02), 0.6)
        for i in range(N): (c.move_to if i == 0 else c.line_to)(xs[i], rows[i])
        c.stroke()
        for i in range(N): ball(c, xs[i], rows[i], 10, hsv(hue0 + i / N))
        v.text(title, TITLE_Y, 44)
        sec = min(60, int(t))
        v.text(f"0:{sec:02d}", 300, 58 if t >= 59.5 else 46, (1, 0.85, 0.2) if t >= 59.5 else (1, 1, 1))
        if t >= 60.5: v.follow(338)
        v.emit(1.4)
        if t > 63.5:
            return title, "aligned at 60s"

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

FORMATS = {f.__name__: f for f in [ring_rush, colour_war, guess_tune, pendulum_wave, marble_race, glass_smash, spiral_countdown]}

if __name__ == "__main__":
    fmt, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    v = Video(out, seed)
    v.parts = []
    title, result = FORMATS[fmt](v)
    v.finish(result, title, fmt)
