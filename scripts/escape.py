"""Original 'Can the ball escape?' physics short: balls bounce inside rotating neon rings.
Each time a ball slips through a ring's gap, the ring shatters and every ball doubles.
Renders silent video frames to ffmpeg, then muxes synthesized audio (no third-party sounds)."""
import math, os, random, subprocess, sys, wave
import numpy as np, cairocffi as cairo, cv2

W, H, FPS = 720, 1280, 30
MAX_T = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
OUT = sys.argv[2] if len(sys.argv) > 2 else "escape.mp4"
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 7
random.seed(SEED); np.random.seed(SEED)

CX, CY = W / 2, 700
N_RINGS = 10
RADII = [100 + i * 28 for i in range(N_RINGS)]
GAP_ARC = float(sys.argv[4]) if len(sys.argv) > 4 else 26.0
GAP = [GAP_ARC / r for r in RADII]
SPIN = [(0.9 + 0.12 * i) * (1 if i % 2 == 0 else -1) for i in range(N_RINGS)]
BR = 9.0            # ball radius
G = 520.0           # gravity px/s^2
SUB = 6
MAX_BALLS = 260

def hsv(h, s=0.85, v=1.0):
    c = cv2.cvtColor(np.uint8([[[int(h * 179) % 180, int(s * 255), int(v * 255)]]]), cv2.COLOR_HSV2RGB)[0, 0]
    return c / 255.0

HUE0 = random.random()
ring_col = [hsv((HUE0 + i / N_RINGS) % 1) for i in range(N_RINGS)]
TITLES = ["CAN THE BALL ESCAPE?", "WILL IT BREAK OUT?", "HOW MANY BALLS AT THE END?", "CAN ONE BALL ESCAPE 10 RINGS?"]
TITLE = TITLES[SEED % len(TITLES)]
alive = [True] * N_RINGS
angle = [random.uniform(0, 2 * math.pi) for _ in range(N_RINGS)]
balls = [[CX, CY - 40, random.uniform(-160, 160), -120.0, random.random()]]  # x y vx vy hue
shards = []  # x y vx vy life col ang spin
events = []  # (time, kind, param)
note_i = 0
t = 0.0
end_t = None
DELAY = float(os.environ.get('RING_DELAY', '5.0'))  # seconds each ring stays closed after the last one breaks
open_t = DELAY

def gap_eff(i):
    if i != inner() or t < open_t:
        return 0.0
    return min(GAP[i] * 3.0, GAP[i] * (0.7 + (t - open_t) * 0.45))

def inner():
    for i in range(N_RINGS):
        if alive[i]:
            return i
    return None

def step(dt):
    global note_i, end_t, open_t
    for i in range(N_RINGS):
        angle[i] += SPIN[i] * dt
    k = inner()
    if k is None:
        return
    r = RADII[k]
    broke = False
    for b in balls:
        b[3] += G * dt
        b[0] += b[2] * dt; b[1] += b[3] * dt
        dx, dy = b[0] - CX, b[1] - CY
        d = math.hypot(dx, dy)
        if d + BR > r:
            a = (math.atan2(dy, dx) - angle[k]) % (2 * math.pi)
            in_gap = a < gap_eff(k)
            if in_gap:
                if d - BR > r + 2:
                    broke = True
                continue
            nx, ny = dx / d, dy / d
            vn = b[2] * nx + b[3] * ny
            if vn > 0:
                b[2] -= 2 * vn * nx; b[3] -= 2 * vn * ny
                sp = math.hypot(b[2], b[3])
                if sp < 520:  # keep it lively
                    b[2] *= 520 / sp; b[3] *= 520 / sp
                if len(events) == 0 or t - events[-1][0] > 0.035:
                    events.append((t, "note", note_i)); note_i += 1
            b[0] = CX + nx * (r - BR); b[1] = CY + ny * (r - BR)
    if broke:
        alive[k] = False
        open_t = t + DELAY
        events.append((t, "glass", k))
        # shatter
        for _ in range(70):
            a = random.uniform(0, 2 * math.pi)
            x, y = CX + math.cos(a) * r, CY + math.sin(a) * r
            sp = random.uniform(60, 320)
            shards.append([x, y, math.cos(a) * sp, math.sin(a) * sp - 120, random.uniform(0.9, 1.8),
                           ring_col[k], random.uniform(0, 6.28), random.uniform(-8, 8)])
        # every ball doubles, all pulled back inside the next ring
        nk = inner()
        new = []
        for b in balls:
            dx, dy = b[0] - CX, b[1] - CY
            d = math.hypot(dx, dy) or 1
            lim = (RADII[nk] if nk is not None else r) - BR - 1
            if d > lim:
                b[0] = CX + dx / d * lim; b[1] = CY + dy / d * lim
            if len(balls) + len(new) < MAX_BALLS:
                new.append([b[0], b[1], -b[2] * 0.9 + random.uniform(-60, 60), b[3], (b[4] + 0.37) % 1])
        balls.extend(new)
        if nk is None and end_t is None:
            end_t = t

def draw(ctx, frame_t):
    ctx.new_path(); ctx.set_source_rgb(0, 0, 0); ctx.paint()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for i in range(N_RINGS):
        if not alive[i]:
            continue
        r = RADII[i]
        ctx.set_line_width(7)
        ctx.set_source_rgb(*ring_col[i])
        g = gap_eff(i)
        ctx.new_sub_path()
        if g > 0: ctx.arc(CX, CY, r, angle[i] + g, angle[i] + 2 * math.pi)
        else: ctx.arc(CX, CY, r, 0, 2 * math.pi)
        ctx.stroke()
    for s in shards:
        ctx.save(); ctx.translate(s[0], s[1]); ctx.rotate(s[6])
        ctx.set_source_rgba(*s[5], min(1, s[4]))
        ctx.move_to(-7, -3); ctx.line_to(8, -1); ctx.line_to(-2, 6); ctx.close_path(); ctx.fill()
        ctx.restore()
    for b in balls:
        c = hsv(b[4])
        ctx.set_source_rgb(*c); ctx.new_sub_path(); ctx.arc(b[0], b[1], BR, 0, 2 * math.pi); ctx.fill()
        ctx.set_source_rgba(1, 1, 1, 0.85); ctx.new_sub_path(); ctx.arc(b[0] - 3, b[1] - 3, BR * 0.35, 0, 2 * math.pi); ctx.fill()
    # text
    ctx.select_font_face("Poppins", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(54 if len(TITLE) < 22 else 40); ctx.set_source_rgb(1, 1, 1)
    msg = TITLE
    e = ctx.text_extents(msg); ctx.move_to(CX - e[2] / 2 - e[0], 250); ctx.show_text(msg)
    left = sum(alive)
    ctx.set_font_size(40)
    sub = f"{left} ring{'' if left == 1 else 's'} left   x{len(balls)} balls" if left else f"ESCAPED!   x{len(balls)} balls"
    e = ctx.text_extents(sub); ctx.move_to(CX - e[2] / 2 - e[0], 1100)
    ctx.set_source_rgb(*(hsv(frame_t * 0.1) if left else (1, 0.85, 0.2))); ctx.show_text(sub)

surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
ctx = cairo.Context(surf)
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                       "-pix_fmt", "yuv420p", "_video_only.mp4"], stdin=subprocess.PIPE)
frame = 0
while True:
    ft = frame / FPS
    for _ in range(SUB):
        step(1 / FPS / SUB); t += 1 / FPS / SUB
    for s in shards:
        s[3] += G * 0.6 / FPS; s[0] += s[2] / FPS; s[1] += s[3] / FPS; s[4] -= 1 / FPS; s[6] += s[7] / FPS
    shards[:] = [s for s in shards if s[4] > 0]
    draw(ctx, ft)
    img = np.ndarray((H, W, 4), np.uint8, surf.get_data())[:, :, :3]
    small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), (W, H), interpolation=cv2.INTER_LINEAR)
    out = cv2.addWeighted(img, 1.0, glow, 1.6, 0)
    ff.stdin.write(out.tobytes())
    frame += 1
    if (end_t is not None and ft > end_t + 2.5) or ft >= MAX_T:
        break
ff.stdin.close(); ff.wait()
dur = frame / FPS

# ---- synthesized audio ----
SR = 44100
aud = np.zeros(int(SR * (dur + 2)))
scale = [0, 2, 4, 7, 9]  # major pentatonic
def tone(f, length=0.35):
    n = int(SR * length); tt = np.arange(n) / SR
    env = np.exp(-tt * 9) * np.minimum(1, tt * 400)
    return (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)) * env
def glass():
    n = int(SR * 0.9); tt = np.arange(n) / SR
    noise = np.random.randn(n) * np.exp(-tt * 14)
    hi = np.diff(noise, prepend=0) * 0.6
    ping = sum(np.sin(2 * np.pi * f * tt) * np.exp(-tt * (6 + j * 2)) for j, f in enumerate([2093, 2637, 3136, 4186]))
    return hi + 0.25 * ping
for (et, kind, p) in events:
    if et > dur: continue
    i0 = int(et * SR)
    if kind == "note":
        step_ = p % 15
        f = 261.63 * 2 ** ((scale[step_ % 5] + 12 * (step_ // 5)) / 12)
        snd = tone(f) * 0.22
    else:
        snd = glass() * 0.5
    aud[i0:i0 + len(snd)] += snd[: len(aud) - i0]
aud = np.tanh(aud * 1.2) * 0.8
aud = aud[: int(SR * dur)]
with wave.open("_audio.wav", "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((aud * 32767).astype(np.int16).tobytes())
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "_video_only.mp4", "-i", "_audio.wav", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "160k", "-shortest", OUT], check=True)
os.remove("_video_only.mp4"); os.remove("_audio.wav")
print(f"done: {dur:.1f}s, rings broken {N_RINGS - sum(alive)}, balls {len(balls)}, events {len(events)}")
