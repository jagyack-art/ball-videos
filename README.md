# ball-videos

Code-made "Can the ball escape?" physics shorts for TikTok.

- `scripts/shorts.py FORMAT SEED OUT.mp4` renders one 61-66 s, 1080x1920, 60 fps short with stereo synthesized sound. In rotation: the sync family (`pendulum_wave`, `orbit_sync`, `arc_sync`: everything lines up at exactly 1:00) plus `guess_tune`, `glass_smash` and the test format `shape_pour` (sand fills a hidden shape, revealed at 1:00; `SHAPE=HEART` picks one); `ring_rush`, `colour_war`, `marble_race` and `spiral_countdown` are held back but still render. A render takes about 4 minutes per core (set `SHORTS_PRESET=ultrafast` for quick tests).
- `scripts/escape.py MAX_SECONDS OUT.mp4 SEED GAP_ARC` (old) renders one 720x1280 video with synthesized sound (no third-party audio). Needs numpy, opencv-python, cairocffi and ffmpeg.
- `queue/` holds rendered videos waiting to be posted. Upload-Post fetches them from their raw GitHub link; they are removed a few days after posting.
