# ball-videos

Code-made "Can the ball escape?" physics shorts for TikTok.

- `scripts/escape.py MAX_SECONDS OUT.mp4 SEED GAP_ARC` renders one 720x1280 video with synthesized sound (no third-party audio). Needs numpy, opencv-python, cairocffi and ffmpeg.
- `queue/` holds rendered videos waiting to be posted. Upload-Post fetches them from their raw GitHub link; they are removed a few days after posting.
