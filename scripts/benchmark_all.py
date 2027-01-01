"""Runs every benchmark row in its own process, one at a time, on an otherwise idle machine."""
import json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C, F, U = f"weights/{os.environ.get('MAIN', 'dino_sharp')}.pt", "weights/dino_fast.pt", "weights/unet.pt"
ROWS = [("A classical", "cpu", "", 0, 0)] + [
    (n, d, ck, sz, h and d != "cpu") for d in (sys.argv[1:] or ["mps", "cpu"]) for n, ck, sz, h in (
        ("B U-Net, 320 px", U, 320, 0), ("C main, 448 px", C, 448, 0),
        ("C, 448 px, fp16", C, 448, 1), ("8 of 12 blocks, 448 px", F, 448, 0),
        ("**D optimised, 336 px, fp16 on GPU**", C, 336, 1)) if not (d == "cpu" and "448 px, fp16" in n)]
rows = []
for n, d, ck, sz, h in ROWS:
    cmd = [sys.executable, ROOT / "scripts/benchmark.py", "--name", n, "--device", d, "--size", str(sz),
           "--n", "20" if d == "cpu" else "40"] + (["--ckpt", ck] if ck else []) + (["--half"] if h else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr[-1500:])
    rows.append(json.loads(r.stdout.strip().splitlines()[-1]))
    print({k: round(v, 1) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
(ROOT / "results/benchmark.json").write_text(json.dumps(rows, indent=1))
