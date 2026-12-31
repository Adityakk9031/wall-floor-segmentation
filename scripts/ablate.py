"""Design-choice ablations on dev. Each row changes one thing. Evaluations share one GPU, so they run in turn."""
import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = [  # name, label, checkpoint, extra flags
    ("c_448", "C at 448 px, raw argmax", "dino_detail", "--size 448"),
    ("c_448_clean", "C + remove specks", "dino_detail", "--size 448 --clean"),
    ("c_448_refine", "C + guided filter", "dino_detail", "--size 448 --refine"),
    ("c_448_flip", "C + average with mirrored image", "dino_detail", "--size 448 --flip"),
    ("c_560", "C at 560 px", "dino_detail", "--size 560"),
    ("c_448_aspect", "C at 448 px, original proportions kept", "dino_detail", "--size 448 --aspect"),
    ("c_392", "C at 392 px", "dino_detail", "--size 392"),
    ("c_336", "C at 336 px", "dino_detail", "--size 336"),
    ("c_336_half", "C at 336 px, half precision", "dino_detail", "--size 336 --half"),
    ("c_280", "C at 280 px", "dino_detail", "--size 280"),
    ("lin_448", "Linear classifier instead of our decoder, 448 px", "dino_linear", "--size 448"),
    ("d_448", "8 of 12 blocks, 448 px", "dino_fast", "--size 448"),
    ("d_336", "8 of 12 blocks, 336 px", "dino_fast", "--size 336"),
]
if __name__ == "__main__":
    for n, _, ck, fl in RUNS:
        if len(sys.argv) > 1 and n not in sys.argv[1:]:
            continue
        subprocess.run([sys.executable, ROOT / "scripts/evaluate.py", "--split", "dev", "--name", n,
                        "--ckpt", f"weights/{ck}.pt", *fl.split()], check=True)
    (ROOT / "results/ablations.json").write_text(json.dumps([(n, t) for n, t, _, _ in RUNS], indent=1))
