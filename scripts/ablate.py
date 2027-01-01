"""Design-choice ablations on dev. Each row changes one thing. Evaluations share one GPU, so they run in turn."""
import json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = os.environ.get("MAIN", "dino_sharp")      # decoder chosen on dev
RUNS = [  # name, label, checkpoint, extra flags
    ("c_448", "C at 448 px (original proportions kept)", MAIN, "--size 448 --aspect"),
    ("c_448_square", "C, photo squashed to a square", MAIN, "--size 448"),
    ("c_448_clean", "C + remove specks", MAIN, "--size 448 --aspect --clean"),
    ("c_448_refine", "C + guided filter", MAIN, "--size 448 --aspect --refine"),
    ("c_448_flip", "C + average with mirrored image", MAIN, "--size 448 --aspect --flip"),
    ("c_672", "C at 672 px", MAIN, "--size 672 --aspect"),
    ("c_560", "C at 560 px", MAIN, "--size 560 --aspect"),
    ("c_336", "C at 336 px", MAIN, "--size 336 --aspect"),
    ("c_336_half", "C at 336 px, half precision", MAIN, "--size 336 --aspect --half"),
    ("s2_448", "Stride-2 decoder, outline-weighted loss, 448 px", "dino_sharp", "--size 448 --aspect"),
    ("s4_448", "Stride-4 decoder, plain loss, 448 px", "dino_detail", "--size 448 --aspect"),
    ("lin_448", "Linear classifier instead of our decoder, 448 px", "dino_linear", "--size 448 --aspect"),
    ("d_448", "Stride-4 decoder on 8 of 12 blocks, 448 px", "dino_fast", "--size 448 --aspect"),
]
if __name__ == "__main__":
    for n, _, ck, fl in RUNS:
        if len(sys.argv) > 1 and n not in sys.argv[1:]:
            continue
        subprocess.run([sys.executable, ROOT / "scripts/evaluate.py", "--split", "dev", "--name", n,
                        "--ckpt", f"weights/{ck}.pt", *fl.split()], check=True)
    (ROOT / "results/ablations.json").write_text(json.dumps([(n, t) for n, t, _, _ in RUNS], indent=1))
