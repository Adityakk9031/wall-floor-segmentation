"""Resumable parallel download of ADE20K SceneParsing (967 MB) and extraction of the files we need."""
import subprocess, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"
SIZE = 967382037


def main(root="data", conns=8):
    raw = Path(root) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    out = raw / "ADEChallengeData2016.zip"
    if not (out.exists() and out.stat().st_size == SIZE):
        step = SIZE // conns + 1

        def part(i):
            a, b = i * step, min(SIZE, (i + 1) * step)
            p = raw / f"part{i}"
            for _ in range(20):
                have = p.stat().st_size if p.exists() else 0
                if have == b - a:
                    return p
                with open(p, "ab") as f:
                    subprocess.run(["curl", "-sfL", "--speed-limit", "2000", "--speed-time", "30",
                                    "-r", f"{a + have}-{b - 1}", URL], stdout=f)
            raise RuntimeError(f"part {i} incomplete")

        with ThreadPoolExecutor(conns) as ex:
            parts = list(ex.map(part, range(conns)))
        with open(out, "wb") as f:
            for p in parts:
                f.write(p.read_bytes())
        assert out.stat().st_size == SIZE
        for p in parts:
            p.unlink()
    with zipfile.ZipFile(out) as z:      # every member's CRC is verified on extraction
        z.extractall(root)
    print("ready:", Path(root) / "ADEChallengeData2016")


if __name__ == "__main__":
    main(*sys.argv[1:2])
