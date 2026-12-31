"""README.md from notebooks/text/readme.md with tables filled from results/."""
import re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.tables import TABLES
s = (ROOT / "notebooks/text/readme.md").read_text()
(ROOT / "README.md").write_text(re.sub(r"\{\{(\w+)\}\}", lambda m: TABLES[m[1]](), s))
