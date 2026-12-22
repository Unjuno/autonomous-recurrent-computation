"""Run arc_step_lm_v1 on any local text corpus (data path via ARC_DATA env var)."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arc_lm_v1  # noqa: E402
arc_lm_v1.DATA = Path(os.environ.get("ARC_DATA", str(HERE / "data" / "enwik8.txt")))
from arc_step_lm_v1 import main  # noqa: E402
raise SystemExit(main())
