"""Run arc_step_lm_v1 on the full 100MB enwik8 corpus (data path override only)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arc_lm_v1  # noqa: E402
arc_lm_v1.DATA = HERE / "data" / "enwik8_100m.txt"
from arc_step_lm_v1 import main  # noqa: E402
raise SystemExit(main())
