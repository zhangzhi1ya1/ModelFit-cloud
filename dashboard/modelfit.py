import runpy
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from filelock import FileLock

entry = Path(__file__).resolve()
data = entry.parents[1] / "data"
sample = data / "public_sample.db"
with FileLock(str(sample) + ".lock"):
    enterprise = sys.modules.get("llmdrift.enterprise")
    if enterprise and not hasattr(enterprise, "TRUST_RULE"):
        sys.modules.pop("llmdrift.enterprise", None)
        sys.modules.pop("studio", None)
        sys.modules.pop("ability_report", None)
    # Cloud may keep the imported form after a dashboard-only update.
    studio = sys.modules.get("studio")
    if studio and getattr(studio, "SOURCE_MTIME", None) != entry.with_name("studio.py").stat().st_mtime_ns:
        sys.modules.pop("studio", None)
    # Cloud can rerun the entry script while the previous dataset classes and
    # importers remain in memory. Refresh them together only on a v1 upgrade.
    service = sys.modules.get("llmdrift.text_service")
    uploads = sys.modules.get("llmdrift.uploads")
    cost_module = sys.modules.get("llmdrift.cost_estimate")
    if (cost_module and "snapshot" not in cost_module.estimate_cost.__code__.co_varnames) or (service is not None and not hasattr(service, "ENTERPRISE_SCHEME")) or (
        uploads is not None and not hasattr(uploads, "preference_candidates")
    ):
        for name in tuple(sys.modules):
            if name == "llmdrift" or name.startswith("llmdrift.") or name == "selection":
                sys.modules.pop(name, None)
    if not sample.exists():
        staging = sample.with_suffix(".tmp")
        staging.unlink(missing_ok=True)
        with closing(sqlite3.connect(staging)) as conn:
            conn.executescript((data / "public_sample.sql").read_text("utf8"))
        staging.replace(sample)
runpy.run_path(str(entry.with_name("home.py")), run_name="__main__")
