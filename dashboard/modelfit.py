import runpy
import sqlite3
from contextlib import closing
from pathlib import Path

from filelock import FileLock

entry = Path(__file__).resolve()
data = entry.parents[1] / "data"
sample = data / "public_sample.db"
with FileLock(str(sample) + ".lock"):
    if not sample.exists():
        staging = sample.with_suffix(".tmp")
        staging.unlink(missing_ok=True)
        with closing(sqlite3.connect(staging)) as conn:
            conn.executescript((data / "public_sample.sql").read_text("utf8"))
        staging.replace(sample)
runpy.run_path(str(entry.with_name("home.py")), run_name="__main__")
