"""Cold-start check: pretend to be a fresh deployment and boot the real app.

Empties models/<tag>/ (the backup lives under .workbuddy/, outside the project
tree the app looks at), runs app/app.py through AppTest -- which executes the
startup fetch for real, against Hugging Face -- then verifies the files came
back byte-identical and removes the backup.
"""
import hashlib
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import bootstrap as bs  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

TAG = "leakage_safe_no_amount_to_balance_oldbalanceOrg"
live = ROOT / "models" / TAG
backup = ROOT / ".workbuddy" / "model-backup"


def digest(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.iterdir()) if p.is_file()}


before = digest(live)
if backup.exists():                       # leftovers from an interrupted run
    shutil.rmtree(backup)
backup.mkdir(parents=True)
for path in live.iterdir():
    if path.is_file():
        shutil.move(str(path), str(backup / path.name))
print(f"moved {len(before)} files away; models/{TAG} is now empty:", digest(live) == {})
print("manifest says missing:", len(bs.missing(ROOT)), "of", len(bs.ARTIFACTS))

started = time.time()
at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=900)
at.run()
print(f"app ran in {time.time() - started:.1f}s | exceptions: {len(at.exception)} "
      f"| errors: {len(at.error)}")
for exc in at.exception:
    print("  EXCEPTION:", exc.value)
for err in at.error:
    print("  ERROR:", err.value)

restored = digest(live)
print("files restored:", len(restored), "of", len(before))
print("byte-identical:", restored == before)
print("still missing according to bootstrap:", bs.missing(ROOT))

if restored == before:
    shutil.rmtree(backup)
    print("backup removed; models/ is back to its original state")
else:
    print("MISMATCH - original files kept at", backup)
