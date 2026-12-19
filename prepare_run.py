"""Stage a fresh Linux run directory without editing the installed package."""
import argparse
from importlib.metadata import distribution
from pathlib import Path
import shutil
import re

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
args = parser.parse_args()
dest = args.directory.resolve()
src = Path(__file__).resolve().parent / "code"
if dest.exists() or src in dest.parents or not re.fullmatch(r"[/a-zA-Z0-9_.-]+",dest.as_posix()):
    parser.error("Choose a new directory outside code with a simple absolute path.")
dist = distribution("ultralytics")
if dist.version != "8.4.176":
    parser.error("Install ultralytics==8.4.176 in a clean environment first.")
pkg = Path(dist.locate_file("ultralytics"))
if not (pkg/"__init__.py").is_file():
    parser.error("A standard Ultralytics wheel installation is required.")
shutil.copytree(src, dest, ignore=shutil.ignore_patterns("runs","runtime","__pycache__"))
for path in list(dest.rglob("*.py")) + list(dest.glob("VisDrone*.yaml")):
    old = path.read_text(encoding="utf8")
    new = old.replace("/root/autodl-tmp/visdrone",dest.as_posix())
    if old != new:
        path.write_text(new,encoding="utf8")
shutil.copytree(pkg, dest/"runtime/ultralytics", ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(src/"runtime",dest/"runtime",dirs_exist_ok=True)
for folder in ("datasets","logs","results","runs/visdrone"):
    (dest/folder).mkdir(parents=True,exist_ok=True)
print(dest)
