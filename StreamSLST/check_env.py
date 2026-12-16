"""Read-only Python dependency and CUDA check for StreamSLST. No pip or network."""
import sys
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

print("Python:", sys.version.split()[0], sys.executable)
if sys.version_info < (3, 10):
    sys.exit("Use Python >= 3.10")
try:
    from packaging.requirements import Requirement
except ImportError:
    sys.exit("Missing packaging. Activate the project's environment first.")
failed = []
for line in Path(__file__).with_name("requirements-persian.txt").read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    req = Requirement(line)
    if req.marker and not req.marker.evaluate():
        continue
    try:
        installed = version(req.name)
    except PackageNotFoundError:
        installed = None
    ok = installed is not None and installed in req.specifier
    print("OK" if ok else "CHECK", req.name, installed or "missing", "expected", str(req.specifier))
    if not ok:
        failed.append(req.name)
try:
    import torch
    print("CUDA available:", torch.cuda.is_available(), "| PyTorch CUDA build:", torch.version.cuda)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
except Exception as e:
    print("Cannot import/use torch:", e)
    failed.append("torch runtime")
if failed:
    sys.exit("Review missing packages / version differences: " + ", ".join(failed))
print("Training dependencies match. GPU access and raw-video dependencies are separate.")
