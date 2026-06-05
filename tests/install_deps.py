# D:\Github\Mk-project\AI-Picker\tests\install_deps.py
"""
依赖安装脚本 - 安装到项目 site_packages 目录
"""
import subprocess
import sys
import os

SITE_PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "site_packages")
os.makedirs(SITE_PKG, exist_ok=True)

PACKAGES = [
    "numpy",
    "scipy",
    "pyyaml",
    "python-dotenv",
    "matplotlib",
    "tqdm",
    "h5py",
    "pandas",
    "scikit-learn",
    "loguru",  # loguru without --no-deps may fail; handled separately
]

print(f"Installing to: {SITE_PKG}")
print(f"Python: {sys.executable}")

for pkg in PACKAGES:
    extra = ["--no-deps"] if pkg == "loguru" else []
    cmd = [sys.executable, "-m", "pip", "install", pkg,
           "--target", SITE_PKG,
           "-i", "https://pypi.tuna.tsinghua.edu.cn/simple",
           "-q"] + extra
    print(f"  Installing {pkg}...", end=" ", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0:
        print("OK")
    else:
        print(f"FAILED\n  {r.stderr.strip()[:200]}")

print("\nDone. Checking imports...")
sys.path.insert(0, SITE_PKG)
for mod in ["numpy", "scipy", "yaml", "matplotlib", "h5py", "pandas", "loguru"]:
    try:
        m = __import__(mod)
        ver = getattr(m, "__version__", "?")
        print(f"  {mod}: {ver}")
    except ImportError as e:
        print(f"  {mod}: IMPORT FAILED - {e}")
