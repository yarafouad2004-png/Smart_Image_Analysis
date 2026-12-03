"""Verify that the environment is ready for the DSP project.

Run:  python check_environment.py
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# import name -> pip package name
LIBRARIES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "cv2": "opencv-python",
    "matplotlib": "matplotlib",
    "pandas": "pandas",
    "skimage": "scikit-image",
    "streamlit": "streamlit",
    "pytest": "pytest",
}

REQUIRED_PATHS = [
    "dataset/images", "dataset/test_images", "results", "report", "tests",
    "src/__init__.py", "src/image_acquisition.py", "src/convolution.py",
    "src/fir_filters.py", "src/iir_filters.py", "src/z_transform.py",
    "src/frequency_analysis.py", "src/feature_extraction.py",
    "src/noise_generation.py", "src/image_metrics.py",
]


def check_python() -> bool:
    v = sys.version_info
    print(f"Python {v.major}.{v.minor}.{v.micro}")
    if v < (3, 9):
        print("  [FAIL] Python 3.9+ is required (3.11/3.12 recommended).")
        return False
    print("  [ OK ] Python version")
    return True


def check_libraries() -> bool:
    ok = True
    for module_name, pip_name in LIBRARIES.items():
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            print(f"  [ OK ] {pip_name:15s} {version}")
        except ImportError:
            print(f"  [FAIL] {pip_name:15s} missing -> pip install {pip_name}")
            ok = False
    return ok


def check_structure() -> bool:
    ok = True
    for rel in REQUIRED_PATHS:
        if not (ROOT / rel).exists():
            print(f"  [FAIL] missing: {rel}")
            ok = False
    if ok:
        print("  [ OK ] all folders and modules exist")
    return ok


def check_dsp_sanity() -> bool:
    """Two tiny DSP checks that preview later phases."""
    import numpy as np
    from scipy import signal

    ok = True

    # 1) A Butterworth low-pass must be stable: every pole inside the unit circle.
    b, a = signal.butter(N=2, Wn=0.3)
    poles = np.roots(a)
    if np.all(np.abs(poles) < 1):
        print(f"  [ OK ] Butterworth poles inside unit circle: |p| = {np.abs(poles).round(3)}")
    else:
        print("  [FAIL] Butterworth filter is unstable")
        ok = False

    # 2) FFT of cos(2*pi*k*n/N) must peak at bin k.
    N, k = 64, 5
    n = np.arange(N)
    x = np.cos(2 * np.pi * k * n / N)
    peak_bin = int(np.argmax(np.abs(np.fft.fft(x))[: N // 2]))
    if peak_bin == k:
        print(f"  [ OK ] FFT peak found at bin {peak_bin} (expected {k})")
    else:
        print(f"  [FAIL] FFT peak at {peak_bin}, expected {k}")
        ok = False
    return ok


def main() -> int:
    print("=== 1. Python ===");            r1 = check_python()
    print("\n=== 2. Libraries ===");       r2 = check_libraries()
    print("\n=== 3. Project structure ==="); r3 = check_structure()
    r4 = True
    if r2:
        print("\n=== 4. DSP sanity checks ==="); r4 = check_dsp_sanity()
    all_ok = all([r1, r2, r3, r4])
    print("\n" + ("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED - fix the items marked [FAIL]"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())