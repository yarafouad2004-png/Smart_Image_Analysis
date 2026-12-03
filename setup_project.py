"""Create the Smart_Image_Analysis folder structure.

Run once from the project root:  python setup_project.py
Safe to run again: existing files are never overwritten.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FOLDERS = [
    "dataset/images",
    "dataset/test_images",
    "src",
    "tests",
    "results",
    "report",
]

# Module name -> one-line description (becomes the file's docstring)
MODULES = {
    "image_acquisition": "Load, validate, resize and convert images.",
    "convolution": "2D convolution and spatial kernels (Gaussian, Laplacian, Sobel).",
    "fir_filters": "FIR filter design and separable image filtering.",
    "iir_filters": "IIR (Butterworth) filter design and separable image filtering.",
    "z_transform": "Transfer function, poles/zeros and stability of the filters.",
    "frequency_analysis": "2D DFT/FFT, magnitude spectrum and frequency-domain filtering.",
    "feature_extraction": "Image statistics, histogram and edge features.",
    "noise_generation": "Gaussian and salt-and-pepper noise.",
    "image_metrics": "MSE, PSNR and image comparison.",
}


def create_folders() -> None:
    for folder in FOLDERS:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
        print(f"[folder] {folder}")


def create_file(path: Path, content: str) -> None:
    if path.exists():
        print(f"[skip]   {path.relative_to(ROOT)} (already exists)")
        return
    path.write_text(content, encoding="utf-8")
    print(f"[file]   {path.relative_to(ROOT)}")


def create_modules() -> None:
    create_file(ROOT / "src" / "__init__.py", '"""Smart Image Analysis - DSP package."""\n')
    for name, description in MODULES.items():
        create_file(ROOT / "src" / f"{name}.py", f'"""{description}"""\n')


if __name__ == "__main__":
    create_folders()
    create_modules()
    create_file(ROOT / "report" / "project_report.md", "# Project Report\n")
    print("\nProject structure ready.")