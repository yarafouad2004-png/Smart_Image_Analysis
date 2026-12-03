"""Command-line entry point of the Smart Image Analysis project.

Examples:
    python main.py
    python main.py --noise gaussian --filter iir_lowpass
    python main.py --image dataset/images/photo.jpg --filter sobel
    python main.py --noise salt_pepper --compare
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from skimage import data

from src import frequency_analysis as fa
from src import pipeline
from src.image_acquisition import ImageError


def parse_args():
    p = argparse.ArgumentParser(description="DSP image analysis")
    p.add_argument("--image", help="image file (default: built-in sample)")
    p.add_argument("--filter", default="fir_lowpass", choices=pipeline.FILTERS)
    p.add_argument("--noise", default="none", choices=pipeline.NOISE_TYPES)
    p.add_argument("--cutoff", type=float, default=0.3, help="1 = Nyquist")
    p.add_argument("--compare", action="store_true",
                   help="compare all smoothing filters")
    return p.parse_args()


def compare(image, noise_type, cutoff):
    """Table of MSE/PSNR for every smoothing filter on the same noisy image."""
    rows = []
    for method in pipeline.SMOOTHERS:
        m = pipeline.run_pipeline(image, method, noise_type, cutoff)["metrics"]
        rows.append({"filter": method, "MSE": m["mse_after"],
                     "PSNR_dB": m["psnr_after"]})
    return pd.DataFrame(rows)


def make_figure(result, title):
    fig, ax = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for a, key, name in zip(ax[0], ("original", "noisy", "output"),
                            ("Original", "Input to filter", title)):
        a.imshow(result[key], cmap="gray", vmin=0, vmax=255)
        a.set_title(name)
        a.axis("off")
    for a, key in zip(ax[1, :2], ("original", "output")):
        a.imshow(fa.log_magnitude(fa.spectrum(result[key])), cmap="gray")
        a.set_title(f"Spectrum: {key}")
        a.axis("off")
    ax[1, 2].hist(result["original"].ravel(), bins=256, range=(0, 255), alpha=0.6,
                  label="original")
    ax[1, 2].hist(result["output"].ravel(), bins=256, range=(0, 255), alpha=0.6,
                  label="output")
    ax[1, 2].set_title("Histograms")
    ax[1, 2].legend()
    return fig


def main():
    args = parse_args()
    try:
        if args.image:
            image, name = (pipeline.load_grayscale(args.image),
                           os.path.splitext(os.path.basename(args.image))[0])
        else:
            image, name = data.camera().astype(float), "camera"
        os.makedirs("results", exist_ok=True)

        if args.compare:
            table = compare(image, args.noise, args.cutoff)
            print(table.round(2).to_string(index=False))
            table.to_csv(f"results/{name}_{args.noise}_comparison.csv",
                         index=False)
            return

        result = pipeline.run_pipeline(image, args.filter, args.noise,
                                       args.cutoff)
    except (ImageError, ValueError) as error:
        sys.exit(f"Error: {error}")

    for key in ("features_original", "features_output", "metrics"):
        if result[key]:
            print(f"\n{key}")
            for k, v in result[key].items():
                print(f"  {k:20s} {v:.4f}")
    if result["analysis"]:
        info = result["analysis"]
        print(f"\n{info['H']}")
        print(f"stable: {info['stable']}  max|p|: {info['max_radius']:.4f}")

    fig = make_figure(result, args.filter)
    path = f"results/{name}_{args.filter}_{args.noise}.png"
    fig.savefig(path, dpi=120)
    print(f"\nSaved: {path}")
    plt.show()


if __name__ == "__main__":
    main()
    