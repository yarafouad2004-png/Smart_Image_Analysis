"""Phase 10: Streamlit dashboard.  Run with:  streamlit run app.py

The dashboard only handles the interface. All DSP work is done in src/.
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from skimage import data

from src import convolution as conv
from src import feature_extraction as fe
from src import fir_filters as fir
from src import frequency_analysis as fa
from src import iir_filters as iir
from src import image_acquisition as acq
from src import pipeline
from src import z_transform as zt

st.set_page_config(page_title="Smart Image Analysis", layout="wide")


# ----------------------------------------------------------------- helpers
def current_image():
    """The uploaded grayscale image, or the built-in sample."""
    if "gray" not in st.session_state:
        return data.camera().astype(np.float64)
    return st.session_state["gray"]


def as_uint8(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def show_images(*pairs):
    """Show (title, uint8 image) pairs side by side."""
    for column, (title, picture) in zip(st.columns(len(pairs)), pairs):
        column.markdown(f"**{title}**")
        column.image(picture)


def show_figure(fig):
    st.pyplot(fig)
    plt.close(fig)            # free memory on every rerun


def response_figure(curves):
    """Plot magnitude responses given as {label: (w, H)}."""
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    for label, (w, H) in curves.items():
        ax.plot(w / np.pi, np.abs(H), label=label)
    ax.set_xlabel("w / pi")
    ax.set_ylabel("|H|")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return fig


def cutoff_slider():
    return st.slider("Cutoff (1 = Nyquist)", 0.05, 0.95, 0.30, 0.05)


# ------------------------------------------------------------------- pages
def home_page():
    st.title("Smart Digital Image Analysis and Processing System Using DSP")
    st.write("A software-only system that analyses and enhances images with "
             "fundamental DSP techniques. It does not classify objects.")
    st.subheader("2D convolution")
    st.latex(r"g[m,n]=\sum_i\sum_j h[i,j]\,f[m-i,n-j]")
    st.subheader("FIR and IIR filters")
    st.latex(r"y[n]=\sum_k b_k x[n-k]-\sum_{k\geq1} a_k y[n-k]")
    st.subheader("Z-transform")
    st.latex(r"H(z)=\frac{B(z)}{A(z)},\quad\text{stable (causal) if all }|p_i|<1")
    st.subheader("2D DFT")
    st.latex(r"F[u,v]=\sum_m\sum_n f[m,n]\,e^{-j2\pi(um/M+vn/N)}")
    st.info("Start with 'Image Upload'. Without an upload, a sample image is used.")


def upload_page():
    st.header("Image Upload")
    file = st.file_uploader("Choose an image",
                            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
    if file is not None:
        try:
            rgb = acq.resize_keep_aspect(
                acq.decode_image_bytes(file.getvalue()), 512)
            if min(rgb.shape[:2]) < 32:
                raise acq.ImageError("Image must be at least 32x32 pixels.")
            st.session_state["rgb"] = rgb
            st.session_state["gray"] = acq.to_grayscale(rgb)
        except acq.ImageError as error:
            st.error(str(error))
    if "rgb" in st.session_state and st.button("Use the sample image instead"):
        del st.session_state["rgb"], st.session_state["gray"]

    rgb = st.session_state.get("rgb")
    original = rgb if rgb is not None else data.camera()
    show_images(("Original", original),
                ("Grayscale", as_uint8(current_image())))
    st.latex(r"Y = 0.299R + 0.587G + 0.114B")
    st.table(pd.DataFrame({"value": {k: str(v) for k, v in
                                     acq.image_info(original).items()}}))
    st.caption("Large images are resized so the longest side is 512 pixels.")


def convolution_page():
    st.header("Convolution")
    image = current_image()
    name = st.selectbox("Kernel", ["gaussian", "laplacian", "sobel"])
    sigma = st.slider("Gaussian sigma", 0.5, 3.0, 1.0, 0.1) \
        if name == "gaussian" else 1.0
    result = pipeline.apply_filter(image, name, sigma=sigma)
    output = as_uint8(result) if name == "gaussian" else conv.to_display(result)
    show_images(("Input", as_uint8(image)), ("Output", output))
    if name == "sobel":
        gx, gy, _, _ = conv.sobel_edges(image)
        show_images(("|Gx| (vertical edges)", conv.to_display(np.abs(gx))),
                    ("|Gy| (horizontal edges)", conv.to_display(np.abs(gy))))

    st.subheader("How one output pixel is computed")
    rows, cols = image.shape
    left, right = st.columns(2)
    m = left.number_input("Row m", 2, rows - 3, rows // 2)
    n = right.number_input("Column n", 2, cols - 3, cols // 2)
    kernel = conv.get_kernel("sobel_x" if name == "sobel" else name, 5, sigma)
    demo = conv.demo_pixel_calculation(image, kernel, int(m), int(n))
    for column, key in zip(st.columns(3),
                           ("patch", "flipped_kernel", "products")):
        column.markdown(f"**{key}**")
        column.dataframe(pd.DataFrame(np.round(demo[key], 3)))
    st.write(f"Sum of products = output pixel = **{demo['value']:.3f}**")
    if name == "sobel":
        st.caption("This is true convolution with Sobel X, so its sign is "
                   "opposite to the correlation used for the gradient.")


def fir_page():
    st.header("FIR Filtering")
    kind = st.selectbox("Type", ["lowpass", "highpass"])
    taps = st.slider("Number of taps", 5, 61, 21, 2)
    cutoff = cutoff_slider()
    image = current_image()
    h = fir.get_fir(kind, taps, cutoff)
    out = pipeline.apply_filter(image, f"fir_{kind}", cutoff, num_taps=taps)
    shown = as_uint8(out) if kind == "lowpass" else conv.to_display(out)
    show_images(("Input", as_uint8(image)), ("Filtered", shown))

    st.subheader("Frequency response")
    show_figure(response_figure({f"FIR {kind}": fir.frequency_response(h)}))
    st.subheader("Impulse response (coefficients)")
    fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
    ax.stem(h)
    ax.set_xlabel("n")
    ax.set_ylabel("h[n]")
    show_figure(fig)
    st.dataframe(pd.DataFrame({"h[n]": h}))


def iir_page():
    st.header("IIR Filtering (Butterworth)")
    kind = st.selectbox("Type", ["lowpass", "highpass"])
    order = st.slider("Order N", 1, 8, 4)
    cutoff = cutoff_slider()
    image = current_image()
    b, a = iir.design_butterworth(order, cutoff, kind)
    out = pipeline.apply_filter(image, f"iir_{kind}", cutoff, order=order)
    shown = as_uint8(out) if kind == "lowpass" else conv.to_display(out)
    show_images(("Input", as_uint8(image)), ("Filtered (zero phase)", shown))

    st.subheader("Frequency response and comparison with FIR")
    w, H = iir.frequency_response(b, a)
    show_figure(response_figure({
        "Butterworth |H|": (w, H),
        "Applied forward-backward |H|^2": (w, np.abs(H) ** 2),
        "FIR 21 taps": fir.frequency_response(fir.get_fir(kind, 21, cutoff)),
    }))
    st.dataframe(pd.DataFrame({"b": b, "a": a}))
    if iir.is_stable(a):
        st.success("Stable: all poles are inside the unit circle.")
    else:
        st.error("Unstable filter.")
    st.table(pd.DataFrame(
        {"FIR": ["Always stable", "Linear phase possible", "Higher order"],
         "IIR": ["Stable if |p| < 1", "Non-linear phase (causal)",
                 "Lower order"]},
        index=["Stability", "Phase", "Order for a sharp cutoff"]))


def z_page():
    st.header("Z-Transform Analysis")
    method = st.selectbox("Filter", ["fir_lowpass", "fir_highpass",
                                     "iir_lowpass", "iir_highpass"])
    cutoff = cutoff_slider()
    taps, order = 21, 4
    if method.startswith("fir"):
        taps = st.slider("Number of taps", 5, 61, 21, 2)
    else:
        order = st.slider("Order N", 1, 8, 4)
    info = pipeline.filter_analysis(method, cutoff, taps, order)

    st.code(zt.transfer_function_string(info["b"], info["a"], max_terms=8))
    message = f"max |pole| = {info['max_radius']:.4f}"
    if info["stable"]:
        st.success(f"Stable: {message}")
    else:
        st.error(f"Unstable: {message}")

    left, right = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    zt.plot_pole_zero(ax, info["zeros"], info["poles"], method)
    left.pyplot(fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    w, H = zt.unit_circle_response(info["b"], info["a"])
    ax.plot(w / np.pi, np.abs(H))
    ax.set_title("|H(z)| on the unit circle")
    ax.set_xlabel("w / pi")
    ax.grid(True, alpha=0.3)
    right.pyplot(fig)
    plt.close(fig)
    st.caption("Zeros farther than the plot limit are not visible.")


def frequency_page():
    st.header("Frequency Analysis")
    image = current_image()
    cutoff = st.slider("Radius (cycles/pixel)", 0.01, 0.50, 0.08, 0.01)
    kind = st.radio("Mask", ["gaussian", "ideal"], horizontal=True)
    F = fa.spectrum(image)
    low, high = fa.split_frequencies(image, cutoff, kind)
    show_images(("Original", as_uint8(image)),
                ("Magnitude spectrum",
                 conv.to_display(fa.magnitude_spectrum(F))),
                ("Log magnitude", conv.to_display(fa.log_magnitude(F))))
    show_images(("Low-frequency part", as_uint8(low)),
                ("High-frequency part", conv.to_display(high)))
    st.metric("Energy inside the radius (DC excluded)",
              f"{fa.low_frequency_energy_ratio(image, cutoff):.1%}")

    st.subheader("DTFT and DFT of 16 pixels from the middle row")
    row, start = image.shape[0] // 2, image.shape[1] // 2 - 8
    x = image[row, start:start + 16]
    x = x - x.mean()
    w = np.linspace(0, 2 * np.pi, 600)
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    ax.plot(w / np.pi, np.abs(fa.dtft_1d(x, w)), label="DTFT (continuous)")
    ax.plot(np.arange(16) / 8, np.abs(np.fft.fft(x)), "o", label="DFT samples")
    ax.set_xlabel("w / pi")
    ax.legend()
    show_figure(fig)


def features_page():
    st.header("Feature Extraction")
    image = current_image()
    threshold = st.slider("Edge threshold", 0, 500, 100, 10)
    features = fe.extract_features(image, threshold)
    st.table(pd.DataFrame({"value": features}))
    show_images(("Image", as_uint8(image)),
                ("Sobel magnitude",
                 conv.to_display(fe.edge_magnitude(image))),
                ("Edge map",
                 fe.edge_map(image, threshold).astype(np.uint8) * 255))
    st.subheader("Histogram (pixel intensity distribution)")
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    ax.bar(np.arange(256), fe.pixel_distribution(image), width=1)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Probability")
    show_figure(fig)


def comparison_page():
    st.header("Comparison")
    image = current_image()
    method = st.selectbox("Filter", pipeline.FILTERS)
    noise_type = st.selectbox("Added noise", pipeline.NOISE_TYPES, index=1)
    cutoff = cutoff_slider()
    result = pipeline.run_pipeline(image, method, noise_type, cutoff)
    output = as_uint8(result["output"])
    show_images(("Original", as_uint8(image)),
                ("Input to filter", as_uint8(result["noisy"])),
                ("Output", output))
    st.download_button("Download output (PNG)",
                       cv2.imencode(".png", output)[1].tobytes(),
                       f"{method}.png", "image/png")

    if result["metrics"] is None:
        st.info("MSE and PSNR are not applicable: this output shows detail or "
                "edges, not a restored copy of the original.")
        return
    m = result["metrics"]
    for column, (label, key) in zip(st.columns(4), (
            ("MSE before", "mse_before"), ("MSE after", "mse_after"),
            ("PSNR before (dB)", "psnr_before"),
            ("PSNR after (dB)", "psnr_after"))):
        column.metric(label, f"{m[key]:.2f}")
    st.subheader("Features: original and output")
    st.table(pd.DataFrame({"original": result["features_original"],
                           "output": result["features_output"]}))
    st.subheader("All smoothing filters on the same input")
    rows = []
    for name in pipeline.SMOOTHERS:
        r = pipeline.run_pipeline(image, name, noise_type, cutoff)["metrics"]
        rows.append({"filter": name, "MSE": r["mse_after"],
                     "PSNR (dB)": r["psnr_after"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True)


PAGES = {
    "Home": home_page,
    "Image Upload": upload_page,
    "Convolution": convolution_page,
    "FIR Filtering": fir_page,
    "IIR Filtering": iir_page,
    "Z-Transform Analysis": z_page,
    "Frequency Analysis": frequency_page,
    "Feature Extraction": features_page,
    "Comparison": comparison_page,
}

PAGES[st.sidebar.radio("Section", list(PAGES))]()