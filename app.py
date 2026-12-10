from pathlib import Path
import tempfile
import numpy as np
import streamlit as st

from src.application.run_single_inpaint import RunSingleInpaintUseCase
from src.infrastructure.inpainters.factory import InpainterFactory
from src.infrastructure.io.image_repository import load_binary_mask, load_rgb_image
from src.infrastructure.masks.square_mask_generator import SquareMaskGenerator
from src.infrastructure.metrics.image_metrics import ImageMetricEvaluator
from src.infrastructure.visualization.grid_plotter import make_masked_input

st.set_page_config(page_title="CPMK 4 — Image Inpainting Demo", layout="wide")
st.title("Image Inpainting Live Demo (Track I — NRP 5054241026)")
st.caption("Perbandingan: cv2.inpaint Telea vs. Patch-Based SSD (Buatan Sendiri) vs. LaMa Pretrained")

with st.sidebar:
    st.header("Pengaturan Input & Parameter")
    uploaded_img = st.file_uploader("Upload Citra Input", type=["jpg", "jpeg", "png"])
    mask_mode = st.radio("Sumber Mask", ["Upload File Mask", "Generate Mask Persegi"])
    uploaded_mask = None
    mask_ratio = 0.25
    mask_seed = 42

    if mask_mode == "Upload File Mask":
        uploaded_mask = st.file_uploader("Upload Mask (Putih = Area Hilang)", type=["png", "jpg", "jpeg"])
    else:
        mask_ratio = st.select_slider("Rasio Luas Mask", options=[0.10, 0.25, 0.40], value=0.25)
        mask_seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42)

    st.divider()
    methods = st.multiselect(
        "Pilih Metode",
        options=list(InpainterFactory.available_methods()),
        default=["telea", "patch_ssd", "lama"],
    )
    patch_size = st.slider("Patch Size (Patch-Based SSD)", min_value=3, max_value=25, value=9, step=2)
    telea_radius = st.slider("Inpaint Radius (Telea)", min_value=1, max_value=15, value=3, step=1)
    max_side = st.selectbox("Resize Sisi Terpanjang", options=[256, 512, 640], index=1)
    compute_metrics = st.checkbox("Hitung Metrik (PSNR, SSIM, LPIPS) vs. Citra Asli", value=True)
    run_btn = st.button("Jalankan Inpainting", type="primary", use_container_width=True)

if uploaded_img is None:
    st.info("Silakan upload citra input pada sidebar untuk memulai demo.")
    st.stop()

with tempfile.NamedTemporaryFile(suffix=Path(uploaded_img.name).suffix) as tmp_img:
    tmp_img.write(uploaded_img.getvalue())
    tmp_img.flush()
    image_rgb = load_rgb_image(Path(tmp_img.name), max_side=max_side)

if mask_mode == "Upload File Mask":
    if uploaded_mask is None:
        st.warning("Upload file mask terlebih dahulu atau pilih mode Generate Mask Persegi.")
        st.stop()
    with tempfile.NamedTemporaryFile(suffix=Path(uploaded_mask.name).suffix) as tmp_mask:
        tmp_mask.write(uploaded_mask.getvalue())
        tmp_mask.flush()
        mask = load_binary_mask(Path(tmp_mask.name), target_shape=image_rgb.shape[:2])
else:
    mask = SquareMaskGenerator().generate(*image_rgb.shape[:2], ratio=mask_ratio, seed=int(mask_seed)).mask

col_in1, col_in2 = st.columns(2)
with col_in1:
    st.image(make_masked_input(image_rgb, mask), caption="Input (Masked)", use_container_width=True)
with col_in2:
    st.image(image_rgb, caption="Citra Asli / Referensi", use_container_width=True)

if run_btn:
    if not methods:
        st.error("Pilih minimal 1 metode inpainting.")
        st.stop()

    with st.spinner("Menjalankan inpainting..."):
        inpainters = [InpainterFactory.create(m) for m in methods]
        evaluator = ImageMetricEvaluator() if compute_metrics else None
        use_case = RunSingleInpaintUseCase(inpainters=inpainters, evaluator=evaluator)
        results, scores = use_case.execute(
            image_rgb=image_rgb,
            mask=mask,
            params_by_method={
                "telea": {"radius": telea_radius},
                "patch_ssd": {"patch_size": patch_size},
            },
            compute_metrics=compute_metrics,
        )

    st.subheader("Hasil Perbandingan")
    cols = st.columns(len(results))
    for col, (name, res) in zip(cols, results.items()):
        with col:
            st.image(res.output_rgb, caption=f"{name} ({res.runtime_sec:.3f}s)", use_container_width=True)
            if name in scores:
                sc = scores[name]
                st.markdown(
                    f"**PSNR Mask:** `{sc.psnr_mask:.2f} dB`  \n"
                    f"**SSIM Mask:** `{sc.ssim_mask:.4f}`  \n"
                    f"**LPIPS Mask:** `{sc.lpips_mask:.4f}`"
                )
