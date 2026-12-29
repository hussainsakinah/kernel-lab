import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from filters import PRESETS, apply_filter, pad

st.set_page_config(page_title="Kernel Lab", layout="wide")
st.title("Kernel Lab")
# Keep the 3x3 grid on one row per kernel row, with room for each value
st.markdown("""<style>
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {display: none;}
[data-testid="stColumn"] [data-testid="stColumn"] {min-width: 0 !important;}
</style>""", unsafe_allow_html=True)
st.write("Upload an image, edit 3×3 kernels and compare each output with the original.")

upload = st.sidebar.file_uploader("Image", type=["png", "jpg", "jpeg", "bmp", "webp"])
gray = st.sidebar.checkbox("Grayscale", value=True)
padding = st.sidebar.selectbox("Padding", ["Replicate", "Zero"])
chosen = st.sidebar.multiselect("Filters", ["Custom", *PRESETS], default=["Sobel X", "Custom"])

if upload:
    picture = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
else:  # sample image until one is uploaded
    picture = Image.new("RGB", (360, 260), (119, 119, 119))
    draw = ImageDraw.Draw(picture)
    draw.rectangle((30, 40, 150, 160), fill=(238, 238, 238))
    draw.ellipse((180, 60, 320, 200), fill=(34, 34, 34))

picture.thumbnail((600, 600), Image.Resampling.BILINEAR)
image = np.array(picture.convert("L") if gray else picture)
height, width = image.shape[:2]

st.sidebar.subheader("Inspect a pixel")
x = st.sidebar.number_input("x (column)", 0, width - 1, min(30, width - 1))
y = st.sidebar.number_input("y (row)", 0, height - 1, min(100, height - 1))

for name in chosen:
    st.subheader(name)
    kernel, divisor, absolute = PRESETS.get(name, PRESETS["Identity"])
    controls, before, after = st.columns([1.3, 2, 2])
    with controls:
        weights = np.array([
            [column.number_input(f"Row {r + 1}, column {c + 1}", value=float(kernel[r][c]), step=1.0,
                                 format="%g", key=f"k_{name}_{r}_{c}", label_visibility="collapsed")
             for c, column in enumerate(st.columns(3, gap="small"))]
            for r in range(3)])
        divisor = st.number_input("Divide by", value=float(divisor), key=f"d_{name}")
        bias = st.number_input("Add bias", value=0.0, key=f"b_{name}")
        absolute = st.checkbox("Absolute value", value=absolute, key=f"a_{name}")
    weights = np.nan_to_num(weights.astype(float))
    result = apply_filter(image, weights, divisor, bias, absolute, padding)

    before.image(image, caption="Original", width="stretch")
    after.image(result, caption="Filtered", width="stretch")
    buffer = io.BytesIO()
    Image.fromarray(result).save(buffer, format="PNG")
    after.download_button("Download PNG", buffer.getvalue(), f"{name}.png", "image/png", key=f"s_{name}")

    with st.expander(f"Arithmetic at pixel ({x}, {y})"):
        channel = image if gray else image[..., 0]
        patch = pad(channel, padding)[y:y + 3, x:x + 3]
        if not gray:
            st.caption("Showing the red channel.")
        for column, label, values in zip(st.columns(3), ["Patch", "Weights", "Products"],
                                         [patch, weights, patch * weights]):
            column.write(label)
            column.dataframe(pd.DataFrame(values), hide_index=True)
        output = result[y, x] if gray else result[y, x, 0]
        st.write(f"Sum = {(patch * weights).sum():g}. After divide, absolute value (if on), "
                 f"bias and clipping to 0–255: **{output}**")
