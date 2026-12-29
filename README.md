# Kernel Lab: 3×3 Image Filter Visualizer

An interactive Streamlit app to see what a 3×3 kernel does to an image, down to the arithmetic of a single pixel. The filtering is written with NumPy, without OpenCV.

Live app: https://kernel-lab.streamlit.app/

![Kernel Lab showing a custom left-edge kernel](screenshot.png)

## Features

**Image input**
- Upload PNG, JPG, JPEG, BMP or WebP images. A sample image is shown until you upload one.
- Images are resized to fit within 600 × 600 pixels, keeping their aspect ratio.
- Switch between grayscale and colour. In colour, each RGB channel is filtered separately.

**Kernels**
- Custom filter: starts as the identity kernel; type any nine weights into the 3×3 grid.
- Presets: Identity, Box blur, Gaussian blur, Sharpen, Sobel X, Sobel Y, Laplacian, Emboss.
- Show several filters at once, each with its own settings.

**Controls for each filter**
- *Divide by*: normalises the weighted sum (0 is treated as 1).
- *Add bias*: shifts the output brightness.
- *Absolute value*: shows negative responses too, so both edge directions appear.

**Padding**
- *Replicate* repeats the border pixels; *Zero* surrounds the image with zeros.

**Output**
- Original and filtered images side by side.
- Download any result as a PNG.

**Pixel inspector**
- Choose a column (x) and row (y), then open *Arithmetic at pixel* to see the image patch, weights, element-wise products, sum and final value. In colour, it shows the red channel.

## How it works

For each pixel, the 3×3 neighbourhood is multiplied element-wise by the kernel and summed. The result is divided, made absolute if selected, offset by the bias, rounded and clipped to 0–255.

The kernel is not flipped, so strictly this is cross-correlation, the operation used in CNN layers.

### Edge direction

With *Absolute value* off, Sobel X responds where brightness increases from left to right, and Sobel Y where it increases from top to bottom. On a bright shape against a dark background, these are the left and top edges.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Project structure

    app.py            Streamlit interface
    filters.py        Padding, filtering and presets
    requirements.txt  Dependencies
