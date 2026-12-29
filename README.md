# Kernel Lab: 3×3 Image Filter Visualizer

An interactive Streamlit app to see what a 3×3 kernel does to an image, down to the arithmetic of a single pixel. The filtering is written with NumPy, without OpenCV.

Live App: https://kernel-lab.streamlit.app/

![Kernel Lab showing a custom left-edge kernel](screenshot.png)

## Features

**Image input**
- Upload PNG, JPG, JPEG, BMP or WebP images. A sample image is shown until you upload one.
- Images are resized to fit within 600 × 600 pixels, keeping their aspect ratio.
- Switch between grayscale and colour. In colour, each RGB channel is filtered separately.

**Kernels**
- Custom filter: starts as the identity kernel; type any nine weights into the 3×3 grid.
- Presets: Identity, Box blur, Gaussian blur, Sharpen, Sobel X, Sobel Y, Prewitt X, Prewitt Y, Laplacian, Emboss.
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

## From derivatives to kernels

An image is a function I(x, y) of pixel intensity, with x increasing to the right and y downwards. Edges are where it changes quickly, so we estimate its partial derivatives from neighbouring pixels, one pixel apart.

### First derivative

Taylor expansion on both sides of x:

```math
I(x \pm 1) = I(x) \pm I'(x) + \tfrac{1}{2} I''(x) \pm \tfrac{1}{6} I'''(x) + \dots
```

Subtracting the two cancels the even terms, giving the central difference:

```math
\frac{\partial I}{\partial x} \approx \frac{I(x+1) - I(x-1)}{2}
\quad\Rightarrow\quad \tfrac{1}{2}\begin{bmatrix} -1 & 0 & 1 \end{bmatrix}
```

Differences amplify noise, so Prewitt and Sobel also average across the other direction.

### Prewitt: equal-weight smoothing

```math
\tfrac{1}{3}\begin{bmatrix} 1 \\ 1 \\ 1 \end{bmatrix}
\tfrac{1}{2}\begin{bmatrix} -1 & 0 & 1 \end{bmatrix}
= \tfrac{1}{6}\begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}
```

### Sobel: centre-weighted smoothing

```math
\tfrac{1}{4}\begin{bmatrix} 1 \\ 2 \\ 1 \end{bmatrix}
\tfrac{1}{2}\begin{bmatrix} -1 & 0 & 1 \end{bmatrix}
= \tfrac{1}{8}\begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}
```

The Y kernels are the transposes of the X kernels. The gradient strength and direction are:

```math
|\nabla I| = \sqrt{G_x^2 + G_y^2}, \qquad \theta = \operatorname{atan2}(G_y, G_x)
```

(The app shows G_x and G_y separately; it does not combine them.)

### Laplacian: second derivative

Adding the two Taylor expansions cancels the odd terms:

```math
\frac{\partial^2 I}{\partial x^2} \approx I(x+1) - 2I(x) + I(x-1)
```

Adding the same expression for y:

```math
\nabla^2 I \approx
\begin{bmatrix} 0 & 0 & 0 \\ 1 & -2 & 1 \\ 0 & 0 & 0 \end{bmatrix} +
\begin{bmatrix} 0 & 1 & 0 \\ 0 & -2 & 0 \\ 0 & 1 & 0 \end{bmatrix} =
\begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}
```

It has no direction, and is sensitive to noise because it differentiates twice.

### Worked example

For a patch whose three rows are each `10 10 50`:

| Filter | Weighted sum | Divide by | Result |
|---|---|---|---|
| Prewitt X | 120 | 6 | 20 |
| Sobel X | 160 | 8 | 20 |
| Laplacian | 40 | 1 | 40 |

Prewitt and Sobel agree with the central difference, (50 − 10) / 2 = 20. The app's presets use *Divide by* = 1; set it to 6 (Prewitt) or 8 (Sobel) to get derivative estimates.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

## Project structure

    app.py            Streamlit interface
    filters.py        Padding, filtering and presets
    requirements.txt  Dependencies
