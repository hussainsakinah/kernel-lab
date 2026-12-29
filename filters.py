"""3x3 filtering written from scratch with NumPy."""
import numpy as np

PRESETS = {  # name: (kernel, divisor, absolute value)
    "Identity": ([[0, 0, 0], [0, 1, 0], [0, 0, 0]], 1, False),
    "Box blur": ([[1, 1, 1], [1, 1, 1], [1, 1, 1]], 9, False),
    "Gaussian blur": ([[1, 2, 1], [2, 4, 2], [1, 2, 1]], 16, False),
    "Sharpen": ([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], 1, False),
    "Sobel X": ([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 1, False),
    "Sobel Y": ([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 1, False),
    "Laplacian": ([[0, 1, 0], [1, -4, 1], [0, 1, 0]], 1, True),
    "Emboss": ([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], 1, False),
}


def pad(image, mode):
    """Add a 1-pixel border to a 2D channel so the output keeps the input size."""
    return np.pad(image.astype(float), 1, mode="edge" if mode == "Replicate" else "constant")


def apply_filter(image, kernel, divisor=1.0, bias=0.0, absolute=False, padding="Replicate"):
    """Cross-correlate a (H, W) or (H, W, 3) uint8 image with a 3x3 kernel."""
    if image.ndim == 3:
        return np.dstack([apply_filter(image[..., c], kernel, divisor, bias, absolute, padding)
                          for c in range(image.shape[2])])
    windows = np.lib.stride_tricks.sliding_window_view(pad(image, padding), (3, 3))  # (H, W, 3, 3)
    out = np.einsum("hwij,ij->hw", windows, np.asarray(kernel, dtype=float)) / (divisor or 1)
    if absolute:
        out = np.abs(out)
    return np.clip(np.rint(out + bias), 0, 255).astype(np.uint8)
