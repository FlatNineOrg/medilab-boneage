"""Visualization utilities for heatmap overlays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: str = "jet",
) -> np.ndarray:
    """Overlay a heatmap on an image.

    Args:
        image: Original image (H, W) in [0, 1] or (H, W, 3) in [0, 255].
        heatmap: Heatmap (H', W') in [0, 1].
        alpha: Blending factor for the heatmap.
        colormap: Matplotlib colormap name.

    Returns:
        RGB overlay image (H, W, 3) as uint8.
    """
    import matplotlib.pyplot as plt
    from matplotlib import cm

    # Normalize image to uint8 RGB
    if image.ndim == 2:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        image_rgb = np.stack([image] * 3, axis=-1)
    else:
        image_rgb = image.astype(np.uint8) if image.max() > 1 else (image * 255).astype(np.uint8)

    # Resize heatmap to image size
    h, w = image_rgb.shape[:2]
    heatmap_resized = np.array(
        Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    ).astype(np.float32) / 255.0

    # Apply colormap
    cmap = cm.get_cmap(colormap)
    heatmap_colored = (cmap(heatmap_resized)[:, :, :3] * 255).astype(np.uint8)

    # Blend
    overlay = (
        (1 - alpha) * image_rgb.astype(np.float32) + alpha * heatmap_colored.astype(np.float32)
    )
    return np.clip(overlay, 0, 255).astype(np.uint8)


def save_overlay(
    image: np.ndarray,
    heatmap: np.ndarray,
    output_path: str | Path,
    alpha: float = 0.4,
) -> None:
    """Generate and save a heatmap overlay."""
    overlay = overlay_heatmap(image, heatmap, alpha=alpha)
    Image.fromarray(overlay).save(str(output_path))


def create_comparison_figure(
    image: np.ndarray,
    heatmap: np.ndarray,
    prediction: float,
    true_age: float | None = None,
    output_path: str | Path | None = None,
) -> None:
    """Create a side-by-side comparison figure: original | heatmap overlay.

    Args:
        image: Original image (H, W) in [0, 1].
        heatmap: GradCAM heatmap (H, W) in [0, 1].
        prediction: Predicted bone age in months.
        true_age: True bone age in months (optional).
        output_path: Path to save figure (optional, shows if None).
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Original image
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original X-ray")
    axes[0].axis("off")

    # Overlay
    overlay = overlay_heatmap(image, heatmap)
    axes[1].imshow(overlay)
    title = f"GradCAM | Predicted: {prediction:.1f}mo"
    if true_age is not None:
        title += f" | True: {true_age:.1f}mo"
    axes[1].set_title(title)
    axes[1].axis("off")

    plt.tight_layout()
    if output_path:
        plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
