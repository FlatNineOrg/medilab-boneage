"""Gradio web demo for bone age prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def create_demo(model_path: str | Path | None = None):
    """Create a Gradio demo interface.

    Args:
        model_path: Optional path to model checkpoint.

    Returns:
        Gradio Blocks app.
    """
    try:
        import gradio as gr
    except ImportError:
        raise ImportError("Gradio is required for the demo: pip install boneage[demo]")

    from boneage.config import BoneAgeConfig
    from boneage.inference.predictor import Predictor

    cfg = BoneAgeConfig()
    predictor = Predictor(cfg, model_path=model_path)

    def predict_fn(image, sex: str, show_gradcam: bool, show_uncertainty: bool):
        """Prediction function for Gradio interface."""
        if image is None:
            return "Please upload an image.", None

        # Save uploaded image temporarily
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            from PIL import Image

            if isinstance(image, np.ndarray):
                Image.fromarray(image).save(tmp.name)
            else:
                Image.open(image).save(tmp.name)
            tmp_path = Path(tmp.name)

        sex_val = 1 if sex == "Male" else 0 if sex == "Female" else -1
        result = predictor.predict(
            image_path=tmp_path,
            sex=sex_val,
            with_uncertainty=show_uncertainty,
            with_gradcam=show_gradcam,
        )

        tmp_path.unlink(missing_ok=True)

        # Format text output
        text = f"**Predicted Bone Age:** {result['predicted_age_months']:.1f} months "
        text += f"({result['predicted_age_years']:.1f} years)\n\n"

        if "uncertainty_std" in result:
            text += f"**Uncertainty (std):** {result['uncertainty_std']:.2f} months\n"
            ci = result.get("confidence_interval", [])
            if ci:
                text += f"**90% CI:** [{ci[0]:.1f}, {ci[1]:.1f}] months\n"

        if "predicted_sex_confidence" in result:
            sc = result["predicted_sex_confidence"]
            text += f"\n**Sex confidence:** Male {sc['male']:.1%}, Female {sc['female']:.1%}\n"

        # GradCAM overlay
        overlay_image = None
        if show_gradcam and "gradcam_heatmap" in result:
            from boneage.data.preprocessing import load_image
            from boneage.explain.visualization import overlay_heatmap

            original = load_image(tmp_path, cfg.model.input_size) if tmp_path.exists() else None
            if original is not None:
                overlay_image = overlay_heatmap(original, result["gradcam_heatmap"])

        return text, overlay_image

    with gr.Blocks(
        title="BoneAge - Bone Age Assessment",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown("# BoneAge: Bone Age Assessment from Hand X-rays")
        gr.Markdown(
            "Upload a pediatric hand X-ray to predict bone age. "
            "Uses a ConvNeXt-Tiny model trained on the RSNA dataset."
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(label="Hand X-ray", type="numpy")
                sex_input = gr.Radio(
                    choices=["Male", "Female", "Unknown"],
                    value="Unknown",
                    label="Patient Sex",
                )
                show_gradcam = gr.Checkbox(label="Show GradCAM heatmap", value=True)
                show_uncertainty = gr.Checkbox(label="Estimate uncertainty", value=False)
                predict_btn = gr.Button("Predict", variant="primary")

            with gr.Column(scale=1):
                result_text = gr.Markdown(label="Results")
                gradcam_output = gr.Image(label="GradCAM Overlay")

        predict_btn.click(
            fn=predict_fn,
            inputs=[image_input, sex_input, show_gradcam, show_uncertainty],
            outputs=[result_text, gradcam_output],
        )

        gr.Markdown(
            "---\n"
            "*BoneAge v0.1.0 | Apache 2.0 License | "
            "Not intended for clinical use without proper validation.*"
        )

    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch()
