"""Fooocus compatibility adapters for Gradio 6 image components.

The former implementation copied Gradio 3.x internals and depended on
ImgSerializable, IOComponent, TokenInterpretable, and the old Image ``tool``
API. This module keeps existing ``grh.Image(...)`` call sites working while
using public Gradio 6 components. Sketch editors translate ImageEditor values
back to Fooocus's legacy ``{"image": ..., "mask": ...}`` callback format.
"""

from __future__ import annotations

import importlib
import tempfile
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image as PILImage

all_components: list[Any] = []


def _track_components() -> None:
    """Keep the component collection used by Fooocus translation helpers."""
    from gradio.blocks import Block

    if getattr(Block, "_fooocus_tracker_installed", False):
        return
    original_init = Block.__init__

    def tracked_init(self, *args, **kwargs):
        all_components.append(self)
        return original_init(self, *args, **kwargs)

    Block.__init__ = tracked_init
    Block._fooocus_tracker_installed = True


def _to_pil(value: Any) -> PILImage.Image | None:
    if value is None:
        return None
    if isinstance(value, PILImage.Image):
        return value
    if isinstance(value, np.ndarray):
        return PILImage.fromarray(value)
    if isinstance(value, (str, Path)):
        with PILImage.open(value) as image:
            return image.copy()
    return None


def _format_value(image: PILImage.Image | None, output_type: str):
    if image is None:
        return None
    if output_type == "pil":
        return image
    if output_type == "numpy":
        return np.asarray(image)
    if output_type == "filepath":
        handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        handle.close()
        image.save(handle.name, format="PNG")
        return handle.name
    raise ValueError(f"Unsupported Fooocus image type: {output_type}")


class _FooocusImageEditor(gr.ImageEditor):
    """Gradio 6 editor returning legacy Fooocus image/mask input data."""

    def __init__(
        self,
        *,
        type: str = "numpy",
        image_mode: str = "RGB",
        brush_color: str = "#FFFFFF",
        brush_radius: float | None = None,
        mask_opacity: float = 0.7,
        **kwargs,
    ):
        self.fooocus_output_type = type
        self.fooocus_image_mode = image_mode
        color = (brush_color, mask_opacity)
        super().__init__(
            type="pil",
            image_mode="RGBA",
            brush=gr.Brush(
                default_size=brush_radius or "auto",
                default_color=color,
                colors=[color],
                color_mode="fixed",
            ),
            layers=False,
            **kwargs,
        )

    def preprocess(self, payload):
        editor_value = super().preprocess(payload)
        if editor_value is None:
            return None

        background = _to_pil(editor_value.get("background"))
        if background is None:
            background = _to_pil(editor_value.get("composite"))
        if background is not None:
            background = background.convert(self.fooocus_image_mode)

        # ImageEditor returns transparent RGBA paint layers. Fooocus expects
        # the alpha channel as a grayscale mask replicated into RGB channels.
        layers = editor_value.get("layers") or []
        mask_image = None
        if layers:
            layer = _to_pil(layers[-1])
            if layer is not None:
                alpha = layer.getchannel("A") if layer.mode == "RGBA" else layer.convert("L")
                mask_image = alpha.convert("RGB")

        return {
            "image": _format_value(background, self.fooocus_output_type),
            "mask": _format_value(mask_image, self.fooocus_output_type),
        }


def Image(*args, **kwargs):
    """Factory compatible with Fooocus's legacy ``grh.Image`` call sites."""
    if args:
        raise TypeError("Fooocus grh.Image accepts keyword arguments only")

    options = dict(kwargs)
    source = options.pop("source", "upload")
    tool = options.pop("tool", None)
    image_type = options.pop("type", "numpy")
    image_mode = options.pop("image_mode", "RGB")
    brush_color = options.pop("brush_color", "#FFFFFF")
    brush_radius = options.pop("brush_radius", None)
    mask_opacity = options.pop("mask_opacity", 0.7)
    show_download_button = options.pop("show_download_button", True)
    show_share_button = options.pop("show_share_button", False)
    # These options were implemented by the old Image component but are not
    # supported by the corresponding public Gradio 6 components.
    options.pop("invert_colors", None)
    options.pop("mirror_webcam", None)
    options.pop("shape", None)
    streaming = options.pop("streaming", False)

    if source == "canvas":
        tool = tool or "sketch"
        source = "upload"
    sources = [source] if isinstance(source, str) else source

    if tool == "sketch":
        return _FooocusImageEditor(
            sources=sources,
            type=image_type,
            image_mode=image_mode,
            brush_color=brush_color,
            brush_radius=brush_radius,
            mask_opacity=mask_opacity,
            **options,
        )

    buttons = []
    if show_download_button:
        buttons.append("download")
    if show_share_button:
        buttons.append("share")
    return gr.Image(
        sources=sources,
        type=image_type,
        image_mode=image_mode,
        streaming=streaming,
        buttons=buttons,
        **options,
    )


_track_components()

# Preserve Fooocus's existing callback timeout workaround.
import gradio.routes  # noqa: E402

gr.routes.asyncio = importlib.reload(gr.routes.asyncio)
if not hasattr(gr.routes.asyncio, "_fooocus_original_wait_for"):
    gr.routes.asyncio._fooocus_original_wait_for = gr.routes.asyncio.wait_for


def _fooocus_wait_for(fut, timeout=None):
    return gr.routes.asyncio._fooocus_original_wait_for(fut, timeout=65535)


gr.routes.asyncio.wait_for = _fooocus_wait_for
