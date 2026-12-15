"""Camera encoding and image history adapted from XPolicyLab; see NOTICE and LICENSE."""

import base64
import io
from typing import Any

import numpy as np
from PIL import Image


def encode_jpeg_data_uri(image: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def compact_image_history(messages: list[dict[str, Any]]) -> None:
    observations = [
        message for message in messages
        if message.get("role") == "user" and isinstance(message["content"], list)
        and any(part["type"] == "input_image" for part in message["content"])
    ]
    for message in observations[:-2]:
        message["content"] = [
            {"type": "input_text", "text": "[earlier camera image omitted to save context]"}
            if part["type"] == "input_image" else part
            for part in message["content"]
        ]
