"""Crop + resize shared by the training-data copy and live evaluation.

`crop_resize()` is the one transform. data/make_cropped_dataset.py applies it to recorded
frames to build the training copy; the `opencv_crop` camera type below applies it to
live frames in eval/eval_policy.sh. Keeping one function means a policy sees the same kind
of image at evaluation as in training.

Camera config (registered by importing this module; tinker/run.py does that):
    {type: opencv_crop, index_or_path: 1, fps: 30,
     capture_width: 1920, capture_height: 1080,
     crop_x: 220, crop_y: 0, crop_w: 1300, crop_h: 975,
     width: 640, height: 480}
`width`/`height` are the OUTPUT size (the policy's image shape); `capture_*` is what the
hardware is asked for; the crop box is in capture pixels.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from lerobot.cameras.configs import CameraConfig
from lerobot.cameras.opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig


def crop_resize(img: np.ndarray, x: int, y: int, w: int, h: int, out_w: int, out_h: int) -> np.ndarray:
    """Crop box (x, y, w, h) out of an HxWxC image, then resize to out_w x out_h (area interpolation)."""
    out = img[y : y + h, x : x + w]
    if out.shape[0] != out_h or out.shape[1] != out_w:
        out = cv2.resize(out, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return out


@CameraConfig.register_subclass("opencv_crop")
@dataclass
class CroppedOpenCVCameraConfig(OpenCVCameraConfig):
    capture_width: int = 1920
    capture_height: int = 1080
    crop_x: int = 0
    crop_y: int = 0
    crop_w: int = 1920
    crop_h: int = 1080

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.width is None or self.height is None:
            raise ValueError("opencv_crop needs the output `width` and `height`.")
        if self.crop_x < 0 or self.crop_y < 0 or self.crop_w <= 0 or self.crop_h <= 0:
            raise ValueError("Crop box must have non-negative x/y and positive w/h.")
        if self.crop_x + self.crop_w > self.capture_width or self.crop_y + self.crop_h > self.capture_height:
            raise ValueError(
                f"Crop box x={self.crop_x}..{self.crop_x + self.crop_w}, y={self.crop_y}..{self.crop_y + self.crop_h} "
                f"is outside the {self.capture_width}x{self.capture_height} capture frame."
            )
        # A different aspect ratio would stretch the image; refuse rather than distort silently.
        if abs(self.crop_w * self.height - self.crop_h * self.width) > 0.01 * self.crop_w * self.height:
            raise ValueError(
                f"Crop {self.crop_w}x{self.crop_h} has a different aspect ratio than output "
                f"{self.width}x{self.height}; the image would be stretched."
            )


class CroppedOpenCVCamera(OpenCVCamera):
    def __init__(self, config: CroppedOpenCVCameraConfig):
        super().__init__(config)
        # The base class assumes the captured frame is `width` x `height`. Here the hardware
        # frame is the capture size, and `width`/`height` are the cropped, resized output.
        self.capture_width = config.capture_width
        self.capture_height = config.capture_height

    def _postprocess_image(self, image):
        # Base: checks the raw frame is capture-sized and converts BGR -> RGB.
        out = super()._postprocess_image(image)
        c = self.config
        return crop_resize(out, c.crop_x, c.crop_y, c.crop_w, c.crop_h, self.width, self.height)
