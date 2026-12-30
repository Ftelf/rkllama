import numpy as np
import logging
import cv2
import base64
import io
from PIL import Image, ImageFile
from rknnlite.api.rknn_lite import RKNNLite    

import rkllama.config

from .rknn_load import load_rknn_file

logger = logging.getLogger("rkllama.rknnlite")

# max_image_pixels replaces the pixel limit of Pillow, so a higher value of the key counts
Image.MAX_IMAGE_PIXELS = None
# Pillow reads only the size. With this, it also opens PNG files with damaged metadata, which OpenCV decodes
ImageFile.LOAD_TRUNCATED_IMAGES = True
# Pillow reads the size and OpenCV decodes. A TIFF, JPEG 2000 or PPM file can show each of them another size
_FORMATS = ("JPEG", "PNG", "WEBP", "BMP")


def run_vision_encoder(model_encoder_path, images_source, image_width, image_height):
    """Returns one float32 array: the embeddings of all images, joined on the first axis. images_source
    is a list of image sources (see load_image).

    The encoder of Qwen3-VL has several outputs. For each image token, the runtime needs the values of
    all of them in the order of the outputs (airockchip/rknn-llm, image_enc.cc, run_imgenc). The
    runtime gives no error if values are missing."""
    
    prepared_images = [prepare_image(image_source, image_width, image_height) for image_source in images_source]

    vision_encoder = RKNNLite(verbose=False)
    try:
        load_rknn_file(vision_encoder, model_encoder_path)
        image_embeddings = []
        for img in prepared_images:
            outputs = vision_encoder.inference(inputs=[img.astype(np.float32)], data_type="float32", data_format="nhwc")
            if outputs is None:
                raise RuntimeError(f"The vision encoder {model_encoder_path} gave no output")
            image_embeddings.append(np.concatenate(outputs, axis=-1))
    finally:
        vision_encoder.release()
    logger.debug(f"Image embeddings shapes: {[emb.shape for emb in image_embeddings]}")

    np_float32_image_embeddings = [emb.astype(np.float32) for emb in image_embeddings]
    concatenated_image_embeddings = np.concatenate(np_float32_image_embeddings, axis=0)
    logger.debug(f"Concatenated image embeddings shape: {concatenated_image_embeddings.shape}")

    return concatenated_image_embeddings


class BadImage(ValueError):
    """An image of a request that cannot be used. The text goes to the client, so it has no image data."""


def load_image(source: str):
    """Returns the image as an RGB array. source is base64 with or without a "data:...;base64," prefix.
    Raises BadImage if it cannot be decoded, or if it has more pixels than max_image_pixels."""
    data = base64.b64decode(source.split(",")[-1])
    try:
        with Image.open(io.BytesIO(data), formats=_FORMATS) as header:
            width, height = header.size
    # Pillow has no common class for a damaged header: a PNG chunk name that is not ASCII raises UnicodeDecodeError
    except Exception as e:
        raise BadImage("Failed to load image") from e

    limit = rkllama.config.get("model", "max_image_pixels")
    if 0 < limit < width * height:
        raise BadImage(f"The image has {width}x{height} pixels, more than the limit of {limit} "
                       "(max_image_pixels in the section [model])")

    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as e:
        raise BadImage("Failed to load image") from e
    if img is None:
        raise BadImage("Failed to load image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

import cv2
import numpy as np


def prepare_image(image_source, image_width, image_height) -> np.ndarray:
    """Returns a float32 array of shape (1, image_height, image_width, 3) in RGB, with values from 0 to
    255. The image keeps its aspect ratio and is centered on black. Raises like load_image."""
    img = load_image(image_source)

    h, w = img.shape[:2]

    scale = min(image_width / w, image_height / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    if scale > 1:
        interp = cv2.INTER_CUBIC
    elif scale < 1:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_LINEAR

    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((image_height, image_width, 3), dtype=np.uint8)

    x_offset = (image_width - new_w) // 2
    y_offset = (image_height - new_h) // 2

    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    canvas = canvas.astype(np.float32)
    canvas = canvas[np.newaxis, :, :, :]

    return canvas
