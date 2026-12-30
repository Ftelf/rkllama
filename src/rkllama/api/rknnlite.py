import numpy as np
import logging
import cv2
import base64
import requests
from rknnlite.api.rknn_lite import RKNNLite    
import os

from .rknn_load import load_rknn_file

logger = logging.getLogger("rkllama.rknnlite")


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


def load_image(source: str):
    """Returns the image as an RGB array, or None if it cannot be loaded. source is a path on the
    server, an http(s) URL, or base64 with or without a "data:...;base64," prefix. A path that exists
    wins."""
    img = None
    
    if os.path.exists(source):
        img = cv2.imread(source)
    
    elif source.startswith("http://") or source.startswith("https://"):
        try:
            response = requests.get(source, timeout=10)
            response.raise_for_status()
            img_array = np.frombuffer(response.content, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.error(f"Error loading from URL: {e}")
    
    else:
        try:
            if "," in source:
                source = source.split(",")[1]
            img_data = base64.b64decode(source)
            img_array = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.error(f"Error loading from Base64: {e}")
    
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
    return img

import cv2
import numpy as np


def prepare_image(image_source, image_width, image_height) -> np.ndarray:
    """Returns a float32 array of shape (1, image_height, image_width, 3) in RGB, with values from 0 to
    255. The image keeps its aspect ratio and is centered on black. Raises FileNotFoundError for each
    source that load_image cannot load, also for a URL or base64."""
    img = load_image(image_source)
    if img is None:
        raise FileNotFoundError(image_source)

    h, w = img.shape[:2]

    scale = min(image_width / w, image_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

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
