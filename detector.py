
import sys
from functools import lru_cache
from huggingface_hub import snapshot_download


@lru_cache(maxsize=1)
def load_detector():

    model_path = snapshot_download(
        "abacusai/Smaug-AI-Image-Detector"
    )

    if model_path not in sys.path:
        sys.path.insert(0, model_path)

    from smaug_image_detect import SmaugImageDetect

    detector = SmaugImageDetect.from_pretrained(
        model_path
    )

    return detector


def detect_image(image):

    detector = load_detector()

    score = float(detector(image))

    score = max(0.0, min(1.0, score))

    if score >= 0.5:
        result = "Likely AI-generated"
    else:
        result = "Likely real"

    return result, score
