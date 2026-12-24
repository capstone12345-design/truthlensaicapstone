import sys
from functools import lru_cache
from huggingface_hub import snapshot_download


# Load the model once so it is not downloaded every time
@lru_cache(maxsize=1)
def load_detector():
    model_path = snapshot_download(
        "abacusai/Smaug-AI-Image-Detector"
    )

    if model_path not in sys.path:
        sys.path.insert(0, model_path)

    from smaug_image_detect import SmaugImageDetect

    model = SmaugImageDetect.from_pretrained(model_path)
    return model


def detect_image(image):
    model = load_detector()

    score = float(model(image, crops=1))

    # Keep the score between 0 and 1
    score = max(0.0, min(1.0, score))

    if score >= 0.5:
        result = "Likely AI-generated"
    else:
        result = "Likely real"

    return result, score
