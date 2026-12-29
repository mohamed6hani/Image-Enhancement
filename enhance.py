"""Clean up a picture, make it 4x larger, or both.

Examples:
    python enhance.py photo.jpg bigger.png
    python enhance.py photo.jpg clean.png --step denoise
    python enhance.py clip.mp4 frame.png --frame 120
"""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import cv2

SCALE = 4
MODEL = Path(__file__).resolve().parent / "models" / "EDSR_x4.pb"
MODEL_URL = "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x4.pb"
MODEL_SHA256 = "dd35ce3cae53ecee2d16045e08a932c3e7242d641bb65cb971d123e06904347f"
PICTURES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def get_model():
    """Download the EDSR model (39 MB) the first time, and check it is complete."""
    if not MODEL.exists():
        print("Downloading the EDSR model (39 MB)...")
        MODEL.parent.mkdir(exist_ok=True)
        with urlopen(MODEL_URL) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != MODEL_SHA256:
            raise ValueError("The model did not download correctly. Please try again.")
        MODEL.write_bytes(content)
    return MODEL


def upscale(picture):
    """Make a picture 4x wider and taller with the EDSR model."""
    network = cv2.dnn_superres.DnnSuperResImpl_create()
    network.readModel(str(get_model()))
    network.setModel("edsr", SCALE)
    return network.upsample(picture)


def resize(picture):
    """Make a picture 4x larger without AI. EDSR should beat this."""
    return cv2.resize(picture, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)


def denoise(picture, strength=10):
    """Remove grain by averaging small areas that look alike. No AI."""
    return cv2.fastNlMeansDenoisingColored(picture, None, strength, strength, 7, 21)


def load(source, frame=0):
    """Read a picture, or one frame of a video (0 is the first)."""
    if Path(source).suffix.lower() in PICTURES:
        picture = cv2.imread(str(source))
    else:
        video = cv2.VideoCapture(str(source))
        if frame:
            video.set(cv2.CAP_PROP_POS_FRAMES, frame)
        picture = video.read()[1]
        video.release()
    if picture is None:
        raise ValueError(f"Could not read a picture from {source}")
    return picture


STEPS = {
    "upscale": upscale,
    "denoise": denoise,
    "both": lambda picture: upscale(denoise(picture)),  # clean first, or the grain grows too
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="a picture or a video")
    parser.add_argument("target", type=Path, help="the picture to save")
    parser.add_argument("--step", choices=STEPS, default="upscale")
    parser.add_argument("--frame", type=int, default=0, help="which video frame to use")
    options = parser.parse_args()

    if not options.source.is_file():
        parser.error(f"there is no file called {options.source}")
    if options.target.suffix.lower() not in PICTURES:
        parser.error("save the result as a picture, such as result.png")
    if not options.target.parent.is_dir():
        parser.error(f"there is no folder called {options.target.parent}")
    if options.source.resolve() == options.target.resolve():
        parser.error("the result must not replace the original")
    if options.frame < 0:
        parser.error("--frame cannot be negative")
    try:
        result = STEPS[options.step](load(options.source, options.frame))
        if not cv2.imwrite(str(options.target), result):
            raise ValueError(f"Could not save {options.target}")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Saved {options.target}")


if __name__ == "__main__":
    main()
