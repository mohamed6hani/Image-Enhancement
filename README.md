# Image Enhancement

Makes a picture 4 times larger with an AI model called EDSR, and removes grain from noisy pictures.

![Top: a small picture enlarged two ways, next to the original. Bottom: a grainy picture before and after cleaning.](images/comparison.png)

I first worked on image enhancement in **MATLAB**, improving pictures and analysing them. In 2024 I did it again in **Python**, enhancing a single frame of a video. In December 2026 I corrected that notebook, added tests and measured the results again. The MATLAB files are not in this repository.

## Results

Three sharp pictures were damaged on purpose, repaired, and compared with the originals. Higher is better in both columns.

| | PSNR | SSIM |
|---|---|---|
| **4x larger:** plain resizing | 25.79 | 0.775 |
| **4x larger:** EDSR | **26.41** | **0.797** |
| **Grain:** not cleaned | 24.97 | 0.570 |
| **Grain:** denoised | **28.66** | **0.775** |

- **Denoising** makes a clear difference.
- **EDSR** gives cleaner edges, but the gain over plain resizing is small. It does least on fine texture such as fur.

This is a small test: the middle 256×256 pixels of three sample pictures. Repeat it with `python measure.py`.

## Run it

You need Python 3.10 to 3.13.

```bash
pip install -r requirements.txt
python enhance.py photo.jpg bigger.png
```

Other things it can do:

```bash
python enhance.py photo.jpg clean.png --step denoise   # remove grain only
python enhance.py photo.jpg better.png --step both     # remove grain, then enlarge
python enhance.py clip.mp4 frame.png --frame 120       # enhance one frame of a video
```

The EDSR model (39 MB) downloads by itself the first time.

To see each step with pictures, open the notebook `image_enhancement.ipynb` here on GitHub, or run it with `jupyter notebook`.

## Corrections to the 2024 version

- **Quality score:** the enlarged picture was shrunk back and compared with the small picture it was made from. That gave a high score (38.89) that did not show whether detail was restored. Measured that way, plain resizing even beats the AI model (50.67 against 48.72). Results are now compared with a sharp original the model never saw.
- **Denoising:** it relied on two files that were never saved, so it could not run. It now uses a method built into OpenCV.
- **Graphics card:** it only ran on a computer with an NVIDIA card. It now runs on any computer.
- **Errors:** a missing video crashed the program instead of showing a message.

## Limits

- Restored detail is a guess. Do not use it to identify a person or read a number plate.
- Denoising also smooths away some real texture.
- It does not use a graphics card, so large pictures are slow. Start with a small one.
- This uses a lighter setup than the 2024 notebook, with a different copy of EDSR. My [AI Video Enhancement](https://github.com/mohamed6hani/AI-Video-Enhancement) project uses the original one, which scores higher (28.15) but needs PyTorch.

## Files

| File | Contents |
|---|---|
| `image_enhancement.ipynb` | The steps, with pictures and results |
| `enhance.py` | Enlarges and cleans pictures |
| `measure.py` | Measures the results |
| `test_enhance.py` | Quick checks: `python -m unittest` |

## Credits

The AI model was designed and trained by others. This project runs and measures it.

- Model file: [Saafke/EDSR_Tensorflow](https://github.com/Saafke/EDSR_Tensorflow), Apache 2.0. Design by B. Lim et al., "Enhanced Deep Residual Networks for Single Image Super-Resolution," 2017.
- Sample pictures come with [scikit-image](https://scikit-image.org).
