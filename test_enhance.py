"""Quick checks. Run `python -m unittest`. They need no downloads."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import enhance
import measure


class EnhanceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.picture = self.folder / "in.png"
        cv2.imwrite(str(self.picture), measure.sample("cat")[:32, :48])

    def run_command(self, *arguments):
        with (
            patch("sys.argv", ["enhance.py", *map(str, arguments)]),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            enhance.main()

    def test_resizing_gives_four_times_the_size(self):
        self.assertEqual(enhance.resize(enhance.load(self.picture)).shape, (128, 192, 3))

    def test_denoising_brings_a_grainy_picture_closer_to_the_original(self):
        original = measure.sample("cat")
        grainy = measure.add_grain(original)
        before = measure.score(original, grainy)
        after = measure.score(original, enhance.denoise(grainy))
        self.assertGreater(after[0], before[0])
        self.assertGreater(after[1], before[1])

    def test_a_chosen_video_frame_is_used(self):
        clip = self.folder / "clip.avi"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for shade in (40, 120, 200):
            writer.write(np.full((48, 64, 3), shade, np.uint8))
        writer.release()
        self.assertAlmostEqual(enhance.load(clip).mean(), 40, delta=5)
        self.assertAlmostEqual(enhance.load(clip, 2).mean(), 200, delta=5)
        with self.assertRaises(ValueError):
            enhance.load(clip, 50)

    def test_the_command_saves_a_picture(self):
        target = self.folder / "out.png"
        self.run_command(self.picture, target, "--step", "denoise")
        self.assertEqual(cv2.imread(str(target)).shape, (32, 48, 3))

    def test_bad_options_are_refused(self):
        broken = self.folder / "broken.png"
        broken.write_text("not a picture")
        blocked = self.folder / "blocked.png"  # a folder, so nothing can be saved here
        blocked.mkdir()
        for arguments in (
            ("missing.png", self.folder / "out.png"),
            (self.picture, self.picture),
            (self.picture, self.folder / "out.mp4"),
            (self.picture, self.folder / "nowhere" / "out.png"),
            (broken, self.folder / "out.png", "--step", "denoise"),
            (self.picture, blocked, "--step", "denoise"),
        ):
            with self.subTest(arguments), self.assertRaises(SystemExit):
                self.run_command(*arguments)

    def test_a_damaged_download_is_not_kept(self):
        model = self.folder / "models" / "model.pb"
        with (
            patch.object(enhance, "MODEL", model),
            patch.object(enhance, "urlopen", lambda url: io.BytesIO(b"half a file")),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(ValueError),
        ):
            enhance.get_model()
        self.assertFalse(model.exists())

    def test_the_2024_score_cannot_tell_ai_from_plain_resizing(self):
        original = measure.sample("cat")
        small = measure.shrink(original)
        plain = enhance.resize(small)
        self.assertGreater(measure.old_score(small, plain)[0], 40)
        self.assertLess(measure.score(original, plain)[0], 35)

    def test_pictures_of_different_sizes_are_not_scored(self):
        with self.assertRaises(ValueError):
            measure.score(np.zeros((64, 64, 3), np.uint8), np.zeros((16, 16, 3), np.uint8))


if __name__ == "__main__":
    unittest.main()
