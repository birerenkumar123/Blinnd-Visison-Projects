import unittest
from unittest.mock import patch

import cv2
import numpy as np

from vision.lanes import detect_lanes


class DetectLanesTests(unittest.TestCase):
    def test_draws_hough_lines_in_flat_and_nested_shapes(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        line = [10, 10, 80, 80]

        for shape in ((1, 4), (1, 1, 4)):
            with self.subTest(shape=shape):
                lines = np.array(line, dtype=np.int32).reshape(shape)
                with patch.object(cv2, "HoughLinesP", return_value=lines):
                    annotated, found = detect_lanes(frame)

                self.assertTrue(found)
                self.assertTrue(np.any(annotated != frame))


if __name__ == "__main__":
    unittest.main()
