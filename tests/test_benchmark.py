import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aerial_benchmark import (
    make_city, observe, detect_roofs, navigate, METHODS, SCENARIOS,
)


class BenchmarkTests(unittest.TestCase):
    def test_reproducible_city(self):
        a = make_city(42, "distractors")
        b = make_city(42, "distractors")
        self.assertEqual(a.objects, b.objects)

    def test_same_image_on_same_input(self):
        c = make_city(2, "clear")
        p = np.r_[c.start, c.altitude]
        self.assertTrue(np.array_equal(observe(c, p, 0)[0], observe(c, p, 0)[0]))

    def test_detection_returns_world_coordinates(self):
        c = make_city(13, "clear")
        p = np.r_[c.objects[0]["xy"], c.altitude]
        image, span = observe(c, p, 0)
        detected = detect_roofs(image, p, span)
        self.assertTrue(any(np.linalg.norm(x["xy"] - c.objects[0]["xy"]) < 15 for x in detected))

    def test_all_methods_return_valid_metrics(self):
        c = make_city(37, "distractors")
        for m in METHODS:
            r = navigate(c, m)
            self.assertTrue(0 <= r["spl"] <= 1)
            self.assertIn(r["success"], (0, 1))
            self.assertGreaterEqual(r["path_length"], 0)

    def test_all_scenarios(self):
        for scenario in SCENARIOS:
            c = make_city(4, scenario)
            image, span = observe(c, np.r_[c.start, c.altitude], 1)
            self.assertEqual(image.shape, (192, 192, 3))
            self.assertGreater(span, 0)

    def test_replay_identical(self):
        c = make_city(24, "occluded")
        a, b = navigate(c, "full"), navigate(c, "full")
        self.assertEqual(
            {k: v for k, v in a.items() if k != "decision_ms"},
            {k: v for k, v in b.items() if k != "decision_ms"},
        )

    def test_target_label_does_not_change_route(self):
        # In a clear, non-occluded scene, changing the evaluation label
        # must not change the policy's observations, decisions or path.
        c = make_city(17, "distractors")
        a = navigate(c, "full", return_trajectory=True)
        c.target_id = 1
        b = navigate(c, "full", return_trajectory=True)
        self.assertEqual(a["trajectory"], b["trajectory"])


if __name__ == "__main__":
    unittest.main()
