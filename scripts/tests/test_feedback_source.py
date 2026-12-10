"""Unit tests for scripts/feedback_source.py (B0 oracle feedback + B1 box geometry).

Run anywhere:  python3 scripts/tests/test_feedback_source.py
The drawing/crop tests need Pillow and are skipped without it; the box-file test is
skipped when scripts/data/vstar_boxes.json is absent (it is committed, so only a
partial checkout should ever skip it).
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)

import feedback_source as fs

try:
    from PIL import Image
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False

BOX_FILE = os.path.join(SCRIPTS, "data", "vstar_boxes.json")


class TestRects(unittest.TestCase):
    def test_union(self):
        self.assertEqual(fs.union_rect([(10, 20, 30, 40), (5, 25, 20, 60)]), (5, 20, 30, 60))

    def test_iou_disjoint_and_identical(self):
        self.assertEqual(fs.iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        self.assertAlmostEqual(fs.iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_expand_square_centered(self):
        # 30x20 box at center of a big image -> side = 3*30 = 90, centered
        r = fs.expand_square((100, 100, 130, 120), 1000, 1000)
        self.assertEqual(r, (70, 65, 160, 155))
        self.assertEqual(r[2] - r[0], r[3] - r[1])

    def test_expand_square_shifts_at_border(self):
        r = fs.expand_square((0, 0, 20, 10), 1000, 1000)
        self.assertEqual(r[:2], (0, 0))          # shifted, not truncated
        self.assertEqual(r[2] - r[0], 64)        # CROP_MIN_SIDE floor (3*20=60 < 64)

    def test_expand_square_caps_at_image(self):
        r = fs.expand_square((0, 0, 900, 900), 1000, 500, factor=3.0)
        self.assertEqual((r[2] - r[0], r[3] - r[1]), (500, 500))  # min(W,H) cap
        self.assertTrue(0 <= r[0] and r[2] <= 1000 and 0 <= r[1] and r[3] <= 500)

    def test_rand_rect_deterministic_low_iou_same_size(self):
        gt = [(1000, 700, 1150, 850)]
        a = fs.rand_rect_like(gt, 2250, 1500, idx=7)
        b = fs.rand_rect_like(gt, 2250, 1500, idx=7)
        c = fs.rand_rect_like(gt, 2250, 1500, idx=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertLess(fs.iou(a, gt[0]), 0.1)
        self.assertEqual((a[2] - a[0], a[3] - a[1]), (150, 150))

    def test_rand_rect_fallback_when_gt_huge(self):
        # GT covers nearly everything: threshold unreachable, still returns least-overlap
        gt = [(0, 0, 999, 999)]
        a = fs.rand_rect_like(gt, 1000, 1000, idx=1)
        self.assertEqual((a[2] - a[0], a[3] - a[1]), (999, 999))


class TestBoxGeometry(unittest.TestCase):
    def test_parse_pred_box_last_and_clamp(self):
        t = "look <box>[1,2,3,4]</box> then <box>[10, 20, 1500, 999]</box> done"
        self.assertEqual(fs.parse_pred_box(t), (10, 20, 999, 999))

    def test_parse_pred_box_absent_or_degenerate(self):
        self.assertIsNone(fs.parse_pred_box("no box here"))
        self.assertIsNone(fs.parse_pred_box(None))
        self.assertIsNone(fs.parse_pred_box("<box>[50,50,50,60]</box>"))  # x2<=x1

    def test_norm_roundtrip(self):
        rect = (564, 142, 719, 299)
        back = fs.from_norm(fs.to_norm(rect, 2250, 1500), 2250, 1500)
        for a, b in zip(rect, back):
            self.assertLess(abs(a - b), 2.5)

    def test_padded_norm_known_case(self):
        # W=864,H=432,res=432: scale=0.5, w=432,h=216, ox=0, oy=(432-216)//2=108
        n = fs.to_padded_norm((0, 0, 864, 432), 864, 432, 432)
        self.assertEqual(n[0], 0)
        self.assertEqual(n[2], 999)
        self.assertEqual(n[1], round(108 / 432 * 999))       # top edge sits below the pad
        self.assertEqual(n[3], round(324 / 432 * 999))

    def test_padded_norm_roundtrip(self):
        for (W, H) in [(2250, 1500), (1500, 2241), (432, 432), (500, 375)]:
            rect = (W * 0.2, H * 0.3, W * 0.7, H * 0.9)
            back = fs.from_padded_norm(fs.to_padded_norm(rect, W, H, 432), W, H, 432)
            for a, b in zip(rect, back):
                # 1 normalized step ~= max(W,H)/999 px
                self.assertLess(abs(a - b), max(W, H) / 999 * 2 + 1)


@unittest.skipUnless(HAVE_PIL, "Pillow not installed")
class TestFeedbackImages(unittest.TestCase):
    def setUp(self):
        self.W, self.H = 2250, 1500
        self.img = Image.new("RGB", (self.W, self.H), (40, 90, 40))
        # unique-colored target patch at the GT box
        self.entry = {"bbox_xywh": [[1000, 700, 150, 150]]}
        px = self.img.load()
        for x in range(1000, 1150):
            for y in range(700, 850):
                px[x, y] = (0, 0, 200)

    def test_crop_square_contains_target(self):
        out = fs.make_feedback(self.img, self.entry, 0, "crop", res=256)
        self.assertEqual(out.width, out.height)
        self.assertEqual(out.width, 450)                  # 3 * 150
        self.assertIn((0, 0, 200), [c for _, c in out.getcolors(1 << 24)])
        # target occupies (150/450)^2 ~ 11% of the crop vs 0.67% of the full image
        n_target = sum(n for n, c in out.getcolors(1 << 24) if c == (0, 0, 200))
        self.assertAlmostEqual(n_target / out.width ** 2, (150 / 450) ** 2, delta=0.02)

    def test_annotate_stroke_survives_model_downscale(self):
        out = fs.make_feedback(self.img, self.entry, 0, "annot", res=256)
        small = out.resize((256, int(256 * self.H / self.W)))
        reds = sum(n for n, (r, g, b) in small.convert("RGB").getcolors(1 << 24)
                   if r > 150 and g < 90 and b < 90)
        self.assertGreater(reds, 20)                      # visible box, not a ghost
        # source image not mutated
        self.assertEqual(self.img.getpixel((1000, 700)), (0, 0, 200))

    def test_annotate_draws_at_gt_location(self):
        out = fs.make_feedback(self.img, self.entry, 0, "annot", res=256)
        w = fs.stroke_width(self.W, self.H, 256)
        self.assertEqual(out.getpixel((1000, 700)), (255, 0, 0))            # corner
        self.assertEqual(out.getpixel((1000 + w, 700 + w)), (0, 0, 200))    # interior intact

    def test_randcrop_misses_target(self):
        out = fs.make_feedback(self.img, self.entry, 3, "randcrop", res=256)
        self.assertEqual(out.width, out.height)
        n_target = sum(n for n, c in out.getcolors(1 << 24) if c == (0, 0, 200))
        self.assertLess(n_target / out.width ** 2, 0.1 * (150 / 450) ** 2 + 0.01)

    def test_two_box_union(self):
        entry = {"bbox_xywh": [[100, 100, 50, 50], [300, 120, 40, 60]]}
        out = fs.make_feedback(self.img, entry, 0, "crop", res=256)
        self.assertEqual(out.width, 720)                  # union 240x80 -> 3*240

    def test_gen_source_rejected(self):
        with self.assertRaises(ValueError):
            fs.make_feedback(self.img, self.entry, 0, "gen", res=256)


@unittest.skipUnless(os.path.exists(BOX_FILE), "vstar_boxes.json not present")
class TestVStarBoxFile(unittest.TestCase):
    def test_full_coverage_and_bounds(self):
        boxes = fs.load_boxes(BOX_FILE)
        self.assertEqual(sorted(boxes) , list(range(191)))
        for idx, e in boxes.items():
            W, H = e["img_wh"]
            self.assertIn(len(e["bbox_xywh"]), (1, 2))
            for x, y, w, h in e["bbox_xywh"]:
                self.assertTrue(0 <= x < W and 0 <= y < H, f"idx {idx}")
                self.assertTrue(x + w <= W + 2 and y + h <= H + 2, f"idx {idx}")
                self.assertTrue(w > 0 and h > 0, f"idx {idx}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
