"""대회 이미지 없이 돌아가는 검사. 가상의 무늬 이미지에 점을 하나 붙여 찾아내는지 본다."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scrapdet.candidates import extract  # noqa: E402
from scrapdet.config import FEATURES, RX0, RX1, RY0, RY1  # noqa: E402
from scrapdet.model import best_threshold, macro_f1  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    """같은 배경에 잡음만 다른 레퍼런스 15장과, 검사할 이미지 한 장."""
    rng = np.random.default_rng(0)
    shape = (RY1 - RY0, RX1 - RX0)
    base = 120 + 40 * cv2.GaussianBlur(rng.normal(size=shape).astype(np.float32), (0, 0), 12) * 12
    stack = np.stack([base + rng.normal(0, 1, shape) for _ in range(15)]).astype(np.float32)
    clean = (base + rng.normal(0, 1, shape)).astype(np.float32)
    info = {"spread": 1.0, "simmin": 0.99, "simmean": 0.99}
    return stack, clean, info


def test_clean_image_has_no_candidate(scene):
    stack, clean, info = scene
    assert extract(clean, stack, np.median(stack, 0), info) == []


def test_added_object_is_found_with_all_features(scene):
    stack, clean, info = scene
    image = clean.copy()
    cy, cx = 220, 400
    cv2.circle(image, (cx, cy), 6, float(image[cy, cx] + 70), -1)
    found = extract(image, stack, np.median(stack, 0), info)
    y, x, feat = max(found, key=lambda c: c[2]["refmin_peak"])
    assert abs(y - RY0 - cy) <= 6 and abs(x - RX0 - cx) <= 6
    assert set(FEATURES) <= set(feat)
    assert feat["polarity"] == 1 and feat["ref_frac_hi"] == 1.0


def test_object_in_a_few_references_does_not_hide_the_defect(scene):
    """레퍼런스 15장 중 3장에 같은 이물이 있어도 중앙값에는 남지 않는다."""
    stack, clean, info = scene
    stack, image = stack.copy(), clean.copy()
    for target in [image, *stack[:3]]:
        cv2.circle(target, (400, 220), 6, 230.0, -1)
    assert extract(image, stack, np.median(stack, 0), info)


def test_macro_f1_and_threshold():
    y = np.array([0, 0, 0, 1, 1])
    assert macro_f1(y, y) == 1.0
    f1, th = best_threshold(y, np.array([0.1, 0.2, 0.3, 0.6, 0.8]))
    assert f1 == 1.0 and 0.3 < th <= 0.6
