"""결함 10장에서 오린 스크랩을 정상 이미지에 붙이고 밝기를 바꿔 학습 예시를 늘린다."""
import random

import cv2
import numpy as np

from .config import RX0, RY0
from .reference import read_gray

PHOTOMETRIC = [
    lambda x: x,
    lambda x: np.clip(x + 45, 0, 255),
    lambda x: np.clip(x - 35, 0, 255),
    lambda x: np.clip((x - x.mean()) * 0.6 + x.mean(), 0, 255),
    lambda x: np.clip(255 * ((x / 255) ** 1.7), 0, 255),
    lambda x: np.clip(255 * ((x / 255) ** 0.6), 0, 255),
]


def defect_info(data_dir, ids=range(501, 511)):
    """정답 마스크에서 결함 중심 좌표와 스크랩 조각을 뽑는다."""
    centers, scraps = {}, {}
    for k in ids:
        img = read_gray(data_dir / "train" / "abnormal" / f"TRAIN_{k}.png").astype(np.float32)
        gt = read_gray(data_dir / "train" / "ground_truth" / f"TRAIN_{k}.png")
        n, lab, st, ct = cv2.connectedComponentsWithStats((gt > 127).astype(np.uint8), 8)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if area >= 8:
                centers.setdefault(k, []).append((int(ct[i][1]), int(ct[i][0])))
            if area < 20:
                continue
            ys = slice(max(0, y - 20), min(img.shape[0], y + h + 20))
            xs = slice(max(0, x - 20), min(img.shape[1], x + w + 20))
            patch = img[ys, xs]
            alpha = np.clip(cv2.GaussianBlur((lab[ys, xs] == i).astype(np.float32), (0, 0), 3) * 2.0, 0, 1)
            ring = patch[alpha < 0.05]
            base = float(np.median(ring)) if ring.size > 30 else float(patch.mean())
            scraps[f"{k}_{i}"] = ((patch - base).astype(np.float32), alpha.astype(np.float32))
    return centers, [scraps[k] for k in sorted(scraps)]


def _photometric(band, j, rng, nprng):
    noise = nprng.randn(*band.shape).astype("float32") * rng.choice([0, 0, 2])
    return np.clip(PHOTOMETRIC[j % len(PHOTOMETRIC)](band) + noise, 0, 255).astype("float32")


def synthetic_defects(pool, scraps, n=420, seed=41):
    """(번호, 배경 번호, 밴드, 붙인 위치)를 차례로 만든다."""
    rng, nprng = random.Random(seed), np.random.RandomState(seed)
    for j in range(n):
        i = rng.randrange(len(pool))
        out = _photometric(pool.band(i), j, rng, nprng)
        d, a = scraps[rng.randrange(len(scraps))]
        if rng.random() < 0.5:
            d, a = d[:, ::-1].copy(), a[:, ::-1].copy()
        s = rng.choice([1.0, 1.0, 0.8, 1.2])
        if s != 1.0:
            d, a = (cv2.resize(v, None, fx=s, fy=s) for v in (d, a))
        gain = rng.uniform(0.35, 0.9)
        cy, cx = rng.randint(80, 400), rng.randint(560, 1270)
        h, w = d.shape
        y0, x0 = cy - RY0 - h // 2, cx - RX0 - w // 2
        if y0 < 0 or x0 < 0 or y0 + h > out.shape[0] or x0 + w > out.shape[1]:
            continue
        roi = out[y0:y0 + h, x0:x0 + w]
        out[y0:y0 + h, x0:x0 + w] = np.clip(roi + d * a * gain, 0, 255)
        yield j, i, out, (cy, cx)


def augmented_normals(pool, n=420, seed=83):
    """이물을 붙이지 않고 밝기만 바꾼 정상 예시."""
    rng, nprng = random.Random(seed), np.random.RandomState(seed)
    for j in range(n):
        i = rng.randrange(len(pool))
        yield j, i, _photometric(pool.band(i), j, rng, nprng), None
