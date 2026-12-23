"""이미지 정렬과 레퍼런스 구성.

이미지마다 겉모습이 가장 비슷한 15장을 고른다. 픽셀별 중앙값을 쓰므로
레퍼런스 몇 장에 이물이 있어도 정상 모습이 남는다.
"""
from pathlib import Path

import cv2
import numpy as np

from .config import K_REF, RX0, RX1, RY0, RY1


def read_gray(path):
    """한글 경로에서도 읽히도록 imdecode 를 쓴다."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)


def descriptor(gray):
    """레퍼런스 선택용 겉모습 벡터. 크게 줄인 영상이라 작은 이물은 남지 않는다."""
    s = cv2.resize(gray.astype(np.float32), (80, 50), interpolation=cv2.INTER_AREA)
    s = (s - s.mean()) / (s.std() + 1e-6)
    q = cv2.resize(gray.astype(np.float32), (320, 200), interpolation=cv2.INTER_AREA)
    q = q - cv2.GaussianBlur(q, (0, 0), 8)
    q = q / (q.std() + 1e-6)
    v = np.concatenate([s.ravel(), q.ravel() * 0.35])
    return (v / np.linalg.norm(v)).astype(np.float32)


def _ecc_warp(image, template_small, max_iter, eps):
    """1/4 크기에서 회전과 이동을 추정해 원본 해상도에 적용한다. 실패하면 원본을 돌려준다."""
    image = image.astype(np.float32)
    try:
        small = cv2.resize(image, None, fx=0.25, fy=0.25)
        warp = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, eps)
        _, warp = cv2.findTransformECC(template_small, small, warp, cv2.MOTION_EUCLIDEAN, criteria)
        full = warp.copy()
        full[:, 2] /= 0.25
        return cv2.warpAffine(image, full, (image.shape[1], image.shape[0]),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        return image


class ReferencePool:
    """정렬된 밴드, 겉모습 벡터, 파일 이름을 담은 이미지 묶음."""

    def __init__(self, bands, descriptors, names):
        self.bands = bands
        self.desc = descriptors / np.linalg.norm(descriptors, axis=1, keepdims=True)
        self.names = list(names)

    @classmethod
    def build(cls, paths, cache_prefix):
        """정렬 결과를 디스크에 저장해 두고 다시 쓴다."""
        cache_prefix = Path(cache_prefix)
        cache_prefix.parent.mkdir(parents=True, exist_ok=True)
        band_file = Path(f"{cache_prefix}_band.npy")
        desc_file = Path(f"{cache_prefix}_desc.npy")
        name_file = Path(f"{cache_prefix}_names.npy")
        paths = sorted(paths)
        if not name_file.exists():
            step = max(1, len(paths) // 25)
            sample = [read_gray(p) for p in paths[::step][:25]]
            template = np.median(np.stack(sample), 0).astype(np.float32)
            template = cv2.resize(template, None, fx=0.25, fy=0.25)
            bands = np.lib.format.open_memmap(band_file, mode="w+", dtype=np.float16,
                                              shape=(len(paths), RY1 - RY0, RX1 - RX0))
            descs = []
            for i, path in enumerate(paths):
                gray = read_gray(path)
                bands[i] = _ecc_warp(gray, template, 50, 1e-5)[RY0:RY1, RX0:RX1]
                descs.append(descriptor(gray))
            bands.flush()
            np.save(desc_file, np.stack(descs))
            np.save(name_file, np.array([p.name for p in paths]))
        return cls.load(cache_prefix)

    @classmethod
    def load(cls, cache_prefix):
        return cls(np.load(f"{cache_prefix}_band.npy", mmap_mode="r"),
                   np.load(f"{cache_prefix}_desc.npy"), np.load(f"{cache_prefix}_names.npy"))

    def __len__(self):
        return len(self.names)

    def band(self, i):
        return self.bands[i].astype(np.float32)

    def references(self, i=None, desc=None):
        """i번 이미지(자기 자신 제외) 또는 바깥 이미지의 레퍼런스 묶음을 고른다."""
        sim = self.desc @ (self.desc[i] if desc is None else desc)
        if desc is None:
            sim[i] = -9
        order = np.argsort(-sim)[:K_REF]
        stack = self.bands[np.sort(order)].astype(np.float32)
        info = {"spread": float(np.median(np.std(stack, 0))),
                "simmin": float(sim[order].min()), "simmean": float(sim[order].mean())}
        return stack, np.median(stack, 0), info

    def align_outside(self, gray):
        """묶음에 없는 이미지를 묶음의 좌표계에 맞춘다."""
        idx = list(range(0, len(self), max(1, len(self) // 25)))[:25]
        template = np.median(np.stack([self.band(i) for i in idx]), 0)
        template = cv2.resize(template, None, fx=0.25, fy=0.25)
        return _ecc_warp(gray[RY0:RY1, RX0:RX1], template, 60, 1e-6)
