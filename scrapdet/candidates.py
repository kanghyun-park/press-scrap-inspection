"""레퍼런스와의 차이에서 이물 후보를 찾고, 후보마다 물리 특징 41개를 계산한다."""
import cv2
import numpy as np

from .config import (ACC_X0, ACC_X1, ACC_Y0, ACC_Y1, AREA_MAX, AREA_MIN, CAP, HP_SIGMA,
                     LOCAL_SHIFT, NMS, PEAK_MIN, REF_HIT, RX0, RY0, SIDE_MAX)


def _highpass(x, sigma=HP_SIGMA):
    return x - cv2.GaussianBlur(x, (0, 0), sigma)


def _fine_align(ref, band):
    """레퍼런스 중앙값을 원본 해상도에서 한 번 더 이동 정렬한다."""
    try:
        warp = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-6)
        _, warp = cv2.findTransformECC(band, ref, warp, cv2.MOTION_TRANSLATION, criteria)
        return cv2.warpAffine(ref, warp, (ref.shape[1], ref.shape[0]),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        return ref


def _best_local_residual(patch, ref_patch):
    """±3px 안에서 잔차가 가장 작은 위치를 찾는다.

    정렬 오차로 생긴 밝고 어두운 쌍은 사라지고, 실제로 추가된 물체는 남는다.
    """
    s = LOCAL_SHIFT
    h, w = patch.shape
    base = patch - ref_patch
    e0 = float(np.abs(base).mean())
    best = (e0, base, 0, 0)
    for dy in range(-s, s + 1):
        for dx in range(-s, s + 1):
            if dy == 0 and dx == 0:
                continue
            r = patch - np.roll(np.roll(ref_patch, dy, 0), dx, 1)
            e = float(np.abs(r[s:h - s, s:w - s]).mean())
            if e < best[0]:
                best = (e, r, dy, dx)
    return best[1], 1.0 - best[0] / max(e0, 1e-6), float(np.hypot(best[2], best[3]))


def _eccentricity(mask):
    yy, xx = np.nonzero(mask)
    if len(yy) < 4:
        return 1.0
    cov = np.cov(np.stack([yy - yy.mean(), xx - xx.mean()]))
    ev = np.maximum(np.linalg.eigvalsh(cov), 1e-6)
    return float(np.sqrt(ev[1] / ev[0]))


def _solidity(mask_u8, area):
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = max(1.0, cv2.contourArea(cv2.convexHull(contours[0]))) if contours else float(area)
    return float(area / hull)


def _peaks(m):
    """국소 최대점을 주변 평균 대비 세기 순으로 고른다."""
    local_max = cv2.dilate(m, np.ones((9, 9), np.uint8))
    ys, xs = np.nonzero((m >= local_max - 1e-6) & (m > PEAK_MIN))
    if not len(ys):
        return []
    contrast = m - cv2.blur(m, (41, 41))
    used = np.zeros(m.shape, bool)
    keep = []
    for k in np.argsort(-contrast[ys, xs]):
        y, x = int(ys[k]), int(xs[k])
        if used[max(0, y - NMS):y + NMS, max(0, x - NMS):x + NMS].any():
            continue
        used[y, x] = True
        keep.append((y, x))
        if len(keep) >= CAP:
            break
    return keep


def _window(y, x, r, shape):
    return max(0, y - r), min(shape[0], y + r), max(0, x - r), min(shape[1], x + r)


def _describe(band, ref, m, lo, hi, pol, y, x, info):
    """후보 하나의 특징을 계산한다. 이물 모양이 아니면 None."""
    peak = float(m[y, x])
    y0, y1, x0, x1 = _window(y, x, 26, m.shape)
    _, lab, st, _ = cv2.connectedComponentsWithStats((m[y0:y1, x0:x1] > peak * 0.5).astype(np.uint8), 8)
    lid = lab[y - y0, x - x0]
    if lid == 0:
        return None
    _, _, bw, bh, area = st[lid]
    if area < AREA_MIN or area > AREA_MAX or max(bw, bh) > SIDE_MAX:
        return None

    wy0, wy1, wx0, wx1 = _window(y, x, 44, m.shape)
    sub = band[wy0:wy1, wx0:wx1]
    resid, drop, shift = _best_local_residual(sub, ref[wy0:wy1, wx0:wx1])
    local = pol * _highpass(resid)

    mask_u8 = np.zeros(sub.shape, np.uint8)
    mask_u8[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = (lab == lid).astype(np.uint8)
    mask = mask_u8.astype(bool)
    dilated = cv2.dilate(mask_u8, np.ones((15, 15), np.uint8))
    ring = (dilated > 0) & ~mask
    if ring.sum() < 40:
        return None
    ring_v, vals = sub[ring], sub[mask]
    bg = float(np.median(ring_v))

    # 크기가 다른 고리로 밝기와 그림자를 다시 잰다.
    multi = {}
    for r in (9, 23):
        rg = (cv2.dilate(mask_u8, np.ones((r, r), np.uint8)) > 0) & ~mask
        if rg.sum() < 30:
            multi[r] = (0.0, 0.0)
        else:
            rb = float(np.median(sub[rg]))
            multi[r] = (float(vals.max()) - rb, float(np.percentile(sub[rg], 3)) - rb)
    shadow = float(np.percentile(ring_v, 3)) - bg
    shadows = [multi[9][1], shadow, multi[23][1]]

    outer = (cv2.dilate(mask_u8, np.ones((49, 49), np.uint8)) > 0) & (dilated == 0)
    opp = float((-local)[outer].max()) if outer.sum() > 20 else 0.0
    dpeak = float(local[mask].max())
    bright, dark = float(vals.max()) - bg, float(vals.min()) - bg
    ms_lo, ms_hi = float(pol * lo[y, x]), float(pol * hi[y, x])
    grad = cv2.Sobel(cv2.GaussianBlur(sub, (0, 0), 8), cv2.CV_32F, 1, 1, ksize=5)
    return dict(
        shadow_r9=shadows[0], shadow_r23=shadows[2], shadow_best=min(shadows),
        shadow_spread=float(max(shadows) - min(shadows)), peak_r9=multi[9][0], peak_r23=multi[23][0],
        dpeak=dpeak, dmean=float(local[mask].mean()), darea=float(area), dw=float(bw), dh=float(bh),
        daspect=max(bw, bh) / max(1, min(bw, bh)), dfill=area / max(1, bw * bh),
        decc=_eccentricity(mask), dsolidity=_solidity(mask_u8, area),
        peak_d=bright, dark_d=dark, mean_d=float(vals.mean()) - bg,
        shadow=shadow, glint=float(np.percentile(ring_v, 97)) - bg,
        dipole=bright - dark, amp=max(abs(bright), abs(dark)),
        ring_std=float(ring_v.std()), bg_grad=float(np.abs(grad).mean()),
        dark_frac=float((ring_v < bg - 8).mean()), polarity=float(pol), ref_spread=info["spread"],
        opp_lobe=opp, opp_ratio=opp / max(dpeak, 1e-6),
        ms_lo=ms_lo, ms_hi=ms_hi, ms_ratio=ms_lo / max(abs(ms_hi), 1e-6),
        ref_simmin=info["simmin"], ref_simmean=info["simmean"],
        shift_gain=shift, resid_drop=float(drop))


def extract(band, stack, ref_median, info):
    """이미지 한 장의 후보 목록 [(y, x, 특징)] 을 만든다. 좌표는 원본 이미지 기준이다."""
    band = np.ascontiguousarray(band, np.float32)
    ref = _fine_align(np.ascontiguousarray(ref_median, np.float32), band)
    diff = band - ref
    hp, lo, hi = _highpass(diff), _highpass(diff, 12.0), _highpass(diff, 45.0)
    found = []
    for pol, m in ((+1, hp), (-1, -hp)):
        for y, x in _peaks(m):
            gy, gx = y + RY0, x + RX0
            if not (ACC_Y0 <= gy <= ACC_Y1 and ACC_X0 <= gx <= ACC_X1):
                continue
            feat = _describe(band, ref, m, lo, hi, pol, y, x, info)
            if feat is not None:
                found.append((gy, gx, feat))
    if not found:
        return found

    # 레퍼런스 한 장씩과도 비교한다. 진짜 이물이면 15장 모두에서 잔차가 크다.
    per_ref = [_highpass(band - r) for r in stack]
    for gy, gx, feat in found:
        y, x = gy - RY0, gx - RX0
        ys, xs = slice(max(0, y - 6), y + 7), slice(max(0, x - 6), x + 7)
        v = np.array([float((feat["polarity"] * r[ys, xs]).max()) for r in per_ref])
        feat.update(refmin_peak=float(v.min()), refmed_peak=float(np.median(v)),
                    refmax_peak=float(v.max()), ref_frac_hi=float((v > REF_HIT).mean()),
                    ref_range=float(v.max() - v.min()))
    return found
