"""학습: 후보 추출 -> 5겹 교차검증 -> 임계값 결정 -> 최종 모델 저장.

예) python train.py --data data --workers 6
"""
import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from scrapdet.candidates import extract
from scrapdet.config import FEATURES
from scrapdet.model import CONFIGS, best_threshold, new_model
from scrapdet.reference import ReferencePool, descriptor, read_gray
from scrapdet.synth import augmented_normals, defect_info, synthetic_defects

_pool = None


def _init(prefix):
    global _pool
    cv2.setNumThreads(1)
    _pool = ReferencePool.load(prefix)


def _run(job):
    name, i, band, desc, centers = job
    band = _pool.band(i) if band is None else band
    rows = []
    for y, x, feat in extract(band, *_pool.references(i, desc)):
        label = int(any(abs(y - a) < 22 and abs(x - b) < 22 for a, b in centers))
        rows.append(dict(img=name, y=y, x=x, label=label, **feat))
    return rows


def jobs(pool, data):
    centers, scraps = defect_info(data)
    for i in range(len(pool)):
        yield f"normal{i}", i, None, None, []
    for k, c in centers.items():
        gray = read_gray(data / "train" / "abnormal" / f"TRAIN_{k}.png")
        yield f"defect{k}", None, pool.align_outside(gray), descriptor(gray), c
    for j, i, band, center in synthetic_defects(pool, scraps):
        yield f"synth{j}", i, band, None, [center]
    for j, i, band, _ in augmented_normals(pool):
        yield f"aug{j}", i, band, None, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    prefix = args.work / "normal"
    pool = ReferencePool.build((args.data / "train" / "normal").glob("*.png"), prefix)
    feat_file = args.work / "train_features.csv"
    if feat_file.exists():
        df = pd.read_csv(feat_file)
    else:
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(prefix,)) as ex:
            df = pd.DataFrame([r for rows in ex.map(_run, jobs(pool, args.data), chunksize=4) for r in rows])
        df.to_csv(feat_file, index=False)

    x, y, g = df[FEATURES].to_numpy(np.float64), df.label.to_numpy(), df.img.to_numpy()
    print(f"후보 {len(df):,}개 (이물 {int(y.sum()):,}개), 이미지 {df.img.nunique():,}장")
    oof = np.zeros((len(CONFIGS), len(df)))
    for c, cfg in enumerate(CONFIGS):
        for tr, va in GroupKFold(n_splits=5).split(x, y, groups=g):
            oof[c, va] = new_model(cfg).fit(x[tr], y[tr]).predict_proba(x[va])[:, 1]
    # 이미지 점수 = 그 이미지에서 가장 의심스러운 후보의 점수
    image = df.assign(score=oof.mean(0)).groupby("img").agg(y=("label", "max"), score=("score", "max"))
    f1, th = best_threshold(image.y.to_numpy(), image.score.to_numpy())
    print(f"교차검증 이미지 AUROC {roc_auc_score(image.y, image.score):.4f}, macro-F1 {f1:.4f}, 임계값 {th:.2f}")

    models = [new_model(cfg).fit(x, y) for cfg in CONFIGS]
    with open(args.work / "model.pkl", "wb") as f:
        pickle.dump(dict(models=models, features=FEATURES, threshold=th), f)


if __name__ == "__main__":
    main()
