"""추론: 이미지 폴더를 검사해 이미지별 점수와 판정을 CSV 로 저장한다.

예) python predict.py --images data/test --out work/prediction.csv --workers 6
"""
import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from scrapdet.candidates import extract
from scrapdet.reference import ReferencePool

_pool = None


def _init(prefix):
    global _pool
    cv2.setNumThreads(1)
    _pool = ReferencePool.load(prefix)


def _run(i):
    return extract(_pool.band(i), *_pool.references(i))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, default=Path("data/test"))
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--out", type=Path, default=Path("work/prediction.csv"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    # 학습 때 저장한 자기 모델 파일만 읽는다. 출처를 모르는 pickle 파일은 열지 않는다.
    with open(args.work / "model.pkl", "rb") as f:
        pk = pickle.load(f)
    prefix = args.work / "images"
    pool = ReferencePool.build(args.images.glob("*.png"), prefix)
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(prefix,)) as ex:
        for name, cands in zip(pool.names, ex.map(_run, range(len(pool)), chunksize=4)):
            score, y, x = 0.0, -1, -1
            if cands:
                m = np.array([[c[2][f] for f in pk["features"]] for c in cands], np.float64)
                p = np.mean([mod.predict_proba(m)[:, 1] for mod in pk["models"]], 0)
                score, (y, x) = float(p.max()), cands[int(p.argmax())][:2]
            rows.append(dict(ID=name, score=score, y=y, x=x, TARGET=int(score >= pk["threshold"])))
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"{len(df)}장 중 {int(df.TARGET.sum())}장을 이상으로 판정 (임계값 {pk['threshold']:.2f}) -> {args.out}")


if __name__ == "__main__":
    main()
