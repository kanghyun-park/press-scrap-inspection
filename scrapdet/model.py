"""후보 분류기와 평가 함수."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

CONFIGS = [
    dict(max_depth=5, max_iter=450, learning_rate=0.06, min_samples_leaf=25, random_state=0),
    dict(max_depth=4, max_iter=600, learning_rate=0.05, min_samples_leaf=20, random_state=1),
    dict(max_depth=6, max_iter=350, learning_rate=0.07, min_samples_leaf=35, random_state=2),
    dict(max_depth=5, max_iter=500, learning_rate=0.05, min_samples_leaf=15, random_state=3),
    dict(max_depth=7, max_iter=300, learning_rate=0.08, min_samples_leaf=40, random_state=4),
]


def new_model(cfg):
    return HistGradientBoostingClassifier(l2_regularization=1.0, **cfg)


def macro_f1(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    return (2 * tp / max(2 * tp + fp + fn, 1e-9) + 2 * tn / max(2 * tn + fn + fp, 1e-9)) / 2


def best_threshold(y, score):
    """학습 데이터의 교차검증 점수에서만 임계값을 고른다."""
    return max((macro_f1(y, (score >= t).astype(int)), float(t)) for t in np.arange(0.02, 0.9, 0.01))
