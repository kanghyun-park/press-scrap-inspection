"""검사 영역과 후보 추출 설정. 값은 학습 데이터(정상 500장, 결함 10장)를 보고 정했다."""

# 검사 밴드(원본 좌표). 이 영역만 잘라서 쓴다.
RY0, RY1, RX0, RX1 = 0, 460, 481, 1348
# 후보로 인정하는 영역. 밴드 테두리에서 생기는 인공물을 뺀다.
ACC_Y0, ACC_Y1, ACC_X0, ACC_X1 = 30, 430, 511, 1318

K_REF = 15            # 이미지마다 고르는 레퍼런스 수
HP_SIGMA = 25.0       # 고주파 잔차를 만드는 가우시안 시그마
PEAK_MIN = 8.0        # 후보 최소 세기
NMS = 12              # 후보 사이 최소 거리(px)
CAP = 260             # 극성별 최대 후보 수
AREA_MIN, AREA_MAX = 8, 700
SIDE_MAX = 70
LOCAL_SHIFT = 3       # 후보 주변 재정렬 탐색 범위(px)
REF_HIT = 20.0        # 레퍼런스 한 장과의 잔차가 이 값을 넘으면 '없던 물체'로 센다

FEATURES = [
    "shadow_r9", "shadow_r23", "shadow_best", "shadow_spread", "peak_r9", "peak_r23",
    "dpeak", "dmean", "darea", "dw", "dh", "daspect", "dfill", "decc", "dsolidity",
    "peak_d", "dark_d", "mean_d", "shadow", "glint", "dipole", "amp",
    "ring_std", "bg_grad", "dark_frac", "polarity", "ref_spread",
    "opp_lobe", "opp_ratio", "ms_lo", "ms_hi", "ms_ratio",
    "ref_simmin", "ref_simmean", "shift_gain", "resid_drop",
    "refmin_peak", "refmed_peak", "refmax_peak", "ref_frac_hi", "ref_range",
]
