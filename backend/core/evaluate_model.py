import os
import json
from collections import Counter
import pandas as pd
import numpy as np
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

try:
    from .preprocessing import normalize_skeleton
except ImportError:
    from preprocessing import normalize_skeleton


EXERCISE_NAME = "dips"

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "lstm_dataset_current")
CSV_PATH = os.path.join(DATA_DIR, f"{EXERCISE_NAME}_dataset.csv")
COND_META_PATH = os.path.join(DATA_DIR, f"{EXERCISE_NAME}_conditions.json")
MODEL_PATH = os.path.join(BASE_DIR, f"{EXERCISE_NAME}_lstm.keras")

MAX_FRAMES = 45

# Recall이 낮은 cond_1(인덱스 1)만 임계값을 낮춰 종합 정자세 F1이 개선되는지 재학습 없이 검증하기 위함
TARGET_COND_IDX = 1
THRESHOLDS = np.array([0.5, 0.4, 0.5, 0.5], dtype=np.float32)

with open(COND_META_PATH, "r", encoding="utf-8") as f:
    COND_NAMES = json.load(f)

NUM_CONDITIONS = len(COND_NAMES)
COND_COLS = [f"cond_{i}" for i in range(NUM_CONDITIONS)]

if len(THRESHOLDS) != NUM_CONDITIONS:
    THRESHOLDS = np.full(NUM_CONDITIONS, 0.5, dtype=np.float32)

print(f"[{EXERCISE_NAME}] 다중 라벨 모델을 불러옵니다... ({MODEL_PATH})")
model = load_model(MODEL_PATH)

try:
    df = pd.read_csv(CSV_PATH)
except UnicodeDecodeError:
    try:
        df = pd.read_csv(CSV_PATH, encoding="cp949")
    except UnicodeDecodeError:
        df = pd.read_csv(CSV_PATH, encoding="latin1")

df["seq_id"] = df["file_name"] + "_" + df["view_name"]
numeric_cols = df.select_dtypes(include=["number"]).columns
coord_cols = [c for c in numeric_cols if c not in COND_COLS][-48:]

sequences = []
multi_labels = []
strata = []
groups = []
# 오답 샘플 추적을 위해 seq_id와 view_name 리스트 추가
seq_ids = []
view_names = []

for seq_id, group in df.groupby("seq_id"):
    coords = group[coord_cols].values
    sequences.append(coords.tolist())

    file_name = group["file_name"].iloc[0]
    view_name = group["view_name"].iloc[0]
    cond_vals = group[COND_COLS].iloc[0].values.astype(np.float32)

    multi_labels.append(cond_vals)
    strata.append("".join(str(int(v)) for v in cond_vals))
    groups.append(file_name)
    seq_ids.append(seq_id)
    view_names.append(view_name)

X_seq = pad_sequences(
    sequences,
    maxlen=MAX_FRAMES,
    padding="post",
    truncating="post",
    dtype="float32"
)

y = np.asarray(multi_labels, dtype=np.float32)
strata = np.asarray(strata)
groups = np.asarray(groups)
seq_ids = np.asarray(seq_ids)
view_names = np.asarray(view_names)

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(sgkf.split(X_seq, strata, groups=groups))

overlap_count = len(set(groups[train_idx]) & set(groups[test_idx]))
print(f"그룹 분할 검증 완료 (Train/Test 중복 file_name 수: {overlap_count}개)")

X_seq_test = normalize_skeleton(X_seq[test_idx])
y_test = y[test_idx]
test_seq_ids = seq_ids[test_idx]
test_views = view_names[test_idx]

print(f"평가 대상 Test셋 샘플 수: {len(y_test)}개")

y_pred_prob = model.predict(X_seq_test, verbose=0)

# [수정 내용] cond_1 임계값 후보군(0.30 ~ 0.60) 자동 탐색 블록 추가
# [이유] 숫자를 일일이 바꿔 실행하지 않고 cond_1 Recall과 종합 정자세 F1이
#        가장 균형 잡히는 최적 임계값을 한 번에 찾기 위함
print("\n" + "=" * 65)
print(f"[cond_{TARGET_COND_IDX}: {COND_NAMES[TARGET_COND_IDX]}] Threshold 탐색")
print("=" * 65)
true_all_correct = np.all(y_test == 1.0, axis=1).astype(int)

for th in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
    temp_th = np.full(NUM_CONDITIONS, 0.5, dtype=np.float32)
    temp_th[TARGET_COND_IDX] = th
    temp_pred = (y_pred_prob >= temp_th).astype(np.float32)

    p_c, r_c, f1_c, _ = precision_recall_fscore_support(
        y_test[:, TARGET_COND_IDX], temp_pred[:, TARGET_COND_IDX],
        pos_label=1.0, average="binary", zero_division=0
    )
    pred_all_temp = np.all(temp_pred == 1.0, axis=1).astype(int)
    p_all, r_all, f1_all, _ = precision_recall_fscore_support(
        true_all_correct, pred_all_temp,
        pos_label=1, average="binary", zero_division=0
    )
    print(
        f" - th={th:.2f} | cond_{TARGET_COND_IDX} (P={p_c:.4f}, R={r_c:.4f}, F1={f1_c:.4f}) "
        f"| 종합 정자세 (P={p_all:.4f}, R={r_all:.4f}, F1={f1_all:.4f})"
    )

y_pred = (y_pred_prob >= THRESHOLDS).astype(np.float32)

print("\n" + "=" * 65)
print(f"[{EXERCISE_NAME}] 조건별 Precision / Recall / F1-Score (Thresholds={THRESHOLDS.tolist()})")
print("=" * 65)
for i, cond_name in enumerate(COND_NAMES):
    p, r, f1, _ = precision_recall_fscore_support(
        y_test[:, i], y_pred[:, i], pos_label=1.0, average="binary", zero_division=0
    )
    pos_count = int(np.sum(y_test[:, i] == 1.0))
    neg_count = int(np.sum(y_test[:, i] == 0.0))
    print(f" - [{i}] {cond_name:<20} (True {pos_count} / False {neg_count}): P={p:.4f} | R={r:.4f} | F1={f1:.4f}")

pred_all_correct = np.all(y_pred == 1.0, axis=1).astype(int)

print("\n" + "=" * 65)
print(f"[종합 정자세 판정 리포트 ({NUM_CONDITIONS}개 조건 모두 True일 때 정자세)]")
print("=" * 65)
print(classification_report(true_all_correct, pred_all_correct, target_names=["오자세(0)", "정자세(1)"], digits=4))

cm = confusion_matrix(true_all_correct, pred_all_correct)
print("[종합 혼동 행렬 (Confusion Matrix)]")
print(f" - TN (오자세 -> 오자세): {cm[0][0]}개 | FP (오자세 -> 정자세 오탐): {cm[0][1]}개")
print(f" - FN (정자세 -> 오자세 놓침): {cm[1][0]}개 | TP (정자세 -> 정자세 탐지): {cm[1][1]}개")