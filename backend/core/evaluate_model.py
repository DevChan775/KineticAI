import os
import json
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

with open(COND_META_PATH, "r", encoding="utf-8") as f:
    COND_NAMES = json.load(f)

NUM_CONDITIONS = len(COND_NAMES)
COND_COLS = [f"cond_{i}" for i in range(NUM_CONDITIONS)]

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

for seq_id, group in df.groupby("seq_id"):
    coords = group[coord_cols].values
    sequences.append(coords.tolist())

    file_name = group["file_name"].iloc[0]
    cond_vals = group[COND_COLS].iloc[0].values.astype(np.float32)
    multi_labels.append(cond_vals)
    strata.append("".join(str(int(v)) for v in cond_vals))
    groups.append(file_name)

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

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(sgkf.split(X_seq, strata, groups=groups))

overlap_count = len(set(groups[train_idx]) & set(groups[test_idx]))
print(f"그룹 분할 검증 완료 (Train/Test 중복 file_name 수: {overlap_count}개)")

X_seq_test = normalize_skeleton(X_seq[test_idx])
y_test = y[test_idx]

print(f"평가 대상 Test셋 샘플 수: {len(y_test)}개")

y_pred_prob = model.predict(X_seq_test, verbose=0)
y_pred = (y_pred_prob >= 0.5).astype(np.float32)

print("\n" + "=" * 65)
print(f"[{EXERCISE_NAME}] 조건별 Precision / Recall / F1-Score (Threshold=0.5)")
print("=" * 65)
for i, cond_name in enumerate(COND_NAMES):
    p, r, f1, _ = precision_recall_fscore_support(
        y_test[:, i], y_pred[:, i], pos_label=1.0, average="binary", zero_division=0
    )
    pos_count = int(np.sum(y_test[:, i] == 1.0))
    neg_count = int(np.sum(y_test[:, i] == 0.0))
    print(f" - [{i}] {cond_name:<20} (True {pos_count} / False {neg_count}): P={p:.4f} | R={r:.4f} | F1={f1:.4f}")

true_all_correct = np.all(y_test == 1.0, axis=1).astype(int)
pred_all_correct = np.all(y_pred == 1.0, axis=1).astype(int)

print("\n" + "=" * 65)
print(f"[종합 정자세 판정 리포트 ({NUM_CONDITIONS}개 조건 모두 True일 때 정자세)]")
print("=" * 65)
print(classification_report(true_all_correct, pred_all_correct, target_names=["오자세(0)", "정자세(1)"], digits=4))

cm = confusion_matrix(true_all_correct, pred_all_correct)
print("[종합 혼동 행렬 (Confusion Matrix)]")
print(f" - TN (오자세 -> 오자세): {cm[0][0]}개 | FP (오자세 -> 정자세 오탐): {cm[0][1]}개")
print(f" - FN (정자세 -> 오자세 놓침): {cm[1][0]}개 | TP (정자세 -> 정자세 탐지): {cm[1][1]}개")