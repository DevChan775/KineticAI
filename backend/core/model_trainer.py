import os
import json
import pandas as pd
import numpy as np
from keras.models import Model
from keras.layers import Input, LSTM, Dense, Dropout, Masking
from keras.preprocessing.sequence import pad_sequences
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.metrics import AUC
from sklearn.model_selection import StratifiedGroupKFold

try:
    from .preprocessing import normalize_skeleton
except ImportError:
    from preprocessing import normalize_skeleton


EXERCISE_NAME = "dips" 
USE_HORIZONTAL_FLIP = (EXERCISE_NAME != "side_lunge")

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "lstm_dataset_current")
CSV_PATH = os.path.join(DATA_DIR, f"{EXERCISE_NAME}_dataset.csv")
COND_META_PATH = os.path.join(DATA_DIR, f"{EXERCISE_NAME}_conditions.json")
MODEL_PATH = os.path.join(BASE_DIR, f"{EXERCISE_NAME}_lstm.keras")


with open(COND_META_PATH, "r", encoding="utf-8") as f:
    COND_NAMES = json.load(f)

NUM_CONDITIONS = len(COND_NAMES)
COND_COLS = [f"cond_{i}" for i in range(NUM_CONDITIONS)]

LEFT_RIGHT_PAIRS = [
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (18, 19), (22, 23),
]

def horizontal_flip_sequence(seq_48: np.ndarray) -> np.ndarray:
    """(frames, 48) 스켈레톤 시퀀스의 좌우 반전 및 좌·우 관절 인덱스 스왑"""
    flipped = seq_48.copy()
    coords = flipped.reshape(flipped.shape[0], 24, 2)
    valid_mask = np.any(coords != 0.0, axis=-1)

    coords[valid_mask, 0] = 1.0 - coords[valid_mask, 0]
    for left_idx, right_idx in LEFT_RIGHT_PAIRS:
        coords[:, [left_idx, right_idx], :] = coords[:, [right_idx, left_idx], :]

    return flipped.reshape(flipped.shape[0], 48).astype(np.float32)


print(f"[{EXERCISE_NAME}] CSV 데이터를 읽어와 다중 라벨 학습 준비를 시작합니다... (조건 {NUM_CONDITIONS}개)")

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

    # strata: 조건 조합 문자열(예: "1011")로 변경하여 kfold 분할 시 조합 쏠림 방지 조건으로 사용
    strata.append("".join(str(int(v)) for v in cond_vals))
    groups.append(file_name)

MAX_FRAMES = 45
NUM_FEATURES = 105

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

X_seq_train, X_seq_test = X_seq[train_idx], X_seq[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

if USE_HORIZONTAL_FLIP:
    rng = np.random.default_rng(42)
    aug_seqs = [horizontal_flip_sequence(seq) for seq in X_seq_train]
    X_seq_train = np.concatenate([X_seq_train, np.asarray(aug_seqs, dtype=np.float32)], axis=0)
    y_train = np.concatenate([y_train, y_train], axis=0)

    shuffle_perm = rng.permutation(len(y_train))
    X_seq_train = X_seq_train[shuffle_perm]
    y_train = y_train[shuffle_perm]


X_seq_train = normalize_skeleton(X_seq_train)
X_seq_test = normalize_skeleton(X_seq_test)

print("X_seq_train min/max:", np.min(X_seq_train), np.max(X_seq_train))
print(f"✅ 학습 데이터 준비 완료! (Train: {len(X_seq_train)}개, Test: {len(X_seq_test)}개, 좌우반전: {USE_HORIZONTAL_FLIP})")

sequence_input = Input(shape=(MAX_FRAMES, NUM_FEATURES), name="sequence_input")
x = Masking(mask_value=0.0, name="sequence_masking")(sequence_input)
x = LSTM(64, return_sequences=True)(x)
x = Dropout(0.3)(x)
sequence_features = LSTM(32)(x)

x = Dense(16, activation="relu")(sequence_features)
x = Dropout(0.2)(x)
output = Dense(NUM_CONDITIONS, activation="sigmoid", name="conditions_output")(x)

model = Model(inputs=sequence_input, outputs=output)

optimizer = Adam(learning_rate=0.001, clipnorm=1.0)
model.compile(
    optimizer=optimizer,
    loss="binary_crossentropy",
    metrics=["binary_accuracy", AUC(curve="PR", multi_label=True, name="pr_auc")]
)

early_stopping = EarlyStopping(
    monitor="val_pr_auc",
    mode="max",
    patience=10,
    restore_best_weights=True,
    verbose=1
)
model_checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_pr_auc",
    mode="max",
    save_best_only=True,
    verbose=1
)

print(f"🧠 [{EXERCISE_NAME}] 다중 라벨 모델 훈련을 시작합니다...")
print("Train 조건별 True 비율:", np.round(np.mean(y_train, axis=0), 4))
print("Test 조건별 True 비율:", np.round(np.mean(y_test, axis=0), 4))

history = model.fit(
    X_seq_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_seq_test, y_test),
    callbacks=[early_stopping, model_checkpoint]
)

print(f"🎉 학습 완료! 모델이 저장되었습니다 -> {MODEL_PATH}")