"""
저장된 조건부 LSTM 모델(conditioned_lstm.keras)의 테스트셋 기준
혼동 행렬(Confusion Matrix)과 재현율(Recall)·정밀도(Precision)를 검증하는 코드
"""

import os
import pandas as pd
import numpy as np
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

try:
    from .preprocessing import normalize_skeleton
except ImportError:
    from preprocessing import normalize_skeleton

BASE_DIR = os.path.dirname(__file__)
CSV_PATH = os.path.join(BASE_DIR, "exercise_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "conditioned_lstm.keras")
ENCODER_PATH = os.path.join(BASE_DIR, "exercise_encoder.pkl")


def evaluate():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        raise FileNotFoundError("모델 또는 인코더 파일이 존재하지 않습니다.")

    try:
        df = pd.read_csv(CSV_PATH)
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(CSV_PATH, encoding="cp949")
        except UnicodeDecodeError:
            df = pd.read_csv(CSV_PATH, encoding="latin1")

    df["seq_id"] = df["file_name"] + "_" + df["view_name"]
    coord_cols = df.iloc[:, 7:].select_dtypes(include=["number"]).columns

    sequences, exercise_names, binary_labels, strata = [], [], [], []
    for _, group in df.groupby("seq_id"):
        sequences.append(group[coord_cols].values.tolist())
        exercise_name = group["exercise"].iloc[0]
        label_name = group["label"].iloc[0]
        exercise_names.append(exercise_name)
        binary_labels.append(float(label_name))
        strata.append(f"{exercise_name}_{label_name}")

    X_seq = pad_sequences(sequences, maxlen=60, padding="post", truncating="post", dtype="float32")

    exercise_encoder = joblib.load(ENCODER_PATH)
    exercise_encoded = exercise_encoder.transform(exercise_names)
    X_ex = to_categorical(exercise_encoded, num_classes=len(exercise_encoder.classes_)).astype(np.float32)
    y = np.asarray(binary_labels, dtype=np.float32)

    _, X_seq_test, _, X_ex_test, _, y_test = train_test_split(
        X_seq, X_ex, y, test_size=0.2, random_state=42, stratify=np.asarray(strata)
    )
    X_seq_test = normalize_skeleton(X_seq_test)

    best_model = load_model(MODEL_PATH)
    y_pred_prob = best_model.predict([X_seq_test, X_ex_test], verbose=0).ravel()

    threshold = 0.5
    y_pred = (y_pred_prob >= threshold).astype(int)
    y_true = y_test.astype(int)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=["Incorrect (0)", "Correct (1)"], digits=4, zero_division=0
    )

    print(f"\n[Confusion Matrix (Threshold={threshold})]")
    print(f"TN: {cm[0][0]} | FP: {cm[0][1]}")
    print(f"FN: {cm[1][0]} | TP: {cm[1][1]}\n")
    print("[Classification Report]")
    print(report)


if __name__ == "__main__":
    evaluate()