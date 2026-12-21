import os
import pandas as pd
import numpy as np
from keras.models import Model
from keras.layers import Input, LSTM, Dense, Dropout, Masking, Concatenate, RepeatVector
from keras.preprocessing.sequence import pad_sequences
from keras.utils import to_categorical
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.metrics import AUC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold
import joblib

try:
    from .preprocessing import normalize_skeleton
except ImportError:
    from preprocessing import normalize_skeleton


BASE_DIR = os.path.dirname(__file__)
CSV_PATH = os.path.join(BASE_DIR, "exercise_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "conditioned_lstm.keras")

# 데이터 증강 (좌우반전) 시 맞바꿀 좌·우 관절 인덱스 쌍
LEFT_RIGHT_PAIRS = [
    (1, 2),    # 좌/우 눈
    (3, 4),    # 좌/우 귀
    (5, 6),    # 좌/우 어깨
    (7, 8),    # 좌/우 팔꿈치
    (9, 10),   # 좌/우 손목
    (11, 12),  # 좌/우 골반
    (13, 14),  # 좌/우 무릎
    (15, 16),  # 좌/우 발목
    (18, 19),  # 좌/우 손바닥   
    (22, 23),  # 좌/우 발
]

def horizontal_flip_sequence(seq_48: np.ndarray) -> np.ndarray:
    """
    (frames, 48) 스켈레톤 시퀀스의 좌우 반전 및 좌·우 관절 인덱스 스왑
    - 정자세는 좌우 대칭이므로 라벨 변형 없이 유효한 대칭 시점 샘플을 2배로 확보하기 위함
    - 패딩 프레임(0.0)은 건드리지 않고 유효 프레임만 반전 후 normalize_skeleton에 전달함
    """
    flipped = seq_48.copy()
    coords = flipped.reshape(flipped.shape[0], 24, 2)
    valid_mask = np.any(coords != 0.0, axis=-1)

    # 유효 프레임의 x 좌표만 반전
    coords[valid_mask, 0] = 1.0 - coords[valid_mask, 0]

    for left_idx, right_idx in LEFT_RIGHT_PAIRS:
        coords[:, [left_idx, right_idx], :] = coords[:, [right_idx, left_idx], :]

    return flipped.reshape(flipped.shape[0], 48).astype(np.float32)

print("CSV 데이터를 읽어와 조건부 이진 분류 학습 준비를 시작합니다...")


try:
    df = pd.read_csv(CSV_PATH)
except UnicodeDecodeError:
    try:
        df = pd.read_csv(CSV_PATH, encoding='cp949')
    except UnicodeDecodeError:
        df = pd.read_csv(CSV_PATH, encoding='latin1')

df['seq_id'] = df['file_name'] + "_" + df['view_name']

coord_cols = df.iloc[:, 7:].select_dtypes(include=['number']).columns

sequences = []
exercise_names = []
binary_labels = []
view_names = []
strata = [] 
groups = []

for seq_id, group in df.groupby('seq_id'):
    coords = group[coord_cols].values
    sequences.append(coords.tolist())

    file_name = group['file_name'].iloc[0]
    exercise_name = group['exercise'].iloc[0]
    view_name = group['view_name'].iloc[0]
    label_name = group['label'].iloc[0]

    exercise_names.append(exercise_name)
    view_names.append(view_name)
    binary_labels.append(float(label_name))
    strata.append(exercise_name + "_" + str(label_name))
    groups.append(file_name)  

MAX_FRAMES = 45
NUM_FEATURES = 105

X_seq = pad_sequences(
    sequences,
    maxlen=MAX_FRAMES,
    padding='post',
    truncating='post',
    dtype='float32'
)

exercise_encoder = LabelEncoder()
exercise_encoded = exercise_encoder.fit_transform(exercise_names)
X_ex = to_categorical(exercise_encoded, num_classes=len(exercise_encoder.classes_)).astype(np.float32)
y = np.asarray(binary_labels, dtype=np.float32)
strata = np.asarray(strata)
groups = np.asarray(groups)
exercise_names_arr = np.asarray(exercise_names)
view_names_arr = np.asarray(view_names)

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(sgkf.split(X_seq, strata, groups=groups))

NEG_TO_POS_RATIO = 6
rng = np.random.default_rng(42)

train_exercises = exercise_names_arr[train_idx]
train_views = view_names_arr[train_idx]
train_y = y[train_idx]

# 각 운동 종목과 카메라 뷰 조합별로 정자세/오자세 비율을 맞춰 언더샘플링
sampled_local_indices = []
unique_buckets = sorted(set(zip(train_exercises, train_views)))
    
for ex_name, v_name in unique_buckets:
    bucket_mask = (train_exercises == ex_name) & (train_views == v_name)
    pos_indices = np.where(bucket_mask & (train_y == 1.0))[0]
    neg_indices = np.where(bucket_mask & (train_y == 0.0))[0]

    n_pos = len(pos_indices)
    target_neg = min(len(neg_indices), n_pos * NEG_TO_POS_RATIO)

    if target_neg > 0:
        selected_neg = rng.choice(neg_indices, size=target_neg, replace=False)
    else:
        selected_neg = np.array([], dtype=int)

    sampled_local_indices.extend(pos_indices.tolist())
    sampled_local_indices.extend(selected_neg.tolist())
    print(f" - {ex_name} | {v_name}: 정자세 {n_pos}개, 오자세 {len(neg_indices)}개 -> {len(selected_neg)}개 추출")

sampled_local_indices = np.asarray(sampled_local_indices, dtype=int)
rng.shuffle(sampled_local_indices)

final_train_idx = train_idx[sampled_local_indices]

X_seq_train, X_seq_test = X_seq[final_train_idx], X_seq[test_idx]
X_ex_train, X_ex_test = X_ex[final_train_idx], X_ex[test_idx]    
y_train, y_test = y[final_train_idx], y[test_idx]

# Train 세트의 정자세(1.0) 샘플에만 좌우 반전 증강 적용 (Test는 원본 유지)
pos_train_mask = y_train == 1.0
pos_seqs = X_seq_train[pos_train_mask]
pos_exs = X_ex_train[pos_train_mask]
pos_ys = y_train[pos_train_mask]

aug_seqs = [horizontal_flip_sequence(seq) for seq in pos_seqs]
if aug_seqs:
    X_seq_train = np.concatenate([X_seq_train, np.asarray(aug_seqs, dtype=np.float32)], axis=0)
    X_ex_train = np.concatenate([X_ex_train, pos_exs], axis=0)
    y_train = np.concatenate([y_train, pos_ys], axis=0)

    # 증강 샘플이 뒤쪽에 몰리지 않도록 학습 데이터 순서 섞기
    shuffle_perm = rng.permutation(len(y_train))
    X_seq_train = X_seq_train[shuffle_perm]
    X_ex_train = X_ex_train[shuffle_perm]
    y_train = y_train[shuffle_perm]

X_seq_train = normalize_skeleton(X_seq_train)
print("X_seq_train min/max:", np.min(X_seq_train), np.max(X_seq_train))
X_seq_test = normalize_skeleton(X_seq_test)

num_exercises = len(exercise_encoder.classes_)

print(
    f"✅ 학습 데이터 준비 완료! (총 {len(X_seq)}개 영상, "
    f"{num_exercises}개 운동 종목, 이진 라벨)"
)

sequence_input = Input(shape=(MAX_FRAMES, NUM_FEATURES), name='sequence_input')
exercise_input = Input(shape=(num_exercises,), name='exercise_input')

# 매 프레임에 종목 조건을 주입하기 위해 시퀀스 길이만큼 복제 (Early Fusion)
masked_sequence = Masking(mask_value=0.0, name='sequence_masking')(sequence_input)
repeated_exercise = RepeatVector(MAX_FRAMES, name='repeat_exercise')(exercise_input)
fused_sequence = Concatenate(axis=-1, name='early_fusion_concat')([masked_sequence, repeated_exercise])

x = LSTM(64, return_sequences=True)(fused_sequence)
x = Dropout(0.3)(x)
sequence_features = LSTM(32)(x)

fused = Dense(16, activation='relu')(sequence_features)
fused = Dropout(0.2)(fused)
output = Dense(1, activation='sigmoid')(fused)

model = Model(inputs=[sequence_input, exercise_input], outputs=output)

optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy', AUC(curve='PR', name='pr_auc')])

early_stopping = EarlyStopping(
    monitor='val_pr_auc',
    mode='max',
    patience=5,
    restore_best_weights=True,
    verbose=1
)
model_checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor='val_pr_auc',
    mode='max',
    save_best_only=True,
    verbose=1
)


print("🧠 인공지능 훈련을 시작합니다...")
print("Train 라벨 분포:", np.unique(y_train, return_counts=True))
print("Test 라벨 분포:", np.unique(y_test, return_counts=True))

pos_weight = 2.0  # 먼저 1.5~2.0부터 시작해 보고 조정
class_weight = {0: 1.0, 1: pos_weight}

history = model.fit(
    [X_seq_train, X_ex_train],
    y_train,
    epochs=30,
    batch_size=32,
    class_weight=class_weight,
    validation_data=([X_seq_test, X_ex_test], y_test),
    callbacks=[early_stopping, model_checkpoint]
)

joblib.dump(exercise_encoder, os.path.join(BASE_DIR, "exercise_encoder.pkl"))

print("🎉 학습 완료! 조건부 LSTM 모델과 운동 종목 인코더가 저장되었습니다.")