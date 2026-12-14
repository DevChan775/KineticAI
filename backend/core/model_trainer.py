import os
import pandas as pd
import numpy as np
from keras.models import Model
from keras.layers import Input, LSTM, Dense, Dropout, Masking, Concatenate
from keras.preprocessing.sequence import pad_sequences
from keras.utils import to_categorical
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
import joblib

try:
    from .preprocessing import normalize_skeleton
except ImportError:
    from preprocessing import normalize_skeleton

# 파일 경로 설정
BASE_DIR = os.path.dirname(__file__)
CSV_PATH = os.path.join(BASE_DIR, "exercise_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "conditioned_lstm.keras")

print("🚀 CSV 데이터를 읽어와 조건부 이진 분류 학습 준비를 시작합니다...")

# 1. 데이터 불러오기 및 그룹화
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

    exercise_name = group['exercise'].iloc[0]
    label_name = group['label'].iloc[0]
    exercise_names.append(exercise_name)
    binary_labels.append(float(label_name))
    strata.append(exercise_name + "_" + str(label_name))


MAX_FRAMES = 45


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

NEG_TO_POS_RATIO = 3
rng = np.random.default_rng(42)

train_exercises = exercise_names_arr[train_idx]
train_views = view_names_arr[train_idx]
train_y = y[train_idx]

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

X_seq_train, X_seq_test = X_seq[train_idx], X_seq[test_idx]
X_ex_train, X_ex_test = X_ex[train_idx], X_ex[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

X_seq_train = normalize_skeleton(X_seq_train)
X_seq_test = normalize_skeleton(X_seq_test)

num_exercises = len(exercise_encoder.classes_)

print(
    f"✅ 학습 데이터 준비 완료! (총 {len(X_seq)}개 영상, "
    f"{num_exercises}개 운동 종목, 이진 라벨)"
)


sequence_input = Input(shape=(MAX_FRAMES, 48), name='sequence_input')
x = Masking(mask_value=0.0)(sequence_input)
x = LSTM(64, return_sequences=True)(x)
x = Dropout(0.3)(x)
sequence_features = LSTM(32)(x)


exercise_input = Input(shape=(num_exercises,), name='exercise_input')


fused = Concatenate()([sequence_features, exercise_input])
fused = Dense(16, activation='relu')(fused)
fused = Dropout(0.2)(fused)
output = Dense(1, activation='sigmoid')(fused)

model = Model(inputs=[sequence_input, exercise_input], outputs=output)

optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])

early_stopping = EarlyStopping(monitor='val_loss', patience=5, verbose=1)
model_checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_loss', save_best_only=True, verbose=1)

classes = np.unique(y_train)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weight_dict = dict(zip(classes, weights))


print("🧠 인공지능 훈련을 시작합니다...")
print("Train 라벨 분포:", np.unique(y_train, return_counts=True))
print("Test 라벨 분포:", np.unique(y_test, return_counts=True))
history = model.fit(
    [X_seq_train, X_ex_train],
    y_train,
    epochs=30,
    batch_size=32,
    validation_data=([X_seq_test, X_ex_test], y_test),
    class_weight=class_weight_dict,
    callbacks=[early_stopping, model_checkpoint]
)

joblib.dump(exercise_encoder, os.path.join(BASE_DIR, "exercise_encoder.pkl"))

print("🎉 학습 완료! 조건부 LSTM 모델과 운동 종목 인코더가 저장되었습니다.")