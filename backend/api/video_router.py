from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import cv2
import numpy as np
import base64
import json
import os
import time
import joblib
import tensorflow as tf
import mediapipe as mp
from jose import JWTError, jwt
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import models
from api.auth_router import ALGORITHM, SECRET_KEY
from core.database import SessionLocal
from core.pose_rules import PushUpAnalyzer

router = APIRouter()

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
CORE_DIR = os.path.join(BASE_DIR, "core")

model_asset_path = os.path.join(CORE_DIR, "pose_landmarker_full.task")

if not os.path.exists(model_asset_path):
    print(f"⚠️ 에러: {model_asset_path} 파일이 존재하지 않습니다. 모델 파일을 먼저 다운로드하세요.")

base_options = python.BaseOptions(model_asset_path=model_asset_path)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    min_pose_detection_confidence=0.3,
    min_pose_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)
detector = vision.PoseLandmarker.create_from_options(options)

model = None
scaler = None
encoder = None

try:
    model = tf.keras.models.load_model(os.path.join(CORE_DIR, "kinetic_lstm_model.keras"))
    scaler = joblib.load(os.path.join(CORE_DIR, "scaler.pkl"))
    encoder = joblib.load(os.path.join(CORE_DIR, "encoder.pkl"))
    print("✅ AI 모델, 스케일러, 인코더 로드 성공!")
except Exception as e:
    print(f"⚠️ 모델/스케일러/인코더 로드 실패: {e}")

SEQ_LENGTH = 60

def normalize_exercise_name(exercise: str) -> str:
    normalized = str(exercise or "").strip().lower().replace("-", "_").replace(" ", "_")
    if normalized == "pushup":
        return "push_up"
    return normalized


def get_accuracy_score(prediction, exercise_name: str) -> float:
    """encoder.classes_에서 exercise_correct 확률을 찾아 0~100 점수로 변환한다."""
    # TODO: 조건부 이진 분류(Sigmoid) + 종목 원-핫 인코딩(Late Fusion) 기반으로 수정할 예정
    #       따라서 아래 코드는 운동 종목을 선택한다는 것을 바탕으로 코드가 수정되어야함
    if encoder is None:
        return 0.0

    classes = getattr(encoder, "classes_", None)
    if classes is None:
        return 0.0

    probabilities = np.asarray(prediction).reshape(-1)
    target_label = f"{normalize_exercise_name(exercise_name)}_correct"

    for class_idx, class_name in enumerate(classes):
        normalized_class = str(class_name).strip().lower().replace(" ", "_").replace("-", "_")
        if normalized_class == target_label:
            if class_idx >= len(probabilities):
                break
            score = float(probabilities[class_idx]) * 100.0
            return round(max(0.0, min(100.0, score)), 2)

    return 0.0


def get_user_id_from_websocket(websocket: WebSocket, db) -> int | None:
    """
    웹소켓 연결에서 JWT 토큰을 추출하고, 디코딩하여 사용자 ID를 반환한다
    """
    token = websocket.query_params.get("token") or websocket.query_params.get("access_token")
    if not token:
        authorization = websocket.headers.get("authorization", "")
        if authorization.lower().startswith("bearer "):
            token = authorization.split(None, 1)[1].strip()

    if not token:
        return None

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = int(payload.get("sub"))
    except (JWTError, TypeError, ValueError):
        return None

    user = db.query(models.User).filter(models.User.id == user_id).first()
    return user.id if user is not None else None


def save_workout_session(db, user_id: int, exercise_type: str, completed_reps: list[dict]) -> None:
    """
    완료된 운동 세션을 DB에 저장한다
    """
    if not completed_reps:
        return

    try:
        # TODO: count_success 아니라도 count 값 올리기
        success_reps = sum(1 for rep in completed_reps if rep["status"] == "count_success")
        avg_accuracy = round(
            sum(float(rep["accuracy_score"]) for rep in completed_reps) / len(completed_reps),
            2,
        )

        session = models.WorkoutSession(
            user_id=user_id,
            exercise_type=exercise_type,
            total_reps=len(completed_reps),
            success_reps=success_reps,
            avg_accuracy=avg_accuracy,
        )
        db.add(session)
        db.flush()

        for rep in completed_reps:
            db.add(models.WorkoutRep(
                session_id=session.id,
                rep_number=rep["rep_number"],
                status=rep["status"],
                accuracy_score=rep["accuracy_score"],
                errors=rep.get("errors"),
            ))

        db.commit()
        print(f"✅ 운동 세션 저장 완료: reps={len(completed_reps)}, success={success_reps}, avg={avg_accuracy:.2f}")
    except Exception as exc:
        db.rollback()
        print(f"⚠️ 운동 세션 저장 실패, 롤백 완료: {exc}")


@router.websocket("/ws/video")
async def websocket_video_endpoint(websocket: WebSocket):
    await websocket.accept()
    db = SessionLocal()
    user_id = get_user_id_from_websocket(websocket, db)
    if user_id is None:
        await websocket.close(code=1008, reason="Invalid or missing authentication token")
        db.close()
        return

    push_up_analyzer = PushUpAnalyzer()
    completed_reps: list[dict] = []
    completed_rep_numbers: set[int] = set()
    session_exercise_type = "push_up"
    print("✅ 핸드폰 앱과 실시간 연결 성공!")

    try:
        while True:
            payload = await websocket.receive_text()
            if not payload:
                continue

            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                print("⚠️ 잘못된 JSON 페이로드")
                continue

            rep_number = data.get("rep_number")
            exercise = str(data.get("exercise", "")).strip().lower()
            frames = data.get("frames")

            if not isinstance(rep_number, int) or rep_number < 1:
                print("⚠️ 유효하지 않은 rep_number")
                continue
            if not isinstance(frames, list) or len(frames) != SEQ_LENGTH:
                print(f"⚠️ rep={rep_number}: 프레임 수가 60개가 아닙니다")
                continue

            frame_keypoints = [None] * SEQ_LENGTH
            landmark_sequence = [None] * SEQ_LENGTH
            valid_frame_count = 0
            rep_start_ms = int(time.time() * 1000)

            for frame_index, frame_base64 in enumerate(frames):
                if not isinstance(frame_base64, str):
                    continue

                try:
                    img_data = base64.b64decode(frame_base64, validate=True)
                    np_arr = np.frombuffer(img_data, np.uint8)
                    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                    if frame is None:
                        continue

                    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
                    timestamp_ms = rep_start_ms + (frame_index * 1000 // 30)
                    detection_result = detector.detect_for_video(mp_image, timestamp_ms)
                except Exception as exc:
                    print(f"⚠️ rep={rep_number} frame={frame_index}: 디코딩/포즈 추출 실패: {exc}")
                    continue

                if not detection_result.pose_landmarks:
                    continue

                landmarks = detection_result.pose_landmarks[0]

                def get_pt(idx):
                    return [landmarks[idx].x, landmarks[idx].y]

                center_shoulder = [
                    (landmarks[11].x + landmarks[12].x) / 2,
                    (landmarks[11].y + landmarks[12].y) / 2,
                ]
                center_hip = [
                    (landmarks[23].x + landmarks[24].x) / 2,
                    (landmarks[23].y + landmarks[24].y) / 2,
                ]

                neck = center_shoulder
                back = [
                    center_shoulder[0] + (center_hip[0] - center_shoulder[0]) * (1 / 3),
                    center_shoulder[1] + (center_hip[1] - center_shoulder[1]) * (1 / 3),
                ]
                waist = [
                    center_shoulder[0] + (center_hip[0] - center_shoulder[0]) * (2 / 3),
                    center_shoulder[1] + (center_hip[1] - center_shoulder[1]) * (2 / 3),
                ]

                l_palm = [(landmarks[15].x + landmarks[19].x) / 2, (landmarks[15].y + landmarks[19].y) / 2]
                r_palm = [(landmarks[16].x + landmarks[20].x) / 2, (landmarks[16].y + landmarks[20].y) / 2]
                l_foot = [(landmarks[27].x + landmarks[31].x) / 2, (landmarks[27].y + landmarks[31].y) / 2]
                r_foot = [(landmarks[28].x + landmarks[32].x) / 2, (landmarks[28].y + landmarks[32].y) / 2]

                keypoints = []
                keypoints.extend(get_pt(0))   # Nose (x, y)
                keypoints.extend(get_pt(2))   # Left Eye
                keypoints.extend(get_pt(5))   # Right Eye
                keypoints.extend(get_pt(7))   # Left Ear
                keypoints.extend(get_pt(8))   # Right Ear
                keypoints.extend(get_pt(11))  # Left Shoulder
                keypoints.extend(get_pt(12))  # Right Shoulder
                keypoints.extend(get_pt(13))  # Left Elbow
                keypoints.extend(get_pt(14))  # Right Elbow
                keypoints.extend(get_pt(15))  # Left Wrist
                keypoints.extend(get_pt(16))  # Right Wrist
                keypoints.extend(get_pt(23))  # Left Hip
                keypoints.extend(get_pt(24))  # Right Hip
                keypoints.extend(get_pt(25))  # Left Knee
                keypoints.extend(get_pt(26))  # Right Knee
                keypoints.extend(get_pt(27))  # Left Ankle
                keypoints.extend(get_pt(28))  # Right Ankle

                keypoints.extend(neck)
                keypoints.extend(l_palm)
                keypoints.extend(r_palm)
                keypoints.extend(back)
                keypoints.extend(waist)
                keypoints.extend(l_foot)
                keypoints.extend(r_foot)

                frame_keypoints[frame_index] = keypoints # ai 예측 전용
                landmark_sequence[frame_index] = landmarks # 관절 평가 데이터
                valid_frame_count += 1

            if valid_frame_count == 0:
                print(f"⚠️ rep={rep_number}: 추출 가능한 포즈가 없습니다")
                continue

            if None in frame_keypoints:
                print(f"⚠️ rep={rep_number}: 일부 프레임에서 포즈 추출 실패, 누락된 프레임이 있습니다")

            # 누락 프레임은 직전 유효 프레임으로 채워 입력 shape를 유지한다
            padded_keypoints = []
            last_valid_keypoints = np.zeros(48, dtype=np.float32)
            for keypoints in frame_keypoints:
                if keypoints is not None:
                    last_valid_keypoints = np.asarray(keypoints, dtype=np.float32)
                padded_keypoints.append(last_valid_keypoints.copy())

            if model is None or scaler is None or encoder is None:
                print(f"⚠️ rep={rep_number}: 모델이 로드되지 않아 추론을 건너뜁니다")
                continue

            input_data = np.asarray(padded_keypoints, dtype=np.float32)
            if input_data.shape != (SEQ_LENGTH, 48):
                print(f"⚠️ rep={rep_number}: 키포인트 shape={input_data.shape}")
                continue

            input_scaled = scaler.transform(input_data)
            input_final = np.expand_dims(input_scaled, axis=0)

            # 이 rep의 60프레임에 대해 model.predict()는 단 1회만 호출한다.
            prediction = model.predict(input_final, verbose=0)
            class_idx = int(np.argmax(prediction))
            max_prob = float(np.max(prediction))

            # TODO: max_prob가 낮아도 확률 추출
            if max_prob < 0.50:
                continue

            # TODO: LSTM 모델을 5개의 운동종목으로 분리 후 수정
            predicted_label = str(encoder.inverse_transform([class_idx])[0]).strip()
            normalized_name = predicted_label.lower().replace(" ", "_").replace("-", "_")
            if normalized_name.endswith("_correct") or normalized_name.endswith("_incorrect"):
                normalized_name = normalized_name.rsplit("_", 1)[0]

            is_push_up = (
                normalized_name in {"push_up", "pushup"}
                or normalized_name.startswith("push_up")
                or normalized_name.startswith("pushup")
            )

            if not is_push_up:
                continue

            exercise_name = normalize_exercise_name(exercise)
            if exercise_name not in {"", "push_up", "pushup"}:
                continue

            session_exercise_type = exercise_name or "push_up"
            if session_exercise_type == "pushup":
                session_exercise_type = "push_up"

            if landmark_sequence:
                rule_result = push_up_analyzer.evaluate_sequence(landmark_sequence, rep_number=rep_number)

                if rule_result and rule_result.get("status") in {"error", "count_success"}:
                    accuracy_score = get_accuracy_score(prediction, session_exercise_type)
                    rule_result["accuracy_score"] = accuracy_score

                    if rep_number not in completed_rep_numbers:
                        completed_rep_numbers.add(rep_number)
                        completed_reps.append({
                            "rep_number": rep_number,
                            "status": rule_result["status"],
                            "accuracy_score": accuracy_score,
                            "errors": rule_result.get("errors"),
                        })

                    await websocket.send_text(json.dumps(rule_result))

    except WebSocketDisconnect:
        print("❌ 핸드폰 앱과의 연결 종료")
    except Exception as e:
        print(f"❌ 서버 에러: {e}")
    finally:
        try:
            save_workout_session(db, user_id, session_exercise_type, completed_reps)
        finally:
            db.close()