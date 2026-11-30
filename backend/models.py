from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from datetime import datetime
from core.database import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    nickname = Column(String(50), nullable=False)
    created_at = Column(DateTime, default=datetime.now)

    sessions = relationship("WorkoutSession", back_populates="user")


class WorkoutSession(Base):
    __tablename__ = "workout_sessions"

    id = Column(Integer, primary_key=True, index=True)                 # 운동 기록(세션) 구분용 고유 번호
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)  # 회원 구분용 외래키 (users.id 참조)
    exercise_type = Column(String(50), nullable=False)                 # 예: "push_up"
    total_reps = Column(Integer, default=0)                            # 총 수행 횟수
    success_reps = Column(Integer, default=0)                          # 정자세 성공 횟수
    avg_accuracy = Column(Float, default=0.0)                          # 세트 평균 LSTM 정확도(%)
    created_at = Column(DateTime, default=datetime.now)                # 운동 일시

    user = relationship("User", back_populates="sessions")
    reps = relationship("WorkoutRep", back_populates="session", cascade="all, delete-orphan")


class WorkoutRep(Base):
    __tablename__ = "workout_reps"

    id = Column(Integer, primary_key=True, index=True)                               # 푸쉬업에서 각 단일 횟수의 고유 번호 
    session_id = Column(Integer, ForeignKey("workout_sessions.id"), nullable=False)
    rep_number = Column(Integer, nullable=False)                                     # 몇 번째 반복인지 (1, 2, 3...)
    status = Column(String(20), nullable=False)                                      # "count_success" 또는 "error"
    accuracy_score = Column(Float, default=0.0)                                      # LSTM 정자세 일치율 (0.0 ~ 100.0)
    errors = Column(JSON, nullable=True)                                             # Rule-based 결함 진단 리스트

    session = relationship("WorkoutSession", back_populates="reps")