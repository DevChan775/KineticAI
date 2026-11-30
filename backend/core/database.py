from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# 형식: mysql+pymysql://아이디:비밀번호@호스트:포트/데이터베이스이름
DATABASE_URL = "mysql+pymysql://root:4856@127.0.0.1:3306/kinetic_ai"

engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():   
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()