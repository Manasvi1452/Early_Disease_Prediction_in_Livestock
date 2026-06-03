from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./livestock.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

# --------------------------
# USER
# --------------------------

class UserDB(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String, unique=True)
    password = Column(String)

# --------------------------
# COW
# --------------------------

class CowDB(Base):
    __tablename__ = "cows"
    id = Column(Integer, primary_key=True)
    owner = Column(String)
    cow_id = Column(Integer)
    age = Column(Integer)
    reg_number = Column(String)

Base.metadata.create_all(bind=engine)