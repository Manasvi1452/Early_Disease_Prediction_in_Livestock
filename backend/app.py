from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import numpy as np
import joblib
import random
import os

from database import SessionLocal, UserDB, CowDB

app = FastAPI()

# --------------------------
# CORS
# --------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------
# STATIC FILES (IMAGES)
# --------------------------

app.mount(
    "/thermal_dataset_raw",
    StaticFiles(directory="thermal_dataset_raw"),
    name="images"
)

# --------------------------
# MODEL LOAD
# --------------------------

model = joblib.load("fusion_model.pkl")
classes = ["Healthy", "Mild", "Severe"]

# --------------------------
# REQUEST MODELS
# --------------------------

class User(BaseModel):
    username: str
    password: str

class RegisterInput(BaseModel):
    username: str
    password: str
    cows: list

class ChatInput(BaseModel):
    message: str

# --------------------------
# REGISTER
# --------------------------

@app.post("/register")
def register(data: RegisterInput):

    db = SessionLocal()

    existing = db.query(UserDB).filter(UserDB.username == data.username).first()
    if existing:
        db.close()
        return {"message": "User already exists"}

    # create user
    db.add(UserDB(username=data.username, password=data.password))

    # add cows
    for cow in data.cows:
        db.add(CowDB(
            owner=data.username,
            cow_id=cow["cow_id"],
            age=int(cow["age"]),
            reg_number=cow["reg_number"]
        ))

    db.commit()
    db.close()

    return {"message": "Registered successfully"}

# --------------------------
# LOGIN
# --------------------------

@app.post("/login")
def login(user: User):

    db = SessionLocal()

    existing = db.query(UserDB).filter(
        UserDB.username == user.username,
        UserDB.password == user.password
    ).first()

    db.close()

    if existing:
        return {"message": "Login successful"}

    return {"message": "Invalid credentials"}

# --------------------------
# GLOBAL HISTORY (PER USER)
# --------------------------

cow_history = {}

def get_user_history(user):
    if user not in cow_history:
        cow_history[user] = {}
    return cow_history[user]

# --------------------------
# GENERATE COW DATA
# --------------------------

def generate_cow(cow, history):

    cow_id = cow.cow_id

    # model prediction
    features = np.random.normal(0, 1, (1, model.n_features_in_)) + random.choice([-1, 0, 1])
    probs = model.predict_proba(features)[0]
    pred = np.argmax(probs)
    status = classes[pred]

    # image mapping
    folder = "healthy" if status == "Healthy" else "SCM"
    folder_path = os.path.join("thermal_dataset_raw", folder)

    images = [img for img in os.listdir(folder_path) if img.endswith(".jpg")]
    img_file = random.choice(images) if images else ""
    img_path = f"thermal_dataset_raw/{folder}/{img_file}" if img_file else ""

    # temperature simulation
    temp = round(random.uniform(37, 39), 2)

    if cow_id not in history:
        history[cow_id] = []

    history[cow_id].append(temp)
    history[cow_id] = history[cow_id][-10:]

    return {
        "cow_id": cow_id,
        "age": cow.age,
        "reg_number": cow.reg_number,
        "status": status,
        "confidence": round(random.uniform(70, 95), 2),
        "temperature": temp,
        "activity": random.choice(["Normal", "Low", "High"]),
        "image": img_path,
        "history": history[cow_id]
    }

# --------------------------
# LIVE STATUS
# --------------------------

@app.get("/live-status")
def live_status(user: str):

    db = SessionLocal()

    cows = db.query(CowDB).filter(CowDB.owner == user).all()

    history = get_user_history(user)

    result = [generate_cow(cow, history) for cow in cows]

    db.close()

    return {"cows": result}

# --------------------------
# CHATBOT (SMART LOCAL)
# --------------------------

@app.post("/chat")
def chat(data: ChatInput):

    msg = data.message.lower()

    knowledge = {
        "fever": "High temperature (>39°C) may indicate infection. Isolate the animal and consult a veterinarian.",
        "mastitis": "Mastitis is an udder infection. Look for swelling and abnormal milk.",
        "not eating": "Loss of appetite may indicate illness. Ensure hydration and monitor closely.",
        "low activity": "Low activity can signal weakness or disease.",
        "temperature": "Normal cattle temperature is between 38°C and 39°C.",
        "healthy": "Healthy cattle maintain normal feeding, activity, and temperature levels."
    }

    for key in knowledge:
        if key in msg:
            return {"reply": knowledge[key]}

    return {
        "reply": "Ensure proper feeding, monitor temperature, and observe behavior. Consult a veterinarian if abnormalities persist."
    }

# --------------------------
# ROOT
# --------------------------

@app.get("/")
def home():
    return {"message": "API running"}