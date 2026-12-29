import joblib 
from fastapi import FastAPI 
from pydantic import BaseModel, Field 
app = FastAPI() 
bundle = joblib.load("model.pkl") 
model, names = bundle["model"], bundle["names"] 
class Flower(BaseModel): 
  features: list[float] = Field(min_length=4, max_length=4) 
@app.get("/") 
def home(): 
  return {"message": "Iris API is running"} 
@app.get("/health") 
def health(): 
  return {"status": "healthy", "model_loaded": True} 
@app.post("/predict") 
def predict(flower: Flower): 
 class_id = int(model.predict([flower.features])[0]) 
 probs = model.predict_proba([flower.features])[0].tolist() 
 return {"predicted_class": names[class_id], "class_id": class_id, 
 "probabilities": dict(zip(names, probs))}