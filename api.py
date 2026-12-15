import torch
from fastapi import FastAPI
from pydantic import BaseModel, field_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification
app = FastAPI(title="DistilBERT Text Classification API")
model_path = "task4_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
class TextInput(BaseModel):
    text: str
    @field_validator("text")
    @classmethod
    def check_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Text cannot be empty")
        return value
@app.get("/")
def home():
    return {"message": "DistilBERT prediction API is running"}

@app.post("/predict")
def predict(data: TextInput):
    inputs = tokenizer(
        data.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    probabilities = torch.softmax(outputs.logits, dim=1)
    confidence, predicted_class = torch.max(probabilities, dim=1)
    label = model.config.id2label[predicted_class.item()]
    return {
        "text": data.text,
        "label": label,
        "confidence": round(confidence.item(), 4)
    }   