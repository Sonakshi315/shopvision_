from pathlib import Path
import json
import io

import numpy as np
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "grocery_model.keras"
LABELS_PATH = PROJECT_DIR / "models" / "class_names.json"
FRONTEND_DIR = PROJECT_DIR / "frontend"

if not MODEL_PATH.exists() or not LABELS_PATH.exists():
    raise FileNotFoundError(
        "Model files are missing. Run python training/train.py first."
    )

model = tf.keras.models.load_model(MODEL_PATH)

with LABELS_PATH.open(encoding="utf-8") as file:
    class_names = json.load(file)

# Example prices in INR. Replace these with your chosen prices.
PRODUCTS = {
    "Almonds 1": {"name": "Almonds", "price": 20.0},
    "Apple 10": {"name": "Apple", "price": 30.0},
    "Garlic bulb 1": {"name": "Garlic", "price": 10.0},
    "Orange 4": {"name": "Orange", "price": 25.0},
    "Tomato 8": {"name": "Tomato", "price": 20.0},
    "Walnut 1": {"name": "Walnut", "price": 30.0},
    "Watermelon 1": {"name": "Watermelon", "price": 40.0},
    "Zucchini 1": {"name": "Zucchini", "price": 35.0},
}

app = FastAPI(title="ShopVision Grocery Recognition API")

FRONTEND_DIR.mkdir(exist_ok=True)
app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="static",
)


class BillLine(BaseModel):
    product: str
    quantity: int = Field(gt=0, le=100)


@app.get("/")
def home():
    page = FRONTEND_DIR / "index.html"
    if not page.exists():
        raise HTTPException(404, "Frontend page not created yet.")
    return FileResponse(page)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in {
        "image/jpeg", "image/png", "image/webp"
    }:
        raise HTTPException(
            400, "Upload a JPG, PNG, or WEBP image."
        )

    try:
        content = await file.read()

        if len(content) > 10 * 1024 * 1024:
            raise HTTPException(413, "Image must be under 10 MB.")

        image = Image.open(io.BytesIO(content)).convert("RGB")
        image = image.resize((224, 224))

        array = np.asarray(image, dtype=np.float32)
        array = np.expand_dims(array, axis=0)

        predictions = model.predict(array, verbose=0)[0]
        index = int(np.argmax(predictions))
        label = class_names[index]
        confidence = float(predictions[index])

        product = PRODUCTS.get(
            label, {"name": label, "price": 0.0}
        )

        return {
            "class_label": label,
            "product": product["name"],
            "confidence": round(confidence * 100, 2),
            "unit_price_inr": product["price"],
            "currency": "INR",
            "billing_ready": label in PRODUCTS,
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            400, f"Could not process image: {exc}"
        ) from exc


@app.post("/bill")
def create_bill(items: list[BillLine]):
    total = 0.0
    lines = []

    for item in items:
        matches = [
            details for details in PRODUCTS.values()
            if details["name"].casefold() == item.product.casefold()
        ]

        if not matches:
            raise HTTPException(
                400, f"Unknown product: {item.product}"
            )

        price = matches[0]["price"]
        subtotal = price * item.quantity
        total += subtotal

        lines.append({
            "product": matches[0]["name"],
            "quantity": item.quantity,
            "unit_price_inr": price,
            "subtotal_inr": round(subtotal, 2),
        })

    return {
        "items": lines,
        "total_inr": round(total, 2),
        "currency": "INR",
    }
