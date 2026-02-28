from fastapi import FastAPI
from services.PredictionService import PredictionService
import base64

app = FastAPI()
service = PredictionService()

@app.post("/predict")
def predict(data: dict):
    try:
        image_bytes = base64.b64decode(data["image"])

        input_data = {
            "min_temp": data["min_temp"],
            "max_temp": data["max_temp"],
            "min_hr": data["min_hr"],
            "max_hr": data["max_hr"],
            "storage_time": data["storage_time"],
            "image": image_bytes
        }

        result = service.predict(input_data)
        return {"result": result}
    
    except Exception as e:
        print("SERVER ERROR:", e)
        raise e