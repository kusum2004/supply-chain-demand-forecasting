from fastapi import FastAPI
import torch
from pathlib import Path

from src.data_preprocessing import load_and_preprocess
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

app = FastAPI()

model = None
dataset = None

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "sales.csv"
MODEL_PATH = BASE_DIR / "models" / "tft_model.pth"


@app.on_event("startup")
def load_trained_model():

    global model, dataset

    try:

        df = load_and_preprocess(str(DATA_PATH))

        dataset = TimeSeriesDataSet(
            df,
            time_idx="time_idx",
            target="sales",
            group_ids=["sku"],
            max_encoder_length=30,
            max_prediction_length=7,
            time_varying_known_reals=[
                "time_idx",
                "price",
                "day",
                "month"
            ],
            time_varying_unknown_reals=[
                "sales",
                "lag_1",
                "lag_7",
                "rolling_mean_7"
            ],
            allow_missing_timesteps=True
        )

        model = TemporalFusionTransformer.from_dataset(dataset)

        model.load_state_dict(
            torch.load(MODEL_PATH, map_location=torch.device("cpu"))
        )

        model.eval()

        print("Model loaded successfully!")

    except Exception as e:

        print(f"Error loading model: {e}")


@app.get("/")
def home():

    return {
        "message": "Supply Chain Forecasting API Running"
    }


@app.post("/predict")
def predict():

    global model, dataset

    try:

        loader = dataset.to_dataloader(
            train=False,
            batch_size=32
        )

        preds = model.predict(loader)

        preds_list = preds.tolist()

        forecast = [
            [round(float(x), 2) for x in row]
            for row in preds_list[:10]
        ]

        return {
            "status": "success",
            "forecast": forecast
        }

    except Exception as e:

        return {
            "status": "error",
            "message": str(e)
        }