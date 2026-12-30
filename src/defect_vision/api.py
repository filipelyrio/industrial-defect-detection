"""FastAPI inference service for industrial steel surface defect inspection."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated, Protocol

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi import Response as FastAPIResponse
from pydantic import BaseModel, Field

from . import CLASSES
from .baseline_cnn import DefectCNN
from .config import load_config
from .preprocess import AblationMode, apply_preprocessing, decode_image, to_cnn_tensor_array


class BoxPrediction(BaseModel):
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: list[float] | None = None


class HealthResponse(BaseModel):
    ready: bool
    backend: str | None = None


class PredictionResponse(BaseModel):
    backend: str
    preprocessing: AblationMode
    latency_ms: float
    predictions: list[BoxPrediction]


class Predictor(Protocol):
    backend: str

    def predict(self, bgr_image: np.ndarray) -> list[BoxPrediction]: ...


class CNNPredictor:
    backend = "pytorch-cnn-baseline"

    def __init__(self, checkpoint: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.image_size = int(payload.get("image_size", 128))
        self.model = DefectCNN().to(self.device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, bgr_image: np.ndarray) -> list[BoxPrediction]:
        tensor = torch.from_numpy(to_cnn_tensor_array(bgr_image, self.image_size)).unsqueeze(0)
        probs = torch.softmax(self.model(tensor.to(self.device)), dim=1)[0].cpu().numpy()
        top_idx = int(probs.argmax())
        return [BoxPrediction(class_name=CLASSES[top_idx], confidence=float(probs[top_idx]))]


class YOLOPredictor:
    backend = "ultralytics-yolo"

    def __init__(self, weights: Path, imgsz: int = 320, conf: float = 0.25) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.conf = conf

    def predict(self, bgr_image: np.ndarray) -> list[BoxPrediction]:
        results = self.model.predict(
            source=bgr_image, imgsz=self.imgsz, conf=self.conf, verbose=False
        )
        preds: list[BoxPrediction] = []
        for res in results:
            if res.boxes is None:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            for box, cid, score in zip(xyxy, cls_ids, confs, strict=True):
                name = CLASSES[cid] if 0 <= cid < len(CLASSES) else str(cid)
                preds.append(
                    BoxPrediction(
                        class_name=name,
                        confidence=float(score),
                        box=[round(float(v), 2) for v in box],
                    )
                )
        return preds


def _load_default_predictor() -> Predictor | None:
    cfg = load_config()
    default_yolo = "runs/neu_det/raw/yolo_train/weights/best.pt"
    yolo_path = Path(os.environ.get("DEFECT_YOLO_WEIGHTS", default_yolo))
    cnn_path = Path(os.environ.get("DEFECT_CNN_WEIGHTS", "runs/neu_det/raw/baseline_cnn.pt"))
    if yolo_path.exists():
        return YOLOPredictor(yolo_path, imgsz=cfg.yolo_image_size, conf=cfg.conf_threshold)
    if cnn_path.exists():
        return CNNPredictor(cnn_path)
    return None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    predictor = _load_default_predictor()
    if predictor is not None:
        app.state.predictor = predictor
    yield


app = FastAPI(title="Industrial Surface Defect Inspection API", lifespan=lifespan)
lock = Lock()


@app.get("/health", response_model=HealthResponse)
def health(response: FastAPIResponse) -> HealthResponse:
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        response.status_code = 503
        return HealthResponse(ready=False, backend=None)
    return HealthResponse(ready=True, backend=predictor.backend)


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: Annotated[UploadFile, File(...)],
    preprocessing: Annotated[AblationMode, Query()] = "raw",
) -> PredictionResponse:
    predictor: Predictor | None = getattr(app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(503, "Model weights not loaded. Train a model or set weight env vars.")
    payload = await file.read()
    try:
        image = decode_image(payload)
        processed = apply_preprocessing(image, mode=preprocessing)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    with lock:
        start = perf_counter()
        predictions = predictor.predict(processed)
        latency_ms = (perf_counter() - start) * 1000.0
    return PredictionResponse(
        backend=predictor.backend,
        preprocessing=preprocessing,
        latency_ms=round(latency_ms, 3),
        predictions=predictions,
    )
