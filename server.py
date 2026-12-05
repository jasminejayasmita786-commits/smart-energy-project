"""Backend for the liquid-glass web frontend (frontend/).

Serves the static frontend and a small JSON API around the trained models in models/.

Run from the project root:
    .venv/bin/uvicorn server:app --port 8000
then open http://localhost:8000
"""
from __future__ import annotations

import datetime as dt
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from src.features import APPLIANCES, NUMERIC, SEASONS, TARGET, season_from_month

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
FRONTEND_DIR = ROOT / "frontend"
DATA_PATH = ROOT / "3_Project_Dataset" / "smart_home_energy_consumption_large.csv"
PRICE_PER_KWH = 8.0
RANDOM_STATE = 42

if not (MODEL_DIR / "metadata.json").exists():
    raise SystemExit("No trained models in models/. Run: .venv/bin/python -m src.train")

META = json.loads((MODEL_DIR / "metadata.json").read_text())
PRE = joblib.load(MODEL_DIR / "preprocessor.joblib")
MODELS = {name: joblib.load(MODEL_DIR / info["file"]) for name, info in META["models"].items()}
MODEL_NAMES = list(MODELS)
DATA = pd.read_csv(DATA_PATH)

app = FastAPI(title="Smart Home Energy API")


# ---------- Schemas ----------
class Inputs(BaseModel):
    appliance: str
    date: dt.date
    time: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    temperature: float = Field(ge=-30, le=55)
    household: int = Field(ge=1, le=10)
    season: str | None = None  # None -> derived from the date

    @field_validator("appliance")
    @classmethod
    def known_appliance(cls, v):
        if v not in APPLIANCES:
            raise ValueError(f"appliance must be one of {APPLIANCES}")
        return v

    @field_validator("season")
    @classmethod
    def known_season(cls, v):
        if v is not None and v not in SEASONS:
            raise ValueError(f"season must be one of {SEASONS}")
        return v

    def resolved_season(self) -> str:
        return self.season or season_from_month(self.date.month)

    def row(self, **override) -> dict:
        r = {
            "Appliance Type": self.appliance,
            "Time": self.time,
            "Date": self.date.isoformat(),
            "Outdoor Temperature (°C)": self.temperature,
            "Season": self.resolved_season(),
            "Household Size": self.household,
        }
        r.update(override)
        return r


class SweepRequest(BaseModel):
    inputs: Inputs
    variable: Literal["temperature", "hour", "household", "month"]


# ---------- Helpers ----------
def predict_rows(rows: list[dict]) -> dict[str, list[float]]:
    X = PRE.transform(pd.DataFrame(rows))
    return {name: np.clip(m.predict(X), 0, None).round(4).tolist() for name, m in MODELS.items()}


@lru_cache(maxsize=1)
def appliance_stats() -> dict:
    out = {}
    for name, s in DATA.groupby("Appliance Type")[TARGET]:
        q = s.quantile([0, 0.25, 0.5, 0.75, 1]).round(3).tolist()
        out[name] = {"min": q[0], "q1": q[1], "median": q[2], "q3": q[3], "max": q[4],
                     "mean": round(s.mean(), 3), "count": int(s.size)}
    return out


@lru_cache(maxsize=1)
def evaluation() -> dict:
    """Recreate the 80/20 split and score every model on the held-out test set."""
    raw_train, raw_test, y_train, y_test = train_test_split(
        DATA, DATA[TARGET], test_size=0.2, random_state=RANDOM_STATE)
    X_test = PRE.transform(raw_test)
    preds = {name: m.predict(X_test) for name, m in MODELS.items()}

    # appliance-mean benchmark (the practical ceiling)
    means = y_train.groupby(raw_train["Appliance Type"]).mean()
    bench = raw_test["Appliance Type"].map(means)
    bench_r2 = r2_score(y_test, bench)
    share_all = 1 - ((DATA[TARGET] - DATA["Appliance Type"].map(DATA.groupby("Appliance Type")[TARGET].mean())) ** 2).sum() \
        / ((DATA[TARGET] - DATA[TARGET].mean()) ** 2).sum()

    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(y_test), size=900, replace=False)
    sample = {
        "actual": y_test.values[idx].round(3).tolist(),
        "appliance": raw_test["Appliance Type"].values[idx].tolist(),
        "pred": {n: p[idx].round(3).tolist() for n, p in preds.items()},
    }
    edges = np.linspace(-3.5, 3.5, 57)
    residuals = {n: np.histogram(y_test.values - p, bins=edges)[0].tolist() for n, p in preds.items()}

    metrics_csv = pd.read_csv(OUT_DIR / "model_metrics.csv").set_index("Model") if (OUT_DIR / "model_metrics.csv").exists() else None
    metrics = []
    for n in MODEL_NAMES:
        info = META["models"][n]
        metrics.append({
            "model": n, "MAE": info["MAE"], "MSE": info["MSE"], "RMSE": info["RMSE"], "R2": info["R2"],
            "trainR2": float(metrics_csv.loc[n, "Train R²"]) if metrics_csv is not None else None,
            "fitSeconds": info["fit_seconds"],
        })

    features = META["feature_names"]
    lin = MODELS["Linear Regression"].named_steps["model"].coef_
    engineered = PRE.named_steps["time_features"].transform(DATA)
    corr = {c: round(float(engineered[c].corr(DATA[TARGET])), 4) for c in NUMERIC}

    return {
        "metrics": metrics,
        "benchmarkR2": round(float(bench_r2), 4),
        "applianceShare": round(float(share_all), 4),
        "sample": sample,
        "residuals": {"edges": edges.round(3).tolist(), "counts": residuals},
        "importance": {n: META["models"][n]["feature_importances"] for n in ("Decision Tree", "Random Forest")},
        "linearCoefficients": dict(zip(features, np.round(lin, 4).tolist())),
        "correlations": corr,
        "testRows": int(len(y_test)),
    }


# ---------- API ----------
@app.get("/api/meta")
def meta():
    return {
        "appliances": APPLIANCES, "seasons": SEASONS, "models": MODEL_NAMES,
        "pricePerKwh": PRICE_PER_KWH,
        "rmse": {n: META["models"][n]["RMSE"] for n in MODEL_NAMES},
        "r2": {n: META["models"][n]["R2"] for n in MODEL_NAMES},
        "applianceStats": appliance_stats(),
        "dataRange": {"tempMin": float(DATA["Outdoor Temperature (°C)"].min()),
                      "tempMax": float(DATA["Outdoor Temperature (°C)"].max()),
                      "householdMax": int(DATA["Household Size"].max())},
    }


@app.post("/api/predict")
def predict(inp: Inputs):
    preds = predict_rows([inp.row()])
    return {
        "season": inp.resolved_season(),
        "autoSeason": season_from_month(inp.date.month),
        "predictions": {n: v[0] for n, v in preds.items()},
        "pricePerKwh": PRICE_PER_KWH,
    }


@app.post("/api/sweep")
def sweep(req: SweepRequest):
    inp = req.inputs
    if req.variable == "temperature":
        xs = list(np.arange(-10, 40.5, 2.5).round(1))
        rows = [inp.row(**{"Outdoor Temperature (°C)": float(x)}) for x in xs]
    elif req.variable == "hour":
        xs = list(range(24))
        rows = [inp.row(Time=f"{h:02d}:{inp.time[3:]}") for h in xs]
    elif req.variable == "household":
        xs = list(range(1, 6))
        rows = [inp.row(**{"Household Size": h}) for h in xs]
    else:  # month: keep day, move month, season follows the month unless overridden
        xs = list(range(1, 13))
        rows = []
        for m in xs:
            d = inp.date.replace(month=m, day=min(inp.date.day, 28))
            rows.append(inp.row(Date=d.isoformat(), Season=inp.season or season_from_month(m)))
    return {"variable": req.variable, "x": [float(x) for x in xs], "predictions": predict_rows(rows)}


@app.get("/api/evaluation")
def get_evaluation():
    try:
        return evaluation()
    except Exception as exc:  # surface a readable error to the UI
        raise HTTPException(500, f"Evaluation failed: {exc}") from exc


# ---------- Frontend ----------
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")
