"""Term 1 endpoints for the original ResNet50 experiments (E1 to E4). Kept so earlier results stay viewable."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..acne_model import EXPERIMENTS_DIR, _validate_experiment_path, get_latest_evaluation, model_status

router = APIRouter(prefix="/api", tags=["term 1 experiments"])


@router.get("/model-status")
def get_model_status():
    return model_status()


@router.get("/model-evaluation")
def get_evaluation(experiment_id: str | None = None):
    return get_latest_evaluation(experiment_id=experiment_id)


def _plot(experiment_id: str | None, name: str):
    if experiment_id:
        d = _validate_experiment_path(experiment_id)
        if d is None:
            raise HTTPException(400, "Invalid experiment identifier.")
        p = d / name
    else:
        found = sorted(EXPERIMENTS_DIR.glob(f"*/{name}"), key=lambda x: x.stat().st_mtime, reverse=True)
        p = found[0] if found else None
    if p is None or not p.exists():
        raise HTTPException(404, "Plot not found.")
    return FileResponse(p, media_type="image/png")


@router.get("/model-evaluation/confusion-matrix")
def confusion(experiment_id: str | None = None):
    return _plot(experiment_id, "confusion_matrix.png")


@router.get("/model-evaluation/training-curves")
def curves(experiment_id: str | None = None):
    return _plot(experiment_id, "training_curves.png")
