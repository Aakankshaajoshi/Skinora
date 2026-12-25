"""Training and serving share one definition of the backbones; see ``app/vision/backbones.py``."""
from app.vision.backbones import CORE, SPECS, build, freeze, head_parameters, load_pretrained

__all__ = ["CORE", "SPECS", "build", "freeze", "head_parameters", "load_pretrained"]
