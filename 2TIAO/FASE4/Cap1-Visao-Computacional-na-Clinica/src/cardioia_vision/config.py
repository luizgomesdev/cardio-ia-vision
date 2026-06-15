"""Parâmetros centrais do projeto."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path = Path(__file__).resolve().parents[2]
    data: Path = root / "data"
    raw: Path = root / "data" / "chest_xray"
    models: Path = root / "models"
    figures: Path = root / "docs" / "figuras"


@dataclass(frozen=True)
class TrainingConfig:
    image_size: tuple[int, int] = (224, 224)
    batch_size: int = 32
    epochs_scratch: int = 15
    epochs_transfer: int = 10
    learning_rate_scratch: float = 1e-3
    learning_rate_transfer: float = 1e-4
    validation_split: float = 0.15
    seed: int = 42


CLASS_NAMES = ("NORMAL", "PNEUMONIA")
PATHS = Paths()
TRAINING = TrainingConfig()
