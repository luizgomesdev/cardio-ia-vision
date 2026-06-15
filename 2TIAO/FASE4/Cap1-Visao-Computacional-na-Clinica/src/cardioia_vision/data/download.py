"""Download do dataset Chest X-Ray Pneumonia (Kermany 2018)."""

from pathlib import Path

import kagglehub

from cardioia_vision.config import PATHS

KAGGLE_DATASET = "paultimothymooney/chest-xray-pneumonia"


def download_chest_xray(target: Path = PATHS.raw) -> Path:
    """Baixa o dataset pela API do Kaggle e devolve o diretório raiz."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and any(target.iterdir()):
        return target

    cached = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    chest_root = cached / "chest_xray"
    chest_root.replace(target)
    return target


if __name__ == "__main__":
    path = download_chest_xray()
    print(f"Dataset disponível em {path}")
