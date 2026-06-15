"""Pipelines de dados para treino, validação e teste.

Padrão atual do Keras (3.x): o dataset entrega imagens em `[0, 255]` e quem
normaliza é o modelo, via `layers.Rescaling` (CNN do zero) ou
`resnet50.preprocess_input` aplicado como camada (transfer learning). Isso
torna a inferência idêntica ao treino, sem etapa manual de normalização no
pipeline.
"""

from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers

from cardioia_vision.config import CLASS_NAMES, TRAINING

AUTOTUNE = tf.data.AUTOTUNE


_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.05),
        layers.RandomContrast(0.1),
    ],
    name="augmentation",
)


def _load_directory(
    directory: Path, *, shuffle: bool, subset: str | None = None
) -> tf.data.Dataset:
    return tf.keras.utils.image_dataset_from_directory(
        directory,
        image_size=TRAINING.image_size,
        batch_size=TRAINING.batch_size,
        class_names=list(CLASS_NAMES),
        shuffle=shuffle,
        seed=TRAINING.seed,
        color_mode="rgb",
        validation_split=TRAINING.validation_split if subset else None,
        subset=subset,
    )


def build_datasets(root: Path) -> dict[str, tf.data.Dataset]:
    """Retorna train, val e test prontos para o treinamento.

    A pasta `val` original do Chest X-Ray Pneumonia tem só 16 imagens. Usamos
    um split de 15% do treino como validação efetiva, mais robusto.
    """
    train_dir = root / "train"
    test_dir = root / "test"

    train = _load_directory(train_dir, shuffle=True, subset="training")
    val = _load_directory(train_dir, shuffle=False, subset="validation")
    test = _load_directory(test_dir, shuffle=False)

    train = train.map(
        lambda x, y: (_augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE
    )
    return {
        "train": train.cache().prefetch(AUTOTUNE),
        "val": val.cache().prefetch(AUTOTUNE),
        "test": test.cache().prefetch(AUTOTUNE),
    }


def class_weights(train_dir: Path) -> dict[int, float]:
    """Pesos inversamente proporcionais à frequência de cada classe."""
    counts = [len(list((train_dir / name).glob("*"))) for name in CLASS_NAMES]
    total = sum(counts)
    return {idx: total / (len(counts) * count) for idx, count in enumerate(counts)}
