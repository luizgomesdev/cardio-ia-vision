"""Aplicação Streamlit para inferência no modelo treinado.

Roda com:
    streamlit run src/cardioia_vision/app/streamlit_app.py

Os pesos do modelo precisam existir em `models/resnet50_transfer.keras`. Gere
o arquivo no notebook (seção 6) e copie para a pasta `models/`.
"""

from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from cardioia_vision.config import CLASS_NAMES, PATHS, TRAINING

MODEL_OPTIONS = {
    "ResNet50 (transfer learning)": PATHS.models / "resnet50_transfer.keras",
    "CNN do zero": PATHS.models / "cnn_scratch.keras",
}


@st.cache_resource(show_spinner="Carregando o modelo...")
def load_model(path: Path) -> tf.keras.Model:
    if not path.exists():
        raise FileNotFoundError(f"Modelo não encontrado em {path}")
    return tf.keras.models.load_model(path)


def preprocess(image: Image.Image) -> np.ndarray:
    """Redimensiona para o formato esperado.

    A normalização vive dentro do modelo (Rescaling ou preprocess_input), então
    aqui só ajustamos tamanho e canal. Mantemos `float32` para alinhar com o
    grafo da rede.
    """
    image = image.convert("RGB").resize(TRAINING.image_size)
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def render_prediction(prob_pneumonia: float, threshold: float) -> None:
    label = "PNEUMONIA" if prob_pneumonia >= threshold else "NORMAL"

    col_main, col_meta = st.columns([2, 1])
    col_main.metric("Classificação", label)
    col_meta.write(f"**Score do modelo:** {prob_pneumonia:.2%}")
    col_meta.write(f"**Threshold:** {threshold:.2f}")
    st.progress(prob_pneumonia, text="Score do modelo (saída sigmoide)")

    if label == "PNEUMONIA":
        st.warning(
            "Sinal sugestivo de pneumonia. Reforce a avaliação clínica e considere exames "
            "complementares."
        )
    else:
        st.info("Imagem classificada como normal. Não substitui parecer médico.")


def sidebar() -> tuple[Path, float]:
    st.sidebar.title("CardioIA Vision")
    st.sidebar.caption("Assistente Cardiológico Virtual com Visão Computacional")

    choice = st.sidebar.selectbox("Modelo", list(MODEL_OPTIONS))

    st.sidebar.divider()
    threshold = st.sidebar.slider(
        "Threshold de decisão",
        min_value=0.30,
        max_value=0.90,
        value=0.75,
        step=0.05,
        help=(
            "Score acima do threshold é classificado como PNEUMONIA. O valor padrão "
            "0,75 calibra a saída do modelo, que tende a ficar entre 0,6 e 0,9 "
            "mesmo em casos NORMAL."
        ),
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "Dataset de treino: Chest X-Ray Pneumonia (Kermany 2018). "
        "Resolução de entrada 224x224, normalização dentro do modelo."
    )
    st.sidebar.caption("FIAP, Fase 4, Cap 1. RM 565151.")
    return MODEL_OPTIONS[choice], threshold


def main() -> None:
    st.set_page_config(page_title="CardioIA Vision", page_icon="🫀", layout="centered")
    model_path, threshold = sidebar()

    st.title("Classificação de raio-X de tórax")
    st.write(
        "Faça o upload de uma imagem de raio-X de tórax. O modelo retorna a probabilidade "
        "de pneumonia versus normal. Resultado meramente demonstrativo, não constitui "
        "diagnóstico médico."
    )

    uploaded = st.file_uploader("Imagem JPEG ou PNG", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.stop()

    image = Image.open(uploaded)
    st.image(image, caption=uploaded.name, use_container_width=True)

    try:
        model = load_model(model_path)
    except FileNotFoundError as err:
        st.error(str(err))
        st.stop()

    tensor = preprocess(image)
    prob_pneumonia = float(model.predict(tensor, verbose=0).ravel()[0])
    render_prediction(prob_pneumonia, threshold)


if __name__ == "__main__":
    main()
