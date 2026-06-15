# FIAP - Faculdade de Informática e Administração Paulista

<p align="center">
<a href="https://www.fiap.com.br/">
  <img src="../../../assets/logo-fiap.png" alt="FIAP" width="40%">
</a>
</p>

<br>

# CardioIA Vision

Classificação automatizada de raio-X de tórax (normal vs pneumonia) usando duas abordagens de deep learning: CNN treinada do zero e transfer learning com ResNet50. Entregue como apoio à etapa de visão computacional do projeto CardioIA.

## Grupo

Grupo 60.

## 👨‍🎓 Integrante

- Luiz Felipe Alves Gomes, RM 565151. <https://www.linkedin.com/in/lipealves/>

## 👩‍🏫 Professores

### Tutor

- Caique. <https://github.com/CaiqueFiap-2026>

### Coordenador

- Andre Godoi Chiovato. <https://www.linkedin.com/in/andregodoichiovato/>

## 📜 Descrição

A Fase 4 do CardioIA adiciona análise de imagens médicas ao produto. Esta entrega é um protótipo que recebe um raio-X de tórax e classifica em `NORMAL` ou `PNEUMONIA`, usando duas arquiteturas comparadas lado a lado.

A primeira é uma CNN simples construída do zero, com quatro blocos convolucionais. A segunda usa transfer learning sobre a ResNet50 pré-treinada em ImageNet, com o backbone congelado e apenas a cabeça densa treinada.

O conjunto de dados é o Chest X-Ray Pneumonia (Kermany 2018, Kaggle), 5.856 imagens divididas em treino, validação e teste. O pré-processamento aplica redimensionamento, augmentação leve e pesos de classe para compensar o desbalanceamento.

O notebook executa o pipeline completo em Google Colab e gera os artefatos (`.keras`, métricas, gráficos). O app Streamlit serve o modelo treinado para inferência interativa.

## 📁 Estrutura de pastas

```
Cap1-Visao-Computacional-na-Clinica/
├── docs/
│   ├── relatorio.md          # relatório técnico, vira PDF para entrega
│   └── figuras/              # imagens geradas pelos scripts
├── notebooks/
│   └── cardioia_vision.ipynb # pipeline completo, Colab ready
├── src/cardioia_vision/
│   ├── config.py             # parâmetros centrais
│   ├── data/
│   │   ├── download.py       # baixa dataset pelo Kaggle
│   │   └── preprocessing.py  # splits, augmentação, class weights
│   ├── models/
│   │   ├── cnn_scratch.py    # CNN baseline
│   │   └── transfer_learning.py  # ResNet50 congelada
│   ├── evaluation/
│   │   └── metrics.py        # métricas e gráficos
│   └── app/
│       └── streamlit_app.py  # interface de inferência
├── data/                     # gitignored, populado por download.py
├── models/                   # gitignored, populado pelo notebook
├── requirements.txt
└── README.md
```

## 📎 Links e Observações

- Vídeo demonstrativo, YouTube não listado: <https://youtu.be/trhOahNSocQ>
- Dataset: <https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia>.
- A entrega não concorre ao pódio.

## 🔧 Como executar o código

### 1. Notebook Colab

A forma mais rápida. O notebook é autoexplicativo, sem dependências do `src/`.

1. Abra `notebooks/cardioia_vision.ipynb` no Colab.
2. `Ambiente de execução, Alterar tipo, GPU`.
3. Rode as células em sequência.
4. Ao final, os modelos ficam em `artifacts/cnn_scratch.keras` e `artifacts/resnet50_transfer.keras`.

### 2. Local com módulos `src/`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m cardioia_vision.data.download
# Treine via notebook ou usando os módulos em src/cardioia_vision/models/
```

### 3. App Streamlit

Copie os arquivos `.keras` do notebook (ou de um treinamento local) para `models/`. Em seguida:

```bash
streamlit run src/cardioia_vision/app/streamlit_app.py
```

A aplicação abre em `http://localhost:8501`. Faça upload de uma imagem de raio-X e veja a probabilidade de pneumonia.

## 📈 Resultados

Treino executado no Google Colab com GPU T4. Métricas no conjunto de teste original do dataset (624 imagens):

| Métrica | CNN do zero | ResNet50 transfer |
|---|---|---|
| Accuracy | 0,6474 | 0,6699 |
| Precision | 0,8373 | 0,6716 |
| Recall | 0,5410 | **0,9231** |
| F1 | 0,6573 | **0,7775** |
| AUC | 0,6975 | **0,7961** |

A ResNet50 com transfer learning é a escolha recomendada para triagem clínica, com recall de 92,3% (versus 54,1% da CNN do zero). Em medicina, falso negativo (deixar passar um doente) tem custo maior que falso positivo (pedir exame extra).

## 🧠 Decisões técnicas

- Pipeline entrega imagens em `[0, 255]`. A normalização vive dentro do modelo (`Rescaling` ou `preprocess_input`), garantindo que treino e inferência usem o mesmo grafo de preprocesso.
- Augmentação com `keras.layers.Random*` ao invés de `tf.image.*`, padrão recomendado pelo Keras 3 (desligamento automático em modo de inferência).
- Validação efetiva é um split de 15% do treino, não a pasta `val` original do dataset (que tem apenas 16 imagens).
- `class_weight` proporcional à frequência inversa compensa o desbalanceamento entre `NORMAL` e `PNEUMONIA`.

## 🗃 Histórico de lançamentos

- 0.1.0, 15/06/2026, entrega inicial com CNN do zero, transfer learning e app Streamlit.

---

## 📋 Licença

<img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/cc.svg?ref=chooser-v1"><img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/by.svg?ref=chooser-v1"><p xmlns:cc="http://creativecommons.org/ns#" xmlns:dct="http://purl.org/dc/terms/"><a property="dct:title" rel="cc:attributionURL" href="https://github.com/SabrinaOtoni/TEMPLATE-FIAP-GRAD-ON-IA">MODELO GIT FIAP</a> por <a rel="cc:attributionURL dct:creator" property="cc:attributionName" href="https://fiap.com.br">FIAP</a> está licenciado sobre <a href="http://creativecommons.org/licenses/by/4.0/?ref=chooser-v1" target="_blank" rel="license noopener noreferrer" style="display:inline-block;">Attribution 4.0 International</a>.</p>
