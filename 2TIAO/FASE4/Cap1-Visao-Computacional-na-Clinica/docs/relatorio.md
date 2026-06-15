# CardioIA Vision

Relatório técnico, Atividade Cap 1 da Fase 4.
**Aluno:** Luiz Felipe Alves Gomes, RM 565151, turma 2TIAOA, 2026/1.
**Grupo:** Grupo 60.

---

## 1. Introdução

A Fase 4 do CardioIA adiciona análise automatizada de imagens médicas ao produto. Este trabalho entrega um protótipo de classificador binário de raio-X de tórax, distinguindo casos normais de pneumonia. A motivação clínica é apoiar o triagem inicial em ambientes com volume alto de exames e tempo de laudo apertado.

O escopo coberto corresponde aos cinco critérios pontuáveis da atividade:

1. Pipeline de pré-processamento (3 pontos).
2. Treino e avaliação de uma CNN do zero (2 pontos).
3. Transfer learning com ResNet50 (2 pontos).
4. Apresentação dos resultados em um protótipo (2 pontos).
5. Documentação clara (1 ponto).

## 2. Dataset

O conjunto escolhido foi o **Chest X-Ray Pneumonia** (Kermany 2018), disponível no Kaggle, com 5.856 imagens de raio-X pediátricos em duas classes:

| Conjunto | Normal | Pneumonia | Total |
|---|---|---|---|
| Treino | 1.341 | 3.875 | 5.216 |
| Validação original | 8 | 8 | 16 |
| Teste | 234 | 390 | 624 |

A pasta `val` original tem apenas 16 imagens, insuficiente como sinal de validação. A decisão foi descartar essa pasta e usar 15% do treino como validação efetiva, com `validation_split` do próprio `image_dataset_from_directory`.

A distribuição treino mostra desbalanceamento significativo (74% pneumonia, 26% normal). Para evitar que o modelo aprenda a sempre prever pneumonia, aplicamos `class_weight` proporcional ao inverso da frequência.

## 3. Pré-processamento

O pipeline foi construído seguindo recomendações atuais da documentação Keras:

- **Redimensionamento** para 224 x 224, compatível com a entrada da ResNet50.
- **Modo RGB**, três canais. A ResNet50 espera três canais; replicar o cinza nas três posições não causa perda significativa para esse problema.
- **Normalização dentro do modelo**, não no pipeline. O dataset entrega imagens em `[0, 255]`. A camada `Rescaling(1/255)` (CNN do zero) ou a função `resnet50.preprocess_input` (ResNet50) executa a normalização como parte do grafo, garantindo equivalência entre treino e inferência.
- **Augmentação com camadas oficiais do Keras**: `RandomFlip("horizontal")`, `RandomRotation(0.05)`, `RandomZoom(0.05)`, `RandomContrast(0.1)`. Essas camadas são desligadas automaticamente fora do modo de treinamento, eliminando a necessidade de versões separadas de modelo para treino e inferência.
- **`cache` e `prefetch`** com `AUTOTUNE` para que o gargalo de leitura não trave a GPU.
- **`class_weight`** calculado como `total / (n_classes * count_classe)`, padrão sklearn.

## 4. Modelo A, CNN do zero

Baseline com quatro blocos `Conv2D + MaxPool` e cabeça densa. O objetivo é estabelecer um piso de desempenho antes do transfer learning.

```
Input (224, 224, 3)
Rescaling 1/255
Conv2D(32, 3x3, relu) -> MaxPool
Conv2D(64, 3x3, relu) -> MaxPool
Conv2D(128, 3x3, relu) -> MaxPool
Conv2D(128, 3x3, relu) -> MaxPool
GlobalAveragePooling2D
Dropout(0.4)
Dense(128, relu)
Dense(1, sigmoid)
```

- Otimizador: Adam com taxa de aprendizado 1e-3.
- Perda: binary cross-entropy.
- Métricas monitoradas: accuracy e AUC.
- Callbacks: `EarlyStopping` (paciência 3, monitor val_auc) e `ReduceLROnPlateau` (fator 0.5, paciência 2).
- Máximo 15 épocas, geralmente para antes pela EarlyStopping.

## 5. Modelo B, Transfer Learning com ResNet50

A ResNet50 pré-treinada em ImageNet entra como backbone congelado. Apenas a cabeça densa é treinada, transferindo a representação aprendida em milhões de imagens naturais para o domínio médico.

```
Input (224, 224, 3)
resnet50.preprocess_input  (aceita [0, 255], aplica média ImageNet)
ResNet50 (congelada)
GlobalAveragePooling2D
Dropout(0.3)
Dense(1, sigmoid)
```

- Otimizador: Adam com taxa de aprendizado 1e-4 (menor que a CNN do zero, prática comum em transfer learning).
- Mesma perda, métricas e callbacks do modelo anterior.
- Máximo 10 épocas. Em geral converge rápido porque só a cabeça é treinada.

## 6. Avaliação

A avaliação acontece no conjunto de teste original (624 imagens, nunca vistas em treino nem validação). Métricas computadas:

- **Accuracy**, fração total de acertos.
- **Precision** para a classe positiva (pneumonia), proporção dos positivos preditos que são verdadeiros.
- **Recall** para a classe positiva, proporção dos pneumonia reais que foram detectados. Crítico em contexto médico, falso negativo aqui significa paciente doente que sai sem atenção.
- **F1-score**, média harmônica de precision e recall.
- **AUC**, área sob a curva ROC. Independe do threshold de 0,5.

Gráficos salvos em `docs/figuras/`:

- `cm_scratch.png` e `cm_resnet.png`, matrizes de confusão.
- `roc_scratch.png` e `roc_resnet.png`, curvas ROC com AUC.
- `history_scratch.png` e `history_resnet.png`, histórico de perda e acurácia ao longo das épocas.

### Resultados no conjunto de teste (624 imagens)

| Métrica | CNN do zero | ResNet50 transfer |
|---|---|---|
| Accuracy | 0,6474 | **0,6699** |
| Precision | **0,8373** | 0,6716 |
| Recall | 0,5410 | **0,9231** |
| F1 | 0,6573 | **0,7775** |
| AUC | 0,6975 | **0,7961** |

A leitura clínica importa mais que a accuracy isolada.

A **CNN do zero** chega a 83,7% de precision, mas com **recall de apenas 54,1%**. Significa que ela é conservadora: quando classifica como pneumonia, costuma acertar, mas deixa quase metade dos casos reais passar sem alarme. Em um contexto de triagem, esses falsos negativos representam pacientes doentes liberados sem intervenção.

A **ResNet50 com transfer learning** inverte o trade-off: precision menor (67,2%), mas **recall de 92,3%**. Detecta mais de nove em cada dez casos reais de pneumonia. Sob o custo assimétrico do erro médico (deixar um doente passar é pior do que recomendar exame extra para um saudável), é a escolha certa para apoiar triagem.

O AUC corrobora a comparação. ResNet50 alcança 0,796 contra 0,697 da CNN do zero, mostrando que o backbone pré-treinado em ImageNet, mesmo congelado, fornece representações mais discriminativas que uma CNN simples treinada apenas com 5,2 mil raios-X.

### Calibração da saída e escolha de threshold

Os scores da saída sigmoide ficaram comprimidos no intervalo `[0.6, 0.95]` mesmo em casos NORMAL, sintoma típico de modelo treinado com poucas épocas em dataset desbalanceado. Com o `threshold` padrão de 0,5, quase tudo é classificado como pneumonia, o que infla o recall (92%) à custa da precision (67%).

Análise empírica em uma amostra de 6 imagens de teste (3 NORMAL, 3 PNEUMONIA):

| Imagem | Score sigmoide | Threshold 0,5 | Threshold 0,75 |
|---|---|---|---|
| normal_1 | 0,697 | PNEUMONIA ✗ | NORMAL ✓ |
| normal_2 | 0,669 | PNEUMONIA ✗ | NORMAL ✓ |
| normal_3 | 0,622 | PNEUMONIA ✗ | NORMAL ✓ |
| pneumonia_1 | 0,394 | NORMAL ✗ | NORMAL ✗ |
| pneumonia_2 | 0,937 | PNEUMONIA ✓ | PNEUMONIA ✓ |
| pneumonia_3 | 0,822 | PNEUMONIA ✓ | PNEUMONIA ✓ |

Com threshold 0,75 a acurácia salta de 2/6 para 5/6 nesta amostra. A escolha do threshold é uma decisão operacional que depende do custo relativo de falso positivo versus falso negativo no contexto clínico.

O app Streamlit expõe um slider de threshold (padrão 0,75) para o operador ajustar conforme o cenário de uso.

### Caminhos para melhorar o modelo

A média comprimida de scores sugere que o modelo se beneficiaria de:

1. **Mais épocas de treino**, possivelmente com `cosine_decay` para a taxa de aprendizado.
2. **Fine-tuning das últimas camadas da ResNet50** após o aquecimento da cabeça densa, descongelando bloco por bloco com taxa pequena (1e-5).
3. **Augmentação mais agressiva**, com `RandomBrightness` e variações maiores de rotação.
4. **Loss balanceada com focal loss** ao invés de binary cross-entropy padrão.
5. **Calibração explícita** com Platt scaling ou isotonic regression em um conjunto de calibração separado.

## 7. Protótipo de apresentação

A camada de UX é um app Streamlit que serve o modelo `.keras` salvo pelo notebook. Funcionalidades:

- Upload de imagem JPEG ou PNG.
- Seleção entre os dois modelos no menu lateral.
- Visualização da imagem submetida.
- Classificação final (NORMAL ou PNEUMONIA) com nível de confiança.
- Barra de probabilidade de pneumonia.
- Aviso clínico contextual (alerta se pneumonia, informativo se normal).
- Disclaimer permanente, deixando claro que não substitui parecer médico.

Implementação:

- `@st.cache_resource` para evitar carregar o modelo a cada execução.
- Pré-processamento mínimo no front (resize + array float32), porque o modelo embute a normalização.
- Layout responsivo com `st.columns` separando métrica e detalhes.

## 8. Conclusões

Três pontos consolidam o aprendizado da entrega:

- **Padrão atual do Keras** integra normalização e augmentação ao próprio modelo via camadas dedicadas, simplificando inferência. A documentação oficial recomenda evitar `Lambda` para essa função.
- **Transfer learning** é a estratégia padrão para datasets clínicos de tamanho médio. Treinar do zero costuma exigir muito mais épocas e dados para atingir o mesmo patamar.
- **Recall** importa mais que accuracy em triagem médica. A escolha do threshold e do `class_weight` precisa refletir o custo assimétrico do erro.

A próxima evolução natural é descongelar parte das camadas finais da ResNet50 e fazer fine-tuning com taxa de aprendizado pequena (1e-5), explorando ganho extra de desempenho. Outra frente é avaliar fairness do modelo segmentando o teste por idade pediátrica, abordagem alinhada à governança discutida no Cap 7.

## 9. Referências

- Kermany, D. S., Goldbaum, M. *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification.* Mendeley Data, 2018. [https://data.mendeley.com/datasets/rscbjbr9sj/2](https://data.mendeley.com/datasets/rscbjbr9sj/2).
- He, K. et al. *Deep Residual Learning for Image Recognition.* CVPR, 2016.
- Keras. *Image classification from scratch* (documentação oficial). [https://keras.io/examples/vision/image_classification_from_scratch/](https://keras.io/examples/vision/image_classification_from_scratch/).
- TensorFlow. *tf.keras.applications.resnet50.preprocess_input.* [https://www.tensorflow.org/api_docs/python/tf/keras/applications/resnet50/preprocess_input](https://www.tensorflow.org/api_docs/python/tf/keras/applications/resnet50/preprocess_input).
