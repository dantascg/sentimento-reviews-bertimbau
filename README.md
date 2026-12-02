# Análise de Sentimentos em Avaliações de Marketplace utilizando BERTimbau

Projeto acadêmico da disciplina de Redes Neurais que investiga a
classificação de sentimentos em avaliações de produtos de um marketplace
brasileiro. O trabalho compara um modelo tradicional de aprendizado de
máquina com um modelo baseado em Transformer para identificar avaliações
positivas e negativas.

## Objetivo

Classificar o sentimento expresso no texto de avaliações de consumidores
e comparar o desempenho de:

-   **Baseline:** TF-IDF + Regressão Logística.
-   **Modelo principal:** BERTimbau, com fine-tuning para classificação
    binária.

Os dois modelos utilizam os mesmos arquivos processados como origem. Para
viabilizar o treinamento em CPU, o BERTimbau foi treinado e avaliado em uma
amostra reduzida; por isso, a comparação registrada é experimental e deve
ser interpretada com essa limitação.

## Dataset

Foi utilizado o **B2W-Reviews01**, conjunto público de avaliações de
produtos de um marketplace brasileiro.

-   Repositório oficial:
    https://github.com/americanas-tech/b2w-reviews01

O dataset original não é armazenado neste repositório. Os arquivos
processados utilizados nos experimentos estão em `data/processed/`.

**Atribuição e licença:** o dataset B2W-Reviews01 é disponibilizado sob
a licença CC BY-NC-SA 4.0. Consulte o repositório oficial para os termos
completos e atribua a autoria à Americanas S.A. ao reutilizar os dados.

## Preparação e rotulagem

A tarefa foi definida como classificação binária a partir da nota da
avaliação:

  Nota original       Classe Sentimento
  ----------------- -------- ------------
  1 ou 2 estrelas          0 Negativo
  3 estrelas             --- Excluída
  4 ou 5 estrelas          1 Positivo

Os dados foram divididos de forma estratificada em treino, validação e
teste.

  Conjunto        Registros
  ----------- -------------
  Treino             77.355
  Validação          16.576
  Teste              16.577
  **Total**     **110.508**

Todos os arquivos possuem as colunas `texto` e `rotulo`.

## Modelos

### Baseline --- TF-IDF + Regressão Logística

O baseline transforma os textos em representações numéricas usando
`TfidfVectorizer` e realiza a classificação com `LogisticRegression` do
scikit-learn.

O vetorizador é ajustado exclusivamente com os textos do conjunto de
treino. Validação e teste são transformados com o mesmo vetorizador, sem
reajuste. O classificador utiliza `max_iter=1000` e `random_state=42`.

O script de treinamento está em `src/baseline/train_baseline.py`. Os
artefatos gerados incluem o vetorizador, o classificador, as métricas em
JSON e as matrizes de confusão em CSV e PNG.

### Modelo principal --- BERTimbau

Foi utilizado o modelo pré-treinado
`neuralmind/bert-base-portuguese-cased`, com fine-tuning para classificação
binária. O script está em `src/bertimbau/train_bertimbau.py` e usa o
conjunto reduzido de 2.000 exemplos de treino, 500 de validação e 500 de
teste para permitir execução em CPU.

## Resultados do baseline

Resultados registrados em `results/baseline/metrics.json`:

  Métrica                  Validação    Teste
  ---------------------- ----------- --------
  Acurácia (Accuracy)         94,17%   94,05%
  Precisão (Precision)        95,55%   95,63%
  Revocação (Recall)          96,21%   95,95%
  F1-score                    95,88%   95,79%

As métricas de precisão, revocação e F1-score apresentadas consideram a
classe positiva (rótulo 1), conforme a configuração padrão das métricas
utilizadas no script.

As matrizes de confusão correspondentes estão disponíveis em
`results/baseline/`.

### Resultados do BERTimbau e comparação

Resultados registrados em `results/bertimbau/metrics.json`:

  Métrica                  Resultado no teste
  ---------------------- -------------------
  Acurácia (Accuracy)                 94,20%
  Precisão (Precision)                94,81%
  Revocação (Recall)                  97,20%
  F1-score                            95,99%

A tabela completa e a comparação estão em `results/evaluation/`. O BERTimbau
apresentou F1-score 0,20 ponto percentual acima da baseline, mas os modelos
foram avaliados em quantidades diferentes de exemplos de teste: 16.577 na
baseline e 500 no BERTimbau. Portanto, a diferença deve ser apresentada como
um resultado experimental, não como uma conclusão definitiva.

## Estrutura do repositório

``` text
data/
  raw/                     # Dataset original (não versionado)
  processed/
    treino.csv             # Dados de treino
    validacao.csv          # Dados de validação
    teste.csv              # Dados de teste

src/
  data_preparation/        # Preparação dos dados
  baseline/
    train_baseline.py      # Treinamento e avaliação do baseline
  bertimbau/               # Implementação do BERTimbau
  evaluation/              # Avaliação comparativa e análise de erros

results/
  baseline/
    metrics.json           # Métricas de validação e teste
    matriz_confusao_*.csv  # Matrizes de confusão em CSV
    matriz_confusao_*.png  # Matrizes de confusão em imagem
    *.joblib               # Vetorizador e classificador treinados
  bertimbau/               # Resultados do BERTimbau
    metrics.json           # Métricas do treinamento reduzido
    model/                 # Modelo salvo localmente após o treinamento

notebooks/
  analise_sentimentos_colab.ipynb  # Notebook executável no Colab
demo/
  predict_sentiment.py     # Demonstração com nova avaliação
docs/                      # Documentação do projeto
COMANDOS.txt               # Comandos de instalação, execução e teste
```

## Tecnologias

-   Python
-   Pandas e NumPy
-   scikit-learn
-   PyTorch
-   Hugging Face Transformers e Datasets
-   Matplotlib e Seaborn
-   Jupyter

## Como executar o projeto

Recomenda-se Python 3.10 ou superior.

1.  Clone o repositório e acesse a pasta do projeto.
2.  Crie um ambiente virtual:

``` bash
python -m venv .venv
```

No Windows PowerShell:

``` powershell
.venv\Scripts\Activate.ps1
```

No Linux/macOS:

``` bash
source .venv/bin/activate
```

3.  Instale as dependências:

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4.  Execute os scripts a partir da raiz do repositório:

``` bash
python src/baseline/train_baseline.py
python src/bertimbau/train_bertimbau.py
python src/evaluation/avaliar_baseline.py
python src/evaluation/gerar_graficos.py
python src/evaluation/comparar_modelos.py
```

Os comandos detalhados estão em `COMANDOS.txt`. Para a demonstração:

```bash
python demo/predict_sentiment.py --model baseline --text "Produto excelente e entrega rápida."
```

O notebook `notebooks/analise_sentimentos_colab.ipynb` executa o fluxo no
Google Colab.

## Uso de inteligência artificial

A inteligência artificial foi utilizada como apoio à organização do código,
à documentação e à revisão da implementação. Os integrantes devem conhecer
e explicar as decisões e os resultados apresentados.

## Equipe e responsabilidades

-   **Leonardo:** preparação, limpeza, rotulagem e divisão do dataset.
-   **Alex:** pesquisa teórica e apresentação.
-   **Yan:** baseline TF-IDF + Regressão Logística, organização do
    GitHub e documentação.
-   **Karine:** implementação e treinamento do BERTimbau.
-   **João:** avaliação final, testes, análise de erros e demonstração.

## Status do projeto

-   [x] Preparação e divisão do dataset.
-   [x] Implementação e avaliação do baseline TF-IDF + Regressão
    Logística.
-   [x] Implementação e treinamento experimental do BERTimbau.
-   [x] Comparação dos modelos e análise de erros.
-   [x] Notebook executável e demonstração básica.
