# Detecção de Anomalias em ECG com Rede Neural Recorrente (GRU)

Projeto desenvolvido para a disciplina de Redes Neurais Artificiais com o objetivo de identificar automaticamente batimentos cardíacos anômalos a partir de sinais de eletrocardiograma (ECG), utilizando uma rede neural recorrente do tipo **GRU** em TensorFlow/Keras no [repositório project_RN](https://www.google.com/search?q=https://github.com/salmao123/project_RN).

## Integrantes

* Ulisses Maia Duarte Costa - 01741312

* Vinícius Azevedo Peroba - 01917019 

* Gabriel Victor Ferreira da Silva- 01731662

* Maxsuel Marques dos Santos Oliveira- 01734138

## Dados Utilizados (Dataset)

O treinamento e a avaliação utilizam o conjunto de dados **`devavratatripathy/ecg-dataset`** (arquivo `ecg.csv`), obtido via Kaggle:

* **Total de registros:** 4.997 leituras de ECG

* **Distribuição das classes:** 2.918 registros anômalos (`1`) e 2.079 registros normais (`0`)

* **Estrutura:** 140 colunas representando instantes de tempo da série temporal (`0` a `139`) e 1 coluna alvo (`Anomalo`)

## Ferramentas e Bibliotecas

* **Ambiente de desenvolvimento:** Google Colab

* **Linguagem:** Python 3

* **Principais bibliotecas:**

  * `tensorflow` (`tf.keras`) — construção, treinamento e avaliação da rede neural GRU

  * `scikit-learn` — divisão dos dados entre treino e teste (`train_test_split`)

  * `pandas` — leitura e manipulação do arquivo CSV

  * `numpy` — operações numéricas com vetores e matrizes

  * `kagglehub` — download automático do dataset do Kaggle

  * `os` — manipulação de caminhos de arquivos

## Etapas da Execução do Código

As etapas abaixo estão implementadas no notebook [Cópia_de_classificacao_de_anomalia_em_ECG.ipynb](https://www.google.com/search?q=https://github.com/salmao123/project_RN/blob/main/C%25C3%25B3pia_de_classificacao_de_anomalia_em_ECG.ipynb):

1. **Importação e coleta dos dados:** importação das bibliotecas e download automático do dataset `devavratatripathy/ecg-dataset` com `kagglehub`.

2. **Pré-processamento:** leitura do `ecg.csv`, renomeação das colunas (`0` a `139` e `Anomalo`) e verificação de valores nulos e duplicados.

3. **Divisão dos dados:** separação em conjunto de treino (75% — 3.747 amostras) e teste (25% — 1.250 amostras) com `random_state=42`.

4. **Definição da arquitetura:** modelo em Keras com `Input(shape=(140,))` → `Lambda` (`tf.expand_dims`) → `GRU(128)` → `Dense(1, activation="sigmoid")`, totalizando **50.433 parâmetros treináveis**.

5. **Compilação:** uso do otimizador **Adam**, função de perda `binary_crossentropy` e monitoramento das métricas `accuracy`, `AUC`, `Precision` e `Recall`.

6. **Treinamento:** execução com `validation_split=0.2`, `batch_size=32` e limite de até 100 épocas, utilizando `EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)` (o treinamento foi encerrado automaticamente na **época 37**).

7. **Avaliação:** medição do desempenho final do modelo no conjunto de teste.

## Resultados Obtidos

Após o treinamento, o modelo alcançou os seguintes resultados no conjunto de teste:

| Métrica | Resultado | 
| ----- | ----- | 
| Accuracy | 98,96% | 
| AUC | 0,9976 | 
| Precision | 98,90% | 
| Recall | 99,31% | 

## Como Executar no Seu Computador

### Pré-requisitos

* Python 3.9 ou superior instalado

* Git instalado

* Conta no Kaggle (caso o `kagglehub` solicite autenticação para baixar o dataset)

### Passo a passo

1. **Clone o repositório:**

```
git clone https://github.com/salmao123/project_RN.git
cd project_RN

```

2. **Crie e ative um ambiente virtual:**

```
# Linux / macOS
python3 -m venv venv
source venv/bin/activate

# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

```

3. **Instale as dependências necessárias:**

```
pip install tensorflow scikit-learn pandas numpy kagglehub jupyter

```

4. **Abra e execute o notebook:**

```
jupyter notebook Cópia_de_classificacao_de_anomalia_em_ECG.ipynb

```

> Você também pode abrir o arquivo diretamente no **VS Code** (com a extensão *Jupyter* instalada) ou importá-lo no **Google Colab** e executar todas as células em sequência.
