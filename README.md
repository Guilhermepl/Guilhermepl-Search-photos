# 📸 Google Photos Local – Busca Semântica de Imagens

Projeto de **busca semântica de imagens local**, usando **embeddings de visão e texto** em um **banco vetorial**.  
A ideia é simular um “Google Photos local”: você faz upload de fotos (pessoas, animais, comida, documentos, paisagens) e busca com frases em linguagem natural, em **português ou inglês**.

O projeto também inclui:

- arquitetura baseada em **agentes inteligentes** (indexação, busca, feedback);
- suporte a **dois modelos de texto**:
  - `clip_en`: CLIP padrão, otimizado para inglês;
  - `clip_multi`: modelo multilíngue alinhado ao CLIP, melhor para consultas em PT/EN;
- scripts para **construção de índice** a partir de CSV e para **avaliação objetiva** (accuracy@k).

---

## 🧠 Ideia Principal

- Cada **imagem** é convertida para um **vetor** usando o encoder de imagem do CLIP (`openai/clip-vit-base-patch32`);
- Cada **texto de busca** é convertido para um vetor:
  - com o encoder de texto do próprio CLIP (`clip_en`), ou
  - com um modelo multilíngue compatível (`clip_multi`);
- A similaridade é calculada no espaço vetorial (cosine via produto interno);
- O sistema retorna as imagens mais próximas da consulta.

Não há tags manuais obrigatórias, nem categorias fixas rígidas: a base é sempre a **similaridade semântica**.

---

## 🏗️ Arquitetura

Componentes principais:

- `app.py`  
  Interface web em **Streamlit** com duas abas:
  - **Indexar imagens**: upload de fotos e construção do índice;
  - **Buscar imagens**: busca semântica, escolha do modelo de texto e feedback do usuário.

- `embeddings.py`  
  - Gera embeddings de imagem (CLIP) e de texto (CLIP / multilíngue);
  - Lê categorias opcionais de uma variável de ambiente para classificação grosseira automática.

- `vector_store.py`  
  - Gerencia o **banco vetorial** (ChromaDB);
  - Cria uma collection por modelo (`images_clip_en`, `images_clip_multi`).

- `agents/`  
  - `IndexingAgent`: recebe imagens, salva no disco, gera embeddings e indexa em todos os modelos;
  - `SearchAgent`: dado uma query e um modelo, consulta o índice, combina similaridade + feedback + categoria;
  - `FeedbackAgent`: armazena feedback implícito (cliques) e gera um pequeno *boost* para imagens já aprovadas;
  - `ImageSearchEnvironment`: ambiente compartilhado com log de eventos e estado do índice.

- `scripts/`  
  - `build_index.py`: monta o índice a partir de um CSV (`dataset_imagens.csv`) e imagens em `data/images/`;
  - `evaluate.py`: roda um conjunto de consultas de teste (`consultas_teste.csv`) e calcula métricas (accuracy@1, accuracy@3).

---

## 📂 Estrutura de Pastas

```text
google-photos-local/
├─ app.py
├─ embeddings.py
├─ vector_store.py
├─ requirements.txt
│
├─ agents/
│   ├─ __init__.py
│   ├─ environment.py
│   ├─ feedback_agent.py
│   ├─ indexing_agent.py
│   └─ search_agent.py
│
├─ scripts/
│   ├─ build_index.py
│   └─ evaluate.py
│
└─ data/
    ├─ images/                  
    ├─ datasets/
    │   └─ dataset_imagens.csv
    └─ eval/
        └─ consultas_teste.csv
```

---

## ✅ Requisitos

- Python 3.10+  
- Pip / venv  

Instalação das dependências:

```bash
pip install -r requirements.txt
```

---

## 📊 Dataset de Imagens (`dataset_imagens.csv`)

Arquivo localizado em `data/datasets/dataset_imagens.csv`.

Formato:

```csv
id_imagem,arquivo,descricao_curta,categoria
1,pessoa_01.jpg,crianca sorrindo na praia,pessoa
2,pessoa_02.jpg,homem usando notebook em casa,pessoa
...
```

Campos:

- `id_imagem`: identificador numérico da imagem;
- `arquivo`: nome do arquivo de imagem dentro de `data/images/`;
- `descricao_curta`: texto curto descritivo (usado só como metadado);
- `categoria`: rótulo opcional usado como **metadata** e para possível boost por categoria.

> **Importante:**  
> Todos os arquivos referenciados em `arquivo` devem existir em `data/images/`.  
> Exemplo: `data/images/pessoa_01.jpg`.

---

## 📈 Consultas de Avaliação (`consultas_teste.csv`)

Arquivo em `data/eval/consultas_teste.csv`.

Formato:

```csv
id_consulta,texto_consulta,id_imagem_esperada
1,"smiling child on the beach",1
2,"crianca correndo na areia",20
3,"a man working on a laptop at home",2
...
```

Campos:

- `id_consulta`: identificador da consulta;
- `texto_consulta`: frase em PT/EN a ser buscada;
- `id_imagem_esperada`: `id_imagem` que deveria aparecer como mais relevante.

Esse arquivo é usado por `scripts/evaluate.py` para comparar modelos (`clip_en` vs `clip_multi`).

---

## ⚙️ Instalação e Execução

### 1. Criar ambiente virtual (opcional, mas recomendado)

```bash
python -m venv .venv
source .venv/bin/activate    # Linux/macOS
# ou
.\.venv\Scriptsctivate     # Windows
```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
```

### 3. Preparar as imagens e o CSV

- Coloque suas imagens em: `data/images/`
- Ajuste/complete `data/datasets/dataset_imagens.csv` com:
  - `id_imagem` único por linha;
  - `arquivo` exatamente igual ao nome do arquivo na pasta `images`;
  - `descricao_curta` com um texto curto;
  - `categoria` (opcional, mas usado para análise).

### 4. (Opcional) Construir índice via script

Se quiser montar o índice diretamente a partir do CSV:

```bash
python scripts/build_index.py
```

Esse script:

- lê `dataset_imagens.csv`;
- verifica se o arquivo de imagem existe em `data/images/`;
- gera embeddings e indexa para **todos os modelos** (`clip_en`, `clip_multi`).

### 5. Rodar a interface Streamlit

```bash
streamlit run app.py
```

A interface abre no navegador (por padrão: `http://localhost:8501`).

---

## 🖥️ Uso da Interface

### Aba “🔁 Indexar imagens”

- Faça upload de uma ou mais imagens (`.jpg` / `.jpeg` / `.png`);
- Clique em **“Indexar imagens”**;
- O sistema:
  - salva as imagens em `data/images/`,
  - gera embeddings com o encoder de imagem do CLIP,
  - indexa em todas as collections (`images_clip_en`, `images_clip_multi`).

Abaixo do botão aparecem:

- Quantas imagens foram indexadas neste upload;
- Para cada modelo, quantas imagens existem no índice (contagem do ChromaDB).

Se alguma imagem falhar, aparece uma lista com os arquivos que deram erro.

### Aba “🔍 Buscar imagens”

- Escolha o **modelo de texto**:
  - `CLIP (inglês)` – melhor para consultas em inglês puro;
  - `CLIP Multilíngue` – melhor para consultas em português ou PT/EN misturado.
- Digite uma descrição (exemplos):
  - `criança sorrindo na praia`
  - `a sad cat on a sofa`
  - `prato de comida caseira`
  - `boleto amassado em cima da mesa`
- Ajuste quantos resultados quer ver (1–12);
- Clique em **“Buscar”**.

Para cada resultado, a interface mostra:

- a imagem;
- o nome original (`original_name`);
- a categoria (`category`, se houver);
- o valor de utilidade `U` e seus componentes:
  - `base` = similaridade vetorial;
  - `fb` = boost por feedback (cliques anteriores);
  - `catb` = pequeno bônus se a categoria bater com o tipo de consulta.

Se você clicar em **“👍 Relevante”**:

- o `FeedbackAgent` registra o feedback no ambiente;
- incrementa a contagem daquela imagem;
- em buscas futuras, essa imagem tende a ganhar um pouco mais de prioridade.

---

## 🔍 Avaliação Quantitativa (scripts/evaluate.py)

Para avaliar objetivamente os modelos:

```bash
python scripts/evaluate.py
```

O script:

1. Lê `data/eval/consultas_teste.csv`;
2. Para cada modelo (`clip_en`, `clip_multi`):
   - roda todas as consultas,
   - coleta a lista de ids retornados;
3. Calcula:
   - `accuracy@1` – % de vezes em que a imagem esperada aparece na primeira posição;
   - `accuracy@3` – % de vezes em que a imagem esperada aparece entre os 3 primeiros.

A saída no terminal fica no formato:

```text
>>> Avaliando modelo: CLIP (inglês) – openai/clip-vit-base-patch32 (clip_en)
  accuracy@1 = 0.65
  accuracy@3 = 0.90

>>> Avaliando modelo: CLIP Multilíngue – clip-ViT-B-32-multilingual-v1 (clip_multi)
  accuracy@1 = 0.70
  accuracy@3 = 0.92
```

Isso permite comparar empiricamente os modelos e discutir a **viabilidade** da abordagem.