<h1 align="center">Distilled RAG System for AWS Documentation</h1>

<p align="center">
  <b>An end-to-end Retrieval-Augmented Generation pipeline powered by a distilled student model.</b><br/>
  Smaller. Faster. Self-hosted. Built for real-world AWS Q&amp;A.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.13-blue.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.10-ee4c2c.svg">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.128-009688.svg">
  <img alt="Gradio" src="https://img.shields.io/badge/Gradio-6.5-f97316.svg">
  <img alt="Weaviate" src="https://img.shields.io/badge/Weaviate-vector%20db-green.svg">
  <img alt="MLflow" src="https://img.shields.io/badge/MLflow-tracking-0194e2.svg">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey.svg">
</p>

---

## Overview

This project is a complete **applied-ML pipeline** that demonstrates how to take a heavy teacher LLM and distill it into a compact student model that runs cheaply on CPU, while keeping retrieval quality high.

The system ingests the **AWS documentation**, embeds it into a vector database, uses a large teacher model to generate a synthetic Q&amp;A dataset, trains a smaller student model on it, and finally serves the student through a FastAPI backend with a Gradio frontend. Every run is tracked through MLflow.

The goal is to show that you don't need a giant model to answer domain-specific questions — a well-prepared **RAG + distillation** stack often beats a much larger zero-shot baseline at a fraction of the cost.

---

## Highlights

| Metric                     | Result                |
|----------------------------|-----------------------|
| Inference latency          | **~60% lower** vs. teacher |
| Model size                 | **~54% smaller** vs. teacher |
| Semantic relevance score   | **~0.90** maintained  |
| Retrieval backend          | Weaviate + MiniLM-L6  |
| Stack                      | Full-stack, monitored, containerizable |

---

## Architecture

<p align="center">
  <img width="482" height="541" alt="System architecture" src="https://github.com/user-attachments/assets/74e8d1cd-0ed2-465e-a370-7b806fd251d4" />
</p>

The pipeline flows top-to-bottom: AWS docs are downloaded, cleaned, and chunked, then embedded with MiniLM and stored in Weaviate. A teacher LLM grounded on retrieved context generates a synthetic Q&amp;A dataset, which is used to distill a smaller student model. The student is then served behind FastAPI and a Gradio UI, with MLflow tracking metrics across the loop.

---

## Tech Stack

- **Language:** Python 3.13
- **Modeling:** PyTorch, HuggingFace Transformers, PEFT, TRL, Accelerate
- **Retrieval:** Weaviate, Sentence-Transformers (`all-MiniLM-L6-v2`), LangChain
- **Serving:** FastAPI + Uvicorn (backend), Gradio (frontend)
- **Tracking:** MLflow
- **Tooling:** `uv`, Docker

---

## Project Structure

```
model_distillation/
├── backend/                  # FastAPI inference service
│   ├── app.py                # API entrypoint (POST /ask)
│   └── inference.py          # Student-model loader + answer generator
├── frontend/
│   └── app.py                # Gradio chat UI
├── ingestion/                # Doc download, cleaning, chunking, embedding
│   ├── download_docs.py
│   ├── preprocess.py
│   ├── chunk_documents.py
│   ├── insert_all_chunks.py
│   └── test_retrieval.py
├── rag_teacher/              # RAG pipeline using the teacher model
│   ├── retrieve_context.py
│   ├── teacher_model.py
│   ├── rag_pipeline.py
│   └── rag_student_pipeline.py
├── distillation/             # Dataset synthesis + student training
│   ├── generate_dataset.py
│   ├── student_model.py
│   └── config.yaml
├── evaluation/               # Latency + relevance benchmarks
│   ├── latency_benchmark.py
│   └── relavence_score.py
├── configs/                  # Centralized YAML configs
│   ├── model_config.yaml
│   ├── rag_config.yaml
│   └── paths.yaml
├── models/aws_student_model/ # Trained student weights
├── data/                     # Raw + processed AWS docs
├── mlflow.db                 # MLflow tracking store
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python **3.13+**
- [`uv`](https://github.com/astral-sh/uv) package manager (recommended) or `pip`
- Docker (for Weaviate)
- [Ollama](https://ollama.com/) (for running the teacher model locally)
- ~4 GB free RAM for inference, ~8 GB recommended for distillation

### 1. Clone the repository

```bash
git clone https://github.com/Tejeswar011/Distilled-RAG-System-For-AWS-Documentations.git
cd Distilled-RAG-System-For-AWS-Documentations
```

### 2. Create the environment

Using `uv` (recommended):

```bash
uv venv
uv sync
```

Or with classic `pip`:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate             # Windows
pip install -r requirements.txt
```

### 3. Start the teacher model (Ollama)

```bash
ollama run mistral
```

### 4. Start the vector database

```bash
docker run -d \
  --name weaviate \
  -p 8080:8080 \
  -e QUERY_DEFAULTS_LIMIT=25 \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
  -e DEFAULT_VECTORIZER_MODULE=none \
  -e PERSISTENCE_DATA_PATH="/var/lib/weaviate" \
  semitechnologies/weaviate:latest
```

Verify it's up:

```bash
python ingestion/test_weaviate_connection.py
```

### 5. Ingest the AWS docs

```bash
python ingestion/download_docs.py
python ingestion/preprocess.py
python ingestion/chunk_documents.py
python ingestion/insert_all_chunks.py
```

### 6. (Optional) Re-run distillation

Skip this step if you just want to serve the bundled student model in `models/aws_student_model`.

```bash
python distillation/generate_dataset.py   # synthesize Q&A pairs with the teacher
python distillation/student_model.py      # fine-tune the student
```

### 7. Launch MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

### 8. Start the API

```bash
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the interactive Swagger UI.

### 9. Start the UI

In a new terminal:

```bash
python frontend/app.py
```

Open the Gradio URL printed in the terminal (usually [http://127.0.0.1:7860](http://127.0.0.1:7860)).

---

## API Usage

Once the backend is running, you can hit it directly:

```bash
curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What is Amazon S3 block public access?"}'
```

Sample response:

```json
{
  "answer": "Amazon S3 Block Public Access provides settings for access points, buckets, and accounts to help you manage public access to your data..."
}
```

### Example questions

- *What is Amazon S3 block public access?*
- *What are the main EC2 instance families and when should I use each?*
- *What is AWS Lambda used for?*
- *How does IAM differ from resource-based policies?*

---

## Configuration

All tunable knobs live in [`configs/`](configs/) — no code changes required.

| File                | Purpose                                                  |
|---------------------|----------------------------------------------------------|
| `model_config.yaml` | Student model path, device, `max_new_tokens`, temperature |
| `rag_config.yaml`   | Retrieval `top_k`, embedding model, generation params     |
| `paths.yaml`        | Centralized paths for models, data, vector DB, logs       |

Example (`configs/model_config.yaml`):

```yaml
model:
  name: aws_student_model
  path: models/aws_student_model
  max_new_tokens: 150
  temperature: 0.7
  device: cpu
```

---

## Evaluation

Two benchmarks ship with the repo and log directly to MLflow:

```bash
python evaluation/latency_benchmark.py   # measures teacher vs. student latency
python evaluation/relavence_score.py     # cosine similarity vs. ground truth
```

Tracked metrics:

- **Latency** (per-query, p50 / p95)
- **Model size** (on disk)
- **Semantic relevance** (sentence-embedding cosine similarity)
- **Answer length** (sanity check for collapse / verbosity)

---

## Roadmap

- [ ] GPU inference path with batched decoding
- [ ] 8-bit / 4-bit quantization for sub-second responses
- [ ] FAISS-backed retrieval as a lighter alternative to Weaviate
- [ ] API authentication + rate limiting
- [ ] Dockerfile + `docker-compose.yml` for one-command deploy
- [ ] Kubernetes manifests + Helm chart

---

## Contributing

Contributions are welcome. If you'd like to propose a change:

1. Fork the repo and create a feature branch (`git checkout -b feat/my-feature`).
2. Make your changes with clear commit messages.
3. Run the evaluation scripts and include before/after metrics in the PR.
4. Open a pull request describing **what** changed and **why**.

For larger changes, please open an issue first to discuss scope.

---

## Author

**N Tejeswar Reddy**
B.Tech (Final Year) — AI / ML Enthusiast

If this project helped you, a star on the repo means a lot.

---

## License

Released under the [MIT License](LICENSE).
