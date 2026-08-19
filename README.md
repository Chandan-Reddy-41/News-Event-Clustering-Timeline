
# 📰 AI News Event Clustering & Timeline Builder

This project groups news articles into coherent event stories, generates concise summaries for each story, and visualizes how those stories evolve over time in a Streamlit dashboard.

## Overview

An end-to-end Machine Learning pipeline and interactive Streamlit application that ingests multi-source news data, generates dense semantic embeddings, clusters related articles into coherent event stories using time-aware algorithms, and visualizes story evolution over time.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Artifacts-yellow)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-Streamlit-red?style=for-the-badge&logo=streamlit)](https://news-event-clustering-timeline.streamlit.app/)

---

## 📌 Key Features

* **Semantic Multi-Article Clustering**: Leverages SentenceTransformers (`all-MiniLM-L6-v2`) to group semantically similar news articles across disparate publishers into single event threads.
* **Time-Aware Decay Mechanics**: Integrates temporal decay penalties into hierarchical clustering to prevent artificial grouping of temporally distant events with high text similarity.
* **Automated Story Summarization**: Generates narrative summaries and timeline milestones for each detected event cluster.
* **Decoupled Architecture**: Separates codebase execution (GitHub) from heavy model/vector binaries, utilizing dynamic runtime fetching from Hugging Face Model Hub.
* **Interactive Analytics Dashboard**: Filterable Streamlit interface powered by custom Plotly visualizations for evaluating article volume, silhouette cluster scores, and temporal event progressions.

---

## 🚀 Live Demo

**Explore the deployed application:**

👉 https://news-event-clustering-timeline.streamlit.app/

The interactive dashboard allows users to:

- Explore discovered news events
- Track event evolution over time
- Inspect grouped articles
- Evaluate clustering quality
- Explore the underlying clustered dataset
- Filter results by dataset year and news category
- Download filtered data as CSV

---

## 🏗️ Architecture & Data Pipeline

```mermaid
flowchart TD
    %% 1. CONFIGURATION & SOURCES
    subgraph Source ["1. DATA SOURCES & CONFIGURATION"]
        direction TB
        S1["Raw News Dataset"]
        S2["Project Config<br/>(config.yaml)"]
        S3["Streamlit Secrets<br/>(HF_TOKEN / HF_REPO_ID)"]
    end

    %% 2. OFFLINE PROCESSING PIPELINE
    subgraph OfflinePipeline ["2. BATCH PROCESSING PIPELINE (main.py)"]
        direction TB
        P1["Pipeline Orchestrator<br/>(main.py)"]
        P2["Data Cleaning & Normalization"]
        P3["SentenceTransformer<br/>Embedding Generation"]
        P4["Time-Aware<br/>Hierarchical Clustering"]
        P5["Metrics & Quality Evaluation"]
        P6["Artifact Exporter"]

        P1 --> P2 --> P3 --> P4 --> P5 --> P6
    end

    %% 3. ARTIFACT STORAGE LAYER
    subgraph ArtifactStore ["3. ARTIFACT REGISTRY & STORAGE"]
        direction TB
        A1[("Local Artifacts Cache<br/>artifacts/models_joblib")]
        A2[("Hugging Face Hub Registry<br/>Chandan-Reddy/news-event-clustering-artifacts")]
    end

    %% 4. WEB APPLICATION LAYER
    subgraph WebApplication ["4. INTERACTIVE STREAMLIT DASHBOARD"]
        direction TB
        W1["Streamlit Entry Point<br/>(app.py)"]
        W2["Dashboard UI Layout<br/>(app_ui.py)"]
        W3["Interactive Filters<br/>(Year & Category)"]
        W4["Story & Event Explorer"]
        W5["KPI Metrics & Plotly Charts"]

        W1 --> W2
        W2 --> W3
        W2 --> W4
        W2 --> W5
    end

    %% CROSS-LAYER FLOWS
    S1 --> P1
    S2 --> P1

    P6 --> A1
    P6 --> A2

    S3 --> W1
    A1 -.->|1. Load Local| W1
    A2 -->|2. Download if Missing| W1

    %% TRANSPARENT BACKGROUND & PURE WHITE STYLING
    classDef default fill:none,stroke:#FFFFFF,stroke-width:1.5px,color:#FFFFFF;
    
    style Source fill:none,stroke:#FFFFFF,stroke-width:1.5px,color:#FFFFFF;
    style OfflinePipeline fill:none,stroke:#FFFFFF,stroke-width:1.5px,stroke-dasharray: 5 5,color:#FFFFFF;
    style ArtifactStore fill:none,stroke:#FFFFFF,stroke-width:1.5px,color:#FFFFFF;
    style WebApplication fill:none,stroke:#FFFFFF,stroke-width:1.5px,stroke-dasharray: 5 5,color:#FFFFFF;
```

This deployment model keeps the application code on GitHub while retaining large generated binary assets externally on Hugging Face Hub. The dashboard resolves local artifacts first and falls back to remote registry downloads when required.

---

## 📁 Repository Structure

```text
News-Event-Clustering-Timeline/
├── app.py                         # Application entry point for Streamlit UI
├── app_ui.py                      # UI layouts and rendering logic
├── main.py                        # Pipeline orchestration script (Ingestion to Export)
├── config.py                      # Central configuration parser
├── config.yaml                    # System configuration & hyperparameters
├── requirements.txt               # Pinned project dependencies
├── src/
│   ├── clustering.py              # Time-aware agglomerative clustering algorithms
│   ├── data_loader.py             # Dataset parsing and schema normalization
│   ├── embedder.py                # Embedding matrix generation & local caching
│   ├── evaluator.py               # Cluster validation and metric calculation
│   ├── embedding_diagnostic.py    # Vector space diagnostics and sanity checks
│   ├── tune_hyperparameters.py    # Hyperparameter optimization workflow
│   └── visualiser.py              # Interactive Plotly chart builders
├── tests/
│   └── test_config_paths.py       # Configuration and path handling unit tests
├── data/                          # Data directory (Ignored in Git)
│   ├── raw/                       # Source raw datasets
│   └── processed/                 # Intermediate outputs
├── artifacts/                     # Model registry directory (Ignored in Git)
│   ├── embeddings/                # Cached vector matrices (.npy)
│   ├── hyperparameters/           # Model tuning outputs (.json)
│   └── models_joblib/             # Production joblib bundles and evaluation metrics
├── .streamlit/
│   ├── config.toml                # Streamlit theme and page settings
│   └── secrets.toml.example       # Template for environment secrets
├── PROJECT_REPORT.md              # Full project report
└── README.md                      # Project documentation

```

---

## 🗄️ Model & Artifact Registry

Heavy model binaries, matrix files, and evaluation outputs are version-controlled outside Git. Missing artifacts are fetched dynamically at runtime via Hugging Face Hub:

| Artifact Name | Format | Purpose | Storage Location |
| --- | --- | --- | --- |
| `model_YYYY.joblib` | Serialized Bundle | Clustered news records & UI dataset | Hugging Face Hub / Local Cache |
| `metrics_YYYY.json` | JSON Report | Silhouette scores & quality metrics | Hugging Face Hub / Local Cache |
| `embeddings_YYYY.npy` | NumPy Matrix | Dense vector representations (384-d) | Hugging Face Hub / Local Cache |
| `best_hyperparameters.json` | JSON Config | Optimized decay parameters & thresholds | Local Config |

---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Environment

```bash
git clone [https://github.com/your-username/News-Event-Clustering-Timeline.git](https://github.com/your-username/News-Event-Clustering-Timeline.git)
cd News-Event-Clustering-Timeline

# Create virtual environment
python -m venv .venv

# Activate environment
# Linux / macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

```

* **Run Full Processing Pipeline Locally**
*Ingests raw data from `data/raw/`, generates embeddings, and builds new artifacts:*
```bash
python main.py
```

*  **Run Streamlit Dasboard**
*run dasboard `app.py`:*
```bash
streamlit run app.py
```
 
* **Run to Tune the Hyperprameter**
*run to improve the score:*
```bash
tune_hyperparameters.py
```

---

## 📊 Benchmarks & Technical Metrics

| Metric | Measured Value | Description / Context |
| --- | --- | --- |
| **Embedding Engine** | `all-MiniLM-L6-v2` | 384-dimensional sentence vectors |
| **Clustering Algorithm** | Time-Aware Hierarchical | Distance thresholding + exponential time decay |
| **Silhouette Score** | `0.0411 - 0.0789` | Evaluated across dynamic temporal news windows |
| **Dashboard Boot Latency** | `< 10s` | Accelerated via `@st.cache_resource` loading |
| **Memory Footprint** | `< 600 MB` | Optimized for free-tier Cloud hosting |

---

## ⚙️ Central Configuration (`config.yaml`)

Core pipeline behavior is dynamically loaded via `config.py`. Key adjustable hyper-parameters in `config.yaml` include:

```yaml
project:
  name: "News Event Clustering & Timeline Builder"
  target_years: [2018, 2019, 2020, 2021, 2022]

model:
  sentence_transformer_model: "all-MiniLM-L6-v2"
  batch_size: 64
  normalize_embeddings: true

pipeline:
  default_target_year: 2022
  time_decay_alpha: 0.35
  time_decay_tau_days: 7.0

```

## Notes

- The dashboard depends on the prebuilt artifacts in artifacts/models_joblib.
- The full pipeline can be memory-intensive for large datasets.
- The project includes a small regression test for configuration path handling under tests/.

---

## 📄 License & Contribution

Distributed under the [MIT License](https://www.google.com/search?q=LICENSE). Contributions, bug reports, and feature requests are welcome via GitHub Pull Requests.
