# 🛡️ Network Intrusion Detection System (NIDS) with XAI

An end-to-end **Network Intrusion Detection System** that combines a Random Forest classifier with **SHAP-based explainability** and a **Groq LLM** to provide analyst-friendly explanations of network traffic predictions. Built with FastAPI, Streamlit, and Docker.

---

## 🧠 How It Works

```
CSV Upload / Network Traffic Input
            │
            ▼
     FastAPI /explanation
            │
            ▼
   Random Forest Classifier
   (trained on UNSW-NB15 dataset)
            │
      ┌─────┴─────┐
      ▼           ▼
   Prediction   SHAP Values
   (Normal /    (Feature
    Attack)      Contributions)
      └─────┬─────┘
            ▼
    Groq LLM (LLaMA 3.1 8B)
    Cybersecurity Explanation
            │
            ▼
   Streamlit Dashboard
   (Prediction + SHAP plot + LLM explanation)
```

---

## 🏗️ Architecture

### Models
| Component | Details |
|---|---|
| Classifier | Random Forest (GridSearchCV optimized) |
| Explainability | SHAP TreeExplainer + Waterfall plot |
| LLM | LLaMA 3.1 8B via Groq API |
| Scaler | StandardScaler (pre-fitted) |

### Dataset
- **UNSW-NB15** — a realistic network traffic dataset with both normal and attack traffic
- Binary classification: `Normal (0)` vs `Attack (1)`
- 39 network traffic features

---

## 📁 Project Structure

```
NIDS/
├── backend/
│   └── api.py                  # FastAPI app with /explanation endpoint
├── common/
│   ├── ai_llm.py               # Groq LLM chain setup
│   ├── shap_dash.py            # SHAP explainer + waterfall plot + Pydantic schema
│   ├── wrapper.py              # Combines SHAP + LLM into one response
│   ├── prepocess.py            # Data preprocessing with StandardScaler
│   └── random_forest.py        # Model training with GridSearchCV
├── frontend/
│   └── dashboard_st.py         # Streamlit dashboard
├── models/
│   ├── random_best.pkl         # Trained Random Forest model
│   └── scaler.pkl              # Pre-fitted StandardScaler
├── dataset/
│   └── UNSW_NB15_training.csv  # Training dataset
├── config.yml                  # Paths and hyperparameters
├── Pipfile                     # Python dependencies
├── dockerfile                  # Docker build
└── docker-compose.yaml         # Multi-service orchestration
```

---

## 🚀 Getting Started

### Prerequisites
- Docker & Docker Compose
- Groq API key

### Environment Setup

Create a `.env` file in the root directory:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### Run with Docker Compose

```bash
docker-compose up --build
```

- **Backend API**: `http://localhost:8000`
- **Frontend Dashboard**: `http://localhost:8501`
- **API Docs (Swagger)**: `http://localhost:8000/docs`

### Run Locally (without Docker)

```bash
# Install dependencies
pipenv install
pipenv shell

# Start backend
uvicorn backend.api:app --host 0.0.0.0 --port 8000

# Start frontend (in a separate terminal)
streamlit run frontend/dashboard_st.py --server.port 8501
```

---

## 📡 API

### `POST /explanation`

Accepts a network traffic sample and returns a prediction, SHAP values, and an LLM-generated explanation.

**Request body** (39 network traffic features):
```json
{
  "dur": 0.12,
  "spkts": 8,
  "dpkts": 6,
  "sbytes": 720,
  "rate": 116.67,
  "sttl": 64,
  ...
}
```

**Response:**
```json
{
  "pred": "Normal",
  "answer": "The model classified this traffic as Normal. The most influential features were...",
  "plot": "<base64 encoded PNG of SHAP waterfall plot>"
}
```

---

## 🖥️ Frontend

The Streamlit dashboard (`frontend/dashboard_st.py`) allows analysts to:

1. **Upload a CSV** file of network traffic samples
2. **Preview** the dataset and select a row by index
3. **Analyze** the selected row — get a prediction, SHAP waterfall plot, and LLM explanation

---

## 🔁 Model Training

To retrain the model from scratch:

```bash
# Step 1: Preprocess data and fit scaler
python common/prepocess.py

# Step 2: Train Random Forest with GridSearchCV
python common/random_forest.py
```

Training config in `config.yml`:
```yaml
model:
  scaler: "models/scaler.pkl"
  random_forest: "models/random_best.pkl"

ai:
  temperature: 0.8
  name: "llama-3.1-8b-instant"
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| ML Model | Scikit-learn Random Forest |
| Explainability | SHAP (TreeExplainer + Waterfall) |
| LLM | Groq (LLaMA 3.1 8B) |
| LLM Framework | LangChain + LangChain-Groq |
| Frontend | Streamlit |
| Containerization | Docker + Docker Compose |
| Data Validation | Pydantic |

---

## 📄 License

MIT