# ResearchRadar

**Academic Research Trend Detection and Forecasting**

ResearchRadar uses OpenAlex publication and citation history to identify research topics with potential for future growth. It combines data ingestion, feature engineering, machine learning, explainable predictions and an interactive web dashboard. The current forecast uses historical features through 2025 to score 2026 candidates.

## Architecture

```mermaid
flowchart LR
    A[OpenAlex API] --> B[Data ingestion and cleaning]
    B --> C[Feature engineering]
    C --> D[ML models]
    D --> E[FastAPI]
    E --> F[React dashboard]
    D --> G[Shapley explanations]
    G --> E
    B --> H[PostgreSQL infrastructure]
    H -. Integration planned .-> E
```

- **Data:** Python, Pandas, NumPy; 1,500-topic catalog, separately sampled keywords, historical coverage 2016–2025.
- **Models:** Random Forest for broad topics (V6), Extra Trees for specific keywords (V8); V7 Random Forest retained for comparison. Logistic Regression, Histogram Gradient Boosting and simple trend baselines were evaluated. LightGBM was not available in the final experiment.
- **Explainability:** SHAP/Shapley feature contributions and a rule-based interpretation layer; the score is not a calibrated probability.
- **Backend:** FastAPI REST API; currently reads prepared CSV and local model artifacts. PostgreSQL schema and import scripts exist; integration with the active API is planned.
- **Frontend:** React, TypeScript, Tailwind CSS, Recharts, Vite; topic search, historical charts, forecast explanations and ranked candidates.

## Model evaluation

V8 predicts whether next-year publications exceed the highest count of the preceding three years by at least 10% and at least 5 publications. It does not predict exact publication counts or establish scientific novelty. Evaluation uses chronological rolling splits, plus a separate keyword group held out from evaluation training.

| Metric (new V8 target) | V7 | V8 |
| --- | ---: | ---: |
| Development 2021–2023 mean Average Precision | 0.3009 | 0.4777 |
| 2024 known-catalog Precision@20 | 75% | 85% |
| 2024 held-out-keyword Precision@20 | 50% | 70% |
| 2024 held-out-keyword Average Precision | 0.5462 | 0.6829 |
| 2024 held-out-keyword Precision | 56.25% | 73.33% |
| 2024 held-out-keyword Recall | 25.71% | 31.43% |

The 2024 feature-year evaluation uses 2025 outcomes and is retrospective. V8 passed 8 of 9 predefined activation criteria; the known-catalog AP was 0.6876 versus 0.6989 for the simple trend rule. It was manually selected because of the other improvements. These are not accuracy percentages or guarantees for 2026. Catalog selection, retrospective OpenAlex updates and limited citation samples constrain generalization. See [docs/V8_Methodology.md](docs/V8_Methodology.md) for methodology.

## Repository layout

- `src/api/`: API routes and inference services
- `src/ingestion/`: OpenAlex data collection and query resolution
- `src/features/`, `src/data_processing/`: feature engineering and cleaning
- `src/ml/`: training, evaluation and explanation code
- `frontend/`: React application
- `database/`: PostgreSQL schema, imports and validation
- `data/samples/`: small sample datasets; `data/raw/` and `data/processed/`: local data
- `models/`: local trusted trained artifacts
- `tests/`: automated tests
- `scripts/`, `docs/`: experiments and documentation (where applicable)

## Local setup (Windows PowerShell)

Python 3.13 and Node.js are needed to reproduce the current environment. The ML library versions are pinned to the versions in the tested local environment. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

Create a local `.env` with `OPENALEX_API_KEY=your_key` for live OpenAlex queries. Do not commit keys. See [database setup](database/README.md) for PostgreSQL; a driver and API integration may be required separately.

### Required local model/data files

The following deployment and development artifacts are kept outside normal Git tracking; a fresh clone alone is not sufficient for all predictions. Obtain these from the project maintainer through a trusted team handoff and keep the relative paths. Never load untrusted joblib/pickle files.

- `models/v6_experts_2026_with2024_candidate.joblib`
- `models/v7_keyword_rf_2026_candidate.joblib`
- `models/v8_keyword_final.joblib`
- `data/processed/v6_experts_2026_with2024_candidate.csv`
- `data/processed/keyword_v7_predictions_2026.csv`
- `data/processed/v8_final/active_predictions_2026.csv`
- `data/processed/topic_year_features_v4_1500_citations.csv`
- `data/processed/keyword_citation_features_v7.csv`
- `data/processed/keyword_citation_features_v7_2025.csv`

The sample catalog/count CSVs in `data/samples/` also need to be present. Historical training and database import may need additional local inputs. Do not upload raw publication dumps, API credentials or virtual environments to GitHub. No database credentials are included here.

### Run

Backend (project root):

```powershell
python -m uvicorn src.api.main:app --reload
```

API: http://127.0.0.1:8000 · Swagger: http://127.0.0.1:8000/docs

Frontend (separate terminal):

```powershell
cd frontend
npm ci
npm run dev
```

If the lockfile is missing, use `npm install` instead of `npm ci`.

Dashboard: http://localhost:5173

### Tests

```powershell
python -m pytest -q
cd frontend
npm run build
```

A Vite chunk-size warning does not indicate a failed build. Run API tests with the required local data available.

## Historical experiments

- `ResearchRadar_Top50.py`
- `scripts/ResearchRadar_V8_Final.py`
- `scripts/analyze_sample.py`
- `scripts/audit_v7_mean_reversion.py`
- `scripts/researchradar_v6_diagnose.py`
- `scripts/researchradar_v6_feature_audit.py`

Run scripts from the repository root. `ResearchRadar_V8_Final.py` is a historical training/activation installer, not a routine startup command; rerunning it against the current UI may fail or replace code. Use `src/ml/` for ongoing model development. Old detailed experiment outputs may be regenerated from their corresponding source scripts; summary metrics, active model files, and raw/training inputs are retained.

## Next steps

- PostgreSQL integration with the active FastAPI services.
- Continued model evaluation and improvements using honest time-aware tests.
- End-to-end verification and reproducible distribution of required local artifacts.

Data source: [OpenAlex](https://openalex.org/).
