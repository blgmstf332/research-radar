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
    B --> H[PostgreSQL]
    C --> H
    D --> H
    H --> E
```

- **Data:** Python, Pandas, NumPy; 1,500-topic catalog, separately sampled keywords, historical coverage 2016–2025.
- **Models:** Random Forest for broad topics (V6), Extra Trees for specific keywords (V8); V7 Random Forest retained for comparison. Logistic Regression, Histogram Gradient Boosting and simple trend baselines were evaluated. LightGBM was not available in the final experiment.
- **Explainability:** SHAP/Shapley feature contributions and a rule-based interpretation layer; the score is not a calibrated probability.
- **Database:** PostgreSQL for topic and keyword catalogs, historical publication counts, citation features and saved model predictions.
- **Backend:** FastAPI REST API integrated with PostgreSQL using Psycopg 3. Database access is managed through a dedicated connection module and repository functions. Local model artifacts and selected CSV-based feature preparation and validation routines are retained.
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

- `src/api/`: API routes, inference services and PostgreSQL access
- `src/ingestion/`: OpenAlex data collection and query resolution
- `src/features/`, `src/data_processing/`: feature engineering and cleaning
- `src/ml/`: training, evaluation and explanation code
- `frontend/`: React application
- `database/`: PostgreSQL schema, migrations, imports and validation
- `data/samples/`: small sample datasets; `data/raw/` and `data/processed/`: local data
- `models/`: local trusted trained artifacts
- `tests/`: automated tests
- `scripts/`, `docs/`: experiments and documentation (where applicable)

## PostgreSQL integration

The active FastAPI services have been integrated with PostgreSQL to reduce runtime dependency on CSV files and provide structured, relational data access.

The integration preserves the existing machine learning models, prediction thresholds, explainability algorithms and frontend implementation.

### Implemented features

- PostgreSQL schema migration for V6, V7 and V8 data.
- Topic and keyword catalog storage.
- Historical publication and citation data storage.
- Model feature and saved prediction storage.
- Primary key, foreign key and index structures.
- FastAPI database connection management using Psycopg 3.
- Repository-based SQL queries.
- CSV-to-PostgreSQL data import scripts.
- Database connection and data validation scripts.
- PostgreSQL integration for saved topic and keyword predictions.
- PostgreSQL integration for selected dynamic research operations.
- Preservation of existing model training and evaluation workflows.

### Database structure

| Table | Description |
| --- | --- |
| `topics` | Research topic catalog |
| `topic_year_counts` | Annual topic publication counts |
| `topic_year_features` | Annual topic model features |
| `topic_year_citations` | Topic citation features |
| `topic_predictions_v6` | Saved V6 topic predictions |
| `keywords` | Research keyword catalog |
| `keyword_year_counts` | Annual keyword publication counts |
| `keyword_year_features` | Keyword feature and citation data |
| `keyword_predictions_v7` | Saved V7 keyword predictions |
| `keyword_predictions_v8` | Saved V8 keyword predictions |
| `works` | Publication records retained from the previous database |
| `topic_year_scores` | Historical V5 topic scores |

Existing V5 data is retained for compatibility and historical use.

### PostgreSQL integration files

- `database/migration_v6_v8.sql`: database schema migration
- `database/import_data_v6_v8.py`: CSV-to-PostgreSQL data import
- `database/test_connection.py`: database connection test
- `database/validate_postgresql.py`: CSV and database data comparison
- `src/api/database.py`: database connection management
- `src/api/repository.py`: reusable database query functions

See [database setup](database/README.md) for database configuration, migration, import and validation instructions.

## Local setup (Windows PowerShell)

Python 3.13, Node.js and PostgreSQL are required to run the integrated application. The requirements files retain the project's specified ML library versions.

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

### Environment configuration

Create a local `.env` file using `.env.example` as a template.

```dotenv
OPENALEX_API_KEY=your_key

DB_HOST=localhost
DB_PORT=5432
DB_NAME=researchradar
DB_USER=postgres
DB_PASSWORD=your_database_password
```

Replace the example values with your local configuration.

Do not commit API keys, database passwords or the `.env` file.

### PostgreSQL setup

1. Install PostgreSQL and start the database server.
2. Create or restore the `researchradar` database.
3. Configure the database connection variables in `.env`.
4. Apply the required base schema and V6/V7/V8 migration.
5. Ensure that the required local CSV datasets are available.
6. Import the data into PostgreSQL.
7. Run the database connection and validation scripts.

Follow the detailed instructions in [database/README.md](database/README.md).

The database must be initialized and populated before starting the integrated FastAPI backend.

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

The sample catalog/count CSVs in `data/samples/` also need to be present. Historical training and database import may need additional local inputs.

Dynamic V6 topic prediction and citation parity validation also require the historical citation sample files under:

```text
data/raw/work_details_v6/sample_100/
```

These files must be obtained separately from the project maintainer.

Do not upload raw publication dumps, database backups, API credentials or virtual environments to GitHub. No actual database credentials are included in this documentation.

### Run

Backend (project root):

```powershell
python -m uvicorn src.api.main:app --reload
```

API: http://127.0.0.1:8000

Swagger: http://127.0.0.1:8000/docs

Frontend (separate terminal):

```powershell
cd frontend
npm ci
npm run dev
```

If the lockfile is missing, use `npm install` instead of `npm ci`.

Dashboard: http://localhost:5173

## Tests and validation

### Database connection test

From the repository root:

```powershell
python -m database.test_connection
```

### Database validation

```powershell
python -m database.validate_postgresql
```

### Backend automated tests

```powershell
python -m pytest tests/ -q
```

The explicit `tests/` path prevents standalone ingestion scripts from being collected as automated tests.

### Frontend production build

```powershell
cd frontend
npm run build
```

A Vite chunk-size warning does not indicate a failed build. Run API tests with the required local data and PostgreSQL database available.

### V6 citation parity test

From the repository root:

```powershell
python -m src.ingestion.researchradar_new_topic_v6 --self-test
```

The required historical citation sample files must be available before running this test.

### Integration validation results

| Test | Result |
| --- | --- |
| PostgreSQL connection | Passed |
| CSV-to-PostgreSQL data comparison | 11/11 passed |
| Backend automated tests | 15/15 passed |
| Frontend production build | Passed |
| V6 citation parity | 35 topics, 0 mismatches |
| V6 saved topic predictions | Passed for tested cases |
| V7 saved keyword predictions | Passed for tested cases |
| V8 saved keyword predictions | Passed for tested cases |
| Dynamic V6 topic predictions | Passed for tested cases |
| Dynamic V8 keyword predictions | Passed for tested cases |
| SHAP explanations | Passed for tested cases |
| Frontend research and prediction workflows | Passed for tested cases |

### Compatibility notes

- Existing model training, evaluation and explainability algorithms were preserved.
- Selected CSV dependencies remain in model feature preparation, saved V6/V7 SHAP explanations and citation parity validation.
- Dynamic OpenAlex queries continue to use the live OpenAlex API. Live publication counts may differ from historical dataset snapshots.
- Dynamic V6 validation requires the historical citation sample files.
- Local integration tests were completed with some ML library versions differing from the pinned requirements.
- In particular, the local scikit-learn version differed from the version used to serialize the trained models. This may affect model compatibility and should be verified in the intended deployment environment.
- SHAP explanations were successfully generated using the existing Python TreeSHAP fallback.
- The frontend production build completed successfully with a JavaScript chunk-size warning.
- Existing npm dependency security warnings were observed during local setup and were not addressed as part of the PostgreSQL integration.
- Full old-versus-new API response parity, clean-environment installation and deployment performance have not yet been fully verified.

## Historical experiments

- `ResearchRadar_Top50.py`
- `scripts/ResearchRadar_V8_Final.py`
- `scripts/analyze_sample.py`
- `scripts/audit_v7_mean_reversion.py`
- `scripts/researchradar_v6_diagnose.py`
- `scripts/researchradar_v6_feature_audit.py`

Run scripts from the repository root. `ResearchRadar_V8_Final.py` is a historical training/activation installer, not a routine startup command; rerunning it against the current UI may fail or replace code. Use `src/ml/` for ongoing model development. Old detailed experiment outputs may be regenerated from their corresponding source scripts; summary metrics, active model files, and raw/training inputs are retained.

## Next steps

- Continued model evaluation and improvements using honest time-aware tests.
- Migration of remaining runtime CSV dependencies where appropriate.
- Full API response parity verification.
- Clean-environment installation and dependency compatibility verification.
- PostgreSQL query performance optimization and deployment preparation.
- Reproducible distribution of required local artifacts.

Data source: [OpenAlex](https://openalex.org/).
