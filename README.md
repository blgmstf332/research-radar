# ResearchRadar

**Which research topics are likely to grow next year?** ResearchRadar collects publication and citation history from [OpenAlex](https://openalex.org/), trains machine learning models on it, and shows ranked, explained 2026 candidates in a web dashboard.

> **Türkçe özet:** ResearchRadar, OpenAlex'teki yayın ve atıf geçmişini kullanarak gelecek yıl yükselmesi beklenen araştırma konularını ve anahtar kelimeleri sıralayan bir veri madenciliği projesidir. Veri toplama, özellik mühendisliği, makine öğrenmesi, SHAP açıklamaları, PostgreSQL, FastAPI ve React katmanlarından oluşur. Skorlar sıralama içindir; olasılık veya kesin gelecek bilgisi değildir.

Term project for the Data Mining (Veri Madenciliği) course. The dashboard interface is in Turkish.

![ResearchRadar dashboard overview](docs/screenshots/overview.png)

| 2026 candidates in Computer Science | Why did the model decide this? (SHAP) |
| --- | --- |
| ![Top rising Computer Science topics](docs/screenshots/cs-rising.png) | ![SHAP explanation of one topic score](docs/screenshots/shap.png) |

## What it does

- **Search:** enter a topic, keyword or full paper title and see its publication history for 2016–2025.
- **Forecast:** rank 1,497 research topics and 335 keywords by their 2026 growth signal.
- **Rising lists:** top 10 candidates for Computer Science and for all fields.
- **Explain:** see which features pushed each score up or down.

## How it works

```mermaid
flowchart LR
    A[OpenAlex API] --> B[Data collection and cleaning]
    B --> C[Feature engineering]
    C --> D[ML models]
    B --> E[(PostgreSQL)]
    C --> E
    D --> E
    E --> F[FastAPI]
    D --> G[SHAP explanations]
    G --> F
    F --> H[React dashboard]
```

| Layer | Technology |
| --- | --- |
| Data | Python, Pandas, NumPy, OpenAlex API |
| Machine learning | scikit-learn, SHAP |
| Database | PostgreSQL, Psycopg 3 |
| Backend | FastAPI |
| Frontend | React, TypeScript, Tailwind CSS, Recharts, Vite |

## Models

Two models are active. They answer different questions, so their scores must not be compared with each other.

| | V6 Topic | V8 Keyword |
| --- | --- | --- |
| Scores | Broad OpenAlex topics | Specific OpenAlex keywords |
| Algorithm | Two routed Random Forests | Extra Trees |
| Predicts | Next-year growth is positive and at least 5 points above the domain median | Next-year publications exceed the 3-year peak by at least 10% and at least 5 publications |

V7 (Random Forest, keywords) is kept only for comparison.

### Results on 2025

For this test, both recipes were rebuilt using only outcomes known before 2025, then compared with what actually happened in 2025.

| Test set | Method | Precision | Recall | Macro-F1 | Average Precision | Precision@20 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1,497 topics | **V6** | 45.1% | 36.3% | 0.575 | 0.462 | 90% |
| | Trend slope baseline | – | – | – | 0.456 | 75% |
| 256 known keywords | **V8** | 72.7% | 33.8% | 0.547 | 0.688 | 85% |
| | Trend rule baseline | 68.2% | 31.7% | 0.522 | 0.699 | 80% |
| 75 held-out keywords | **V8** | 73.3% | 31.4% | 0.580 | 0.683 | 70% |
| | Trend rule baseline | 53.3% | 22.9% | 0.490 | 0.626 | 60% |

**How to read this:**

- The top of each list is the most reliable part. Both models miss about two thirds of the items that actually rise.
- The Average Precision differences from the simple trend baselines are not statistically significant, and on known keywords the trend rule scores slightly higher. V8 met 8 of its 9 predefined activation criteria and was selected manually.
- The test is retrospective. 2025 had already been inspected during V8 development, and OpenAlex data can change over time.
- The model files in `models/` were later trained with 2025 outcomes as well, so testing those files on 2025 would give misleadingly high results.
- Scores are for ranking. They are not calibrated probabilities, and SHAP values do not show cause and effect.

Reproduce the table with `python -m src.ml.evaluate_2025_holdout` (needs the local data files described below). More detail: [V8 methodology](docs/V8_Methodology.md).

## Run it locally

You need Python 3.13, Node.js 20.19+ or 22+, and PostgreSQL. Commands are for Windows PowerShell.

> **Data files:** a fresh clone includes the trained models and sample data, but not the processed CSV files in `data/processed/`. The database import and the forecasts need them. They can be requested from the project maintainer; the list is in [database/README.md](database/README.md).

**1. Install**

```powershell
git clone https://github.com/blgmstf332/research-radar.git
cd research-radar
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

Fill in `.env` with your own OpenAlex API key and PostgreSQL password. This file is ignored by Git.

**2. Set up the database** by following [database/README.md](database/README.md) (in Turkish).

**3. Start the backend**

```powershell
python -m uvicorn src.api.main:app --reload
```

API documentation: http://127.0.0.1:8000/docs

**4. Start the frontend** in a second terminal

```powershell
cd frontend
npm ci
npm run dev
```

Dashboard: http://127.0.0.1:5173

## Tests

```powershell
python -m pytest
cd frontend
npm run build
```

Tests that read saved data need the populated PostgreSQL database.

## Repository layout

| Folder | Contents |
| --- | --- |
| `src/ingestion/` | OpenAlex data collection |
| `src/data_processing/`, `src/features/` | Cleaning and feature engineering |
| `src/ml/` | Training, evaluation and explanations, including earlier experiments |
| `src/api/` | FastAPI routes and database access |
| `frontend/` | React dashboard |
| `database/` | PostgreSQL schema, import and validation |
| `models/` | Trained V6, V7 and V8 models |
| `data/samples/` | Sample catalogs and yearly counts |
| `scripts/` | One-off diagnostic scripts |
| `tests/` | Automated backend tests |

## Limitations

- Topics are a sample of 1,500, not all of OpenAlex, and the keyword catalog is small.
- Citation features come from limited samples of papers per topic or keyword.
- Live OpenAlex counts can differ from the stored data.
- Forecasting a topic outside the catalog also needs raw citation samples that are not in this repository.

## Team

- **Mustafa Kılıç** ([@blgmstf332](https://github.com/blgmstf332))
- **Hanım Yılmaz** ([@hnmylmz](https://github.com/hnmylmz))
- **Rümeysa Kaya** ([@rumeysakaya2929](https://github.com/rumeysakaya2929))
- **Beyza Ünlü** ([@Byzunlu](https://github.com/Byzunlu))

Advisor: Dr. Öğr. Üyesi Kerem Gencer

Data source: [OpenAlex](https://openalex.org/)
