# AutoML Studio

MCA capstone: Explainable AutoML for tabular datasets.

## Structure

- `backend/app/` — FastAPI application, authentication, dataset ingestion, preprocessing, feature engineering, model search, training, explanation and prediction.
- `backend/tests/` — maintained Python automated tests (keep these).
- `backend/requirements.txt` — core Python dependencies.
- `backend/requirements-dev.txt` — development/test dependencies.
- `backend/requirements-optional.txt` — optional ML/explainability dependencies.
- `backend/.env.example` — example settings; copy to `backend/.env` and set secure values locally.
- `frontend/src/` — React/Vite application and styling.
- `frontend/tests/` — maintained JavaScript logic tests (keep these).
- `sample_data/Titanic-Dataset.csv` — sample dataset for manual testing.

## Start locally (Windows PowerShell)

Backend: create/activate a Python virtual environment, install `backend/requirements.txt` and optionally `backend/requirements-dev.txt`, configure `backend/.env`, start MongoDB, then from `backend` run `python -m uvicorn app.main:app --reload`.

Frontend: from `frontend`, run `npm ci` and `npm run dev`.

## Tests

From `backend`: `python -m pytest -q` (requires development dependencies).
From `frontend`: `npm test` and `npm run build`.

## Cleanup note

Historical `backups/` and `verification/` directories were excluded from this distribution. Those contained previous source copies and one-off reports/logs; application source and maintained automated tests were preserved. The Titanic CSV was moved into `sample_data/`. No source-code functionality was intentionally changed.

This ZIP does not include your existing Windows MongoDB records, uploaded datasets, stored model artifacts or local secrets. Preserve those when applying updates. The original `AutoML_Studio_Verified2.zip` remains unchanged as a rollback archive.
