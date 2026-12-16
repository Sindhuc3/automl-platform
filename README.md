# AutoML Studio

### Explainable Automated Machine Learning Platform

AutoML Studio is a web-based platform designed to simplify machine learning for tabular datasets. It automates the major stages of the machine learning workflow, allowing users to build predictive models without manually implementing each step.

Users can upload datasets, explore their data, perform automated preprocessing, select machine learning algorithms, optimize model hyperparameters, train models, and evaluate results through an intuitive interface.

## Features

- **Dataset Upload:** Upload CSV files for machine learning analysis.
- **Data Profiling:** Analyze dataset structure, data types, missing values, and statistical information.
- **Automated Preprocessing:** Handle missing values, categorical variables, and data preparation.
- **Feature Engineering:** Select and transform relevant features to improve model performance.
- **Algorithm Selection:** Evaluate multiple machine learning algorithms and identify suitable models.
- **Hyperparameter Optimization:** Automatically search for effective model configurations.
- **Model Training:** Train machine learning models using selected configurations.
- **Model Evaluation:** Evaluate model performance using appropriate metrics.
- **Explainable AI:** Gain insights into model behavior and predictions.
- **Prediction:** Generate predictions using trained models.
- **Pipeline Inspection:** Explore the different stages of the automated machine learning workflow.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React.js, Vite, JavaScript, CSS |
| Backend | Python, FastAPI |
| Machine Learning | Scikit-learn, XGBoost, LightGBM, CatBoost |
| Database | MongoDB |

## Project Structure

```text
AutoML_Studio/
│
├── backend/
│   ├── app/                  # Backend application
│   ├── requirements.txt      # Python dependencies
│   ├── requirements-dev.txt
│   └── requirements-optional.txt
│
├── frontend/
│   ├── src/                  # React frontend
│   └── package.json
│
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12
- Node.js and npm
- MongoDB
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Sindhuc3/automl-platform.git
cd automl-platform
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd backend
```

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Configure the environment variables using the provided `.env.example` file. Create a `.env` file and update the required settings.

Ensure MongoDB is running.

Start the backend server:

```bash
python -m uvicorn app.main:app --reload
```

Backend URL: `http://127.0.0.1:8000`

### 3. Frontend Setup

Open another terminal and navigate to the frontend directory:

```bash
cd frontend
```


Start the frontend development server:

```bash
npm run dev
```

Open the local URL displayed in the terminal to access AutoML Studio.