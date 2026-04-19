# Telco customer churn

Exploratory work and models on the IBM Telco churn dataset: cleaning, encoding, logistic regression and a decision tree baseline. The main flow is in **`Churn_Prediction.ipynb`**; raw data is under **`Data_Sets/Telco-Customer-Churn.csv`**.

### Layout

| Path | What it is |
|------|----------------|
| `Churn_Prediction.ipynb` | Notebook (EDA → train → evaluate) |
| `Data_Sets/` | CSV input |
| `api/` | FastAPI app + training script that match the notebook’s preprocessing |

### Running the API

Use a venv if you like, then from **`api/`**:

1. `pip install -r requirements.txt`
2. `python train_model.py` — trains on the CSV and saves `artifacts/churn_model.joblib`
3. `uvicorn app:app --reload`

Then open **http://127.0.0.1:8000/docs**
