# AI-10: Electricity Outage Predictor

This project predicts electricity outage risk using a real public outage dataset.

## Dataset

The project uses the **Event-correlated Outage Dataset in America**, published by Pacific Northwest National Laboratory through the Open Energy Data Initiative.

Dataset page:

https://data.openei.org/submissions/6458

The original dataset contains yearly CSV files from 2014 to 2023. For this beginner-intermediate project, the monthly state-level summary files were combined into one machine learning dataset.

## Processed Dataset

Processed file:

`monthly_outage_risk_dataset.csv`

The processed dataset contains:

- 6,108 state-month records
- Data from 2014 to 2023
- 54 U.S. states or areas
- A binary target column called `high_outage_risk`

## Target Variable

The target variable is:

`high_outage_risk`

It means:

- `0`: Low or normal outage risk month
- `1`: High outage risk month

The cutoff is based on the median monthly outage count. Months with outage count above the median are labelled as high outage risk.

## Why High Outage Risk Was Used

Most months in the dataset have at least one outage. Because of that, predicting only outage versus no outage would be too easy and less useful.

Predicting high outage risk creates a better classification problem because the model learns to identify months with unusually high outage activity.

## Main Features

The model can use:

- `state`
- `year`
- `month`
- `quarter`
- `season`
- `previous_month_outage_count`
- `previous_month_max_duration`
- `previous_month_customer_weighted_hours`
- `rolling_3_month_outage_count`

The current month outcome columns should not be used as input features because they would leak the answer into the model.

## Models

Recommended models:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

The final model comparison showed that Random Forest performed best by F1-score.

Random Forest results:

- Accuracy: 91.9%
- Precision: 91.6%
- Recall: 92.3%
- F1-score: 91.9%

## Evaluation

Recommended evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Recall is important because the project should avoid missing high-risk outage months.

## Chronological Validation

A second evaluation trained Random Forest on 2014–2021 and tested it on 2022–2023. It achieved 93.9% accuracy, 93.4% precision, 96.4% recall, and 94.9% F1-score. This provides a more realistic check of performance on later unseen periods.

## How to Run

1. Create and activate a Python environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Run `python train_outage_model.py`.
4. The script reads `monthly_outage_risk_dataset.csv`, retrains the models, writes `model_results.md`, and refreshes the charts in `charts/`.

## Project Files

- `train_outage_model.py` — reproducible training and evaluation script.
- `monthly_outage_risk_dataset.csv` — processed dataset.
- `model_results.md` — model metrics and interpretation.
- `project_report.md` — capstone report.
- `notebook/electricity_outage_predictor.ipynb` — Jupyter walkthrough.
- `charts/` — project visualizations.
- `final_defense_qa.md` — defense preparation.


## Interactive Application

The project includes a Streamlit web application in `app.py`.

The application allows a user to enter a state/area, prediction month/year, and recent outage-history indicators, then returns a predicted outage-risk class and high-risk probability using the trained Random Forest model.

### Run the application locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will provide a local web address, normally `http://localhost:8501`.

### Deployment

The application can be deployed to a public Streamlit-compatible hosting service after the project is pushed to GitHub. The main entry point is `app.py`.

## Limitations

- The source dataset is U.S.-based, so the model is not a direct forecast for Nigeria.
- Historical patterns cannot capture every future grid event.
- Weather, infrastructure condition, planned maintenance, generation constraints and other operational variables are not fully represented.
- This application is a 3MTT capstone demonstration, not an operational utility-control system.

## Future Work

- Integrate live utility outage feeds.
- Add weather and severe-event features.
- Add infrastructure and grid-level indicators.
- Introduce scheduled retraining and model monitoring.
- Expand from monthly classification to multi-month probabilistic forecasting.
