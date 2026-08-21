# Submission Checklist

## Files To Submit

Recommended files:

- `project_report.md`
- `README.md`
- `monthly_outage_risk_dataset.csv`
- `model_results.md`
- `final_defense_qa.md`
- `train_outage_model.py`
- `requirements.txt`
- `notebook/electricity_outage_predictor.ipynb`
- `charts/outage_count_by_year.png`
- `charts/average_outage_count_by_month.png`
- `charts/top_states_by_outage_count.png`

## What Each File Is For

`project_report.md`

Main written report for the project.

`README.md`

Short project overview for GitHub or submission folder.

`monthly_outage_risk_dataset.csv`

Cleaned dataset used for machine learning.

`model_results.md`

Evaluation results, metrics, confusion matrix, and model interpretation.

`final_defense_qa.md`

Questions and answers to help with oral defense.

`train_outage_model.py`

Runnable training script.

`charts/`

Visuals for exploratory data analysis.

## Defense Order

Use this order when explaining:

1. Introduce the problem.
2. Explain the real dataset source.
3. Explain why it is classification.
4. Explain the target variable.
5. Explain the features.
6. Explain how leakage was avoided.
7. Explain the model.
8. Explain the results.
9. Explain chronological validation.
10. Explain limitations and improvements.

## One-Minute Presentation

My project is an Electricity Outage Predictor. I used a real public dataset called the Event-correlated Outage Dataset in America, published through the Open Energy Data Initiative. I cleaned the data and converted it into monthly state-level records from 2014 to 2023. Instead of only predicting whether any outage happened, I predicted high outage risk because most months already had at least one outage. I compared Logistic Regression, Decision Tree, and Random Forest models using features such as state, month, season, previous month outage count, and rolling three-month outage count. Random Forest performed best in the primary stratified holdout test with 91.9% accuracy, 91.6% precision, 92.3% recall, and 91.9% F1-score. A chronological validation trained on 2014–2021 and tested on 2022–2023 achieved 93.9% accuracy, 93.4% precision, 96.4% recall, and 94.9% F1-score. The project can be improved by adding weather and electricity demand data.

## Application / Deployment
- [ ] Run `pip install -r requirements.txt`
- [ ] Run `streamlit run app.py`
- [ ] Confirm the prediction interface loads
- [ ] Test at least one low/moderate/high-risk example
- [ ] Push the project to GitHub
- [ ] Deploy `app.py` with Streamlit Community Cloud
- [ ] Copy the live app URL into the 3MTT submission form
