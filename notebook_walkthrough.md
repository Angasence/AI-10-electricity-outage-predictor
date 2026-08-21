# Electricity Outage Predictor: Notebook Walkthrough

## Step 1: Import Libraries

The project uses:

- `pandas` for loading and cleaning data
- `numpy` for model calculation
- `matplotlib` for charts

## Step 2: Load the Processed Dataset

The processed dataset is:

`monthly_outage_risk_dataset.csv`

It contains 6,108 rows and 13 columns.

## Step 3: Understand the Target

The target column is:

`high_outage_risk`

It has two classes:

- `0`: Low or normal outage risk
- `1`: High outage risk

The classes are balanced:

- Class 0: 3,054 rows
- Class 1: 3,054 rows

## Step 4: Explore the Data

Three charts were created:

- Total outage count by year
- Average outage count by month
- Top 10 states/areas by outage count

These charts help show outage patterns over time and by location.

## Step 5: Prepare Features

The model input features are:

- `state`
- `year`
- `month`
- `quarter`
- `season`
- `previous_month_outage_count`
- `previous_month_max_duration`
- `previous_month_customer_weighted_hours`
- `rolling_3_month_outage_count`

The following columns were not used as inputs:

- `outage_count`
- `max_outage_duration`
- `customer_weighted_hours`

They describe the current month's result, so using them would cause data leakage.

## Step 6: Split the Dataset

The dataset was split into:

- 80% training data
- 20% testing data

The training set teaches the model. The test set checks whether the model can perform well on unseen data.

## Step 7: Train the Models

The models compared were:

- Majority Class Baseline
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Step 8: Evaluate the Model

The best model was Random Forest. Its results were:

- Accuracy: 91.9%
- Precision: 91.6%
- Recall: 92.3%
- F1-score: 91.9%

Confusion matrix:

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 559 | 52 |
| Actual 1 | 47 | 564 |

## Step 9: Interpret the Model

The strongest model signals were:

- `rolling_3_month_outage_count`
- `previous_month_outage_count`
- `season_summer`
- `season_spring`

This means that recent outage history and season were very useful for predicting high outage risk.

## Step 10: Conclusion

The model showed that historical outage activity can help predict future outage risk. The project achieved strong results using a real public dataset and a supervised classification approach.

The project can be improved by adding weather, demand, and infrastructure data.
