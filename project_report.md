# AI-10: Electricity Outage Predictor

## Introduction

Electricity outages affect homes, businesses, hospitals, schools, and public services. When electricity interruptions happen unexpectedly, people may lose productivity, businesses may lose money, and critical services may be affected.

This project applies machine learning to historical outage data in order to predict whether a particular state and month is likely to experience high outage activity.

## Problem Statement

The problem is to predict electricity outage risk using past outage patterns. Instead of waiting until outages happen, a predictive model can help identify periods with higher risk.

The project is framed as a supervised classification problem. The model learns from historical records where the outcome is already known, then predicts whether a future state-month record belongs to a low/normal outage risk class or a high outage risk class.

## Dataset

The dataset used is the **Event-correlated Outage Dataset in America**, published by Pacific Northwest National Laboratory through the Open Energy Data Initiative.

Dataset page:

https://data.openei.org/submissions/6458

The dataset contains outage-related records from 2014 to 2023. The project uses the monthly state-level summary files because they are easier to understand and suitable for a beginner-intermediate machine learning project.

## Data Preparation

The original yearly monthly summary files were combined into one dataset. Month `0` was removed because it represents an annual summary row, not a real calendar month.

Additional time-based and historical features were created:

- `quarter`
- `season`
- `previous_month_outage_count`
- `previous_month_max_duration`
- `previous_month_customer_weighted_hours`
- `rolling_3_month_outage_count`

These features help the model learn from recent outage history.

## Target Variable

The target variable is `high_outage_risk`.

The value is:

- `0` for low or normal outage risk
- `1` for high outage risk

The threshold was based on the median monthly outage count. If a month had an outage count above the median, it was labelled as high outage risk.

This target was chosen because most months in the dataset had at least one outage. A simple outage/no-outage target would therefore be too easy and less useful.

## Machine Learning Approach

The planned models are:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Logistic Regression is useful as a simple baseline model. Decision Tree is easy to explain because it makes rule-based splits. Random Forest is expected to perform better because it combines many decision trees and can capture more complex patterns.

## Evaluation Metrics

The model should be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Recall is especially important because failing to detect a high-risk outage month may be more serious than wrongly predicting a month as high-risk.

## Model Results

The models were trained and evaluated using `scikit-learn`. Four models were compared:

- Majority Class Baseline
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

The results were:

| Model | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0.919 | 0.916 | 0.923 | 0.919 |
| Logistic Regression | 0.917 | 0.929 | 0.903 | 0.916 |
| Decision Tree | 0.905 | 0.901 | 0.910 | 0.906 |
| Majority Class Baseline | 0.500 | 0.000 | 0.000 | 0.000 |

The best model by F1-score was Random Forest.

Random Forest performance:

- Accuracy: 0.919
- Precision: 0.916
- Recall: 0.923
- F1-score: 0.919

The Random Forest model performed much better than the majority-class baseline. This shows that the model learned useful patterns from state, season, time, and previous outage history.

The Logistic Regression coefficients also showed that recent outage history, especially `previous_month_outage_count` and `rolling_3_month_outage_count`, were among the strongest signals.

### Chronological Validation

Because the records are time-ordered, an additional chronological validation was performed. The model was trained on 2014–2021 and tested on 2022–2023. Random Forest achieved 93.9% accuracy, 93.4% precision, 96.4% recall, and 94.9% F1-score on this later-period test set. This provides a stronger real-world check because the model is trained on earlier periods and evaluated on later periods rather than randomly mixing years.

## Conclusion

This project shows how historical outage data can be transformed into a machine learning classification problem. By using previous outage patterns, time features, and state-level information, the model can learn to predict months with high outage risk.

The project can be improved in the future by adding weather data, electricity demand data, and more detailed location-level features.
