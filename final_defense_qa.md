# Electricity Outage Predictor: Defense Q&A

## 1. What is your project about?

My project is an Electricity Outage Predictor. It uses historical outage data to predict whether a state-month is likely to have high outage activity.

## 2. What type of machine learning problem is this?

It is a supervised classification problem.

It is supervised because the dataset already contains known past outcomes. It is classification because the model predicts a category:

- `0`: Low or normal outage risk
- `1`: High outage risk

## 3. What dataset did you use?

I used the Event-correlated Outage Dataset in America, published by Pacific Northwest National Laboratory through the Open Energy Data Initiative.

Dataset source:

https://data.openei.org/submissions/6458

## 4. Is the dataset real or synthetic?

The dataset is real. It is not generated from scratch. It contains historical outage records from public energy data sources.

## 5. Why did you not predict outage versus no outage?

Most months in the dataset already had at least one outage. If I used outage versus no outage, the model could perform well just by predicting outage most of the time.

To make the task more meaningful, I predicted `high_outage_risk`, which means months with outage count above the median.

## 6. What is the target variable?

The target variable is `high_outage_risk`.

It means:

- `0`: Low or normal outage risk month
- `1`: High outage risk month

## 7. What features did you use?

The model used:

- State
- Year
- Month
- Quarter
- Season
- Previous month outage count
- Previous month maximum outage duration
- Previous month customer weighted hours
- Rolling three-month outage count

## 8. What is data leakage?

Data leakage happens when the model is given information it would not have in real life at prediction time.

For example, if I am predicting whether the current month is high risk, I should not use the current month's `outage_count` as an input feature because that is already part of the answer.

## 9. How did you avoid data leakage?

I did not use current-month outcome columns as input features. I excluded:

- `outage_count`
- `max_outage_duration`
- `customer_weighted_hours`

Instead, I used previous-month and rolling historical features.

## 10. What models did you train?

I trained and compared four models using scikit-learn:

- Majority Class Baseline
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Random Forest was the best model by F1-score.

## 11. What results did you get?

The best model was Random Forest. It achieved:

- Accuracy: 91.9%
- Precision: 91.6%
- Recall: 92.3%
- F1-score: 91.9%

## 12. What does accuracy mean?

Accuracy means the percentage of total predictions the model got correct.

In this project, 91.9% accuracy means the model correctly classified most state-month records in the test set.

## 13. What does precision mean?

Precision means: when the model predicted high outage risk, how often was it correct?

The precision was 91.6%, so most high-risk predictions were correct.

## 14. What does recall mean?

Recall means: out of all truly high-risk months, how many did the model correctly detect?

The recall was 92.3%, meaning the model detected most high-risk months.

## 15. Which metric matters most here?

Recall is very important because missing a truly high-risk outage month can be costly. However, precision is also useful because too many false warnings can reduce trust in the model.

## 16. What were the strongest predictors?

The strongest Logistic Regression signals were:

- Rolling three-month outage count
- Previous month outage count
- Some state/location indicators

This means recent outage history and location patterns helped the model make predictions.

## 17. What is the confusion matrix?

The Random Forest confusion matrix was:

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 559 | 52 |
| Actual 1 | 47 | 564 |

This means:

- 559 low-risk records were correctly predicted as low-risk.
- 564 high-risk records were correctly predicted as high-risk.
- 52 low-risk records were wrongly predicted as high-risk.
- 47 high-risk records were missed.

## 18. What are the limitations of the project?

The model uses monthly state-level data, so it cannot predict exact outage time, street, transformer, or household-level outage. The project can also be improved by adding weather data, electricity demand data, and infrastructure condition data.

## 19. How can the project be improved?

Future improvements include:

- Add weather features like rainfall, storm, wind speed, and temperature.
- Use county-level or city-level data.
- Try advanced models such as Random Forest or XGBoost.
- Deploy the model in a simple web app.

## 20. Give a short summary of your whole project.

I used a real public electricity outage dataset to build a supervised classification model. I cleaned and transformed the data into monthly state-level records, created historical features, and compared Logistic Regression, Decision Tree, and Random Forest models. Random Forest performed best with 91.9% accuracy, showing that previous outage history is useful for predicting future outage risk.
