# Model Results

## Dataset

- Rows used: 6,108
- Training rows: 4,886
- Testing rows: 1,222
- Target: `high_outage_risk`

## Target Meaning

- `0`: Low or normal outage risk month
- `1`: High outage risk month

## Models Compared

| Model | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0.919 | 0.916 | 0.923 | 0.919 |
| Logistic Regression | 0.917 | 0.929 | 0.903 | 0.916 |
| Decision Tree | 0.905 | 0.901 | 0.910 | 0.906 |
| Majority Class Baseline | 0.500 | 0.000 | 0.000 | 0.000 |

## Best Model

The best model by F1-score was **Random Forest**.

- Accuracy: 0.919
- Precision: 0.916
- Recall: 0.923
- F1-score: 0.919

Confusion matrix for the best model:

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 559 | 52 |
| Actual 1 | 47 | 564 |

## Top Logistic Regression Signals

| Feature | Coefficient |
| --- | ---: |
| `num__previous_month_outage_count` | 3.5062 |
| `num__rolling_3_month_outage_count` | 3.0869 |
| `cat__state_Nevada` | -1.8608 |
| `cat__state_New Hampshire` | -1.7324 |
| `cat__state_Delaware` | -1.5945 |
| `cat__state_New Jersey` | 1.5708 |
| `cat__state_Nebraska` | -1.5138 |
| `cat__state_Vermont` | -1.5067 |
| `cat__state_South Dakota` | -1.4916 |
| `cat__state_Massachusetts` | 1.4528 |

## Interpretation

The machine learning models perform much better than the majority-class baseline. This means the model is learning useful patterns from state, season, time, and previous outage history.

Recent outage history is one of the strongest signals. This supports the idea that past outage behavior can help predict high outage risk in future months.
