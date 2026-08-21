# Monthly Outage Risk Dataset Summary

## Source Files

This processed dataset was created from the `eaglei_outages_*_group.csv` files in the Event-correlated Outage Dataset in America.

## Shape

- Rows: 6,108
- Columns: 13
- Years: 2014 to 2023
- States/areas: 54

## Target Variable

The target column is:

`high_outage_risk`

It means:

- `0`: Low or normal outage risk month
- `1`: High outage risk month

The cutoff was the median monthly outage count:

`outage_count > 128.5`

## Class Balance

- Class 0 rows: 3,054
- Class 1 rows: 3,054

## Why This Target Was Used

The raw data contains many months where at least one outage happened, so predicting only `outage` versus `no outage` would be too easy and less useful. Predicting high outage risk creates a more meaningful classification problem for machine learning.

## Features Used For Prediction

The model should use information that would be known before or at the beginning of the month, such as:

- `state`
- `year`
- `month`
- `quarter`
- `season`
- `previous_month_outage_count`
- `previous_month_max_duration`
- `previous_month_customer_weighted_hours`
- `rolling_3_month_outage_count`

The columns `outage_count`, `max_outage_duration`, and `customer_weighted_hours` describe the current month's outcome and should not be used as model input features.
