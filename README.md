# Gull & Grind Sales Analytics and Forecasting Dashboard

**Author:** Saffwan Chowdhury  
**Course:** ECON 2P36  
**Institution:** Brock University

## Project Overview

Gull & Grind Café & Creamery operates five fictional coffee
and ice cream locations across the Niagara region.

This interactive Streamlit dashboard allows operations
analysts to explore historical performance from 2022–2025,
evaluate customer behaviour and operational efficiency,
and generate store-specific sales forecasts for 2026.

All monetary values are expressed in Canadian dollars.

## Technologies

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Statsmodels

## Installation and Execution

Open the repository in GitHub Codespaces and run the
following commands from the repository root.

```bash
pip install -r requirements.txt
streamlit run app.py
```

To regenerate the default forecast file, run:

```bash
python forecast.py
```

## How to Use the Dashboard

Use the sidebar to select store locations, historical
dates and performance measures.

### 1. Executive Overview

Review total sales, customer traffic, sales per customer
and customers per staff hour. Compare performance with
the previous year and explore store locations on the map.

### 2. Sales Trends

Compare daily, weekly or monthly performance across
stores using an interactive line chart. Download the
underlying results as a CSV file.

### 3. Business Patterns

Explore average open-day performance by weekday, month,
holiday, festival and Brock University academic session.

### 4. Weather Analysis

Investigate relationships between temperature and sales.
Adjust the temperature range, compare rainy and dry days,
and examine store-specific correlations.

### 5. Operational Efficiency

Track customer spending and staff productivity over time.
Compare promotional and ordinary days at the same store
and on matching weekdays.

### 6. 2026 Forecast

Compare recorded 2025 sales with projected 2026 sales
using weekly or monthly intervals.

Adjust summer temperatures between -5°C and +5°C to
explore alternative weather scenarios.

The forecast uses the selected stores and the complete
forecast year. Historical date and measure selections
do not change the forecasting model.

### 7. About the Data

Review dataset coverage, missing observations, cleaning
decisions and business limitations.

## Forecasting Method

Separate Ridge regression models were estimated for
each store using historical open-day sales.

The models use the natural logarithm of daily sales
as the dependent variable. Ridge regularization helps
stabilize coefficient estimates for less frequent
calendar events.

Forecasting variables include:

- Day of the week
- Historical yearly differences
- Seasonal sine and cosine terms
- Monthly indicators for selected stores
- Holidays and regional festivals
- Promotional activity
- Daily high temperature
- Precipitation probability
- Academic sessions for Brock University

Separate models allow each location to have different
seasonal patterns and responses to weather.

Forecasts are converted back into Canadian dollars
using the exponential function.

## Historical Model Fit

| Store | R² |
|---|---:|
| Downtown St. Catharines | 0.777 |
| Port Dalhousie Waterfront | 0.943 |
| Niagara-on-the-Lake | 0.935 |
| Brock University Campus | 0.917 |
| Niagara Falls Clifton Hill | 0.922 |

R² indicates the proportion of historical daily sales
variation explained by each model.

For example, an R² of 0.943 means the model explains
approximately 94.3% of historical open-day sales variation.

Historical fit does not guarantee future forecast accuracy.

## Forecast Validation

Models were trained using historical observations through
2024 and evaluated against recorded 2025 sales.

Predictions were aggregated into Monday-to-Sunday
store-weeks and evaluated using mean absolute
percentage error (MAPE).

| Store | Weekly MAPE |
|---|---:|
| Downtown St. Catharines | 6.73% |
| Port Dalhousie Waterfront | 13.97% |
| Niagara-on-the-Lake | 9.37% |
| Brock University Campus | 9.02% |
| Niagara Falls Clifton Hill | 18.24% |
| **Overall** | **11.27%** |

The evaluation included 238 store-weeks with positive
actual sales and complete recorded sales observations.

The 2025 results helped guide model selection, so this
validation estimate may be optimistic.

The final models were fitted using available historical
observations through December 2025.

## Weather Assumptions

Typical 2026 temperatures are estimated using historical
average high temperatures for each calendar date.

Precipitation is represented using the historical
proportion of days with precipitation for that date.

The weather scenario slider adjusts June, July and
August temperatures while holding other inputs constant.

## Price Increase

The models retain the latest historical year effect
as the baseline for 2026.

A single 3% increase is applied to projected sales
beginning April 1, 2026, assuming no corresponding
change in customer demand.

## Closed Days and Missing Values

The historical dataset contains 6,438 store-day records.

| Data Quality Measure | Count |
|---|---:|
| Open store-days | 5,327 |
| Closed store-days | 1,111 |
| Missing temperatures | 30 |
| Missing customer counts | 8 |
| Missing coffee sales | 8 |
| Missing ice cream sales | 8 |
| Missing food sales | 8 |
| Missing total sales | 8 |

Missing temperatures were estimated using regional
daily temperatures and linear interpolation.

Missing sales and customer observations were excluded
from calculations requiring those values. They were
not replaced with zero.

Closed days were excluded from open-day averages.
All scheduled closures receive zero forecast sales.

## Forecast Output

The file `forecast_2026.csv` contains 1,825 daily
predictions covering all five stores throughout 2026.

| Forecast Summary | Value |
|---|---:|
| Forecast year | 2026 |
| Store locations | 5 |
| Daily predictions | 1,825 |
| Missing predictions | 0 |
| Projected annual sales | $3,804,066.26 |

The submitted forecast uses default historical weather
assumptions.

## Limitations

- Future weather and customer behaviour remain uncertain.
- Niagara Falls has a shorter historical operating period.
- Promotional comparisons describe observed associations
  and cannot independently establish causation.
- Historical relationships may change over time.
- The model assumes the scheduled price increase does
  not reduce customer demand.

## Data Source

All datasets were provided through the ECON 2P36
course repository.

[Course Data Repository](https://github.com/Brainologist/Python-For-Data-Analytics/tree/main/Data)

## AI-Use Statement

OpenAI ChatGPT (GPT-6) was used throughout this project
to assist with Python code generation, Streamlit dashboard
development, data cleaning, visualization, regression
modelling, forecast validation, debugging and documentation.

AI-generated code and forecasting files were incorporated
into the project. The dashboard was tested using the
provided course datasets, and its outputs were compared
with independently calculated results.