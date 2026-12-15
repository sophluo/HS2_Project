# Forecasting HS2 Environmental Measurements Using Machine Learning and Conformal Prediction

## Overview

This project develops a machine learning framework for forecasting environmental measurements at construction sites along the High Speed Two (HS2) railway project.

Using publicly available HS2 environmental monitoring data, the project investigates how time-series forecasting and **conformal prediction** can support more proactive environmental impact management during large-scale infrastructure construction.

The framework combines data extraction, data quality auditing, exploratory data analysis, machine learning and uncertainty quantification. It generates forecasts of environmental measurements alongside prediction intervals, providing information about both expected values and the uncertainty associated with those predictions.

The project focuses primarily on air quality ($\mathrm{PM_{10}}$) and noise measurements, using monitoring data from HS2's North, Central and South regions. It also includes reusable data processing functions and analysis of vibration measurements.

## Motivation

Environmental monitoring during major infrastructure projects is essential for understanding and managing the impacts of construction activities.

Traditional monitoring approaches often identify environmental issues through measurements that exceed specified thresholds. Although essential, these approaches are largely reactive.

Predictive modelling offers an opportunity to complement conventional monitoring by anticipating potential changes in environmental conditions and identifying periods of increased environmental risk.

However, real-world environmental monitoring datasets introduce several challenges:

- Missing observations and inconsistent monitoring records.
- Differences in data formats across monitoring locations.
- Irregularities, abnormal measurements and gaps in time series.
- Temporal variation and changes in underlying measurement patterns.
- Uncertainty in forecasts, particularly when environmental conditions change.

This project addresses these challenges through a reproducible data processing and forecasting framework, with particular emphasis on the practical application of conformal prediction.

## Methodology

The project is organised into five main stages.

### 1. Data extraction and preparation

A reusable data extraction pipeline processes HS2 environmental monitoring Excel workbooks and converts monitoring records into standardised CSV files.

The pipeline includes:

- Extraction of monitoring data from individual Excel worksheets.
- Identification and standardisation of measurement columns.
- Classification of air quality, noise and vibration measurements.
- Removal of duplicate observations.
- Processing and standardisation of timestamps.
- Extraction and processing of monitoring location information.

### 2. Data quality auditing

The resulting time-series datasets are assessed to investigate data completeness and reliability.

The audit includes:

- Identification of missing observations.
- Analysis of gaps in monitoring records.
- Identification of duplicate measurements.
- Detection of abnormal values using predefined physical limits.
- Regional comparisons of monitoring data quality.

### 3. Exploratory and regional data analysis

Exploratory data analysis is used to investigate the characteristics of environmental measurements across monitoring locations.

This includes examining:

- Temporal patterns and trends.
- Measurement distributions and variability.
- Differences between monitoring locations.
- Regional differences across HS2's North, Central and South sections.
- Relationships between environmental measurements and time.

### 4. Time-series forecasting

Machine learning models are developed to forecast future environmental measurements using historical monitoring data.

The forecasting framework investigates:

- Temporal and lag-based feature engineering.
- Training, calibration and testing data splits.
- Time-series validation.
- Comparison of different regression models.
- Forecast performance using established regression metrics.

The models investigated include:

- Linear Regression.
- Ridge Regression.
- Decision Tree Regression.
- Random Forest Regression.
- CatBoost Regression.

### 5. Uncertainty quantification using conformal prediction

Conformal prediction is applied to generate prediction intervals around model forecasts.

Rather than providing only a point forecast, this approach estimates a range within which future environmental measurements are expected to fall.

The analysis investigates different calibration strategies, including approaches that account for construction working hours and potential changes in measurement patterns.

Prediction intervals are evaluated using:

- **Empirical coverage:** The proportion of observed measurements contained within the prediction intervals.
- **Average interval width:** The average width of the prediction intervals.
- **Winkler score:** A metric that considers both interval width and the penalty associated with observations falling outside the interval.
- **Normalised Winkler score:** The Winkler score normalised by the standard deviation of the observed measurements.

These metrics help assess the trade-off between prediction interval coverage and informativeness.

## Key Features

- Reusable extraction of environmental monitoring data from Excel workbooks.
- Automated data cleaning and standardisation.
- Data quality auditing across multiple monitoring locations.
- Analysis of air quality, noise and vibration measurements.
- Regional comparisons across HS2's North, Central and South sections.
- Time-series forecasting using multiple machine learning models.
- Lag-based feature engineering and temporal validation.
- Split conformal prediction for uncertainty quantification.
- Evaluation of prediction intervals using coverage, width and Winkler scores.

## Repository Structure

```text
HS2_Project/
│
├── audit/
│   └── Data quality audit outputs
│
├── conformal_prediction/
│   └── Conformal prediction outputs
│
├── docs/
│   └── Project figures and documentation
│
├── imgs/
│   └── Maps and visualisations
│
├── 1._Reusable_Data_Extraction_Process.ipynb
├── 2._Audit_Analysis.ipynb
├── 3._Regional_Data_Analysis.ipynb
├── 4._Full_Timeseries_Extraction.ipynb
├── 5._Forecasting.ipynb
├── 5._Forecasting_lag_only.ipynb
├── 6._Conformal_Prediction.ipynb
├── 6._Conformal_Prediction_lag_only.ipynb
├── Burton_Green_Tunnel.ipynb
│
├── functions.py
├── functions_ml.py
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10 or later.
- Git.
- Jupyter Notebook, JupyterLab or VS Code with the Jupyter extension.

### Installation

1. Clone the repository:

```bash
git clone https://github.com/sophluo/HS2_Project.git
```

2. Navigate to the project directory:

```bash
cd HS2_Project
```

3. Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

4. Install the project dependencies:

```bash
pip install -r requirements.txt
```

5. Launch Jupyter Notebook:

```bash
jupyter notebook
```

Alternatively, open the repository in JupyterLab or VS Code.

### Running the Notebooks

The notebooks are numbered to indicate the main stages of the project:

| Notebook | Description |
|---|---|
| `1._Reusable_Data_Extraction_Process` | Extracts and standardises monitoring data from Excel workbooks. |
| `2._Audit_Analysis` | Investigates data completeness and abnormal measurements. |
| `3._Regional_Data_Analysis` | Explores environmental monitoring data across HS2 regions. |
| `4._Full_Timeseries_Extraction` | Extracts and combines monitoring time series. |
| `5._Forecasting` | Develops and evaluates machine learning forecasting models. |
| `5._Forecasting_lag_only` | Investigates forecasting using lag-based features. |
| `6._Conformal_Prediction` | Implements and evaluates conformal prediction approaches. |
| `6._Conformal_Prediction_lag_only` | Investigates conformal prediction with lag-based features. |
| `Burton_Green_Tunnel` | Contains additional analysis for Burton Green Tunnel. |

Run the notebooks in sequence where they depend on outputs from earlier stages. The forecasting and conformal prediction notebooks require the relevant processed time-series datasets and supporting input files.

**Note:** The raw monitoring datasets and intermediate files may need to be obtained separately and placed in the directory locations expected by the notebooks. Some notebooks also use external data sources.

## Example Results

The following figure illustrates an example of conformal prediction applied to HS2 noise measurements, showing the relationship between observed measurements, model forecasts and prediction intervals.

![Conformal prediction intervals for HS2 noise measurements](docs/conformal_prediction_noise.png)

## Future Work

Potential extensions include:

- **Longer forecasting horizons:** Investigating whether the framework can provide useful predictions further into the future.
- **Spatial generalisation:** Extending model evaluation across a wider range of monitoring locations.
- **Additional environmental indicators:** Further investigating vibration measurements alongside air quality and noise.
- **Adaptive conformal prediction:** Investigating methods that better accommodate temporal dependence and distribution shifts.
- **Operational integration:** Exploring how predictive outputs could support environmental monitoring and earlier intervention.

## Potential Impact

By combining environmental monitoring, machine learning and uncertainty quantification, this project investigates the potential of predictive analytics to improve understanding of environmental conditions during large-scale infrastructure construction.

Ultimately, the aim is to explore how reliable forecasts and informative prediction intervals could complement traditional environmental monitoring, supporting more proactive and data-driven environmental management.

## Author

Developed as a research project investigating machine learning, time-series forecasting and conformal prediction for environmental monitoring.