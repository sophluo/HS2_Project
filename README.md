# Forecasting HS2 Environmental Measurements Using Machine Learning and Conformal Prediction

## Overview

This project develops a machine learning framework to forecast air quality and noise measurements at construction sites along the High Speed Two (HS2) railway project.

Using publicly available HS2 environmental monitoring datasets, the project investigates how predictive modelling and **conformal prediction** can support more proactive environmental impact management during construction.

The framework combines data cleaning, exploratory data analysis, machine learning and uncertainty quantification to generate forecasts alongside statistically valid prediction intervals. These intervals provide an indication of predictive uncertainty, helping communicate not only what environmental measurements are expected to be, but also how uncertain those predictions are.

## Motivation

HS2 is one of Britain's largest infrastructure projects, with extensive construction activities generating potential environmental impacts, particularly through air pollution and noise.

Traditional approaches to environmental monitoring often rely on identifying and responding to threshold exceedances after they have occurred. Predictive modelling offers an opportunity to complement these reactive approaches by anticipating potential exceedances and supporting earlier intervention.

However, working with real-world environmental monitoring data presents several challenges, including data quality, missing observations, inconsistent monitoring records and temporal variation.

This project addresses these challenges by developing a reproducible data analysis and forecasting pipeline, with a particular focus on the practical application of conformal prediction to environmental monitoring.

## Methodology

The project covers the following stages:

1. **Data preparation:** Cleaning, processing and integrating HS2 environmental monitoring datasets.
2. **Exploratory data analysis:** Investigating temporal patterns, distributions and relationships in air quality and noise measurements.
3. **Machine learning:** Developing predictive models to forecast environmental measurements at construction sites.
4. **Uncertainty quantification:** Applying conformal prediction to construct prediction intervals with statistical coverage guarantees under appropriate assumptions.
5. **Evaluation:** Assessing predictive performance and uncertainty calibration to investigate the potential application of the framework to environmental monitoring.

## Key Features

- Analysis of real-world HS2 environmental monitoring data.
- Data cleaning and preprocessing for environmental time-series datasets.
- Machine learning-based forecasting of air quality and noise measurements.
- Conformal prediction for uncertainty quantification.
- Prediction intervals to communicate forecast uncertainty.
- Potential application to proactive environmental impact management.

## How to Run

1. Clone this repository:

   ```bash
   git clone https://github.com/sophluo/HS2_Project.git
   ```

2. Navigate to the project directory:

   ```bash
   cd HS2_Project
   ```

3. Open the Jupyter notebook(s) in Jupyter Notebook, JupyterLab or VS Code.

4. Run the notebook cells sequentially to reproduce the analysis and view the results.

*Note: Install the Python dependencies specified in the project's requirements file, if provided.*

## Example Output

The following figure illustrates an example of the conformal prediction results for noise measurements.

![Conformal prediction intervals for HS2 noise measurements](docs/conformal_prediction_noise.png)

## Future Improvements

Potential extensions to the project include:

- **Longer forecasting horizons:** Extending predictions to longer time periods to support earlier identification of potential environmental issues.
- **Wider monitoring coverage:** Applying the framework across a greater number of HS2 monitoring locations to investigate spatial generalisability.
- **Additional environmental indicators:** Incorporating vibration monitoring data to extend the framework beyond air quality and noise.
- **Model comparison:** Investigating alternative machine learning models and conformal prediction methods to improve forecasting performance and interval calibration.
- **Operational application:** Exploring how predictive outputs could be integrated into environmental monitoring workflows to support earlier intervention.

## Potential Impact

By combining environmental monitoring data, machine learning and uncertainty quantification, this project explores how predictive analytics could complement traditional monitoring approaches.

The ultimate aim is to support more proactive, data-driven environmental management during large-scale infrastructure construction.