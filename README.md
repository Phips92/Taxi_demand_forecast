# Taxi Demand Forecasting

This repository presents a complete data science pipeline for forecasting hourly taxi demand across spatial clusters in a metropolitan area. The project supports urban logistics and mobility planning by identifying demand hotspots and enabling proactive vehicle deployment.

## Project Structure
```
Taxi_Demand_Forecasting/
│
├── data/
│   ├── raw/                  <- Original CSV data (monthly taxi trips)
│   ├── processed/            <- Cleaned, clustered & merged datasets
│
├── notebooks/
│   ├── 01_data_understanding.ipynb             <- Initial exploration & visualization
│   ├── 02_data_preparation.ipynb               <- Cleaning, filtering & time feature extraction
│   ├── 03_clustering.ipynb                     <- KMeans clustering of GPS data
│   ├── 04_modeling.ipynb                       <- Model training (Random Forest etc.)
│   ├── 05_evaluation.ipynb                     <- Evaluation & residual/error analysis
│   ├── 06_demand_variability_analysis.ipynb    <- Monthly/weekday/hourly demand analysis
│   ├── 07_hotspot_analysis.ipynb               <- Cluster activity by hour and weekday
│
├── src/
│   ├── load_data.py              <- Loads and merges raw monthly CSVs
│   ├── prepare_data.py           <- Cleans and filters raw data
│   ├── clustering.py             <- Applies KMeans and adds cluster_id
│   ├── modeling.py               <- Trains multiple models and saves the best
│   ├── evaluation.py             <- Evaluates saved models, saves results and plots
│
├── models/
│   ├── random_forest_model.pkl   <- Trained and saved model file
│
├── reports_and_visualizations/
│   ├── cluster_hourly_heatmap.png              <- Hour vs. cluster demand visualization
│   ├── cluster_weekday_heatmap.png             <- Weekday vs. cluster demand visualization
│   ├── GUI.png                                 <- Graphical user interface
│   ├── seasonality_hourly_demand.png           <- Hourly demand overview
│   ├── seasonality_weekday_demand.png          <- Weekday demand overview
│   ├── seasonality_monthly_demand.png          <- Monthly demand overview
│   ├── model_comparison.json                   <- Model comparison thrue metrics (R², MAE)
│   ├── random_forest_model_cluster_errors.png  <- Mean prediction error per cluster
│   ├── random_forest_model_metrics.json        <- Evaluation metrics (MAE, RMSE, R²)
│   ├── random_forest_model_residuals.png       <- Residual distribution (histogram)
│   ├── random_forest_model_scatter.png         <- Predicted vs. actual (scatterplot)
│
├── environment.yml          <- Conda environment specification
├── README.md                <- Project overview & usage instructions
├── requirements.txt         <- If pip-based install is needed
├── CASE_STUDY.pdf           <- Final written report
```

## Objective

Support a public transportation logistics team by:
- Identifying **high-demand areas** for taxi deployment (spatial clustering)
- Predicting **hourly demand** per cluster using regression models
- Visualizing **seasonal patterns**, **cluster behavior**, and **model performance**
- Providing a concept for a **future GUI** to assist operational decision-making

## Pipeline Overview

| Step                | Description                                                              |
|---------------------|--------------------------------------------------------------------------|
| Data Ingestion      | Load and merge monthly CSV files                                         |
| Data Preparation    | Parse timestamps, remove noise, clip to NYC bounds                       |
| Clustering          | K-Means clustering to define 10 demand hotspots                          |
| Feature Engineering | Hour, weekday, and month as predictive features                          |
| Modeling            | Random Forest, Linear Regression, Gradient Boosting, KNN                 |
| Evaluation          | MAE, RMSE, R², feature importance, residuals, cluster-wise error analysis|
| Visualization       | Heatmaps, scatter plots, temporal analysis plots                         |
| GUI Concept         | Wireframe for a logistics dashboard built with Lucidchart                |

## Results Summary

| Model              | R² Score | MAE  | Saved |
|--------------------|----------|------|-------|
| Random Forest      | 0.891    | 3.08 | YES   |
| Gradient Boosting  | 0.799    | 4.53 | NO    |
| KNN                | 0.801    | 4.49 | NO    |
| Linear Regression  | 0.107    | 10.59| NO    |

The **Random Forest model** outperformed all others and was used for further analysis.

## Seasonality Insights

- **Weekday peaks**: Tuesday-Thursday
- **Hourly peaks**: 8-9 AM and 4-6 PM
- **Monthly pattern**: Artificially flat due to data sample capping

Cluster analysis showed **spatial variation in demand** across time, supporting the case for dynamic fleet management.

## GUI Concept

A mockup (see `GUI.png`) illustrates a user-friendly dashboard for:
- Cluster selection via map
- Date/hour input
- Forecasted demand display
- Line chart of predicted demand evolution
- Interactive heatmaps

## Future Work

- Incorporate **real-time input data** for streaming predictions
- Extend to **multi-model ensemble** architecture
- Deploy as a **web-based dashboard** (e.g., Streamlit or Dash)
- Include **holiday/event features** to boost accuracy

## Setup Instructions

```bash
# Create conda environment
conda env create -f environment.yml

# Activate environment
conda activate taxi-demand-env

# Run pipeline components
cd src
python load_data.py
python prepare_data.py
python clustering.py
python modeling.py
python evaluate.py --model ../models/random_forest_model.pkl
```
## License & Author

Author: [Philipp Mc Guire]

License: \This project is licensed under the GNU General Public License v3.0




