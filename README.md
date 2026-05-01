# Telco Customer Churn Prodaction

A machine learning project focused on predicting telecom customer churn using a complete end-to-end workflow: from Exploratory Data Analysis and data preprocessing to model training, optimization, final model selection and deployment through API.

## Project Overview

The goal of this project is to predict customer churn probability based on customer demographic, service and billing-related features.

The project includes:

* Exploratory Data Analysis (EDA)
* Data Preprocessing
* Feature Engineering 
* Training and comparing multiple classification models
* Hyperparameter Tuning using **Halving search**
* Decision Threshold Tuning for business-orientated optimization
* Final model selection (**XGBoost**)
* Saving a production-ready pipeline 
* FastAPI implementation for model serving

## Optimization Goals

Although the final model was evaluated using multiple metrics, the primary focus was: 

* **Primary Evaluation Metric**: ROC-AUC
* **Optimization Target**: F1-Score
* **Additional metrics**: Recall, Precision

Why:

* **ROC-AUC** - measures overall ranking and discrimination performance
* **F1-Score** - balances Precision and Recall
* **Recall** - reduces false negatives (missing potential churners)
* **Precision** - reduces false positives

## Final Solution

Selected model:

1. *XGBoost*

## Project Structure

    .
    ├── app
    │   ├── main.py
    │   ├── model.py
    │   └── schemas.py
    ├── artifacts
    │   ├── best_threshold.json
    │   └── churn_prediction_pipeline.pkl
    ├── dataset
    │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
    ├── notebooks
    │   └── telco_cusstomer_churn.ipynb
    ├── Pipfile
    ├── README.md
    └── requirements.txt


## Deployment 

A lightweight **FastAPI** service was developed for practical production use.

Features:

* Accept customer input data
* Predict churn probability
* Apply optimized threshold
* Return the final churn prediction

Run API:

    uvicorn api.main:app --reload

## Installation

    git clone https://github.com/Car1LL/Telco-Customer-Churn.git
    cd telco-customer-churn
    pip3 install -r requirements.txt

## Using Jupyter Notebook

    cd telco-customer-churn
    jupyter lab

Detailed project documentation and experimentation are available in the `notebooks/` directory.

## Results

* Final selected model: **XGBoost**
* Optimized for: **F1-Score**
* Main evaluation metric: **ROC-AUC**
* Threshold Tuning performed for production suitability
* Production-ready pipeline saved
* FastAPI service implemented

## Conclusion 

This project demonstrates the full lifecycle of an applied machine learning solution:

**EDA -> Preprocessing -> Modeling -> Optimization -> Threshold Tuning -> Deployment**

The focus was not only on achieving strong predictive performance, but also on preparing the model for real-world production through a reusable pipeline and API deployment.
