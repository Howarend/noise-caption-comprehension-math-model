# noise-caption-comprehension-math-model

A Python-based mathematical model studying how **background noise** and **caption text reduction** affect comprehension for individuals with cochlear implants.

## Model

The model combines a logistic function for the effect of background noise with a quadratic function for caption text reduction:

`C(N,P) = max(0, 100/(1 + e^(0.3065(N − 13.375))) − 0.1185(P − 9.714)² − β₂N(P − 9.714)²)`

The interaction coefficient **β₂** is evaluated through sensitivity analysis because the available data do not directly estimate the interaction between noise and text reduction.

## Analysis

The code includes:

* Data processing and parameter estimation
* Model implementation and predictions
* Sensitivity and uncertainty analysis
* Heatmaps and visualizations

## Tools

Python, NumPy, Pandas, SciPy, Matplotlib, and Google Colab.

## Purpose

To use mathematical modeling to investigate captioning conditions and comprehension while accounting for uncertainty in the available empirical data.
