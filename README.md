# noise-caption-comprehension-math-model

A Python-based exploratory mathematical model studying how **background noise** and **caption text reduction** may jointly affect comprehension for individuals with cochlear implants and hearing loss.

## Model

The model combines a logistic function for auditory speech recognition with a quadratic function for caption text reduction.

**Noise component:**

`A(N) = 79.6313 / (1 + e^(0.296305(N - 13.22675)))`

**Caption text-reduction component:**

`B(P) = 41 + 1.0625P - 0.0546875P²`

**Combined model:**

`C(N,P) = A(N) + (100 - A(N)) × R(N,P)`

`R(N,P) = 0.461607 × [1 - (0.118472 + β₂N)(P - 9.714286)² / 100]`

The interaction coefficient **β₂** is not empirically estimated. It is evaluated using three hypothetical sensitivity scenarios:

- Baseline: β₂ = 0
- Saturation: β₂ = -0.005923598
- Amplification: β₂ = +0.005923598

The model uses reconstructed speech-recognition scores from Friesen et al. (2001) and graph-estimated caption-comprehension scores from Burnham et al. (2008).

## Analysis

The Python code includes:

- Data reconstruction and parameter estimation
- Logistic fitting and quadratic interpolation
- Combined-model calculations
- Sensitivity analysis and numerical checks
- Generation of Figures 1–5 and Tables 1–2

## Tools

Python, NumPy, Pandas, SciPy, Matplotlib, and Google Colab.

## How to Run

Run the Python script in Google Colab or another Python environment with the required libraries installed.

The code generates figures, tables, and numerical results in the `reproduced_outputs` folder.

## Purpose and Limitations

This project uses mathematical modeling to explore how noise and caption text reduction could interact under different assumptions.

Because the two source studies used different participant groups and outcome measures, the combined model has not been experimentally validated. Its outputs represent **hypothetical index values**, not measured comprehension percentages or verified predictions.
