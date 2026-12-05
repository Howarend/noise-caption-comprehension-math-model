# noise-caption-comprehension-math-## Model

The model combines a logistic function for auditory speech recognition with a quadratic function for caption text reduction.

**Noise component:**

`A(N) = 79.6313 / (1 + e^(0.296305(N - 13.22675)))`

**Caption text-reduction component:**

`B(P) = 41 + 1.0625P - 0.0546875P²`

**Combined model:**

`C(N,P) = A(N) + (100 - A(N)) × R(N,P)`

`R(N,P) = 0.461607143 × [1 - (0.118471954 + β₂N)(P - 9.714286)² / 100]`

The interaction coefficient **β₂** is evaluated under three hypothetical sensitivity scenarios:

- Baseline: β₂ = 0
- Saturation: β₂ = -0.005923598
- Amplification: β₂ = +0.005923598

Here, N is the constructed noise index (0–20), and P is the percentage of caption text removed (0–16%).

The combined model produces a **hypothetical index (0–100)** rather than experimentally validated comprehension percentages.ed comprehension percentages or verified predictions.
