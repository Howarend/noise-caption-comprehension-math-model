# noise-caption-comprehension-math-model

Python code for an exploratory mathematical sensitivity analysis of background noise and edited caption text reduction. The analysis reconstructs the speech-recognition scores from Friesen et al. (2001) and estimates caption-comprehension scores from Figure 3 of Burnham et al. (2008).

## Model

- `A(N) = 79.6313 / (1 + exp(0.296305*(N - 13.22675)))`
- `B(P) = 41 + 1.0625*P - 0.0546875*P**2`
- `C(N,P) = A(N) + (100 - A(N))*R(N,P)`
- `R(N,P) = 0.461607143*(1 - (0.118471954 + beta2*N)*(P - 9.714286)**2/100)`

Here `N` is a constructed noise index from 0 to 20. `P` is **overall caption text reduction** from 0% to 16%, based on the percentage of the original text retained. Burnham's reduced captions used shortening, contraction, simplification, and omission, not word deletion alone.

Three **assumed**, not fitted, interaction settings are tested: baseline (`beta2 = 0`), saturation (`beta2 ≈ -0.005923598`), and amplification (`beta2 ≈ +0.005923598`).

## Run

Install the libraries in `requirements.txt`, then run `python analysis_reproducible.py`. The script creates a `reproduced_outputs` folder with Figures 1–5 (PNG/PDF), Tables 1–2, logistic residuals, linear comparisons, nominal conditional fitting intervals, alternative Quiet-index and four-point fits, and the grid checks. It can also be run in Google Colab.

## Interpretation

Friesen values are reconstructed from published fitted curves. Burnham subgroup means (approximately 41%, 46%, 44%) and SE bars (roughly 4 percentage points) are visually estimated, not published as exact numerical subgroup results. The combined output is a **hypothetical 0–100 index**, not a measured comprehension percentage or an experimentally validated conditional recovery probability. A shared-task experiment is needed to test the combination rule.
