from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import t

OUT = Path("reproduced_outputs")
OUT.mkdir(parents=True, exist_ok=True)

# Exact, published (but rounded) original Friesen Table X fit parameters:
FRIESEN = {
    "Nucleus-22 / 20 electrodes": {"n": 10, "Q": 87.1, "PRT": 6.47, "slope": 0.30},
    "Clarion / 7-8 electrodes": {"n": 9, "Q": 68.8, "PRT": 6.86, "slope": 0.31},
}
NOISE_LABELS = ["Quiet", "+15 dB", "+10 dB", "+5 dB", "0 dB"]
N_SAMPLES = np.array([0., 5., 10., 15., 20.])
SNR_FINITE = np.array([15., 10., 5., 0.])

def friesen_original_sigmoid(snr, Q, PRT, slope):
    return Q / (1. + np.exp(-slope * (np.asarray(snr) - PRT)))

def reconstructed(group):
    return np.r_[group["Q"], friesen_original_sigmoid(
        SNR_FINITE, group["Q"], group["PRT"], group["slope"])]

groups = list(FRIESEN.values())
nu = reconstructed(groups[0]); cl = reconstructed(groups[1])
source_y = (groups[0]["n"]*nu + groups[1]["n"]*cl) / (
    groups[0]["n"] + groups[1]["n"])

def logistic(n, L, k, N0):
    n = np.asarray(n)
    return L / (1. + np.exp(k * (n - N0)))

fit, cov = curve_fit(logistic, N_SAMPLES, source_y, p0=[80., .3, 13.],
                     bounds=([0, 1.e-4, -100], [100, 10, 100]), maxfev=100000)
L, k, N0 = map(float, fit)
fit_y = logistic(N_SAMPLES, *fit)
residual = source_y - fit_y
sse = float(np.sum(residual**2))
rmse = float(np.sqrt(np.mean(residual**2)))
r2 = 1. - sse / float(np.sum((source_y-source_y.mean())**2))
assert np.allclose(source_y, [78.43157895,72.71976208,57.69106705,29.67024125,9.2269517],atol=1.e-6)
assert np.allclose(fit, [79.6313436, .29630508, 13.2267498], atol=1.e-5)

# Reproduce the linear comparisons and conditional fit intervals.
line_coef = np.polyfit(N_SAMPLES, source_y, 1)
line_fitted = np.polyval(line_coef, N_SAMPLES)
line_sse = float(np.sum((source_y - line_fitted)**2))
line_r2 = 1. - line_sse/float(np.sum((source_y-source_y.mean())**2))
quiet_slope = float(np.sum(N_SAMPLES*(source_y-source_y[0])) / np.sum(N_SAMPLES**2))
anchored_fitted = source_y[0] + quiet_slope*N_SAMPLES
anchored_sse = float(np.sum((source_y - anchored_fitted)**2))
anchored_r2 = 1. - anchored_sse/float(np.sum((source_y-source_y.mean())**2))
fit_se = np.sqrt(np.diag(cov))
tcrit = float(t.ppf(.975, len(source_y)-len(fit)))
ci_low, ci_high = fit-tcrit*fit_se, fit+tcrit*fit_se
fourpoint = lambda x, k, N0: source_y[0]/(1+np.exp(k*(np.asarray(x)-N0)))
params_4, _ = curve_fit(fourpoint, N_SAMPLES[1:], source_y[1:], p0=[.3,13],maxfev=100000)
assert abs(line_r2-.9521) < .0001 and abs(anchored_r2-.9256)<.0001
assert np.allclose(params_4,[.30390919,13.36632604],atol=1e-5)
pd.DataFrame([{'Fit':'Logistic','R2':r2,'SSE':sse,'RMSE':rmse},
              {'Fit':'Unconstrained linear','R2':line_r2,'SSE':line_sse,'RMSE':np.sqrt(line_sse/5)},
              {'Fit':'Quiet-anchored linear','R2':anchored_r2,'SSE':anchored_sse,'RMSE':np.sqrt(anchored_sse/5)}]).to_csv(OUT/'Fit_Comparisons.csv',index=False)
pd.DataFrame({'Parameter':['L','k','N0'],'Estimate':fit,'Covariance SE':fit_se,
              'Lower nominal 95%':ci_low,'Upper nominal 95%':ci_high}).to_csv(
              OUT/'Nominal_Conditional_Fit_Intervals.csv',index=False)
pd.DataFrame([{'Fit':'Four finite-SNR values, Quiet reference as asymptote',
               'Fixed asymptote':source_y[0],'k':params_4[0],'N0':params_4[1]}]).to_csv(
               OUT/'Four_Point_Alternative_Fit.csv',index=False)


# Burnham Figure 3 subgroup n=17: values and standard-error bars visually estimated.
P_SAMPLES = np.array([0., 8., 16.])
B_MEANS = np.array([41., 46., 44.])
B_APPROX_SE = np.array([4., 4., 4.])   # NOT exact source-published SEs

def B(p):
    p = np.asarray(p)
    return 41 + 1.0625*p - 0.0546875*p**2

alpha = 1.0625/(2*.0546875)
bvertex = float(B(alpha))
rmax = bvertex/100.
beta1 = 100.*.0546875/bvertex
beta2limit = beta1/20.
scenarios = {"Baseline":0., "Saturation":-beta2limit,
             "Amplification":beta2limit}

def R(n,p,beta2):
    return rmax*(1. - (beta1 + beta2*np.asarray(n))*(np.asarray(p)-alpha)**2/100.)

def C(n,p,beta2):
    a = logistic(n,*fit)
    return a + (100.-a)*R(n,p,beta2)

# Table 1 directly corresponds to the current manuscript's table labeling.
t1 = []
for name, b2 in scenarios.items():
    c = float(C(20,0,b2))
    t1.append({"Assumed scenario":name,"beta2":round(b2,9),
               "C(20,0) index units":round(c,2),
               "Difference from A(20) index units":round(c-float(logistic(20,*fit)),2),
               "Empirically measured joint value?":"No"})
pd.DataFrame(t1).to_csv(OUT/"Table1_Hypothetical_Index_Sensitivity.csv",index=False)
assert [round(float(C(20,0,b2)),2) for b2 in scenarios.values()] == [46.57,51.24,41.89]

# Table 2: within-study normalization is LEGACY comparison only, not C inputs.
t2 = []
for lab,n,v in zip(NOISE_LABELS,N_SAMPLES,source_y):
    t2.append({"Source and condition":f"Friesen: {lab}", "Constructed input":str(int(n)),
               "Source-scale score (%)":round(float(v),2),
               "Legacy normalized (%)":round(float(100*v/source_y[0]),2),
               "Data provenance":"Reconstructed from published fitted curves"})
for p,v in zip(P_SAMPLES,B_MEANS):
    t2.append({"Source and condition":f"Burnham: {int(p)}% reduction",
               "Constructed input":f"P = {int(p)}",
               "Source-scale score (%)":round(float(v),2),
               "Legacy normalized (%)":round(float(100*v/bvertex),2),
               "Data provenance":"Graph-estimated mean; approximately ±4 pp SE"})
pd.DataFrame(t2).to_csv(OUT/"Table2_Source_Data_and_Legacy_Normalization.csv",index=False)

# All tested-point scenarios, preserving units as 'index', not comprehension %.
scenario_rows=[]
for lab,n in zip(NOISE_LABELS,N_SAMPLES):
    for p in P_SAMPLES:
        row={"Listening condition":lab,"Constructed N":n,"Text reduction P (%)":p,
             "Reconstructed audio score (%)":float(logistic(n,*fit)),
             "Approximate caption-question score (%)":float(B(p))}
        for name,b2 in scenarios.items():
            row[f"{name} hypothetical index C"] = float(C(n,p,b2))
        scenario_rows.append(row)
pd.DataFrame(scenario_rows).to_csv(OUT/"All_15_Test_Point_Scenarios.csv",index=False,float_format="%.8f")

pd.DataFrame({"Condition":NOISE_LABELS,"Constructed N":N_SAMPLES,
              "Nucleus Table X reconstructed (%)":nu,
              "Clarion Table X reconstructed (%)":cl,
              "Sample-size-weighted reconstructed (%)":source_y,
              "New logistic fit (%)":fit_y,
              "Residual (source minus fit), percentage points":residual}).to_csv(
                  OUT/"Friesen_Source_Reconstruction_Residuals.csv",index=False,float_format="%.8f")

# Four finite-SNR datapoints plus assumed effective Quiet SNR: source assumptions,
# not measured extra SNRs or an empirical choice of the most accurate Quiet SNR.
quiet_rows=[]
for quiet_snr in [20.,22.5,25.,30.,40.]:
    x=np.r_[20.-quiet_snr,[5.,10.,15.,20.]]
    ps,_=curve_fit(logistic,x,source_y,p0=[80,.3,13],
                   bounds=([0,1.e-4,-100],[100,10,100]),maxfev=100000)
    err=source_y-logistic(x,*ps)
    quiet_rows.append({"Assumed effective Quiet SNR (dB)":quiet_snr,
                       "Constructed Quiet index":x[0],"L":ps[0],"k":ps[1],"N0":ps[2],
                       "RMSE (percentage points)":np.sqrt(np.mean(err**2))})
pd.DataFrame(quiet_rows).to_csv(OUT/"Friesen_Quiet_Index_Sensitivity.csv",index=False,float_format="%.8f")

# Sensitivity examples are illustrative, not statistical confidence intervals.
burnham_rows=[]
for name,y in [("Nominal",[41,46,44]),("Strict +1 pp",[41,46,45]),
               ("Moderate -2 pp",[41,44,44]),("Moderate -3 pp",[41,43,44]),
               ("Moderate -4 pp",[41,42,44])]:
    a2,a1,a0=np.polyfit(P_SAMPLES,y,2)
    vertex = (-a1/(2*a2)) if abs(a2)>1e-10 else np.nan
    burnham_rows.append({"Sensitivity scenario":name,"P=0 estimate":y[0],
                         "P=8 estimate":y[1],"P=16 estimate":y[2],
                         "Quadratic curvature":a2,
                         "Vertex P (%)":vertex,
                         "Interior maximum (0 to 16%)": bool(a2<0 and 0<=vertex<=16)})
pd.DataFrame(burnham_rows).to_csv(OUT/"Burnham_Vertex_Sensitivity.csv",index=False,float_format="%.8f")

# Check the complete modeled domain and three scenarios.
n_grid=np.linspace(0,20,1001)[:,None]
p_grid=np.linspace(0,16,801)[None,:]
valid=[]
for name,b2 in scenarios.items():
    a=logistic(n_grid,*fit)
    r=R(n_grid,p_grid,b2)
    c=C(n_grid,p_grid,b2)
    assert np.all(np.isfinite(c))
    assert r.min()>=-1.e-10 and r.max()<=1+1.e-10
    assert c.min()>=0 and c.max()<=100
    assert np.all(c+1.e-10>=a)
    assert np.all(np.diff(c,axis=0)<0)
    valid.append({"Scenario":name,"beta2":b2,"Min R":float(r.min()),
                  "Max R":float(r.max()),"Min hypothetical index C":float(c.min()),
                  "Max hypothetical index C":float(c.max()),
                  "Monotonic decrease in C with N":True})
pd.DataFrame(valid).to_csv(OUT/"Combined_Model_Bounds_and_Monotonicity.csv",index=False,float_format="%.9f")

# Reproduce all five graphics with consistent annotation and domain. The source
# manuscript-embedded PNGs are canonical; these are re-rendered from the
# same numerical inputs and are not expected to match image bytes.
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'font.size':10,'axes.titlesize':11})
xs=np.linspace(0,20,501)
fig,ax=plt.subplots(figsize=(8.4,5.6))
ax.plot(xs,logistic(xs,*fit),label="Re-fitted raw-scale logistic")
ax.scatter(N_SAMPLES,source_y,s=35,label="Reconstructed from published sigmoid fits",zorder=3)
ax.set(ylim=(0,100),xlim=(-.6,20.6),ylabel="HINT words recognized in sentences (%)",
       xlabel="Listening condition (N = 0, 5, 10, 15, 20)",
       title="Figure 1. Friesen-derived HINT recognition and logistic approximation")
ax.set_xticks(N_SAMPLES,NOISE_LABELS)
ax.grid(alpha=.12);ax.legend(fontsize=8,loc='lower left')
fig.tight_layout()
fig.savefig(OUT/"Figure1_Friesen_Logistic.png",dpi=300)
fig.savefig(OUT/"Figure1_Friesen_Logistic.pdf")
plt.close(fig)

xs=np.linspace(0,16,501)
fig,ax=plt.subplots(figsize=(8.4,5.6))
ax.plot(xs,B(xs),label="Exploratory quadratic interpolation")
ax.errorbar(P_SAMPLES,B_MEANS,yerr=B_APPROX_SE,fmt='o',capsize=4,
            label="Graph-estimated means ± approximate SE")
ax.axvline(alpha,linestyle='--',label="Calculated vertex: 9.71% (not an observed optimum)")
ax.set(xlim=(-.5,16.5),ylim=(0,100),xlabel="Overall caption text reduction P (%)",
       ylabel="Comprehension questionnaire score (%)",
       title="Figure 2. Burnham subgroup: exploratory quadratic")
ax.grid(alpha=.12);ax.legend(fontsize=8,loc='lower left')
fig.tight_layout()
fig.savefig(OUT/"Figure2_Burnham_Quadratic.png",dpi=300)
fig.savefig(OUT/"Figure2_Burnham_Quadratic.pdf")
plt.close(fig)

NN,PP=np.meshgrid(np.linspace(0,20,241),np.linspace(0,16,193))
levels=np.linspace(40,90,21)
contours=np.array([50,60,70,80])
for number,(name,b2) in enumerate(scenarios.items(),3):
    fig,ax=plt.subplots(figsize=(8.4,5.6))
    z=C(NN,PP,b2)
    # All panels have the same bounds and colors for honest comparisons.
    color=ax.contourf(NN,PP,z,levels=levels,cmap='viridis',extend='neither')
    lines=ax.contour(NN,PP,z,levels=contours,colors='black',linewidths=.55,alpha=.75)
    ax.clabel(lines,fmt='%d',inline=True,fontsize=8)
    ax.axhline(alpha,linestyle='--',color='white',linewidth=1.5)
    ax.set(xlim=(0,20),ylim=(0,16),xlabel="Constructed noise index N",
           ylabel="Overall caption text reduction P (%)",
           title=f"Figure {number}. {name} hypothetical sensitivity: β₂ = {b2:+.6f}")
    cb=fig.colorbar(color,ax=ax,ticks=np.arange(40,91,5))
    cb.set_label('Hypothetical combined INDEX (0–100; not measured %)')
    fig.tight_layout()
    fig.savefig(OUT/f"Figure{number}_{name}_Hypothetical.png",dpi=300)
    fig.savefig(OUT/f"Figure{number}_{name}_Hypothetical.pdf")
    plt.close(fig)

with (OUT/"Numerical_Checks.txt").open('w') as f:
    f.write('Reconstructed Friesen pooled percentages: '+str(source_y.tolist())+'\n')
    f.write(f'Fitted L={L:.10f}, k={k:.10f}, N0={N0:.10f}\n')
    f.write(f'Friesen SSE={sse:.8f}, RMSE={rmse:.8f} pp, R2={r2:.9f}\n')
    f.write(f'Burnham alpha={alpha:.9f}, B(alpha)={bvertex:.9f}, beta1={beta1:.9f}, rmax={rmax:.9f}\n')
    f.write(f'Unconstrained linear: SSE={line_sse:.6f}, R2={line_r2:.6f}\n')
    f.write(f'Quiet-anchored linear: SSE={anchored_sse:.6f}, R2={anchored_r2:.6f}\n')
    f.write(f'Nominal fit t critical, df=2: {tcrit:.6f}\n')
    for name,lo,hi in zip(['L','k','N0'],ci_low,ci_high):
        f.write(f'{name} conditional interval: {lo:.6f} to {hi:.6f}\n')
    f.write(f'Four-point alternative fixed-asymptote fit: k={params_4[0]:.8f}, N0={params_4[1]:.8f}\n')
    for name,b2 in scenarios.items():
        f.write(f'{name}: beta2={b2:+.9f}, C(20,0)={float(C(20,0,b2)):.8f} index units\n')
    f.write('All dense-grid model checks passed. Outputs are hypothetical, not validated comprehension percentages.\n')

print('Success: generated five figures (PNG+PDF), source and scenario tables,')
print('      sensitivity analyses, residuals, and validation checks in', OUT)
print((OUT/'Numerical_Checks.txt').read_text())
