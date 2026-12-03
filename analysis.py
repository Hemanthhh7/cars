"""Statistics, line fitting and k-means clustering. Writes figures/ and results.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from data import load_clean, FEATURES

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200})
BLUE, ORANGE, GREEN = "#2b6cb0", "#dd6b20", "#2f855a"
CLUSTER_COLS = [BLUE, ORANGE, GREEN, "#805ad5", "#c53030"]
res = {}


def r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


df, res["cleaning"] = load_clean()

# ---- Plot 1: distribution of mpg -------------------------------------------
m = df["mpg"]
res["mpg"] = dict(mean=m.mean(), median=m.median(), std=m.std(), skew=stats.skew(m),
                  kurt=stats.kurtosis(m), min=m.min(), max=m.max(),
                  q1=m.quantile(.25), q3=m.quantile(.75))
fig, ax = plt.subplots(figsize=(6.2, 2.5))
ax.hist(m, bins=22, color=BLUE, edgecolor="white")
ax.axvline(m.mean(), color=ORANGE, lw=1.8, label=f"mean = {m.mean():.1f}")
ax.axvline(m.median(), color=GREEN, lw=1.8, ls="--", label=f"median = {m.median():.1f}")
ax.set(xlabel="Fuel economy (miles per gallon)", ylabel="Number of cars")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig1_mpg_hist.png"); plt.close(fig)

# ---- Plot 2: line fitting weight -> mpg ------------------------------------
x, y = df["weight"].to_numpy(float), df["mpg"].to_numpy(float)
lin = lambda x, a, b: a * x + b
inv = lambda x, a, b: 1.0 / (a * x + b)           # constant fuel use per distance
p_lin, c_lin = curve_fit(lin, x, y)
p_inv, c_inv = curve_fit(inv, x, y, p0=[1e-5, 0.0])
xs = np.linspace(x.min(), x.max(), 300)

# 95% confidence band for the linear fit (analytic) and for the inverse (bootstrap)
n = len(x)
resid = y - lin(x, *p_lin)
se = np.sqrt(resid @ resid / (n - 2))
band = stats.t.ppf(.975, n - 2) * se * np.sqrt(1 / n + (xs - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
rng = np.random.default_rng(42)
boots = []
for _ in range(500):
    idx = rng.integers(0, n, n)
    pb, _ = curve_fit(inv, x[idx], y[idx], p0=p_inv)
    boots.append(inv(xs, *pb))
lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)

res["fit"] = dict(
    lin_slope=p_lin[0], lin_intercept=p_lin[1], lin_slope_err=np.sqrt(c_lin[0, 0]),
    lin_r2=r2(y, lin(x, *p_lin)), lin_rmse=float(np.sqrt(np.mean(resid ** 2))),
    inv_a=p_inv[0], inv_b=p_inv[1], inv_r2=r2(y, inv(x, *p_inv)),
    inv_rmse=float(np.sqrt(np.mean((y - inv(x, *p_inv)) ** 2))),
    pearson_r=stats.pearsonr(x, y)[0])

fig, ax = plt.subplots(figsize=(6.2, 2.9))
ax.scatter(x, y, s=10, alpha=.45, color="grey", label="cars")
ax.fill_between(xs, lo, hi, color=GREEN, alpha=.2)
ax.plot(xs, lin(xs, *p_lin), color=ORANGE, lw=2,
        label=f"linear: R$^2$ = {res['fit']['lin_r2']:.3f}")
ax.fill_between(xs, lin(xs, *p_lin) - band, lin(xs, *p_lin) + band, color=ORANGE, alpha=.25)
ax.plot(xs, inv(xs, *p_inv), color=GREEN, lw=2,
        label=f"inverse: R$^2$ = {res['fit']['inv_r2']:.3f}")
ax.set(xlabel="Vehicle weight (lb)", ylabel="Fuel economy (mpg)")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig2_weight_fit.png"); plt.close(fig)

# ---- Plot 3: correlation heatmap -------------------------------------------
corr = df[FEATURES].corr()
res["corr"] = corr.round(3).to_dict()
fig, ax = plt.subplots(figsize=(4.6, 3.3))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax,
            cbar_kws={"shrink": .8}, annot_kws={"size": 8})
ax.tick_params(axis="x", rotation=30)
fig.tight_layout(); fig.savefig(FIG / "fig3_corr_heatmap.png"); plt.close(fig)

# ---- Plot 4: elbow + silhouette, then clustering ---------------------------
X = StandardScaler().fit_transform(df[FEATURES])
ks = range(2, 9)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
    inertia.append(km.inertia_); sil.append(silhouette_score(X, km.labels_))
res["k_search"] = dict(k=list(ks), inertia=inertia, silhouette=sil)
best_k = 3   # chosen from elbow (see report); silhouette is checked below
res["best_k_by_silhouette"] = int(list(ks)[int(np.argmax(sil))])
res["chosen_k"] = best_k

fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.4))
axs[0].plot(list(ks), inertia, "o-", color=BLUE)
axs[0].axvline(best_k, color=ORANGE, ls="--"); axs[0].set(xlabel="k", ylabel="Inertia", title="Elbow")
axs[1].plot(list(ks), sil, "o-", color=GREEN)
axs[1].axvline(best_k, color=ORANGE, ls="--"); axs[1].set(xlabel="k", ylabel="Silhouette", title="Silhouette")
fig.tight_layout(); fig.savefig(FIG / "fig4_elbow_silhouette.png"); plt.close(fig)

km = KMeans(n_clusters=best_k, n_init=50, random_state=42).fit(X)
# order clusters by mean mpg (high -> low) so labels are stable and meaningful
order = df.assign(c=km.labels_).groupby("c")["mpg"].mean().sort_values(ascending=False).index
remap = {old: new for new, old in enumerate(order)}
df["cluster"] = [remap[c] for c in km.labels_]
res["silhouette_final"] = float(silhouette_score(X, df["cluster"]))
prof = df.groupby("cluster")[FEATURES + ["cylinders"]].mean().round(1)
prof["n"] = df["cluster"].value_counts().sort_index()
prof["pct_usa"] = (df.assign(u=df.origin.eq("Usa")).groupby("cluster")["u"].mean() * 100).round(0)
res["profile"] = prof.reset_index().to_dict(orient="records")
res["origin_by_cluster"] = pd_ct = df.groupby(["cluster", "origin"]).size().unstack(fill_value=0).to_dict()

fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.7))
for c in range(best_k):
    s = df[df.cluster == c]
    axs[0].scatter(s.weight, s.mpg, s=10, alpha=.7, color=CLUSTER_COLS[c], label=f"Cluster {c+1}")
    axs[1].scatter(s.horsepower, s.acceleration, s=10, alpha=.7, color=CLUSTER_COLS[c])
axs[0].set(xlabel="Weight (lb)", ylabel="mpg"); axs[1].set(xlabel="Horsepower", ylabel="0-60 acceleration (s)")
axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig5_clusters.png"); plt.close(fig)

json.dump(res, open(ROOT / "results.json", "w"), indent=2, default=float)
print(json.dumps({k: res[k] for k in ["cleaning", "mpg", "fit", "best_k_by_silhouette", "silhouette_final"]}, indent=1, default=float))
print(prof); print(df.groupby(["cluster","origin"]).size().unstack(fill_value=0))
print([round(s,3) for s in sil], [round(i) for i in inertia])
