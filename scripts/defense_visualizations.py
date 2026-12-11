# ============================================================
# DEFENSE SLIDE VISUALIZATIONS
# Copy each block into a new cell in your notebook
# Run them AFTER your existing cells (they depend on your
# already-defined variables: master_p, X, y, X_test, y_test,
# predictions, etr_pipe, num_cols, FEATURES, TARGETS)
# ============================================================


# ── CELL A ── EDA: Target Variable Distributions (for EDA slide)
# ─────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Distribution of Target Variables", fontsize=13, fontweight="bold")

targets_plot = {"PERFDIAM_MEAN": "Perforation Diameter (in)", 
                "HYDR_DIAM_IN":  "Hydraulic Diameter (in)"}

colors = ["steelblue", "#D4537E"]

for ax, (col, label), color in zip(axes, targets_plot.items(), colors):
    data = pd.to_numeric(master_p[col], errors="coerce").dropna()
    ax.hist(data, bins=40, color=color, edgecolor="white", linewidth=0.4)
    ax.axvline(data.mean(),   color="black", linestyle="--", linewidth=1.2, label=f"Mean = {data.mean():.3f}")
    ax.axvline(data.median(), color="gray",  linestyle=":",  linewidth=1.2, label=f"Median = {data.median():.3f}")
    ax.set_title(label, fontsize=11)
    ax.set_xlabel(label, fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    skew_val = data.skew()
    ax.text(0.97, 0.95, f"Skewness = {skew_val:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color="dimgray")
    ax.legend(fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig("slide_EDA_target_distributions.png", dpi=180, bbox_inches="tight")
plt.show()
print("Saved: slide_EDA_target_distributions.png")


# ── CELL B ── Spearman Heatmap (clean version for Spearman slide)
# ─────────────────────────────────────────────────────────────
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

feature_cols = ["CUM_PROP_LB", "Surface_pressure(psi)", "Injection_rate(bpm)",
                "PROP_LB_GAL", "PROP_SURF_LB_GAL", "is_proppant"]
target_cols  = ["PERFDIAM_MEAN", "HYDR_DIAM_IN"]

df_corr = master_p[feature_cols + target_cols].apply(pd.to_numeric, errors="coerce").dropna()

corr_matrix = pd.DataFrame(index=feature_cols, columns=target_cols)
for f in feature_cols:
    for t in target_cols:
        rho, _ = spearmanr(df_corr[f], df_corr[t])
        corr_matrix.loc[f, t] = round(rho, 3)
corr_matrix = corr_matrix.astype(float)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap="RdYlGn",
            vmin=-1, vmax=1, linewidths=0.5, ax=ax,
            annot_kws={"size": 11, "weight": "bold"})
ax.set_title("Spearman Correlation: Features vs Targets", fontsize=12, pad=12)
ax.set_xlabel("")
ax.set_ylabel("")
ax.tick_params(axis="x", labelsize=10)
ax.tick_params(axis="y", labelsize=9, rotation=0)
plt.tight_layout()
plt.savefig("slide_spearman_heatmap.png", dpi=180, bbox_inches="tight")
plt.show()
print("Saved: slide_spearman_heatmap.png")


# ── CELL C ── Model Comparison Bar Chart (for Model Comparison slide)
# ─────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

metric_rows = []
for name, pred in predictions.items():
    for i, target in enumerate(TARGETS):
        y_true = y_test[target].values
        y_hat  = pred[:, i]
        metric_rows.append({
            "model":  name,
            "target": target,
            "R²":     r2_score(y_true, y_hat),
            "MAE":    mean_absolute_error(y_true, y_hat),
            "RMSE":   np.sqrt(mean_squared_error(y_true, y_hat)),
        })
metrics_df = pd.DataFrame(metric_rows)

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Model Performance Comparison — PERFDIAM_MEAN", fontsize=12, fontweight="bold")

df_plot = metrics_df[metrics_df["target"] == "PERFDIAM_MEAN"].copy()
model_colors = {"ExtraTrees": "steelblue", "RandomForest": "seagreen",
                "Ridge": "crimson", "GBR": "darkorange",
                "Lasso": "#9b59b6", "ElasticNet": "#e67e22", "MLP": "#1abc9c"}

for ax, metric in zip(axes, ["R²", "MAE", "RMSE"]):
    colors_list = [model_colors.get(m, "gray") for m in df_plot["model"]]
    bars = ax.bar(df_plot["model"], df_plot[metric], color=colors_list, edgecolor="white", linewidth=0.5)
    ax.set_title(metric, fontsize=11)
    ax.set_ylabel(metric, fontsize=10)
    ax.tick_params(axis="x", rotation=35, labelsize=9)
    ax.spines[["top","right"]].set_visible(False)
    for bar, val in zip(bars, df_plot[metric]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("slide_model_comparison.png", dpi=180, bbox_inches="tight")
plt.show()
print("Saved: slide_model_comparison.png")


# ── CELL D ── Feature Importance Bar Chart (for Feature Importance slide)
# ─────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import numpy as np

# Extract feature importances from the trained ExtraTrees pipeline
preprocessor  = etr_pipe.named_steps["preprocess"]
multi_model   = etr_pipe.named_steps["model"]

# Average importance across both output estimators
importances = np.mean(
    [est.feature_importances_ for est in multi_model.estimators_], axis=0
)

# Get transformed feature names
try:
    ohe_cats = preprocessor.named_transformers_["cat"].categories_[0]
    ohe_names = [f"mesh_{c}" for c in ohe_cats]
    numeric_names = ["CUM_PROP_LB", "Surface_pressure(psi)", "Injection_rate(bpm)",
                     "PROP_LB_GAL", "PROP_SURF_LB_GAL", "is_proppant"]
    all_names = numeric_names + ohe_names
except:
    all_names = [f"Feature {i}" for i in range(len(importances))]

feat_imp = pd.Series(importances, index=all_names[:len(importances)]).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
colors_imp = ["steelblue" if v == feat_imp.max() else "#B5D4F4" for v in feat_imp.values]
ax.barh(feat_imp.index, feat_imp.values, color=colors_imp, edgecolor="white")
ax.set_title("ExtraTrees Feature Importance", fontsize=12, fontweight="bold")
ax.set_xlabel("Importance Score", fontsize=10)
ax.spines[["top","right"]].set_visible(False)
for i, (val, name) in enumerate(zip(feat_imp.values, feat_imp.index)):
    ax.text(val + 0.002, i, f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("slide_feature_importance.png", dpi=180, bbox_inches="tight")
plt.show()
print("Saved: slide_feature_importance.png")


# ── CELL E ── Predicted vs Actual Scatter (ExtraTrees, both targets)
# ─────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score

etr_pred = predictions["ExtraTrees"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("ExtraTrees: Predicted vs Actual", fontsize=12, fontweight="bold")

target_labels = {"PERFDIAM_MEAN": "Perforation Diameter (in)",
                 "HYDR_DIAM_IN":  "Hydraulic Diameter (in)"}
colors_scatter = ["steelblue", "#D4537E"]

for ax, (i, (col, label)), color in zip(axes, enumerate(target_labels.items()), colors_scatter):
    y_true = y_test[col].values
    y_hat  = etr_pred[:, i]
    r2     = r2_score(y_true, y_hat)
    lims   = [min(y_true.min(), y_hat.min()) * 0.97,
              max(y_true.max(), y_hat.max()) * 1.03]
    ax.scatter(y_true, y_hat, alpha=0.4, s=18, color=color, edgecolors="none")
    ax.plot(lims, lims, "k--", linewidth=1, label="Perfect fit")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(f"Actual {label}", fontsize=10)
    ax.set_ylabel(f"Predicted {label}", fontsize=10)
    ax.set_title(f"{label}\nR² = {r2:.4f}", fontsize=10)
    ax.legend(fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig("slide_predicted_vs_actual.png", dpi=180, bbox_inches="tight")
plt.show()
print("Saved: slide_predicted_vs_actual.png")


# ── CELL F ── OFAT Combined Summary (all 3 parameters, 1 figure)
# ─────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import numpy as np

baseline_row = X_train.sample(1, random_state=42).iloc[0].copy()
cum_min  = float(X["CUM_PROP_LB"].min())
cum_max  = float(X["CUM_PROP_LB"].max())
cum_grid = np.linspace(cum_min, cum_max, 60)

def make_sweep_df(base, cum_values):
    rows = []
    for v in cum_values:
        r = base.copy()
        r["CUM_PROP_LB"]    = v
        r["cum_prop_bin"]   = int(v // 5000)
        r["is_proppant"]    = 1 if v > 0 else 0
        rows.append(r)
    return pd.DataFrame(rows)

def predict_curves(df_sweep):
    preds = etr_pipe.predict(df_sweep)
    return preds[:, 0], preds[:, 1]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("OFAT Sensitivity Analysis — ExtraTrees Model", fontsize=13, fontweight="bold")

# Row 0 = PERFDIAM, Row 1 = HYDR_DIAM
# Col 0 = Injection rate, Col 1 = Proppant conc, Col 2 = Mesh size

inj_values  = [20, 35, 50]
ppg_values  = [4.0, 6.0, 7.5]
mesh_values = ["100", "20/40", "40/70"]
palette     = ["steelblue", "seagreen", "darkorange"]

# Injection rate
for val, color in zip(inj_values, palette):
    df_sw = make_sweep_df(baseline_row, cum_grid)
    df_sw["Injection_rate(bpm)"] = float(val)
    p, h = predict_curves(df_sw)
    axes[0,0].plot(cum_grid, p, label=f"{val} bpm", color=color)
    axes[1,0].plot(cum_grid, h, label=f"{val} bpm", color=color)
for ax, title in zip([axes[0,0], axes[1,0]], ["PERFDIAM_MEAN", "HYDR_DIAM_IN"]):
    ax.set_title(f"Injection Rate → {title}", fontsize=10)
    ax.set_xlabel("Cum. Proppant (lb)", fontsize=9)
    ax.set_ylabel("Diameter (in)", fontsize=9)
    ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)

# Proppant concentration
for val, color in zip(ppg_values, palette):
    df_sw = make_sweep_df(baseline_row, cum_grid)
    df_sw["PROP_LB_GAL"] = float(val)
    p, h = predict_curves(df_sw)
    axes[0,1].plot(cum_grid, p, label=f"{val} ppg", color=color)
    axes[1,1].plot(cum_grid, h, label=f"{val} ppg", color=color)
for ax, title in zip([axes[0,1], axes[1,1]], ["PERFDIAM_MEAN", "HYDR_DIAM_IN"]):
    ax.set_title(f"Proppant Conc. → {title}", fontsize=10)
    ax.set_xlabel("Cum. Proppant (lb)", fontsize=9)
    ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)

# Mesh size
for val, color in zip(mesh_values, palette):
    df_sw = make_sweep_df(baseline_row, cum_grid)
    df_sw["mesh_size_num"] = pd.Categorical([val]*len(df_sw),
                             categories=X["mesh_size_num"].cat.categories)
    p, h = predict_curves(df_sw)
    axes[0,2].plot(cum_grid, p, label=val, color=color)
    axes[1,2].plot(cum_grid, h, label=val, color=color)
for ax, title in zip([axes[0,2], axes[1,2]], ["PERFDIAM_MEAN", "HYDR_DIAM_IN"]):
    ax.set_title(f"Mesh Size → {title}", fontsize=10)
    ax.set_xlabel("Cum. Proppant (lb)", fontsize=9)
    ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)

plt.tight_layout()
plt.savefig("slide_OFAT_combined.png", dpi=180, bbox_inches="tight")
plt.show()
print("Saved: slide_OFAT_combined.png")
