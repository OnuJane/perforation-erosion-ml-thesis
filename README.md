# perforation-erosion-ml-thesis

Master's thesis code (Colorado School of Mines): machine-learning prediction of perforation erosion during hydraulic fracturing, from Oka-style synthetic data generation and cluster-level Monte Carlo simulation to model training, grouped validation and the final model.

| File | Contents |
|---|---|
| `notebooks/01_oka_synthetic_dataset.ipynb` | Oka-style erosion simulator and synthetic dataset generation |
| `notebooks/02_correlation_and_linear_regression.ipynb` | Correlation / mutual-information analysis and group-aware linear regression |
| `notebooks/03_first_model_tryout.ipynb` | First end-to-end modeling pass |
| `notebooks/04_perforation_monte_carlo.ipynb` | Perforation-level Monte Carlo erosion simulation |
| `notebooks/05_cluster_level_simulation.ipynb` | Cluster-level pump schedule and erosion simulation |
| `notebooks/06_single_cluster_dataset.ipynb` | Single-cluster simulation dataset build |
| `notebooks/07_final_thesis_work.ipynb` | Main thesis modeling across sensitivity cases |
| `notebooks/08_group_validation.ipynb` | Grouped cross-validation on the harmonized dataset |
| `notebooks/09_svr_lstm_groupkfold.ipynb` | SVR and LSTM with GroupKFold |
| `notebooks/10_thesis_run_field_validation.ipynb` | Full run with field-data validation |
| `notebooks/11_final_model_and_field_validation.ipynb` | Final model selection (Random Forest vs Extra Trees) and field case validation |
| `notebooks/12_dataset_plots.ipynb` | Plots of the harmonized dataset |
| `scripts/defense_visualizations.py` | Figures for the thesis defense |
| `exploration/perf_erosion_colab_starter.ipynb` | Colab starter (EDA to modeling) |
| `exploration/predicted_vs_actual.ipynb` | Early predicted-vs-actual comparison |
| `exploration/r2_metrics.ipynb` | Early R² comparison |
| `exploration/shap_analysis.ipynb` | SHAP feature importance |

## Notes

Data files and trained models are not included. Notebooks read data from local paths; update the file paths at the top of each notebook to point to your own copies.

Author: Jane Onu
