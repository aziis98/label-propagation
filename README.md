# Experiment Results — Label Propagation via Diffusion on a Graph

> Auto-generated from `main` @ [`854ee10`](https://github.com/aziis98/label-propagation/commit/854ee101427a34a132910181fbd52f8a74d16a63) on 2026-12-06 17:12 UTC.
> This orphan branch keeps a single always-up-to-date commit of generated figures and metrics.

## Table of Contents

- [Phase 1 — Binary Benchmark (Thresh vs CMN)](#phase1)
- [Phase 2 — Joint (l, u) Sensitivity & 1-NN Baseline](#phase2)
- [Phase 3 — Scale Selection & Anisotropic Learning (MNIST)](#phase3)
- [Phase 4 — Sparse k-NN Graphs (Toy 2D)](#phase4)
- [Phase 5 — Multiclass 10-Digit MNIST](#phase5)
- [Phase 6 — Harmonic Diffusion vs Local Averaging (NW & k-NN)](#phase6)
- [Appendix 0 & 0-bis — Geolife Data Prep & Anti-Leakage EDA](#appendix0)
- [Appendix 1 — Geolife Binary Benchmark](#appendix1)
- [Appendix 2 — Geolife Joint (l, u) Sensitivity](#appendix2)
- [Appendix 3 — Geolife Scale Selection & ARD](#appendix3)
- [Appendix 4 — Geolife Sparse k-NN vs Dense RBF](#appendix4)
- [Appendix 5 — Geolife Multiclass (4 Transport Modes)](#appendix5)
- [Appendix 6 — Geolife Leakage-Free Nested Cross-Validation](#appendix6)
- [Appendix 7 — Geolife Overfitting Quantification & Prevention](#appendix7)
- [Shared / Other Artifacts](#other)

---

<a id="phase1"></a>
## Phase 1 — Binary Benchmark (Thresh vs CMN)

**Metrics:** [`phase1_plot_cache.npz`](metrics/phase1_plot_cache.npz), [`phase1_summary.csv`](metrics/phase1_summary.csv)

### Mnist Potential Hist ([PDF](figures/phase1_mnist_potential_hist.pdf))

![Mnist Potential Hist](figures/phase1_mnist_potential_hist.png)

### Toy2D Grid ([PDF](figures/phase1_toy2d_grid.pdf))

![Toy2D Grid](figures/phase1_toy2d_grid.png)

<a id="phase2"></a>
## Phase 2 — Joint (l, u) Sensitivity & 1-NN Baseline

**Metrics:** [`phase2_lu_grid.csv`](metrics/phase2_lu_grid.csv), [`phase2_tensors.npz`](metrics/phase2_tensors.npz)

### Curves Vs L ([PDF](figures/phase2_curves_vs_l.pdf))

![Curves Vs L](figures/phase2_curves_vs_l.png)

### Curves Vs U ([PDF](figures/phase2_curves_vs_u.pdf))

![Curves Vs U](figures/phase2_curves_vs_u.png)

### Heatmaps Lu ([PDF](figures/phase2_heatmaps_lu.pdf))

![Heatmaps Lu](figures/phase2_heatmaps_lu.png)

<a id="phase3"></a>
## Phase 3 — Scale Selection & Anisotropic Learning (MNIST)

**Metrics:** [`phase3_anisotropic_sigmas.npz`](metrics/phase3_anisotropic_sigmas.npz), [`phase3_entropy_scan_1d.csv`](metrics/phase3_entropy_scan_1d.csv), [`phase3_gradient_benchmark.csv`](metrics/phase3_gradient_benchmark.csv), [`phase3_methods_comparison.csv`](metrics/phase3_methods_comparison.csv), [`phase3_optimization_trajectories.csv`](metrics/phase3_optimization_trajectories.csv)

### Entropy Smoothing 1D ([PDF](figures/phase3_entropy_smoothing_1d.pdf))

![Entropy Smoothing 1D](figures/phase3_entropy_smoothing_1d.png)

### Gd Trajectories ([PDF](figures/phase3_gd_trajectories.pdf))

![Gd Trajectories](figures/phase3_gd_trajectories.png)

### Gradient Direct Vs Adjoint ([PDF](figures/phase3_gradient_direct_vs_adjoint.pdf))

![Gradient Direct Vs Adjoint](figures/phase3_gradient_direct_vs_adjoint.png)

### Mnist Sigma Map ([PDF](figures/phase3_mnist_sigma_map.pdf))

![Mnist Sigma Map](figures/phase3_mnist_sigma_map.png)

<a id="phase4"></a>
## Phase 4 — Sparse k-NN Graphs (Toy 2D)

**Metrics:** [`phase4_dense_vs_best_knn.csv`](metrics/phase4_dense_vs_best_knn.csv), [`phase4_knn_scan.csv`](metrics/phase4_knn_scan.csv), [`phase4_knn_vs_dense_l_curve.csv`](metrics/phase4_knn_vs_dense_l_curve.csv)

### Knn Accuracy And Components ([PDF](figures/phase4_knn_accuracy_and_components.pdf))

![Knn Accuracy And Components](figures/phase4_knn_accuracy_and_components.png)

### Knn Graph Potential Grid ([PDF](figures/phase4_knn_graph_potential_grid.pdf))

![Knn Graph Potential Grid](figures/phase4_knn_graph_potential_grid.png)

### Knn Vs Dense Vs L ([PDF](figures/phase4_knn_vs_dense_vs_l.pdf))

![Knn Vs Dense Vs L](figures/phase4_knn_vs_dense_vs_l.png)

<a id="phase5"></a>
## Phase 5 — Multiclass 10-Digit MNIST

**Metrics:** [`phase5_class_mass_diagnostics.csv`](metrics/phase5_class_mass_diagnostics.csv), [`phase5_confusion_matrices.json`](metrics/phase5_confusion_matrices.json), [`phase5_multiclass_curves.csv`](metrics/phase5_multiclass_curves.csv), [`phase5_plot_cache.json`](metrics/phase5_plot_cache.json)

### Class Mass Diagnostics ([PDF](figures/phase5_class_mass_diagnostics.pdf))

![Class Mass Diagnostics](figures/phase5_class_mass_diagnostics.png)

### Confusion Matrices ([PDF](figures/phase5_confusion_matrices.pdf))

![Confusion Matrices](figures/phase5_confusion_matrices.png)

### Multiclass Learning Curves ([PDF](figures/phase5_multiclass_learning_curves.pdf))

![Multiclass Learning Curves](figures/phase5_multiclass_learning_curves.png)

<a id="phase6"></a>
## Phase 6 — Harmonic Diffusion vs Local Averaging (NW & k-NN)

**Metrics:** [`phase6_local_averaging_curves.csv`](metrics/phase6_local_averaging_curves.csv), [`phase6_summary_low_l.csv`](metrics/phase6_summary_low_l.csv)

### Local Averaging Curves ([PDF](figures/phase6_local_averaging_curves.pdf))

![Local Averaging Curves](figures/phase6_local_averaging_curves.png)

### Toy2D Boundaries ([PDF](figures/phase6_toy2d_boundaries.pdf))

![Toy2D Boundaries](figures/phase6_toy2d_boundaries.png)

<a id="appendix0"></a>
## Appendix 0 & 0-bis — Geolife Data Prep & Anti-Leakage EDA

**Metrics:** [`appendix0b_geolife_eda_report.json`](metrics/appendix0b_geolife_eda_report.json), [`appendix0b_geolife_eda_summary.csv`](metrics/appendix0b_geolife_eda_summary.csv)

### Geolife Eda Map ([PDF](figures/appendix0_geolife_eda_map.pdf))

![Geolife Eda Map](figures/appendix0_geolife_eda_map.png)

### Geolife Eda Diagnostics ([PDF](figures/appendix0b_geolife_eda_diagnostics.pdf))

![Geolife Eda Diagnostics](figures/appendix0b_geolife_eda_diagnostics.png)

<a id="appendix1"></a>
## Appendix 1 — Geolife Binary Benchmark

**Metrics:** [`appendix1_geolife_summary.csv`](metrics/appendix1_geolife_summary.csv)

### Geolife Potential Hist ([PDF](figures/appendix1_geolife_potential_hist.pdf))

![Geolife Potential Hist](figures/appendix1_geolife_potential_hist.png)

### Geolife Potential Map ([PDF](figures/appendix1_geolife_potential_map.pdf))

![Geolife Potential Map](figures/appendix1_geolife_potential_map.png)

<a id="appendix2"></a>
## Appendix 2 — Geolife Joint (l, u) Sensitivity

**Metrics:** [`appendix2_geolife_lu_grid.csv`](metrics/appendix2_geolife_lu_grid.csv)

### Geolife Curves Lu ([PDF](figures/appendix2_geolife_curves_lu.pdf))

![Geolife Curves Lu](figures/appendix2_geolife_curves_lu.png)

### Geolife Heatmaps Lu ([PDF](figures/appendix2_geolife_heatmaps_lu.pdf))

![Geolife Heatmaps Lu](figures/appendix2_geolife_heatmaps_lu.png)

<a id="appendix3"></a>
## Appendix 3 — Geolife Scale Selection & ARD

**Metrics:** [`appendix3_geolife_anisotropic_sigmas.csv`](metrics/appendix3_geolife_anisotropic_sigmas.csv), [`appendix3_geolife_entropy_scan_1d.csv`](metrics/appendix3_geolife_entropy_scan_1d.csv), [`appendix3_geolife_gradient_benchmark.csv`](metrics/appendix3_geolife_gradient_benchmark.csv), [`appendix3_geolife_methods_comparison.csv`](metrics/appendix3_geolife_methods_comparison.csv), [`appendix3_geolife_trajectories.csv`](metrics/appendix3_geolife_trajectories.csv)

### Geolife Entropy 1D ([PDF](figures/appendix3_geolife_entropy_1d.pdf))

![Geolife Entropy 1D](figures/appendix3_geolife_entropy_1d.png)

### Geolife Feature Scales ([PDF](figures/appendix3_geolife_feature_scales.pdf))

![Geolife Feature Scales](figures/appendix3_geolife_feature_scales.png)

### Geolife Grad And Trajectories ([PDF](figures/appendix3_geolife_grad_and_trajectories.pdf))

![Geolife Grad And Trajectories](figures/appendix3_geolife_grad_and_trajectories.png)

<a id="appendix4"></a>
## Appendix 4 — Geolife Sparse k-NN vs Dense RBF

**Metrics:** [`appendix4_geolife_knn_scan.csv`](metrics/appendix4_geolife_knn_scan.csv), [`appendix4_geolife_knn_vs_dense_l_curve.csv`](metrics/appendix4_geolife_knn_vs_dense_l_curve.csv)

### Geolife Graph Map ([PDF](figures/appendix4_geolife_graph_map.pdf))

![Geolife Graph Map](figures/appendix4_geolife_graph_map.png)

### Geolife Knn Scan ([PDF](figures/appendix4_geolife_knn_scan.pdf))

![Geolife Knn Scan](figures/appendix4_geolife_knn_scan.png)

### Geolife Knn Vs Dense L ([PDF](figures/appendix4_geolife_knn_vs_dense_l.pdf))

![Geolife Knn Vs Dense L](figures/appendix4_geolife_knn_vs_dense_l.png)

<a id="appendix5"></a>
## Appendix 5 — Geolife Multiclass (4 Transport Modes)

**Metrics:** [`appendix5_geolife_class_mass_diagnostics.csv`](metrics/appendix5_geolife_class_mass_diagnostics.csv), [`appendix5_geolife_confusion_matrices.json`](metrics/appendix5_geolife_confusion_matrices.json), [`appendix5_geolife_multiclass_curves.csv`](metrics/appendix5_geolife_multiclass_curves.csv)

### Geolife Mass And Confusion ([PDF](figures/appendix5_geolife_mass_and_confusion.pdf))

![Geolife Mass And Confusion](figures/appendix5_geolife_mass_and_confusion.png)

### Geolife Multiclass Curves ([PDF](figures/appendix5_geolife_multiclass_curves.pdf))

![Geolife Multiclass Curves](figures/appendix5_geolife_multiclass_curves.png)

### Geolife Multiclass Map ([PDF](figures/appendix5_geolife_multiclass_map.pdf))

![Geolife Multiclass Map](figures/appendix5_geolife_multiclass_map.png)

<a id="appendix6"></a>
## Appendix 6 — Geolife Leakage-Free Nested Cross-Validation

**Metrics:** [`appendix6_geolife_cv_inner_grid.csv`](metrics/appendix6_geolife_cv_inner_grid.csv), [`appendix6_geolife_cv_outer_grid.csv`](metrics/appendix6_geolife_cv_outer_grid.csv), [`appendix6_geolife_cv_protocols.csv`](metrics/appendix6_geolife_cv_protocols.csv), [`appendix6_geolife_cv_report.json`](metrics/appendix6_geolife_cv_report.json), [`appendix6_geolife_cv_selection.csv`](metrics/appendix6_geolife_cv_selection.csv), [`appendix6_geolife_cv_summary.csv`](metrics/appendix6_geolife_cv_summary.csv)

### Geolife Cv Diagnostics ([PDF](figures/appendix6_geolife_cv_diagnostics.pdf))

![Geolife Cv Diagnostics](figures/appendix6_geolife_cv_diagnostics.png)

<a id="appendix7"></a>
## Appendix 7 — Geolife Overfitting Quantification & Prevention

**Metrics:** [`appendix7_capacity_curve.csv`](metrics/appendix7_capacity_curve.csv), [`appendix7_interpolation.csv`](metrics/appendix7_interpolation.csv), [`appendix7_label_noise.csv`](metrics/appendix7_label_noise.csv), [`appendix7_pagerank_eps.csv`](metrics/appendix7_pagerank_eps.csv), [`appendix7_prevention_1se.csv`](metrics/appendix7_prevention_1se.csv), [`appendix7_report.json`](metrics/appendix7_report.json), [`appendix7_selection_optimism.csv`](metrics/appendix7_selection_optimism.csv), [`appendix7_sigma_selection.csv`](metrics/appendix7_sigma_selection.csv), [`appendix7_stability.csv`](metrics/appendix7_stability.csv)

### Geolife Overfitting ([PDF](figures/appendix7_geolife_overfitting.pdf))

![Geolife Overfitting](figures/appendix7_geolife_overfitting.png)

<a id="other"></a>
## Shared / Other Artifacts

**Metrics:** [`appendix_geolife_audit.json`](metrics/appendix_geolife_audit.json), [`appendix_geolife_fixed_sigmas.json`](metrics/appendix_geolife_fixed_sigmas.json), [`fixed_sigmas.json`](metrics/fixed_sigmas.json)
