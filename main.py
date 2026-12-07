"""
Main entry point for Harmonic Energy Minimization Experiments.
Reference: Xiaojin Zhu, Zoubin Ghahramani, John Lafferty (ICML 2003).

Available phases:
- Phase 1: Binary benchmark across 4 datasets (Thresholding vs CMN, dense RBF)
- Phase 2: Joint (l, u) sensitivity analysis and 1-NN supervised baseline
- Phase 3: Scale selection & learning on MNIST_bin (Manual vs PageRank Entropy vs Direct vs Adjoint)
- Phase 4: Sparse symmetrized k-NN graph on the 3 Toy 2D datasets (excluding MNIST)
- Phase 5: Multiclass 10-digit MNIST (Balanced vs Imbalanced, Thresh vs CMN)
- Phase 6: Local averaging baselines (Nadaraya-Watson & k-NN) vs Harmonic across Toy 2D and MNIST
- Phase 7: 10-class MNIST anisotropic sigma optimization & ZGL Fig. 1-style digit graph
- Appendix: Real-world Geolife GPS Trajectories case study (App. 0, 0-bis, 1..5)
- CV (App. 6): Leakage-free nested cross-validation of the harmonic model on Geolife
- Overfit (App. 7): Overfitting diagnostics (effective capacity, calibration, stability) and preventions
- CV circles (App. 8): Nested cross-validation of the harmonic model on Concentric Circles
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment_utils import set_force_recompute
from experiments.phase1_binary_benchmark import run_phase1_benchmark
from experiments.phase2_lu_sensitivity import run_phase2_sensitivity
from experiments.phase3_sigma_study import run_phase3_sigma_study
from experiments.phase4_knn_toy2d import run_phase4_knn_toy2d
from experiments.phase5_multiclass_mnist import run_phase5_multiclass_mnist
from experiments.phase6_local_averaging import run_phase6_local_averaging
from experiments.phase7_mnist_multiclass_sigma import run_phase7_mnist_multiclass_sigma
from experiments.appendix0_geolife_prep import run_appendix0_geolife_prep
from experiments.appendix0b_geolife_eda import run_appendix0b_geolife_eda
from experiments.appendix1_geolife_binary import run_appendix1_geolife_binary
from experiments.appendix2_geolife_lu import run_appendix2_geolife_lu
from experiments.appendix3_geolife_sigma import run_appendix3_geolife_sigma
from experiments.appendix4_geolife_knn import run_appendix4_geolife_knn
from experiments.appendix5_geolife_multiclass import run_appendix5_geolife_multiclass
from experiments.appendix6_geolife_cv import run_appendix6_geolife_cv
from experiments.appendix7_geolife_overfitting import run_appendix7_geolife_overfitting
from experiments.appendix8_circles_cv import run_appendix8_circles_cv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Harmonic Energy Minimization experiments (Phases 1-5 and Geolife Appendix)."
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["1", "2", "3", "4", "5", "6", "7", "appendix", "cv", "overfit", "cvcircles", "all"],
        help=(
            "Specify which phase to run ('1'..'7', 'appendix', 'cv' for the Appendix 6 "
            "nested cross-validation, 'overfit' for the Appendix 7 overfitting study, "
            "'cvcircles' for the Appendix 8 nested cross-validation on Concentric Circles, "
            "or 'all'). Default: 'all'."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute steps even if their cached outputs already exist in results/.",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="After running, publish results/ to the orphan 'results' branch and push to origin.",
    )
    args = parser.parse_args()
    set_force_recompute(args.force)

    print("\n" + "=" * 90)
    print(" HARMONIC ENERGY MINIMIZATION — SEMI-SUPERVISED LEARNING (ICML 2003)")
    print("=" * 90)

    if args.phase in ("1", "all"):
        print("\n>>> STARTING PHASE 1: Binary Benchmark (Thresh vs CMN)...")
        run_phase1_benchmark()

    if args.phase in ("2", "all"):
        print("\n>>> STARTING PHASE 2: (l, u) Sensitivity & 1-NN Comparison...")
        run_phase2_sensitivity()

    if args.phase in ("3", "all"):
        print("\n>>> STARTING PHASE 3: Sigma Selection & Anisotropic Adjoint Learning (MNIST_bin)...")
        run_phase3_sigma_study()

    if args.phase in ("4", "all"):
        print("\n>>> STARTING PHASE 4: Sparse k-NN Graph on 2D Toy Manifolds...")
        run_phase4_knn_toy2d()

    if args.phase in ("5", "all"):
        print("\n>>> STARTING PHASE 5: Multiclass 10-Digit MNIST (Thresh vs CMN)...")
        run_phase5_multiclass_mnist()

    if args.phase in ("6", "all"):
        print("\n>>> STARTING PHASE 6: Local Averaging (NW & k-NN) vs Harmonic Diffusion...")
        run_phase6_local_averaging()

    if args.phase in ("7", "all"):
        print("\n>>> STARTING PHASE 7: 10-Class MNIST Anisotropic Sigma Optimization & Digit Graph...")
        run_phase7_mnist_multiclass_sigma()

    if args.phase in ("appendix", "all"):
        print("\n>>> STARTING APPENDIX 0: Geolife Data Preparation & Kinematic Features...")
        processed_npz = PROJECT_ROOT / "data" / "geolife_processed.npz"
        try:
            run_appendix0_geolife_prep()
        except FileNotFoundError as exc:
            if processed_npz.exists():
                print(
                    f"[INFO] Raw Geolife dataset not found locally ({exc}).\n"
                    f"[INFO] Reusing existing preprocessed master pool at '{processed_npz}'."
                )
            else:
                raise
        print("\n>>> STARTING APPENDIX 0-BIS: Geolife Anti-Leakage Diagnostic EDA...")
        run_appendix0b_geolife_eda()
        print("\n>>> STARTING APPENDIX 1: Geolife Binary Benchmark (Thresh vs CMN)...")
        run_appendix1_geolife_binary()
        print("\n>>> STARTING APPENDIX 2: Geolife Joint (l, u) Sensitivity...")
        run_appendix2_geolife_lu()
        print("\n>>> STARTING APPENDIX 3: Geolife Scale Selection & Anisotropic Learning...")
        run_appendix3_geolife_sigma()
        print("\n>>> STARTING APPENDIX 4: Geolife Sparse k-NN vs Dense RBF...")
        run_appendix4_geolife_knn()
        print("\n>>> STARTING APPENDIX 5: Geolife Multiclass 4-Mode Benchmark...")
        run_appendix5_geolife_multiclass()

    if args.phase in ("cv", "all"):
        print("\n>>> STARTING APPENDIX 6: Leakage-Free Nested Cross-Validation (Geolife)...")
        run_appendix6_geolife_cv()

    if args.phase in ("overfit", "all"):
        print("\n>>> STARTING APPENDIX 7: Overfitting Quantification & Prevention (Geolife)...")
        run_appendix7_geolife_overfitting()

    if args.phase in ("cvcircles", "all"):
        print("\n>>> STARTING APPENDIX 8: Nested Cross-Validation (Concentric Circles)...")
        run_appendix8_circles_cv()

    if args.publish:
        from scripts.publish_results import publish_results

        print("\n>>> PUBLISHING RESULTS TO ORPHAN 'results' BRANCH...")
        publish_results()

    print("\n" + "=" * 90)
    print(" EXECUTION FINISHED.")
    print(" Results stored in 'results/metrics/' and 'results/figures/'.")
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()
