import argparse
import time

import numpy as np
from clustpy.centroid import (
    DipMeans,
    GMeans,
    PGMeans,
    ProjectedDipMeans,
    XMeans,
)
from clustpy.centroid.xmeans import _clustering_score
from clustpy.density import MultiDensityDBSCAN, SkinnyDip
from clustpy.spectral import SpecialK
from hdbscan import validity_index
from kneed import KneeLocator
from kneeliverse import dfdt, lmethod, menger
from Pipeline.DPA import DensityPeakAdvanced
from pyclustering.cluster.elbow import elbow as pycl_elbow
from sklearn.cluster import HDBSCAN, OPTICS, AffinityPropagation, MeanShift
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.utils import check_random_state

from benchmark import (
    ACM,
    PostHoc,
    _calculate_inertia,
    benchmark_base,
    benchmark_center_regularity,
    benchmark_density_diff,
    benchmark_elongation,
    benchmark_hardness,
    benchmark_n_clusters,
    benchmark_n_features,
    benchmark_n_noise_features,
    benchmark_n_outliers,
    benchmark_n_samples,
    benchmark_non_gaussian,
    benchmark_one_cluster,
    benchmark_random,
    benchmark_random_gen,
    benchmark_real_world,
    benchmark_runtime_n_clusters,
    benchmark_runtime_n_features,
    benchmark_runtime_n_samples,
    benchmark_sklearn,
    benchmark_unbalance,
    benchmark_variance,
)
from methods.adpc import ADPC
from methods.asc import AutomaticSpectralClustering
from methods.bayesian_kmeans import BayesianKMeans
from methods.disco import disco_score
from methods.eigengap import SpectralClusteringEigengap
from methods.mdl_rvq import MDLRobustVectorQuantisation
from methods.posthocs import (
    simplified_silhouette,
    my_dunn,
    my_hartigan,
    my_jump,
    my_sdbw,
    my_gap_statistic,
    information_theory_score_full,
    cvnn_score_fix,
    prediction_strength
)
from methods.ric import RIC
from methods.stsc import SelfTuningSpectralClustering
from methods.torque import TorqueClustering
from methods.uniforce import My_UniForCE


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-e",
        "--experiment",
        type=str,
        default="features",
        help="Experiment to be run.",
    )

    parser.add_argument(
        "-d",
        "--dataset",
        nargs="+",
        type=int,
        default=None,
        help="The dataset indices to evaluate. By default evaluates all",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Results output path.",
    )

    parser.add_argument(
        "-n",
        "--dataname",
        type=str,
        nargs="+",
        default=None,
        help="List of real-world (optdigits, symbols, ...), non-gaussian (shell, moons, ...) or single cluster (gaussian, uniform) dataset names",
    )

    parser.add_argument(
        "-v",
        "--values",
        nargs="+",
        type=float,
        default=None,
        help="List of experiment values separated by spaces (floats only)"
    )

    parser.add_argument(
        "-m",
        "--method",
        nargs="+",
        type=int,
        default=None,
        help="Indices of methods to consider (e.g., 27 = XMeans - see method_registry for more information)",
    )

    parser.add_argument(
        "--n_datasets",
        type=int,
        default=10,
        help="Number of sampled datasets for each setting.",
    )

    parser.add_argument(
        "--n_repeats",
        type=int,
        default=10,
        help="Number of repeats for each dataset.",
    )

    parser.add_argument(
        "--posthoc",
        action="store_true",
        help="Only process post-hoc methods."
    )

    parser.add_argument(
        "--acm",
        action="store_true",
        help="Only process automatic clustering methods."
    )

    args = parser.parse_args()
    return args


"""
Individual PostHoc Wrappers
"""


def _get_results_with_best_inertia(ks: np.ndarray, inertias: np.ndarray):
        unique_k = np.unique(ks)
        best_indices = np.zeros(len(unique_k), dtype=np.uint16)
        for i, k in enumerate(unique_k):
            indices = np.where(ks == k)[0]
            best_inertia_idx = np.argmin(inertias[indices])
            best_indices[i] = indices[best_inertia_idx]
        return unique_k, best_indices


class PostHoc_CVNN(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        labels_list = [l for l in labels]
        scores = cvnn_score(X, labels_list, **self.params)
        idx = np.argmin(scores)
        return ks[idx], labels[idx]


class PostHoc_CVNN_fix(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        labels_list = [l for l in labels]
        scores = cvnn_score_fix(X, labels_list, **self.params)
        idx = np.argmin(scores)
        return ks[idx], labels[idx]


class PostHoc_Kneedle(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        unique_k, best_indices = _get_results_with_best_inertia(ks, inertias)
        knee_idx = KneeLocator(unique_k, inertias[best_indices], curve="convex", direction="decreasing", **self.params).knee
        if knee_idx is not None:
            knee_idx = knee_idx - unique_k[0]
            return unique_k[knee_idx], labels[best_indices[knee_idx]]
        else:
            return 1, np.zeros(X.shape[0], dtype=np.int32)


class PostHoc_Pyclustering(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        unique_k, best_indices = _get_results_with_best_inertia(ks, inertias)
        pyclust_elbow = pycl_elbow(X, unique_k[0], unique_k[-1], ccore=False)
        pyclust_elbow._elbow__wce = inertias[best_indices].copy()
        pyclust_elbow._elbow__calculate_elbows()
        pyclust_elbow._elbow__find_optimal_kvalue()
        knee_idx = pyclust_elbow._elbow__kvalue - unique_k[0]
        return unique_k[knee_idx], labels[best_indices[knee_idx]]


class PostHoc_LMethod(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        unique_k, best_indices = _get_results_with_best_inertia(ks, inertias)
        x_data = np.array(unique_k, dtype=float)
        knee_idx = lmethod.get_knee(x_data, inertias[best_indices])[0]
        return unique_k[knee_idx], labels[best_indices[knee_idx]]


class PostHoc_Menger(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        unique_k, best_indices = _get_results_with_best_inertia(ks, inertias)
        X_norm = (unique_k - unique_k[0]) / (unique_k[-1] - unique_k[0])
        Y_norm = (inertias[best_indices] - inertias[best_indices].min()) / (inertias[best_indices].max() - inertias[best_indices].min())
        points = np.c_[X_norm, Y_norm]
        knee_idx = menger.knee(points)
        return unique_k[knee_idx], labels[best_indices[knee_idx]]


class PostHoc_DFDT(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        unique_k, best_indices = _get_results_with_best_inertia(ks, inertias)
        x_data = np.array(unique_k, dtype=float)
        knee_idx = dfdt.get_knee(x_data, inertias[best_indices])
        return unique_k[knee_idx], labels[best_indices[knee_idx]]


class PostHoc_GAP(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        unique_k, best_indices = _get_results_with_best_inertia(ks, inertias)
        random_state = check_random_state(42)
        if self.params is None:
            my_params = {}
        else:
            my_params = self.params.copy()
        if "n_boots" not in my_params:
            my_params["n_boots"] = 50
        if "use_log" not in my_params:
            my_params["use_log"] = True
        if "weighted" not in my_params:
            my_params["weighted"] = False
        if "use_principal_components" not in my_params:
            my_params["use_principal_components"] = True
        if "stopping_criterion" not in my_params:
            my_params["stopping_criterion"] = "original"
        best_index = my_gap_statistic(X, unique_k, labels[best_indices], random_state=random_state, **my_params)[0]
        return unique_k[best_index], labels[best_indices[best_index]]


class PostHoc_PredictionStrength(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        unique_k, best_indices = _get_results_with_best_inertia(ks, inertias)
        best_k, _ = prediction_strength(X, unique_k.max(), random_state=42)
        return best_k, labels[best_indices[best_k - 1]]


class PostHoc_Hartigan(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        if self.params is None:
            my_params = {}
        else:
            my_params = self.params.copy()
        if "strategy" not in my_params:
            my_params["strategy"] = "difference"
        assert my_params["strategy"] in ["original", "difference", "ratio"], "Strategy for Hartigan has to be 'original', 'difference', or 'ratio'"
        unique_k, best_indices = _get_results_with_best_inertia(ks, inertias)
        posthoc_scores = np.zeros(len(unique_k) - 1)
        for i in range(len(unique_k) - 1):
            posthoc_hartigan = my_hartigan(X, labels[best_indices[i]], labels[best_indices[i + 1]])
            posthoc_scores[i] = posthoc_hartigan
        if my_params["strategy"] == "original":
            best_score_idx = np.where(posthoc_scores <= 10)[0][0]
        elif my_params["strategy"] == "difference":
            best_score_idx = np.argmax(posthoc_scores[:-1] - posthoc_scores[1:]) + 1
        else:
            best_score_idx = np.argmax(posthoc_scores[:-1] / posthoc_scores[1:]) + 1

        return unique_k[best_score_idx], labels[best_indices[best_score_idx]]


class PostHoc_Jump(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        unique_k, best_indices = _get_results_with_best_inertia(ks, inertias)
        posthoc_scores = np.zeros(len(unique_k))
        for i in range(1, len(unique_k)):
            posthoc_jump = my_jump(X, labels[best_indices[i]], labels[best_indices[i-1]])
            posthoc_scores[i] = posthoc_jump
        best_score_idx = np.argmax(posthoc_scores)

        return unique_k[best_score_idx], labels[best_indices[best_score_idx]]


class PostHoc_BIC(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        assert "split_criterion" in self.params.keys() and self.params
        if self.params is None:
            my_params = {}
        else:
            my_params = self.params.copy()
        if "split_criterion" not in my_params:
            my_params["split_criterion"] = "bic-original"
        assert my_params["split_criterion"] in ["bic-original", "bic-corrected", "aic-original", "aic-corrected"]
        n_points = X.shape[0]
        n_dims = X.shape[1]
        cluster_scores = [_clustering_score(n_points, np.unique(labels[idx], return_counts=True)[1], n_dims, inertia, split_criterion=my_params["split_criterion"]) for idx, inertia in enumerate(inertias)]
        best_score_idx = np.argmax(cluster_scores)
        return ks[best_score_idx], labels[best_score_idx]


class PostHoc_DBCV(PostHoc):

    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray]:
        posthoc_scores = []
        for lab in labels:
            _, cluster_sizes = np.unique(lab, return_counts=True)
            if 1 in cluster_sizes:
                posthoc_scores.append(-1)
            else:
                posthoc_scores.append(validity_index(X, lab, **self.params))
        best_score_idx = np.argmax(posthoc_scores)
        return ks[best_score_idx], labels[best_score_idx]


def run_experiments(args):
    start_time = time.time()
    kmax = 150
    significance = 0.001 # common significance param
    significance_gmeans = 0.0001
    significance_skinnydip = 0.05
    significance_specialk = 0.01
    n_neighbors = 5
    # for running methods separately
    method_registry = {
                       0: PostHoc("ControlARI", ari, True, use_gt=True),
                       1: PostHoc("SIL", silhouette_score, True, True),
                       2: PostHoc("SIL-simpl", simplified_silhouette, True, True),
                       3: PostHoc("DB", davies_bouldin_score, False, True),
                       4: PostHoc("CH", calinski_harabasz_score, True, True),
                       5: PostHoc("Dunn", my_dunn, True, True),
                       6: PostHoc("S_Dbw", my_sdbw, False, True),
                       7: PostHoc("DISCO", disco_score, True, True, {"min_points": n_neighbors}),
                       8: PostHoc_DBCV("DBCV", validity_index, True, True),
                       9: PostHoc_Hartigan("Hartigan_diff", None, True, False, {"strategy": "difference"}),
                       10: PostHoc_Hartigan("Hartigan_orig", None, True, False, {"strategy": "original"}),
                       11: PostHoc_Jump("Jump", None, True, False),
                       12: PostHoc_GAP("GAP", None, True, False, params={"use_log": True, "weighted": False, "use_principal_components": True, "stopping_criterion": "original"}),
                       13: PostHoc_GAP("GAP-full", None, True, False, params={"use_log": True, "weighted": False, "use_principal_components": True, "stopping_criterion": "max"}),
                       14: PostHoc_GAP("GAP*", None, True, False, params={"use_log": False, "weighted": False, "use_principal_components": True, "stopping_criterion": "original"}),
                       15: PostHoc_GAP("Weighted-GAP", None, True, False, params={"use_log": True, "weighted": True, "use_principal_components": True, "stopping_criterion": "original"}),
                       16: PostHoc_GAP("DD-Weighted-GAP", None, True, False, params={"use_log": True, "weighted": True, "use_principal_components": True, "stopping_criterion": "ddgap"}),
                       17: PostHoc_BIC("BIC-xmeans", None, True, False, params={"split_criterion": "bic-original"}),
                       18: PostHoc_BIC("BIC", None, True, False, params={"split_criterion": "bic-corrected"}),
                       19: PostHoc_BIC("AIC-xmeans", None, True, False, params={"split_criterion": "aic-original"}),
                       20: PostHoc_BIC("AIC", None, True, False, params={"split_criterion": "aic-corrected"}),
                       21: PostHoc_CVNN("CVNN", None, False, True, {"n_neighbors": n_neighbors}),
                       22: PostHoc_Kneedle("Kneedle", None, False, False),
                       23: PostHoc_Pyclustering("NaiveElbow", None, False, False),
                       24: PostHoc_LMethod("L-Method", None, False, False),
                       25: PostHoc_DFDT("DFDT", None, False, False),
                       26: PostHoc_Menger("Menger", None, False, False),
                       27: ACM("XMeans", XMeans, False, {"n_clusters_init": 1, "max_n_clusters": kmax, "split_criterion": "bic-original"}),
                       28: ACM("XMeans-corrected", XMeans, False, {"n_clusters_init": 1, "max_n_clusters": kmax, "split_criterion": "bic-corrected"}),
                       29: ACM("XMeans-merges", XMeans, False, {"n_clusters_init": 1, "max_n_clusters": kmax, "allow_merging": True, "split_criterion": "bic-corrected"}),
                       30: ACM("GMeans", GMeans, False, {"n_clusters_init": 1, "significance": significance_gmeans, "max_n_clusters": kmax, "pval_strategy": "equation"}),
                       31: ACM("PGMeans", PGMeans, False, {"significance": significance, "n_clusters_init": 1, "max_n_clusters": kmax}),
                       32: ACM("DipMeans", DipMeans, False, {"significance": significance, "n_clusters_init": 1, "max_n_clusters": kmax}),
                       33: ACM("pDipMeans", ProjectedDipMeans, False, {"significance": significance, "n_clusters_init": 1, "max_n_clusters": kmax}),
                       34: ACM("SkinnyDip (Uni)", SkinnyDip, True, {"significance": significance_skinnydip, "outliers": True, "add_tails": False}),
                       35: ACM("SkinnyDip (Tailored)", SkinnyDip, False, {"significance": significance_skinnydip, "outliers": False, "add_tails": True}),
                       36: ACM("SpecialK", SpecialK, False, {"significance": significance_specialk, "n_neighbors": n_neighbors, "similarity_matrix": "SAM", "max_n_clusters": kmax}),
                       37: ACM("BayesianKMeans", BayesianKMeans, False, None),
                       38: ACM("MeanShift", MeanShift, False, None),
                       39: ACM("OPTICS", OPTICS, True, {"min_samples": n_neighbors}),
                       40: ACM("HDBSCAN", HDBSCAN, True, {"min_cluster_size": n_neighbors}),
                       41: ACM("AP", AffinityPropagation, False, None),
                       42: ACM("DPA", DensityPeakAdvanced, True, {"k_max": kmax}),
                       43: ACM("Torque", TorqueClustering, True, {"noise_in_data": False}),
                       44: ACM("ADPC", ADPC, False, {"max_n_clusters": kmax}),
                       45: ACM("Eigengap", SpectralClusteringEigengap, False, {"n_neighbors": n_neighbors, "max_n_clusters": kmax}),
                       46: ACM("STSC", SelfTuningSpectralClustering, False, {"n_neighbors": n_neighbors, "max_n_clusters": kmax}),
                       47: ACM("ASC", AutomaticSpectralClustering, False, {"n_neighbors": n_neighbors}),
                       48: ACM("UniForCE", My_UniForCE, False, {"significance": significance, "init_n_clusters": kmax}),
                       49: ACM("RIC", RIC, True, {"n_clusters_init": kmax, "add_cluster_parameter_costs": True}),
                       50: ACM("MDL-RVQ", MDLRobustVectorQuantisation, True, {"n_clusters_init": kmax}),
                       51: ACM("MD-DBSCAN", MultiDensityDBSCAN, True, {"k": n_neighbors, "min_cluster_size": n_neighbors}),
                       52: PostHoc("BIC-full", information_theory_score_full, True, False, {"criterion": "bic"}),
                       53: PostHoc("AIC-full", information_theory_score_full, True, False, {"criterion": "aic"}),
                       54: PostHoc_CVNN_fix("CVNN-fix", None, False, True, {"n_neighbors": n_neighbors}),
                       55: PostHoc("S_Dbw-fix", my_sdbw, False, True, params={"fix_density_range": True}),
                       56: PostHoc_PredictionStrength("PredStr", None, True, False),
                       }
    acms = [method_registry[i] for i in method_registry if isinstance(method_registry[i], ACM)]
    posthocs = [method_registry[i] for i in method_registry if isinstance(method_registry[i], PostHoc)]

    if args.method is not None:
        methods = [method_registry[m] for m in args.method]
        print("Evaluate methods:", [m.name for m in methods])
        acms = [m for m in methods if isinstance(m, ACM)]
        posthocs = [m for m in methods if isinstance(m, PostHoc)]
    else:
        if args.posthoc:
            print("Evaluate only PostHocs")
            acms = []
        if args.acm:
            print("Evaluate only ACMs")
            posthocs = []
    assert len(acms) + len(posthocs) > 0

    values = args.values
    data_idx = args.dataset
    data_names = args.dataname
    
    n_rep = args.n_repeats
    n_data = args.n_datasets
    n_kmeans_rep = 10

    out_path = args.output

    if args.experiment == "features":
        if args.output is None:
            out_path = "test_benchmark_increase_d.csv"
        df = benchmark_n_features(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "samples":
        if args.output is None:
            out_path = "test_benchmark_increase_n.csv"
        df = benchmark_n_samples(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "clusters":
        if args.output is None:
            out_path = "test_benchmark_increase_k.csv"
        df = benchmark_n_clusters(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "variance":
        if args.output is None:
            out_path = "test_benchmark_increase_variance.csv"
        df = benchmark_variance(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "elongation":
        if args.output is None:
            out_path = "test_benchmark_elongation.csv"
        df = benchmark_elongation(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "outliers":
        if args.output is None:
            out_path = "test_benchmark_ourliers.csv"
        df = benchmark_n_outliers(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "noise":
        if args.output is None:
            out_path = "test_benchmark_noise_features.csv"
        df = benchmark_n_noise_features(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "unbalance":
        if args.output is None:
            out_path = "test_benchmark_unbalance.csv"
        df = benchmark_unbalance(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "density":
        if args.output is None:
            out_path = "test_benchmark_density_diff.csv"
        df = benchmark_density_diff(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "one":
        if args.output is None:
            out_path = "test_benchmark_one_cluster.csv"
        df = benchmark_one_cluster(acms, posthocs, data_names, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "non-gaussian":
        if args.output is None:
            out_path = "test_benchmark_non_gaussian.csv"
        df = benchmark_non_gaussian(acms, posthocs, data_names, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "base":
        if args.output is None:
            out_path = "test_benchmark_baseline.csv"
        df = benchmark_base(acms, posthocs, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "hardness":
        if args.output is None:
            out_path = "test_benchmark_hardness.csv"
        df = benchmark_hardness(acms, posthocs, values, data_idx,  kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "regularity":
        if args.output is None:
            out_path = "test_benchmark_regularity.csv"
        df = benchmark_center_regularity(acms, posthocs, values, data_idx,  kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "realworld":
        if args.output is None:
            out_path = "test_benchmark_realworld.csv"
        df = benchmark_real_world(acms, posthocs, data_names, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "runtime-samples":
        if args.output is None:
            out_path = "test_benchmark_runtime_n.csv"
        df = benchmark_runtime_n_samples(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=1, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "runtime-features":
        if args.output is None:
            out_path = "test_benchmark_runtime_d.csv"
        df = benchmark_runtime_n_features(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=1, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "runtime-clusters":
        if args.output is None:
            out_path = "test_benchmark_runtime_k.csv"
        df = benchmark_runtime_n_clusters(acms, posthocs, values, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=1, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "sklearn":
        if args.output is None:
            out_path = "test_benchmark_sklearn.csv"
        df = benchmark_sklearn(acms, posthocs, data_names, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=1, kmeans_repetitions=n_kmeans_rep, random_state=42)
    
    elif args.experiment == "random_gen":
        if args.output is None:
            out_path = "test_benchmark_random.csv"
        acms = []
        posthocs = [PostHoc("ControlARI", ari, True, use_gt=True)]
        benchmark_random_gen(acms, posthocs, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=1, n_same_data_setting=1, kmeans_repetitions=n_kmeans_rep, random_state=42)

    elif args.experiment == "random":
        if args.output is None:
            out_path = "test_benchmark_random.csv"
        df = benchmark_random(acms, posthocs, data_idx, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, kmeans_repetitions=n_kmeans_rep, random_state=42)

    else:
        raise ValueError(f"Unknown experiement {args.experiment}")     
    print(df)

    print(f"Total experiment runtime {time.time() - start_time}")


if __name__ == "__main__":
    args = parse_args()
    run_experiments(args)