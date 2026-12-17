import inspect
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from clustpy.metrics.external import unsupervised_clustering_accuracy as acc
from hdbscan import validity_index as dbcv
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import cdist, pdist
from sklearn.base import ClusterMixin
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.metrics import normalized_mutual_info_score as nmi
from sklearn.utils import check_random_state

from data.real_world_data import load_real_data
from data.synthetic import make_grid_clusters

N_SAMPLES_SPECIAL = 1000

BASE_N_SAMPLES = 100
BASE_N_FEATURES = 10
BASE_N_CLUSTERS = 10
BASE_LOCAL_OUTLIERS = 0
BASE_NOISE_FEATURES = 0
BASE_ENLONGATION = 1
BASE_OVERLAP_RATIO = 0.1
BASE_GLOBAL_OUTLIERS = 0
BASE_GLOBAL_OUTLIER_MARGIN = 1

VALUES_N_CLUSTERS = [2, 5, 20, 50, 100]
VALUES_N_FEATURES = [2, 20, 50, 200, 500]
VALUES_N_SAMPLES = [20, 50, 250, 500, 1000]
VALUES_N_OUTLIERS = [0.1, 0.2, 0.5, 1.0, 2.0]
VALUES_N_NOISE_FEATUERS = [1, 2, 5, 10, 20]
VALUES_VARIANCES = [0.05, 0.15, 0.2, 0.3, 0.4]
VALUES_ELONGATION = [2, 4, 6, 8, 10]
VALUES_UNBALANCE = [2, 4, 6, 8, 10]
VALUES_DENSITY_DIFF = [2, 3, 4, 5, 6]
VALUES_CENTER_DIST = [2, 4, 6, 8, 10]

VALUES_N_CLUSTERS_RUNTIME = [5, 10, 15, 20, 25, 30]
VALUES_N_FEATURES_RUNTIME = [5, 10, 15, 20, 25, 30]
VALUES_N_SAMPLES_RUNTIME = [50, 100, 150, 200, 250, 300]
VALUES_HARDNESS = [0, 1, 2, 3, 4, 5]
VALUES_REALWORLD = ["pendigits", "nrletters", "coil100", "optdigits", "multiple_features", "symbols", "bbcsport", "breast_cancer", "soybean", "seeds", "geneexp"]
VALUES_SKLEARN = ["circles", "moons", "varied", "aniso", "blobs", "no_structure"]
VALUES_NON_GAUSSIAN = ["cube", "rectangle", "shell", "nested-shell", "moons", "densired"]
VALUES_ONE_CLUSTER = ["gaussian", "uniform"]

"""
Wrapper methods
"""


class ACM:
    def __init__(self, name: str, method: ClusterMixin, identifies_outliers: bool = False, params: dict | None = None):
        self.name = name
        self.method = method
        self.identifies_outliers = identifies_outliers
        if params is None:
            params = {}
        self.params = params


class PostHoc:
    def __init__(self, name: str, method: Callable | None, higher_better: bool = True, exclude_single_cluster: bool = False, params: dict | None = None, use_gt: bool = False):
        self.name = name
        self.method = method
        if params is None:
            params = {}
        self.params = params
        self.higher_better = higher_better
        self.exclude_single_cluster = exclude_single_cluster
        self.use_gt = use_gt

    def final_result(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None = None) -> tuple[int, np.ndarray, float]:
        if self.exclude_single_cluster:
            not_single_cluster = ks != 1
            labels = labels[not_single_cluster]
            ks = ks[not_single_cluster]
            inertias = inertias[not_single_cluster]
        posthoc_start_time = time.time()
        result_k, result_labels = self._final_result_internal(X, labels, ks, inertias, L_gt)
        posthoc_end_time = time.time()
        posthoc_runtime = posthoc_end_time - posthoc_start_time
        return result_k, result_labels, posthoc_runtime
        
    def _final_result_internal(self, X: np.ndarray, labels: np.ndarray, ks: np.ndarray, inertias: np.ndarray, L_gt: np.ndarray | None) -> tuple[int, np.ndarray]:
        assert self.method is not None, "Method has to be defined for PostHoc method!"
        if self.use_gt:
            assert L_gt is not None, "Ground truth labels are required for PostHoc method!"
            posthoc_scores = [self.method(L_gt, lab, **self.params) for lab in labels]
        else:
            posthoc_scores = [self.method(X, lab, **self.params) for lab in labels]
        if self.higher_better:
            best_score_idx = np.argmax(posthoc_scores)
        else:
            best_score_idx = np.argmin(posthoc_scores)
        return ks[best_score_idx], labels[best_score_idx]


"""
Benchmark
"""



def _get_results(X, L_gt, L_pred):
    try:
        result_ari = ari(L_gt, L_pred)
    except:
        result_ari = np.nan
    try:
        result_nmi = nmi(L_gt, L_pred)
    except:
        result_nmi = np.nan
    try:
        result_ami = ami(L_gt, L_pred)
    except:
        result_ami = np.nan
    try:
        result_acc = acc(L_gt, L_pred)
    except:
        result_acc = np.nan
    try:
        result_sil = silhouette_score(X, L_pred)
    except:
        result_sil = np.nan
    try:
        result_db = davies_bouldin_score(X, L_pred)
    except:
        result_db = np.nan
    try:
        result_ch = calinski_harabasz_score(X, L_pred)
    except:
        result_ch = np.nan
    try:
        result_dbcv = dbcv(X, L_pred)
    except:
        result_dbcv = np.nan
    return result_ari, result_nmi, result_ami, result_acc, result_sil, result_db, result_ch, result_dbcv


def _calculate_inertia(X: np.ndarray, L: np.ndarray) -> tuple[float, np.ndarray]:
    unique_l = np.unique(L)
    centers = np.array([np.mean(X[L == l], axis=0)  for l in unique_l])
    inertia = np.sum((X - centers[L]) ** 2)
    return inertia, unique_l


def _assign_outliers(X: np.ndarray, L: np.ndarray) -> np.ndarray:
    L_no_outliers = L.copy()
    is_outlier = L_no_outliers == -1
    if np.any(is_outlier):
        outliers = X[is_outlier]
        non_outliers = X[~is_outlier]
        if non_outliers.shape[0] != 0:
            labels_non_outliers = L_no_outliers[~is_outlier]
            distances = cdist(outliers, non_outliers)
            new_labels_idx = np.argmin(distances, axis=1)
            L_no_outliers[is_outlier] = labels_non_outliers[new_labels_idx]
        else:
            L_no_outliers = np.zeros(X.shape[0], dtype=np.int32)
    return L_no_outliers


def _check_already_included(labels_test: np.ndarray, labels_list: list) -> bool:
    is_same_label = any([ari(labels_test, l) == 1.0 for l in labels_list])
    return is_same_label


def _do_clustering(X: np.ndarray, L: np.ndarray, acms : list[ACM], posthocs: list[PostHoc], n_repetitions: int, kmeans_repetitions: int, kmax: int, 
                   is_outlier: np.ndarray | None, execution_seeds: np.ndarray, quiet: bool, ignore_duplicate_labels: bool) -> dict:
    all_results = dict()
    n_columns = 11
    L_no_outlier = L if is_outlier is None else L[~is_outlier]
    X_no_outliers = X if is_outlier is None else X[~is_outlier]

    if len(posthocs) > 0:
        assert all([isinstance(posthoc, PostHoc) for posthoc in posthocs]), "All posthocs have to be of type PostHoc"
        # pre-compute linkage matrices (deterministic)
        link_start_time = time.time()
        euclid_dist = pdist(X)
        linkage_matrices = {
            "single": linkage(euclid_dist, method="single"),
            "average": linkage(euclid_dist, method="average"),
            "complete": linkage(euclid_dist, method="complete"),
            "ward": linkage(euclid_dist, method="ward"),
        }
        link_end_time = time.time()
        link_runtime = link_end_time - link_start_time
        linkage_labels = []
        linkage_ks = []
        linkage_inertias = []
        # Save results for each repetition
        all_results = {**all_results, **{posthoc.name: np.zeros((n_repetitions, n_columns)) for posthoc in posthocs}}
        higher_better = [posthoc.higher_better for posthoc in posthocs]
        posthoc_results = np.ones(len(posthocs)) * np.inf
        posthoc_results[higher_better] = -np.inf
        label_single = np.zeros(X.shape[0], dtype=np.uint16)
        inertia_single, _ = _calculate_inertia(X, label_single)
        for rep in range(n_repetitions):
            all_labels = [label_single] + linkage_labels
            all_inertias = [inertia_single] + linkage_inertias
            all_ks = [1] + linkage_ks
            km_runtime = 0.
            for k in range(2, kmax + 1):
                new_labels_k = [] if rep == 0 or not ignore_duplicate_labels else [linkage_labels for idx, linkage_labels in enumerate(linkage_labels) if linkage_ks[idx] == k]
                # agglomerative clustering (is only necessary in the first reoetition, since it is deterministic)
                if rep == 0:
                    for link in ["single", "average", "complete", "ward"]:
                        link_start_time = time.time()
                        link_labels = np.array(cut_tree(linkage_matrices[link], n_clusters=k).flatten(), dtype = np.uint16)
                        link_end_time = time.time()
                        link_runtime += link_end_time - link_start_time
                        already_included = _check_already_included(link_labels, new_labels_k) if ignore_duplicate_labels else False
                        if not already_included:
                            link_inertia, _ = _calculate_inertia(X, link_labels)
                            linkage_ks.append(k)
                            linkage_inertias.append(link_inertia)
                            linkage_labels.append(link_labels)
                            all_ks.append(k)
                            all_inertias.append(link_inertia)
                            new_labels_k.append(link_labels)
                # k-means
                km_start_time = time.time()
                km = KMeans(k, n_init=kmeans_repetitions, random_state=execution_seeds[rep]).fit(X)
                km_end_time = time.time()
                km_runtime += km_end_time - km_start_time
                already_included = _check_already_included(km.labels_, new_labels_k) if ignore_duplicate_labels else False
                if not already_included:
                    all_ks.append(k)
                    all_inertias.append(km.inertia_)
                    new_labels_k.append(km.labels_)
                all_labels = all_labels + new_labels_k

            assert ignore_duplicate_labels or len(all_labels) == len(all_inertias) == len(all_ks) == (kmax - 1) * 5 + 1, f"Rep: {rep}, Lengths: {len(all_labels)} == {len(all_inertias)} == {len(all_ks)} == {(kmax - 1) * 5 + 1}."
            all_labels_np = np.array(all_labels, dtype=np.uint16)
            all_inertias_np = np.array(all_inertias, dtype=float)
            all_ks_np = np.array(all_ks, dtype=np.uint16)
            baseline_runtime = km_runtime + link_runtime
            for j, posthoc in enumerate(posthocs):
                try:
                    if posthoc.use_gt and is_outlier is not None:
                        all_labels_no_outliers = all_labels_np[:, ~is_outlier]
                        result_k, result_labels, posthoc_runtime = posthoc.final_result(X_no_outliers, all_labels_no_outliers, all_ks_np, all_inertias_np, L_no_outlier)
                        labels_no_outlier = result_labels
                    else:
                        result_k, result_labels, posthoc_runtime = posthoc.final_result(X, all_labels_np, all_ks_np, all_inertias_np, L_no_outlier)
                        labels_no_outlier = result_labels if is_outlier is None else result_labels[~is_outlier]

                    result_ari, result_nmi, result_ami, result_acc, result_sil, result_db, result_ch, result_dbcv = _get_results(X_no_outliers, L_no_outlier, labels_no_outlier)

                    if not quiet:
                        print(f"{rep} - {posthoc.name}: k = {result_k}, ARI = {result_ari:.2f}, NMI = {result_nmi:.2f}, AMI = {result_ami:.2f}, ACC = {result_acc:.2f}, SIL = {result_sil:.2f}, DB = {result_db:.2f}, CH = {result_ch:.2f}, DBCV = {result_dbcv:.2f}, Runtime = {posthoc_runtime:.2f}, Base Runtime = {baseline_runtime:.2f}")
                    all_results[posthoc.name][rep] = [result_k, result_ari, result_nmi, result_ami, result_acc, result_sil, result_db, result_ch, result_dbcv, posthoc_runtime, baseline_runtime]
                except Exception as ex:
                    print(f"[Benchmark Error] {posthoc.name} ran into an error in repetition {rep}. Error: {ex}")
                    # Fill row with placeholders
                    all_results[posthoc.name][rep] = [np.nan] * n_columns
    if len(acms) > 0:
        assert all([isinstance(acm, ACM) for acm in acms]), "All acms have to be of type ACM"
        all_results = {**all_results, **{acm.name: np.zeros((n_repetitions, n_columns)) for acm in acms}}
        for rep in range(n_repetitions):
            for j, acm in enumerate(acms):
                algo_input_params = inspect.getfullargspec(acm.method).args + inspect.getfullargspec(acm.method).kwonlyargs
                try:
                    acm_start_time = time.time()
                    if "random_state" in algo_input_params and "random_state" not in acm.params:
                        acm_obj = acm.method(random_state=execution_seeds[rep], **acm.params).fit(X)
                    else:
                        acm_obj = acm.method(**acm.params).fit(X)
                    acm_end_time = time.time()
                    acm_runtime = acm_end_time - acm_start_time
                    acm_labels = acm_obj.labels_ if not acm.identifies_outliers else _assign_outliers(X, acm_obj.labels_)
                    unique_labels = np.unique(acm_labels)
                    result_k = len(unique_labels[unique_labels >= 0]) # Outliers should not be contained anymore
                    acm_labels_no_outlier = acm_labels if is_outlier is None else acm_labels[~is_outlier]

                    result_ari, result_nmi, result_ami, result_acc, result_sil, result_db, result_ch, result_dbcv = _get_results(X_no_outliers, L_no_outlier, acm_labels_no_outlier)

                    if not quiet:
                        print(f"{rep} - {acm.name}: k = {result_k}, ARI = {result_ari:.2f}, NMI = {result_nmi:.2f}, AMI = {result_ami:.2f}, ACC = {result_acc:.2f}, SIL = {result_sil:.2f}, DB = {result_db:.2f}, CH = {result_ch:.2f}, DBCV = {result_dbcv:.2f}, Runtime = {acm_runtime:.2f}")
                    all_results[acm.name][rep] = [result_k, result_ari, result_nmi, result_ami, result_acc, result_sil, result_db, result_ch, result_dbcv, acm_runtime, 0]
                except Exception as ex:
                    print(f"[Benchmark Error] {acm.name} ran into an error in repetition {rep}. Error: {ex}")
                    # Fill row with placeholders
                    all_results[acm.name][rep] = [np.nan] * n_columns
    return all_results


def _create_df_from_dict(
    results_dict: dict,
    setting_name: str,
    data_nr: int,
    metric_names=("k", "ari", "nmi", "ami", "acc", "sil", "db", "ch", "dbcv", "runtime", "runtimebase"),
) -> pd.DataFrame:

    frames = []

    for method_name, values in results_dict.items():
        values = np.asarray(values)

        # experiment results
        method_df = pd.DataFrame(values, columns=metric_names)

        # insert method name, setting, dataset number, repeat number columns
        method_df.insert(0, "repeat", np.arange(len(method_df)))
        method_df.insert(0, "dataset", data_nr)
        method_df.insert(0, "setting", setting_name)
        method_df.insert(0, "method", method_name)

        frames.append(method_df)

    return pd.concat(frames, ignore_index=True)


def _save_df(df, df_path: str | Path, path_postfix: str | None = None) -> None:
    if df_path is not None:
        if isinstance(df_path, str):
            df_path = Path(df_path)
        if path_postfix is not None:
            df_path = df_path.with_name(f"{df_path.stem}_{path_postfix}{df_path.suffix}")
        # Check if directory exists
        df_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(df_path, mode="a", header = not df_path.is_file(), index=False)


def _load_df(df_path: str | Path, path_postfix: str | None = None) -> pd.DataFrame | None:
    if df_path is not None:
        if isinstance(df_path, str):
            df_path = Path(df_path)
        if path_postfix is not None:
            df_path = df_path.with_name(f"{df_path.stem}_{path_postfix}{df_path.suffix}")
        if df_path.is_file():
            df = pd.read_csv(df_path, header=[0, 1], index_col=None)
        else:
            raise ValueError(f"File {df_path} does not exist!")
        return df
    return None


def _get_seeds(n_repetitions: int, n_same_data_setting: int, random_state: np.random.RandomState | int | None) -> tuple[np.random.RandomState, np.ndarray, np.ndarray]:
    np_random_state = check_random_state(random_state)
    execution_seeds = np_random_state.randint(0, 999999, size=n_repetitions)
    dataset_seeds = np_random_state.randint(0, 999999, size=n_same_data_setting)
    return np_random_state, execution_seeds, dataset_seeds


def _get_values_and_data_indices(values_input: list[int] | list[float] | list[str] | None, values_default: list[int] | list[float] | list[str], 
                                 n_same_data_setting: int, data_idx: int | list[int] | None) -> tuple[np.ndarray, np.ndarray]:
    if values_input is None:
        values = np.array(values_default)
    elif isinstance(values_default[0], int):
        values = np.asarray(values_input, dtype=int)
    elif isinstance(values_default[0], float):
        values = np.asarray(values_input, dtype=float)
    else:
        values = np.asarray(values_input, dtype=str)

    if data_idx is None:
        data_indices = np.arange(n_same_data_setting)
    elif isinstance(data_idx, list):
        data_indices = np.asarray(data_idx, dtype=int)
    elif isinstance(data_idx, int):
        data_indices = np.array([data_idx])
    else: 
        raise ValueError("data_idx must be None, an int, or a list of ints")
    assert np.all(data_indices < n_same_data_setting), "all data_indices have to be smaller than n_same_data_setting"
    return values, data_indices


def _get_unbalance_values(unbalance: float, n_clusters: int, n_samples_per_cluster: int, random_state: np.random.RandomState) -> int | list[int]:
    if unbalance != 1:
        N_total = n_clusters * n_samples_per_cluster
        points_per_cluster = np.linspace(1, unbalance, n_clusters)
        points_per_cluster *= n_samples_per_cluster / np.mean(points_per_cluster)
        points_per_cluster_list = [int(ppc) for ppc in points_per_cluster]
        # make sure the dataset size is correct by adding missing points to the second smallest cluster
        n_points = np.sum(points_per_cluster_list)
        missing = max(0, int(N_total - n_points))
        points_per_cluster_list[1] += missing
        random_state.shuffle(points_per_cluster_list)
        return points_per_cluster_list
    else:
        return n_samples_per_cluster


def _get_density_diff_values(density_diff: float, n_clusters: int, sigma: float, random_state: np.random.RandomState) -> float | list[float]:
    if density_diff != 1:
        density_per_cluster = np.linspace(1, density_diff, n_clusters)
        density_per_cluster *= sigma / np.mean(density_per_cluster)
        random_state.shuffle(density_per_cluster)
        return density_per_cluster.tolist()
    else:
        return sigma


def gaussian_hardness_data(n_clusters, unbalance, sigma, density_diff, elongation, features, max_dist, random_state):
    # for hardness experiment
    points_per_cluster = _get_unbalance_values(unbalance, n_clusters, BASE_N_SAMPLES, random_state)
    density_per_cluster = _get_density_diff_values(density_diff, n_clusters, sigma, random_state)
    X, L = make_grid_clusters(n_clusters=n_clusters, points_per_cluster=points_per_cluster, n_features=features,
                                outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                overlap_ratio=density_per_cluster, elongation=elongation,
                                n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                center_max_dist=max_dist, random_state=random_state)
    return X, L


"""
Actual benchmark experiments
"""


def benchmark_base(acms : list[ACM], posthocs: list[PostHoc], data_idx: list[int] | int | None = None,
                   n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_base.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    _, data_indices = _get_values_and_data_indices(None, [], n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark basline setting. Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for data_nr in data_indices:
        if not quiet:
            print("-> Baseline benchmark - #Data", data_nr)
        X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=BASE_N_SAMPLES, n_features=BASE_N_FEATURES,
                                outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                random_state=dataset_seeds[data_nr])
        is_outlier = None if not np.any(L == -1) else (L == -1)
        results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
        df_data = _create_df_from_dict(results_dict, "base", data_nr)
        _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_random_gen(acms : list[ACM], posthocs: list[PostHoc], data_idx: list[int] | int | None = None,
                   n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_random.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    # _, data_indices = _get_values_and_data_indices(None, [], n_same_data_setting, data_idx)
    # random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    random_state = np.random.RandomState(42)
    n_datasets = 0
    n_tries = 0
    while n_datasets < 100 or n_tries < 100_000:
        n_tries += 1
        if not quiet:
            print(f"Generating data (try {n_tries}), accepted [{n_datasets} / 100]")
        seed_data = random_state.choice(99999999)
        seed_eval = random_state.choice(99999999)
        cluster_counts = np.arange(5, 51)
        
        features_sizes = np.arange(2, 201)
        d = random_state.choice(features_sizes)
        print("d", d)
        k = random_state.choice(cluster_counts)
        print("k", k)

        max_dist = random_state.uniform(2, 10)

        print("tau", max_dist)

        sample_sizes = np.arange(20, 500)

        points_per_cluster = random_state.choice(sample_sizes, size=k)
        print("samples", points_per_cluster)

        overlap_ratio = random_state.uniform(0.05, 0.4, size=k)
        print("sigmas", overlap_ratio.round(2))

        elongation_ratio = random_state.uniform(1, 8, size=k)
        print("q", elongation_ratio.round(2))

        # outlier_ratio = np.random.uniform(0, 0.1)
        # outliers = int(np.sum(points_per_cluster) * outlier_ratio)
        # print("outliers", outlier_ratio)

        X, L = make_grid_clusters(n_clusters=k, center_max_dist=max_dist, points_per_cluster=points_per_cluster, n_features=d, overlap_ratio=overlap_ratio, elongation=elongation_ratio, cluster_type="random", n_global_outliers=0, random_state=seed_data)

        is_outlier = None if not np.any(L == -1) else (L == -1)
        results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, [seed_eval], quiet, ignore_duplicate_labels)
        print(results_dict)
        control_ari = results_dict["ControlARI"].flatten()[1]
        print(f"ARI={control_ari}")
        
        if control_ari > 0.8:
            n_datasets += 1
            np.save(f"data/random_data{n_datasets}_x.npy", X)
            np.save(f"data/random_data{n_datasets}_y.npy", L)
        # df_data = _create_df_from_dict(results_dict, f"random={n_datasets}", n_datasets)
        # _save_df(df_data, df_path)
        # df = _load_df(df_path)

    return None

def benchmark_random(acms : list[ACM], posthocs: list[PostHoc], data_idx: list[int] | int | None = None,
                n_repetitions: int = 10, kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_base.csv", quiet: bool = True,
                ignore_duplicate_labels: bool = False, random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:

    if data_idx is None:
        data_idx = np.arange(1,101)

    random_state, execution_seeds, _ = _get_seeds(n_repetitions, 1, random_state)
    for data_nr in data_idx:
        if not quiet:
            print("-> Random datasets - #Data", data_nr)
        X = np.load(f"data/random_data/random_data{data_nr}_x.npy")
        L = np.load(f"data/random_data/random_data{data_nr}_y.npy")
        is_outlier = None if not np.any(L == -1) else (L == -1)
        results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
        df_data = _create_df_from_dict(results_dict, f"rdata={data_nr}", data_nr)
        _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_n_clusters(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None,
                         n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_n_clusters.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_N_CLUSTERS, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark number of clusters. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for n_clusters in values_list:
        if not quiet:
            print("===> Increasing n_clusters =", n_clusters)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with n_clusters =", n_clusters, " - #Data", data_nr)
            X, L = make_grid_clusters(n_clusters=n_clusters, points_per_cluster=BASE_N_SAMPLES, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"k={n_clusters}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_n_features(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None,
                         n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_n_features.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_N_FEATURES, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark features. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for n_features in values_list:
        if not quiet:
            print("===> Increasing n_features =", n_features)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with n_features =", n_features, " - #Data", data_nr)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=BASE_N_SAMPLES, n_features=n_features,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"d={n_features}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_n_samples(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None,
                        n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_n_samples.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_N_SAMPLES, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark dataset size. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for n_samples in values_list:
        if not quiet:
            print("===> Increasing n_samples =", n_samples)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with n_samples =", n_samples, " - #Data", data_nr)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=n_samples, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"N={n_samples}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_center_regularity(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None,
                                n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_center_regularity.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_CENTER_DIST, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark center distances. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for max_dist in values_list:
        if not quiet:
            print("===> Increasing center_max_dist =", max_dist)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with center_max_dist =", max_dist, " - #Data", data_nr)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=BASE_N_SAMPLES, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      center_max_dist=max_dist, random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"max_dist={max_dist}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_n_outliers(acms : list[ACM], posthocs: list[PostHoc], values: list[float] | None = None, data_idx: list[int] | int | None = None,
                         n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_n_outliers.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_N_OUTLIERS, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark outlier ratios. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for n_outlier_ratio in values_list:
        if not quiet:
            print("===> Increasing n_outliers =", n_outlier_ratio)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with n_outliers =", n_outlier_ratio, " - #Data", data_nr)
            global_outliers = int(BASE_N_SAMPLES * BASE_N_CLUSTERS * n_outlier_ratio)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=BASE_N_SAMPLES, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                      n_global_outliers=global_outliers, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"O={n_outlier_ratio}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_n_noise_features(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None,
                               n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_n_noise_features.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_N_NOISE_FEATUERS, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark number of noise features. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for n_noise_features in values_list:
        if not quiet:
            print("===> Increasing n_noise_features =", n_noise_features)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with n_noise_features =", n_noise_features, " - #Data", data_nr)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=BASE_N_SAMPLES, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=n_noise_features,
                                      overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"d_noise={n_noise_features}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_variance(acms : list[ACM], posthocs: list[PostHoc], values: list[float] | None = None, data_idx: list[int] | int | None = None,
                       n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_variance.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_VARIANCES, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark variance. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for variance in values_list:
        if not quiet:
            print("===> Increasing variance =", variance)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with variance =", variance, " - #Data", data_nr)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=BASE_N_SAMPLES, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=variance, elongation=BASE_ENLONGATION,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"sigma={variance}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_elongation(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None,
                         n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_elongation.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_ELONGATION, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark elongation. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for elongation in values_list:
        if not quiet:
            print("===> Increasing elongation =", elongation)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with elongation =", elongation, " - #Data", data_nr)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=BASE_N_SAMPLES, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=BASE_OVERLAP_RATIO, elongation=elongation,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"l={elongation}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_unbalance(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None,
                        n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_unbalance.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_UNBALANCE, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark unbalanced cluster sizes. Values: {values_list}, Data indices: {data_indices} from [0, ...,  {n_same_data_setting-1}]")
    for unbalance in values_list:
        if not quiet:
            print("===> Increasing unbalance =", unbalance)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with unbalance =", unbalance, " - #Data", data_nr)
            points_per_cluster = _get_unbalance_values(unbalance, BASE_N_CLUSTERS, BASE_N_SAMPLES, random_state)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=points_per_cluster, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"u={unbalance}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_density_diff(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None,
                           n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_density_diff.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_DENSITY_DIFF, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark density difference. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for density_diff in values_list:
        if not quiet:
            print("===> Increasing density_diff =", density_diff)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with density_diff =", density_diff, " - #Data", data_nr)
            density_per_cluster = _get_density_diff_values(density_diff, BASE_N_CLUSTERS, BASE_OVERLAP_RATIO, random_state)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=BASE_N_SAMPLES, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=density_per_cluster, elongation=BASE_ENLONGATION,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"dens_diff={density_diff}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_one_cluster(acms : list[ACM], posthocs: list[PostHoc], values: list[str] | None = None, data_idx: list[int] | int | None = None,
                          n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_one_cluster.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_ONE_CLUSTER, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark one cluster. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for noise_type in values_list:
        assert noise_type in VALUES_ONE_CLUSTER
        if not quiet:
            print("===> Noise type =", noise_type)
        for data_nr in data_indices:
            if not quiet:
                print("-> Noise type" ,noise_type, "- #Data", data_nr)
            X, L = make_grid_clusters(n_clusters=1, points_per_cluster=N_SAMPLES_SPECIAL, n_features=BASE_N_FEATURES,
                                    outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                    overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                    n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                    pure_noise=noise_type, random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"noise={noise_type}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_non_gaussian(acms : list[ACM], posthocs: list[PostHoc], values: list[str] | None = None, data_idx: list[int] | int | None = None,
                           n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_non_gauss.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_NON_GAUSSIAN, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark non-gaussian. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for cluster_type in values_list:
        assert cluster_type in VALUES_NON_GAUSSIAN
        if cluster_type == "rectangle":
            elongation = 0.3
        else:
            elongation = 1.0

        if cluster_type == "moons":
            overlap = 0.2
        elif cluster_type == "rectangle" or cluster_type == "cube":
            overlap = 0.3
        else:
            overlap = 0.35

        if cluster_type == "cube":
            cluster_type_final = "rectangle" # cube -> rectangle
        else:
            cluster_type_final = cluster_type

        if not quiet:
            print("===> Cluster type =", cluster_type)
        for data_nr in data_indices:
            if not quiet:
                print("-> Cluster type" ,cluster_type, "- #Data", data_nr)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=BASE_N_SAMPLES, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=overlap, elongation=elongation,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                    cluster_type=cluster_type_final, shell_ratio=0.9, random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"manifold={cluster_type}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_real_world(acms : list[ACM], posthocs: list[PostHoc], values: list[str] | None = None, n_repetitions: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_real_world.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, _ = _get_values_and_data_indices(values, VALUES_REALWORLD, 1, None)
    random_state, execution_seeds, _ = _get_seeds(n_repetitions, 1, random_state)
    print(f"Benchmark real world. Values: {values_list}")
    for dataset in values_list:
        assert dataset in VALUES_REALWORLD
        if not quiet:
            print("===> Dataset =", dataset)
        X, L = load_real_data(dataset)
        is_outlier = None if not np.any(L == -1) else (L == -1)
        results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
        df_data = _create_df_from_dict(results_dict, f"dataset={dataset}", 0)
        _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_runtime_n_samples(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None,
                                n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_runtime_n_samples.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_N_SAMPLES_RUNTIME, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark number of samples for runtime. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for n_samples in values_list:
        if not quiet:
            print("===> Increasing n_samples =", n_samples)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with n_samples =", n_samples, " - #Data", data_nr)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=n_samples, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"time_N={n_samples}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_runtime_n_features(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None,
                                 n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_runtime_n_features.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_N_FEATURES_RUNTIME, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark number of features for runtime. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for n_features in values_list:
        if not quiet:
            print("===> Increasing n_features =", n_features)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with n_features =", n_features, " - #Data", data_nr)
            X, L = make_grid_clusters(n_clusters=BASE_N_CLUSTERS, points_per_cluster=BASE_N_SAMPLES, n_features=n_features,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"time_d={n_features}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_runtime_n_clusters(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None,
                                 n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_runtime_n_clusters.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_N_CLUSTERS_RUNTIME, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark number of clusters for runtime. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for n_clusters in values_list:
        if not quiet:
            print("===> Increasing n_clusters =", n_clusters)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with n_clusters =", n_clusters, " - #Data", data_nr)
            # divide the samples evenly between clusters
            samples_per_cluster = [N_SAMPLES_SPECIAL // n_clusters] * n_clusters
            for j in range(N_SAMPLES_SPECIAL % n_clusters):
                samples_per_cluster[j] += 1
            X, L = make_grid_clusters(n_clusters=n_clusters, points_per_cluster=samples_per_cluster, n_features=BASE_N_FEATURES,
                                      outlier_ratio=BASE_LOCAL_OUTLIERS, noise_variables=BASE_NOISE_FEATURES,
                                      overlap_ratio=BASE_OVERLAP_RATIO, elongation=BASE_ENLONGATION,
                                      n_global_outliers=BASE_GLOBAL_OUTLIERS, global_outlier_margin=BASE_GLOBAL_OUTLIER_MARGIN,
                                      random_state=dataset_seeds[data_nr])
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"time_k={n_clusters}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_hardness(acms : list[ACM], posthocs: list[PostHoc], values: list[int] | None = None, data_idx: list[int] | int | None = None, 
                       n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_hardness.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    clusters = [5, 10, 15, 20, 25, 30]
    density_diff = [1, 2, 3, 4, 5, 6]
    unbalance = [1, 2, 3, 4, 5, 6]
    sigma = [0.2, 0.24, 0.28, 0.32, 0.36, 0.4]
    elongation = [1, 1.5, 2, 2.5, 3, 3.5]
    features = [5, 10, 15, 20, 25, 30]
    max_dist = [2, 2.5, 3, 3.5, 4, 4.5]

    values_list, data_indices = _get_values_and_data_indices(values, VALUES_HARDNESS, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark hardness. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for idx in values_list:
        assert idx < len(clusters), f"Index {idx} is out of bounds for the hardness values. Maximum index is {len(clusters)-1}."
        if not quiet:
            print(f"===> Increasing hardness={idx}")
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with hardness =", idx, " - #Data", data_nr)
            data_random_state = check_random_state(dataset_seeds[data_nr])
            X, L = gaussian_hardness_data(clusters[idx], unbalance[idx], sigma[idx], density_diff[idx], elongation[idx], features[idx], max_dist[idx], data_random_state)
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"hard={idx+1}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df


def benchmark_sklearn(acms : list[ACM], posthocs: list[PostHoc], values: list[str] | None = None, data_idx: list[int] | int | None = None,
                      n_repetitions: int = 10, n_same_data_setting: int = 10,
                         kmeans_repetitions: int = 10, kmax: int = 150, df_path: str | Path = "benchmark_sklearn.csv", quiet: bool = True,
                         ignore_duplicate_labels: bool = False,
                         random_state: np.random.RandomState | int | None = 42) -> pd.DataFrame:
    values_list, data_indices = _get_values_and_data_indices(values, VALUES_SKLEARN, n_same_data_setting, data_idx)
    random_state, execution_seeds, dataset_seeds = _get_seeds(n_repetitions, n_same_data_setting, random_state)
    print(f"Benchmark sklearn data. Values: {values_list}, Data indices: {data_indices} from [0, ..., {n_same_data_setting-1}]")
    for setting in values_list:
        if not quiet:
            print("===> Setting =", setting)
        for data_nr in data_indices:
            if not quiet:
                print("-> New data with setting =", setting, " - #Data", data_nr)
            if setting == "circles":
                X, L = make_circles(n_samples=N_SAMPLES_SPECIAL, factor=0.5, noise=0.05, random_state=dataset_seeds[data_nr])
            elif setting == "moons":
                X, L = make_moons(n_samples=N_SAMPLES_SPECIAL, noise=0.05, random_state=dataset_seeds[data_nr])
            elif setting == "varied":
                X, L = make_blobs(n_samples=N_SAMPLES_SPECIAL, cluster_std=[1.0, 2.5, 0.5], random_state=dataset_seeds[data_nr])
            elif setting == "aniso":
                X, L = make_blobs(n_samples=N_SAMPLES_SPECIAL, random_state=dataset_seeds[data_nr])
                transformation = [[0.6, -0.6], [-0.4, 0.8]]
                X = np.dot(X, transformation)
            elif setting == "blobs":
                X, L = make_blobs(n_samples=N_SAMPLES_SPECIAL, random_state=dataset_seeds[data_nr])
            elif setting == "no_structure":
                rng = np.random.RandomState(dataset_seeds[data_nr])
                X = rng.rand(N_SAMPLES_SPECIAL, 2)
                L = np.zeros(N_SAMPLES_SPECIAL, dtype=np.int32)
            else:
                raise ValueError(f"Setting = {setting} is not valid!")
            is_outlier = None if not np.any(L == -1) else (L == -1)
            results_dict = _do_clustering(X, L, acms, posthocs, n_repetitions, kmeans_repetitions, kmax, is_outlier, execution_seeds, quiet, ignore_duplicate_labels)
            df_data = _create_df_from_dict(results_dict, f"setting={setting}", data_nr)
            _save_df(df_data, df_path)
    df = _load_df(df_path)
    return df
