import numpy as np
from scipy.spatial.distance import cdist
from clustpy.metrics._metrics_utils import _check_length_data_and_labels
from clustpy.centroid.gapstatistic import (
    _execute_clusterer,
    _generate_random_data,
    _get_data_min_max,
    gap_statistic_score,
)
from scipy.linalg import eigh
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from benchmark import _calculate_inertia
from scipy.stats import multivariate_normal
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state


def simplified_silhouette(X, labels, centers=None):
    """Computes the Simplified Silhouette score.
    Returns an average score over the dataset.

    Reference:
    Wang, F., Franco-Penya, H.-H., Kelleher, J. D., Pugh, J., & Ross, R. (2017). 
    An Analysis of the Application of Simplified Silhouette to the Evaluation of k-means Clustering Validity. 
    In P. Perner (Ed.), Machine Learning and Data Mining in Pattern Recognition (pp. 291-305). 
    Springer International Publishing. https://doi.org/10.1007/978-3-319-62416-7_21


    Parameters
    ----------
    X : array-like
        Dataset
    labels : array-like
        Cluster labels
    centers : array-like or None
        Cluster-centers (e.g., from k-means)

    Returns
    -------
    float
        Simplified Silhouette score.
    """
    n, d = X.shape

    if centers is None:
        k = len(np.unique(labels))
        centers = np.zeros((k, d))
        for j in range(k):
            centers[j] = np.mean(X[labels == j], axis=0)

    all_idx = np.array(range(n))
    distances_to_centers = cdist(X, centers, metric='sqeuclidean')

    # distances to own cluster
    intra_distances = distances_to_centers[all_idx, labels]

    # distances to second closest other cluster
    distances_to_centers[all_idx, labels] = np.inf # replace the distance to own cluster with inf
    min_other_distances = np.min(distances_to_centers, axis=1)

    pointwise_scores = (min_other_distances - intra_distances) / (np.maximum(intra_distances, min_other_distances) + 1e-8)
    simplified_silhouette_score = np.mean(pointwise_scores)
    return simplified_silhouette_score


def my_dunn(X, L, metric="euclidean"):
    X, L = _check_length_data_and_labels(X, L)
    unique_l = np.unique(L)
    distances_within_cluster = []
    distances_between_clusters = []
    for l in unique_l:
        X_in_cluster = X[L == l]
        if X_in_cluster.shape[0] > 1:
            distances_within_cluster.append(pdist(X_in_cluster, metric=metric).max())
        if l != unique_l[-1]:
            distances_between_clusters.append(cdist(X_in_cluster, X[L > l], metric=metric).min())
    max_in_cluster_dist = np.max(distances_within_cluster)
    min_between_cluster_dist = np.min(distances_between_clusters)
    dunn_index = min_between_cluster_dist / max_in_cluster_dist
    return dunn_index


def my_hartigan(X, L, L_next):
    X, L = _check_length_data_and_labels(X, L, True)
    # Inertia of clustering
    inertia, unique_l = _calculate_inertia(X, L)
    # Inertia of next clustering
    inertia_next, _ = _calculate_inertia(X, L_next)
    hartigan = (inertia / inertia_next - 1) * (X.shape[0] - len(unique_l) - 1)
    return hartigan


def my_jump(X, L, L_prev, transformation_power=None):
    X, L = _check_length_data_and_labels(X, L, True)
    if transformation_power is None:
        transformation_power = X.shape[1] / 2
    divisor = X.shape[0] * X.shape[1]
    # Inertia of clustering
    inertia, _ = _calculate_inertia(X, L)
    distortion = inertia / divisor
    # Inertia of prev clustering
    inertia_prev, _ = _calculate_inertia(X, L_prev)
    distortion_prev = inertia_prev / divisor
    # Calculate jump
    jump_score =  distortion**(-transformation_power) - distortion_prev**(-transformation_power)
    return jump_score


"""
def my_lbt(X, L):
    # "Choosing the Number of Clusters in K-Means Clustering" by steinley et al.
    X, L = _check_length_data_and_labels(X, L, True)
    unique_l = np.unique(L)
    n_clusters = len(unique_l)
    global_mean = np.mean(X, axis=0)
    X_centered = X - global_mean
    inertia_global = np.sum((X_centered) ** 2)
    # Inertia of clustering
    centers = np.array([np.mean(X_centered[L == l], axis=0)  for l in unique_l])
    inertia = np.sum((X_centered - centers[L]) ** 2)
    if X.shape[1] >= n_clusters:
        XTX_matrix = X_centered.T @ X_centered
        XXT_matrix = X_centered @ X_centered.T
        eigenvalues = eigh(XXT_matrix, eigvals_only = True)
        eigenvalues = eigenvalues[::-1]
        sse_min = np.trace(XTX_matrix) - eigenvalues[:n_clusters].sum()
    else:
        sse_min = 0
    lbt_score = (inertia - sse_min) / inertia_global
    return lbt_score
"""


def my_sdbw(X, L, fix_density_range = False):
    X, L = _check_length_data_and_labels(X, L)
    unique_l = np.unique(L)
    n_clusters = len(unique_l)
    sum_cluster_var_norms = 0
    sum_cluster_std_norms_dens_range = 0
    all_cluster_centers = []
    all_cluster_distances = []
    all_X_clusters = []
    global_mean = np.mean(X, axis=0)
    global_var = np.zeros(X.shape[1])
    # Calculate cluster parameters
    for l in unique_l:
        X_in_cluster = X[L == l]
        cluster_size = X_in_cluster.shape[0]
        all_X_clusters.append(X_in_cluster)
        center = np.mean(X_in_cluster, axis=0)
        all_cluster_centers.append(center)
        squared_distances = (X_in_cluster - center) ** 2
        cluster_distances = np.sqrt(np.sum(squared_distances, axis=1))
        all_cluster_distances.append(cluster_distances)
        cluster_var = np.sum(squared_distances, axis=0) / cluster_size
        sum_cluster_var_norms += np.linalg.norm(cluster_var)
        if fix_density_range:
            sum_cluster_std_norms_dens_range += np.sqrt(cluster_var.sum())
        global_var += np.sum((X_in_cluster - global_mean) ** 2, axis=0)
    if fix_density_range:
        stdev = sum_cluster_std_norms_dens_range / n_clusters
    else:
        stdev = np.sqrt(sum_cluster_var_norms) / n_clusters
    # Calculate Dens_bw
    densities = [(all_cluster_distances[i] <= stdev).sum() for i in range(n_clusters)]
    dens_bw = 0
    for i in range(n_clusters - 1):
        for j in range(i+1, n_clusters):
            max_dens = max(densities[i], densities[j])
            if max_dens == 0:
                return np.inf
            between_cluster_center = (all_cluster_centers[i] + all_cluster_centers[j]) / 2
            distance_between_cluster_center_i = cdist(all_X_clusters[i], [between_cluster_center], metric = "euclidean")
            distance_between_cluster_center_j = cdist(all_X_clusters[j], [between_cluster_center], metric = "euclidean")
            density_ij_1 = np.sum(distance_between_cluster_center_i <= stdev)
            density_ij_2 = np.sum(distance_between_cluster_center_j <= stdev)
            dens_bw += (density_ij_1 + density_ij_2) / max_dens
    dens_bw *= 2 / (n_clusters * (n_clusters - 1))
    # calculate Scat
    global_var /= X.shape[0]
    global_var_norm = np.linalg.norm(global_var)
    scat = sum_cluster_var_norms / n_clusters / global_var_norm
    sdbw = scat + dens_bw
    return sdbw


def my_gap_statistic(X: np.ndarray, all_n_clusters: np.ndarray, all_labels: list[np.ndarray], stopping_criterion: str, use_log: bool, 
                             weighted: bool, use_principal_components: bool, n_boots: int, 
                             random_state: np.random.RandomState) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Start the actual Gap Statistic procedure on the input data set.
    If no satisfactory result can be identified, the number of clusters will be set to one.

    Parameters
    ----------
    X : np.ndarray
        the given data set
    all_n_cluster : np.ndarray
        Array containing the number of clusters
    all_labels : list[np.ndarray]
        A list containing all the label arrays
    stopping_criterion : str
        Defines when to stop the process. Can be:
        - "original": Abort the process when a result with Gap[k-1] >= Gap[k] - sks[k] is identified
        - "original-all": Returns the same result as original, but calculates all Gaps until max_n_clusters
        - "max": Returns the maximum gap identified
        - "ddgap": Returns the maximum DDGap value, defined as Gap(k) - Gap(k-1) - Gap(k+1) 
        (see Yan and Ye "Determining the Number of Clusters Using the Weighted Gap Statistic.")
    use_log : bool
        True, if the logarithm of the within cluster dispersion should be used.
        For more information see Mohajer et al. "A comparison of Gap statistic definitions with and without logarithm function."
    weighted : bool
        True if weighted Gap should be calculated.
        For more information see Yan and Ye "Determining the Number of Clusters Using the Weighted Gap Statistic."
    use_principal_components : bool
        True, if the random data sets should be created using the feature-wise minimum and maximum value of the Principle Components.
        Else, the minimum and maximum value of the regular data set will be used
    n_boots : int
        Number of random data sets that should be created to calculate Gap Statistic. Has to match bootstrapped_data
    random_state : np.random.RandomState
        use a fixed random state to get a repeatable solution

    Returns
    -------
    tuple : tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]
        The first number of clusters that fulfills the Gap condition (can be None),
        The labels as identified by the Gap Statistic (can be None),
        The cluster centers as identified by the Gap Statistic (Can be None),
        The Gap values,
        The sk values
    """
    assert n_boots > 0, "n_boots must be larger than 0"
    # Get min and max values for each dimension
    use_principal_components = use_principal_components if X.shape[0] > X.shape[1] else False
    mins, maxs, pca = _get_data_min_max(X, use_principal_components)
    # Create bootstrapped data
    bootstrapped_data = [_generate_random_data(X.shape, mins, maxs, pca, random_state) for _ in range(n_boots)]
    # Prepare parameters
    gaps = []
    sks = []
    fulfills_gap_idx = None
    for i, labels in enumerate(all_labels):
        n_clusters = all_n_clusters[i]
        # Save labels
        gap_boot, sk_boot = gap_statistic_score(X, labels, n_clusters, True, use_log, weighted, use_principal_components, None, None, 
                                                KMeans, None, bootstrapped_data, n_boots, random_state)
        # Save Gap Statistic
        gaps.append(gap_boot)
        sks.append(sk_boot)
        if fulfills_gap_idx is None and len(gaps) != 1 and gaps[-2] >= gaps[-1] - sks[-1]:
            fulfills_gap_idx = len(gaps) - 2
            if stopping_criterion == "original":
                break
    gaps = np.array(gaps)
    sks = np.array(sks)
    ddgaps = None
    if stopping_criterion == "max":
        fulfills_gap_idx = np.argmax(gaps)
    elif stopping_criterion == "ddgap":
        ddgaps = 2 * gaps[1:-1] - gaps[:-2] - gaps[2:]
        fulfills_gap_idx = np.argmax(ddgaps) + 1
    return fulfills_gap_idx, gaps, sks, ddgaps


def information_theory_score_full(X, L, criterion = "bic"):
    criterion = criterion.lower()
    assert criterion in ["bic", "aic"]
    X, L = _check_length_data_and_labels(X, L)
    n, d = X.shape
    unique_l = np.unique(L)
    n_clusters = len(unique_l)
    # Calculate cluster parameters
    log_prob_sum = 0
    for l in unique_l:
        X_in_cluster = X[L == l]
        n_j = X_in_cluster.shape[0]
        assignment_prob = n_j * np.log(n_j)
        if n_j <= 1:
            log_prob = 0
        else:
            mean = X_in_cluster.mean(0)
            centered_X = X_in_cluster - mean
            cov = (centered_X.T @ centered_X) / n_j
            log_prob = multivariate_normal.logpdf(X_in_cluster, mean, cov, allow_singular=True).sum()
        log_prob_sum += log_prob + assignment_prob
    log_prob_sum -= n * np.log(n)
    n_parameters = n_clusters * (d + d * (d + 1) / 2 + 1) - 1 # equal to n_clusters * d + n_clusters * d * (d + 1) / 2 + n_clusters - 1
    parameter_cost = np.log(n) / 2 if criterion == "bic" else 1
    model_cost = log_prob_sum - n_parameters * parameter_cost
    return model_cost


def cvnn_score_fix(X: np.ndarray, labels: np.ndarray | list | tuple, n_neighbors: int = 5, metric: str = "euclidean") -> float | np.ndarray:

    def _internal_cvnn_score(X: np.ndarray, labels: np.ndarray, nrbs_indices: np.ndarray, metric: str) -> tuple[float, float]:
        """
        The real calculation method of the CVNN score.

        Parameters
        ----------
        X : np.ndarray
            The data set
        labels : np.ndarray
            The given labels
        nrbs_indices : np.ndarray
            The indicices of the nearest neighbors for each point. Has shape n_samples x n_neighbors
        metric : str
            The metric used to calculate the inner-cluster distance.
        noise_strategy : str
                Strategy for handling noise

        Returns
        -------
        tuple : tuple[float, float]
            The cluster spearation and cluster compactness value
        """
        X, labels = _check_length_data_and_labels(X, labels)
        assert isinstance(labels, np.ndarray), "labels must be of type np.ndarray. Your input has type {0}".format(type(labels))
        unique_clusters = np.unique(labels)
        # Calculate neighbor weights
        n_neighbors = nrbs_indices.shape[1]
        n_neighbors_not_in_cluster = (labels.reshape((-1, 1)) != labels[nrbs_indices]).mean(1)
        cluster_separation_scores = np.zeros(unique_clusters.shape[0])
        cluster_compactness_scores = np.zeros(unique_clusters.shape[0])
        # Do per-cluster calculations
        for i, c in enumerate(unique_clusters):
            in_cluster = (labels == c)
            # Calculate separation (mean of neighbor weights in cluster)
            cluster_separation_scores[i] = n_neighbors_not_in_cluster[in_cluster].mean()
            # Calculate compartness (mean of pair-wise distances in cluster)
            X_in_cluster = X[in_cluster]
            if X_in_cluster.shape[0] > 1:
                cluster_distances = pdist(X_in_cluster, metric=metric)
                cluster_compactness_scores[i] = cluster_distances.mean()
            else:
                cluster_compactness_scores[i] = 0
        # Calculate final CVNN
        cluster_separation_final = cluster_separation_scores.max()
        cluster_compactness_final = cluster_compactness_scores.mean()
        return cluster_separation_final, cluster_compactness_final

    # Compute nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric=metric).fit(X)
    _, nrbs_indices = nbrs.kneighbors()
    # Get CVNN
    if isinstance(labels, list) or isinstance(labels, tuple):
        # Calculate cluster separation and cluster compactness for each labels array in the list
        n_labels = len(labels)
        cluster_separations = np.zeros(n_labels)
        cluster_compactnesses = np.zeros(n_labels)
        for i, l in enumerate(labels):
            cluster_separation_l, cluster_compactness_l = _internal_cvnn_score(X, l, nrbs_indices, metric)
            cluster_separations[i] = cluster_separation_l
            cluster_compactnesses[i] = cluster_compactness_l
        # Normalize scores
        max_cluster_separations = cluster_separations.max()
        max_cluster_compactnesses = cluster_compactnesses.max()
        if max_cluster_separations != 0 and max_cluster_compactnesses != 0:
            cvnn = cluster_separations / max_cluster_separations + cluster_compactnesses / max_cluster_compactnesses
        else:
            cvnn = 0
    elif isinstance(labels, np.ndarray):
        # Do not normalize scores
        cluster_separation, cluster_compactness = _internal_cvnn_score(X, labels, nrbs_indices, metric)
        cvnn = cluster_separation + cluster_compactness
    else:
        raise ValueError("The labels must be of type list/tuple (indicating a list of different labels) or np.ndarray (indicating a single labels array). Your input is {0}".format(type(labels)))
    return cvnn


def prediction_strength(X, k_max=10, n_random_splits=50, threshold=0.8, random_state = None):
    """Tibshirani & Walther (2005). Returns (selected k, the prediction strengths)."""
    assert 0.0 < threshold <= 1.0, "threshold has to be within (0, 1]"
    random_state = check_random_state(random_state)
    n = X.shape[0]
    ps = [1.0] # ps(1) = 1 by definition
    perms = [random_state.permutation(n) for _ in range(n_random_splits)]
    for k in range(2, k_max + 1):
        if k > n // 2:
            ps.append(0.0)
            break
        scores = []
        for split in range(n_random_splits):
            idx_a, idx_b = perms[split][:n // 2], perms[split][n // 2:] # two-fold: each half gets tested
            km_a = KMeans(k, n_init=10, random_state=random_state).fit(X[idx_a])
            km_b = KMeans(k, n_init=10, random_state=random_state).fit(X[idx_b])
            for i in range(2): # check both folds
                if i == 0: # a is train, b is test
                    labels_tr = km_a.predict(X[idx_b])
                    labels_te = km_b.labels_
                else: # a is test, b is train
                    labels_te = km_a.labels_
                    labels_tr = km_b.predict(X[idx_a])
                worst = 1.0
                for j in range(k): # min over test clusters
                    in_cluster_te = (labels_te == j)
                    cluster_size_te = in_cluster_te.sum()
                    if cluster_size_te <= 1:
                        new_worst = 0.0
                    else:
                        _, n_unique_tr = np.unique(labels_tr[in_cluster_te], return_counts=True)
                        n_same_label_pairs_tr = (n_unique_tr * (n_unique_tr - 1)).sum()
                        n_same_label_pairs_te = cluster_size_te * (cluster_size_te - 1)
                        new_worst = n_same_label_pairs_tr / n_same_label_pairs_te
                    if new_worst < worst:
                        worst = new_worst
                        if worst == 0.0: # minimum value reached
                            break
                scores.append(worst)
        ps.append(np.mean(scores))
    last_rule_fulfilled = np.argwhere(np.array(ps) >= threshold)[-1, 0] # get last entry that fulfills the rule; the first entry always fulfills the rule
    best_k = last_rule_fulfilled + 1
    return best_k, ps
