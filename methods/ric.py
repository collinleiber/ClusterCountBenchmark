import numpy as np
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
from scipy.stats import norm, laplace
from sklearn.base import BaseEstimator, ClusterMixin
from clustpy.utils.checks import check_parameters


DISTRIBUTIONS = ["gaussian", "laplacian", "uniform"]


class VACCluster():
    """
    Class to handle the "Value after compression" (VAC) computations.
    Includes the Robust Fitting step.

    Parameters
    ----------
    n_total : int
        Total number of samples in the data set
    gamma : float
        The gamma parameter, i.e., the grid constant
    f_bits : float
        The number of bits used to encode the parameters in the correlation matrices
    costs_outlier : float
        The number of bits used to encode an outlier
    add_cluster_parameter_costs: bool
        Add costs for the distribution-specific parameters of each cluster (e.g., the mean and std for a Gaussian)

    Attributes
    ----------
    costs_ : float
        the VAC value of this cluster
    costs_inliers_ : float
        the VAC value required for encoding the inliers
    costs_outliers_ : float
        the VAC value required for encoding the outliers
    distributions_ = list[str]
        the distribution used to encode each feature
    V_ : np.ndarray
        the decorrelation/rotation matrix best_V
    mean_ : np.ndarray
        the mean used to compute the decorrelation matrix
    best_rotation_id_ : int
        the id of the chosen rotation (0: identity with mean, 1: identity with median, 2: correlation, 
        3: correlation with 50% of data, 4: robust correlation, 5: robust correlation with 50% of the data)
    """
    def __init__(self, n_total: int, gamma: float, f_bits: float, costs_outlier: float, add_cluster_parameter_costs: bool):
        self.n_total = n_total
        self.gamma = gamma
        self.f_bits = f_bits
        self.costs_outlier = costs_outlier
        self.add_cluster_parameter_costs = add_cluster_parameter_costs

    def robust_fitting(self, X: np.ndarray, identify_outliers: bool) -> tuple[float, float, float]:
        """
        Execute the Robust Fitting procedure.
        Identifies the best decorrelation matrix and optionally identifies outliers (if identify_outliers is True).
        Finally returns the model that produces the lowest VAC.

        Parameters
        ----------
        X : np.ndarray
            The data set
        identify_outliers : bool
            Defines whether outliers should be identified
        
        Returns
        -------
        costs : float
            The VAC of the input data
        costs_inliers : float
            The VAC of the input data when only inliers are considered
        costs_outliers : float
            The VAC of the input data when only outliers are considered
        """
        n, d = X.shape
        if n > 1:
            mean, median, X_50_mean, X_50_median, sigma_C, sigma_C_50, sigma_R, sigma_R_50 = self._get_means_and_correlations(X)
            candidate_means = [mean, median]
            candidate_Vs: list[np.ndarray | None] = [None] * 2
            candidate_variances = [sigma_C.diagonal(), sigma_R.diagonal()]
        else:
            candidate_means = [X]
            candidate_Vs: list[np.ndarray | None] = [None]
            candidate_variances = [np.zeros(d)]
        costs_assignment_plus_precision = self._get_assignment_and_precision_costs(X)
        costs_v = (d ** 2) * self.f_bits
        costs_cluster_model = 1 if not self.add_cluster_parameter_costs else 1 + 2 * d * self.f_bits
        minimum_costs_for_decorrelation = costs_assignment_plus_precision + costs_v + costs_cluster_model
        best_costs = np.inf
        best_mean = None
        best_V = None
        best_inlier_idx = None
        best_cost_components = (np.inf, np.inf)
        best_distributions = [""]
        best_rotation_id = None
        i = 0
        while i < len(candidate_Vs):
            V = candidate_Vs[i]
            if V is not None:
                X_trans = X @ V
                rotated_mean = candidate_means[i] @ V
            else:
                X_trans = X
                rotated_mean = candidate_means[i]
            if identify_outliers:
                # Identify outliers for initial robust fitting phase
                inlier_idx, costs, cost_components, distributions = self._identify_outliers(X_trans, rotated_mean, candidate_variances[i], costs_cluster_model)
            else:
                # Do not search for outliers again in the merging phase
                costs_all_inliers, distributions = self._get_VAC(X_trans, rotated_mean)
                costs_all_inliers += costs_cluster_model
                costs_outlier_assignments = np.log2(self.n_total / n)
                costs_all_outliers = n * (self.costs_outlier + costs_outlier_assignments)
                if costs_all_inliers < costs_all_outliers:
                    inlier_idx = np.arange(n)
                    costs = costs_all_inliers
                    cost_components = (costs, 0)
                else:
                    inlier_idx = np.array([], dtype=int)
                    costs = costs_all_outliers
                    distributions = ["outliers"]
                    cost_components = (0, costs)
            if i > 1 and len(inlier_idx) > 0:
                # If i > 1, we are applying a decorrelation/rotation
                cost_components = (cost_components[0] + costs_v, cost_components[1])
                costs += costs_v
            if costs < best_costs:
                best_costs = costs
                best_mean = candidate_means[i]
                best_inlier_idx = inlier_idx
                best_cost_components = cost_components
                best_V = V
                best_distributions = distributions
                best_rotation_id = i
            if i == 1 and best_costs > minimum_costs_for_decorrelation:
                # If costs are sufficiently expensive, we also consider a decorrelated data space
                new_candidate_means, new_candidate_Vs, new_candidate_variances = self._get_decorrelation_matrices(mean, X_50_mean, median, X_50_median, sigma_C, sigma_C_50, sigma_R, sigma_R_50)
                candidate_means.extend(new_candidate_means)
                candidate_Vs.extend(new_candidate_Vs)
                candidate_variances.extend(new_candidate_variances)
            # prepare next iteration
            i += 1
        # Save parameters
        self.costs_ = best_costs
        self.costs_inliers_ = best_cost_components[0]
        self.costs_outliers_ = best_cost_components[1]
        self.distributions_ = best_distributions
        self.V_ = best_V
        self.mean_ = best_mean
        self.best_rotation_id_ = best_rotation_id
        # Save labels
        labels = -np.ones(n, dtype=np.int32)
        labels[best_inlier_idx] = 0
        self.labels_ = labels
        return self.costs_, self.costs_inliers_, self.costs_outliers_

    def _identify_outliers(self, X_trans: np.ndarray, mean_trans: np.ndarray, variances: np.ndarray, costs_cluster_model: float) -> tuple[
        np.ndarray, float, tuple[float, float], list[str]]:
        """
        Identify outliers in the data.
        Starts with all points as outliers and then iteratively considers points as inliers.
        The order in which points are processed depends on the distance to the mean value.

        Parameters
        ----------
        X_trans : np.ndarray
            The decorrelated/rotated data set
        mean_trans : np.ndarray
            The decorrelated/rotated mean
        variances : np.ndarray
            The per-dimension variances of the rotated data
        costs_cluster_model : float
            The costs to model a cluster. Usually a single bit to indicate the type of rotation

        Returns
        -------
        inlier_idx : np.ndarray
            the ids of the inlier points
        best_costs : float
            the best identified VAC
        cost_components : tuple[float, float]
            separate VAC for inliers and outliers
        best_distributions : list[str]
            the best identified distribution per feature
        """
        n, d = X_trans.shape
        # Get ordering to query outliers
        variances = np.maximum(variances, 1e-6)
        mahalanobis_dists = ((X_trans-mean_trans) ** 2 / variances).sum(1)
        point_ordering = np.argsort(mahalanobis_dists)
        # Costs for outliers
        costs_outlier_assignments = np.log2(self.n_total / n)
        best_costs = n * (self.costs_outlier + costs_outlier_assignments)
        cost_components = (0., best_costs)
        best_distributions = []
        best_n_inliers = 0
        current_point_sum = np.zeros(d)
        max_values = np.zeros(d) - np.inf
        min_values = np.zeros(d) + np.inf
        for i in range(n):
            n_inliers = i + 1
            n_outliers = n - n_inliers
            inlier_idx = point_ordering[:n_inliers]
            X_inliers = X_trans[inlier_idx]
            new_inlier = X_trans[point_ordering[i]]
            current_point_sum += new_inlier
            inliers_mean = current_point_sum / n_inliers
            max_values = np.maximum(max_values, new_inlier)
            min_values = np.minimum(min_values, new_inlier)
            costs_inliers, distributions = self._get_VAC(X_inliers, inliers_mean, (max_values, min_values))
            costs_inliers += costs_cluster_model # Cost for cluster model rotation indication
            costs_outliers = n_outliers * self.costs_outlier
            if n_outliers > 0:
                costs_outliers += n_outliers * np.log2(self.n_total / n_outliers)
            costs_total = costs_inliers + costs_outliers
            if costs_total < best_costs:
                best_costs = costs_total
                cost_components = (costs_inliers, costs_outliers)
                best_distributions = distributions
                best_n_inliers = n_inliers
        # Add costs for decorrelation / rotation
        inlier_idx = point_ordering[:best_n_inliers]
        return inlier_idx, best_costs, cost_components, best_distributions

    def _get_means_and_correlations(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                  np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the mean and median of the data as well as robust versions that only consider the 50% points closest to the median.
        For each mean/median, the corresponding correlation matrix is calculated.

        Parameters
        ----------
        X : np.ndarray
            The data set

        Returns
        -------
        mean : np.ndarray
            The mean of the data
        X_50_mean : np.ndarray
            The mean of the data when only considering the 50% points clostest to the median
        median: np.ndarray
            The median of the data
        X_50_median : np.ndarray
            The median of the data when only considering the 50% points closest to the median
        sigma_C : np.ndarray
            The correlation matrix considering all data
        sigma_C_50 : np.ndarray
            The correlation matrix when only considering the 50% points closest to the median
        sigma_R : np.ndarray
            The robust correlation matrix considering the median instead of the mean
        sigma_R_50 : np.ndarray
            The robust correlation matrix when only considering the 50% points closest to the median
        """
        n, d = X.shape
        # Identify best rotation
        mean = np.mean(X, axis=0)
        median = np.median(X, axis=0)
        # Create dataset by only considering 50% of data closest to mean/median
        distances_median = cdist(X, [median], metric="sqeuclidean")[:, 0]
        half_of_points = max(1, n // 2)
        is_within_50_perc = np.argsort(distances_median)[:half_of_points]
        X_50 = X[is_within_50_perc]
        X_50_mean = np.mean(X_50, axis=0)
        X_50_median = np.median(X_50, axis=0)
        # Use mean for rotation
        centered_X_mean = X - mean
        centered_X_mean_50 = X_50 - X_50_mean
        sigma_C = (centered_X_mean.T @ centered_X_mean) / n
        sigma_C_50 = (centered_X_mean_50.T @ centered_X_mean_50) / half_of_points
        # Use median for rotation
        centered_X_median = X - median
        centered_X_median_50 = X_50 - X_50_median
        sigma_R = np.zeros((d, d))
        sigma_R_50 = np.zeros((d, d))
        for i in range(d):
            # Get the product of (xi - mu_i) * (xj - mu_j) for all points in the cluster
            products = centered_X_median[:, i:i+1] * centered_X_median
            products_50 = centered_X_median_50[:, i:i+1] * centered_X_median_50
            # The (i, j) entry is the median of these products over all data points
            sigma_R[i, :] = np.median(products, axis=0)
            sigma_R_50[i, :] = np.median(products_50, axis=0)
        return mean, median, X_50_mean, X_50_median, sigma_C, sigma_C_50, sigma_R, sigma_R_50

    def _get_decorrelation_matrices(self, mean: np.ndarray, X_50_mean: np.ndarray, median: np.ndarray, X_50_median: np.ndarray, sigma_C: np.ndarray, sigma_C_50: np.ndarray,
                                    sigma_R: np.ndarray, sigma_R_50: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """
        Prepare all possible decorrelation matrices.
        These are the eigenvectors of a standard correlation matrix as well as the eigenvectors of a robust correlation matrix that considers the median instead of the mean.

        Parameters
        ----------
        mean : np.ndarray
            The mean of the data
        X_50_mean : np.ndarray
            The mean of the data when only considering the 50% points clostest to the median
        median: np.ndarray
            The median of the data
        X_50_median : np.ndarray
            The median of the data when only considering the 50% points closest to the median
        sigma_C : np.ndarray
            The correlation matrix considering all data
        sigma_C_50 : np.ndarray
            The correlation matrix when only considering the 50% points closest to the median
        sigma_R : np.ndarray
            The robust correlation matrix considering the median instead of the mean
        sigma_R_50 : np.ndarray
            The robust correlation matrix when only considering the 50% points closest to the median

        Returns
        -------
        candidate_means : list[np.ndarray]
            the corresponding mean for each potential decorrelation
        candidate_Vs : list[np.ndarray]
            the corresponding rotation for each potential decorrelation
        candidate_variances : list[np.ndarray]
            the corresponding feature-wise variance for each potential decorrelation
        """
        d = mean.shape[0]
        # Add phi to sigma_R and sigma_R_50
        phi = 1.1 * np.max([np.abs(sigma_R[i]).sum() - 2 * np.abs(sigma_R[i, i]) for i in range(d)])
        phi = max(0, phi)
        sigma_R_adj = sigma_R + np.eye(d) * phi
        phi_50 = 1.1 * np.max([np.abs(sigma_R_50[i]).sum() - 2 * np.abs(sigma_R_50[i, i]) for i in range(d)])
        phi_50 = max(0, phi_50)
        sigma_R_50_adj = sigma_R_50 + np.eye(d) * phi_50
        # Compute eigenvectors
        eigenvalues_C, eigenvectors_C = np.linalg.eigh(sigma_C)
        eigenvalues_C_50, eigenvectors_C_50 = np.linalg.eigh(sigma_C_50)
        eigenvalues_R, eigenvectors_R = np.linalg.eigh(sigma_R_adj)
        eigenvalues_R_50, eigenvectors_R_50 = np.linalg.eigh(sigma_R_50_adj)
        # Test each potential rotation and check which is cheapest
        candidate_means = [mean, X_50_mean, median, X_50_median]
        candidate_sigmas = [sigma_C, sigma_C_50, sigma_R, sigma_R_50]
        candidate_Vs = [eigenvectors_C, eigenvectors_C_50, eigenvectors_R, eigenvectors_R_50]
        candidate_variances = [eigenvalues_C, eigenvalues_C_50, eigenvalues_R, eigenvalues_R_50]
        return candidate_means, candidate_Vs, candidate_variances

    def _get_VAC(self, X_trans: np.ndarray, mean_trans: np.ndarray, max_min_values: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[float, list[str]]:
        """
        Get the VAC considering the decorrelated/rotated data and mean.
        Tests for the uniform, Gaussian, and Laplacian which distribution leads to the cheapest encoding.

        Parameters
        ----------
        X_trans : np.ndarray
            The decorrelated/rotated data set
        mean_trans : np.ndarray
            The decorrelated/rotated mean
        max_min_values : tuple[np.ndarray, np.ndarray] | None
            A tuple containing the max and min values per feature. If None, it will be calculated in this method (default: None)

        Returns
        -------
        costs : float
            the VAC
        best_distributions : list[str]
            the best identified distribution per feature 
        """
        n_points, d = X_trans.shape
        sigma = np.sqrt(((X_trans - mean_trans) ** 2).mean(0))
        b_laplace = sigma / np.sqrt(2)
        if max_min_values is None:
            min_val = np.min(X_trans, axis=0)
            max_val = np.max(X_trans, axis=0)
        else:
            max_val = max_min_values[0]
            min_val = max_min_values[1]
        max_min_range = max_val - min_val
        max_min_range[max_min_range < self.gamma] = self.gamma
        costs_assignments_plus_precision = self._get_assignment_and_precision_costs(X_trans)

        contains_spread = sigma >= self.gamma
        costs_norm = np.zeros(d) + np.inf
        costs_laplace = np.zeros(d) + np.inf
        if np.any(contains_spread):
            # gaussian
            probs_norm = norm.pdf(X_trans[:, contains_spread], loc=mean_trans[contains_spread], scale=sigma[contains_spread])
            costs_norm[contains_spread] = -np.log2(probs_norm).sum(0)
            # laplace
            probs_laplace = laplace.pdf(X_trans[:, contains_spread], loc=mean_trans[contains_spread], scale=b_laplace[contains_spread])
            costs_laplace[contains_spread] = -np.log2(probs_laplace).sum(0)
        # uniform
        probs_uni = np.ones(d) / max_min_range
        costs_uni = -np.log2(probs_uni) * n_points
        # combine everything
        costs_all_dists = np.r_[costs_norm.reshape((1, -1)), costs_laplace.reshape((1, -1)), costs_uni.reshape((1, -1))]
        best_dist_idx = np.argmin(costs_all_dists, axis=0)
        best_distributions = [DISTRIBUTIONS[i] for i in best_dist_idx]
        costs_best_dist = np.array([costs_all_dists[best_dist_idx[i], i] for i in range(d)]).sum()
        costs = costs_best_dist + costs_assignments_plus_precision
        return costs, best_distributions

    def _get_assignment_and_precision_costs(self, X: np.ndarray) -> float:
        """
        Get the costs regarding the cluster assignments and the encoding of the precision.

        Parameters
        ----------
        X : np.ndarray
            The data set

        Returns
        -------
        costs : float
            the sum of assignment and precision costs
        """
        n_points, d = X.shape
        costs_assignments = np.log2(self.n_total / n_points)
        costs_precision = -np.log2(self.gamma) * d
        costs = n_points * (costs_assignments + costs_precision)
        return costs


def _merge_clusters(X: np.ndarray, n_clusters: int, labels_robust: np.ndarray, ids_in_each_cluster: list[np.ndarray],
                    all_vacs: np.ndarray, all_distributions: list[list[str]], costs_outlier: float, gamma: float, 
                    f_bits: float, t_iterations: int, add_cluster_parameter_costs: bool) -> tuple[np.ndarray, list[list[str]]]:
    """
    Merge clusters by checking if combining them leads to a lower VAC, i.e., VAC(C_1) + VAC(C_2) > VAC(C_1+C_2).
    Iteratively checks each pair of clusters and merges the one that leads to the lowest VAC.

    Parameters
    ----------
    X : np.ndarray
        The data set
    n_clusters : int
        The current number of clusters
    labels_robust : np.ndarray
        The labels after the Robust Fitting step
    ids_in_each_cluster: list[np.ndarray]
        List containing the ids of all points within a specific clusters, i.e., len(ids_in_each_cluster) is equal to n_clusters
    all_vacs : np.ndarray
        Array containing the VAC values for each cluster, i.e., len(all_vacs) is equal to n_clusters
    all_distributions : list[list[str]]
        List containing the feature-wise distributions leading to the best VAC for each cluster, i.e., len(all_distributions) is equal to n_clusters
    costs_outlier : float
        The number of bits used to encode an outlier
    gamma : float
        The gamma parameter, i.e., the grid constant
    f_bits : float
        The number of bits used to encode the parameters in the correlation matrices
    t_iterations : int
        Number of iterations to continue merging even though no better result has been identified
    add_cluster_parameter_costs : bool
        Add costs for the distribution-specific parameters of each cluster (e.g., the mean and std for a Gaussian)
    
    Returns
    -------
    costs : float
        the VAC
    best_distributions : list[str]
        the best identified distribution per feature 
    """
    n_total = X.shape[0]
    best_merge_costs = all_vacs.sum()
    # Check cluster combinations
    iter_no_improvement = 0
    n_clusters_left = n_clusters
    best_labels = labels_robust.copy()
    final_distributions = all_distributions.copy()
    # Prepare matrices by calculating all pair-wise costs
    combined_costs = np.zeros((n_clusters, n_clusters))
    potential_saves = np.zeros((n_clusters, n_clusters)) - np.inf
    combined_distributions: dict[tuple[int, int], list[str]] = dict()
    for c1 in range(n_clusters - 1):
        in_cluster_c1 = ids_in_each_cluster[c1]
        for c2 in range(c1 + 1, n_clusters):
            in_cluster_c2 = ids_in_each_cluster[c2]
            in_both_clusters = np.r_[in_cluster_c1, in_cluster_c2]
            vac_combined = VACCluster(n_total, gamma, f_bits, costs_outlier, add_cluster_parameter_costs)
            costs_combined, _, _ = vac_combined.robust_fitting(X[in_both_clusters], False)                    
            potential_saves[c1, c2] = all_vacs[c1] + all_vacs[c2] - costs_combined
            combined_costs[c1, c2] = costs_combined
            combined_distributions[(c1, c2)] = vac_combined.distributions_
    while True:
        largest_save_1_orig, largest_save_2_orig = np.unravel_index(potential_saves.argmax(), potential_saves.shape)
        largest_save_1 = int(largest_save_1_orig)
        largest_save_2 = int(largest_save_2_orig)
        if potential_saves[largest_save_1, largest_save_2] == -np.inf:
            break
        # Update cluster memberships
        labels_robust[labels_robust == largest_save_2] = largest_save_1
        ids_in_each_cluster[largest_save_1] = np.r_[ids_in_each_cluster[largest_save_1], ids_in_each_cluster[largest_save_2]]
        ids_in_each_cluster[largest_save_2] = np.array([], dtype=int)
        all_distributions[largest_save_2] = []
        all_distributions[largest_save_1] = combined_distributions[(largest_save_1, largest_save_2)]
        # Update VAC costs
        all_vacs[largest_save_2] = np.inf
        all_vacs[largest_save_1] = combined_costs[largest_save_1, largest_save_2]
        n_clusters_left -= 1
        sum_of_costs = all_vacs[all_vacs != np.inf].sum()
        # Save best result
        if sum_of_costs < best_merge_costs:
            best_merge_costs = sum_of_costs
            best_labels = labels_robust.copy()
            final_distributions = all_distributions.copy()
            iter_no_improvement = 0
        else:
            iter_no_improvement += 1
        if iter_no_improvement >= t_iterations or n_clusters_left <= 1:
            break
        # Prepare next iteration
        potential_saves[largest_save_2, :] = -np.inf
        potential_saves[:, largest_save_2] = -np.inf
        c1 = largest_save_1
        in_cluster_c1 = ids_in_each_cluster[c1]
        for c2 in range(n_clusters):
            if c1 == c2:
                continue
            in_cluster_c2 = ids_in_each_cluster[c2]
            if len(in_cluster_c2) == 0:
                continue
            in_both_clusters = np.r_[in_cluster_c1, in_cluster_c2]
            vac_combined = VACCluster(n_total, gamma, f_bits, costs_outlier, add_cluster_parameter_costs)
            costs_combined, _, _ = vac_combined.robust_fitting(X[in_both_clusters], False)
            min_c = min(c1, c2)
            max_c = max(c1, c2)
            potential_saves[min_c, max_c] = all_vacs[c1] + all_vacs[c2] - costs_combined
            combined_costs[min_c, max_c] = costs_combined
            combined_distributions[(min_c, max_c)] = vac_combined.distributions_
    return best_labels, final_distributions


class RIC(ClusterMixin, BaseEstimator):
    """
    Execute the Robust Information-theoretic clustering procedure.
    It starts either with a given clustering result (y in the fit() method) or runs k-Means with a given number of clusters.
    Afterward, it runs the Robust Fitting procedure.
    Here, the decorrelation matrix and the inlier-outlier split is identified that leads to the lowest Volume after Compression (VAC).
    Lastly, the algorithm tries to merge clusters to lower the VAC even more.

    Parameters
    ----------
    n_clusters_init : int | None
        The initial number of clusters. Can be None if labels are provided in the fit method (default: 8)
    gamma: float | None
        The gamma parameter, i.e., the grid constant (default: None)
    f_bits : float | None
        The number of bits used to encode the parameters in the correlation matrices (default: None)
    t_iterations: int = 10
        Number of iterations to continue merging even though no better result has been identified (default: 10)
    add_cluster_parameter_costs: bool
        Add costs for the distribution-specific parameters of each cluster (e.g., the mean and std for a Gaussian).
        While this value is not explicitly mentioned in the paper, it is likely that it should be included (default: True)
    random_state : np.random.RandomState | int | None
        use a fixed random state to get a repeatable solution. Can also be of type int (default: None)

    Attributes
    ----------
    n_clusters_ : int
        The final number of clusters
    labels_ : np.ndarray
        The final labels
    distributions_ = list[str]
        the distribution used to encode each feature of each cluster
    n_features_in_ : int
        the number of features used for the fitting

    Examples
    ----------
    >>> from clustpy.centroid import RIC
    >>> rs = np.random.RandomState(11)
    >>> X_gauss = rs.multivariate_normal(mean=(9,9), cov=np.eye(2)*0.5, size=1000)
    >>> X_laplace = np.c_[rs.laplace(0, 2, size=1000), rs.laplace(0, 2, size=1000)]
    >>> theta = np.pi / 4 * 1.2
    >>> transformation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    >>> cov = transformation @ np.array([[0.8, 0], [0, 0.01]]) @ transformation.T
    >>> X_skewed_gauss = rs.multivariate_normal(mean=(-9,9), cov=cov, size=1000)
    >>> X_uniform = np.c_[rs.uniform(10, 15, size=500), rs.uniform(-15, -12, size=500)]
    >>> X_noise = rs.rand(500, 2) * 40 - 20
    >>> X = np.r_[X_gauss, X_laplace, X_skewed_gauss, X_uniform, X_noise]
    >>> L = [0] * 1000 + [1] * 1000 + [2] * 1000 + [3] * 500 + [-1] * 500
    >>> ric = RIC(10).fit(X)
            
    References
    ----------
    Böhm, Christian, et al. "Robust information-theoretic clustering."
    Proceedings of the 12th ACM SIGKDD international conference on Knowledge discovery and data mining. 2006.
    """

    def __init__(self, n_clusters_init: int | None = 8, gamma: float | None = None, f_bits: float | None = None, t_iterations: int = 10,
                 add_cluster_parameter_costs: bool = True, random_state: np.random.RandomState | int | None = None):
        self.n_clusters_init = n_clusters_init
        self.gamma = gamma
        self.f_bits = f_bits
        self.t_iterations = t_iterations
        self.add_cluster_parameter_costs = add_cluster_parameter_costs
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> 'RIC':
        """
        Initiate the actual clustering process on the input data set.
        The resulting cluster labels will be stored in the labels_ attribute.

        Parameters
        ----------
        X : np.ndarray
            The given data set
        y : np.ndarray | None
            The input clustering.
            If None, the initial clustering will be obtained by running k-Means (default: None)

        Returns
        -------
        self : RIC
            This instance of the RIC algorithm
        """
        X, _, random_state = check_parameters(X=X, y=y, random_state=self.random_state)
        n_total, d = X.shape
        if self.n_clusters_init is not None and n_total < self.n_clusters_init:
            print("[WARNING] initial number of cluster for RIC is too large and will be reduced. The number of samples ({n_total}) has te be at least as large as the number of initial clusters ({self.n_clusters_init}).")
            n_clusters_init = n_total
        else:
            n_clusters_init = self.n_clusters_init
        # Set gamma (precision)
        if self.gamma is None:
            features_sorted = np.sort(X, axis=0)
            features_distances = features_sorted[1:] - features_sorted[:-1]
            non_zero_distances = features_distances[features_distances > 0]
            if len(non_zero_distances) > 0:
                gamma = non_zero_distances.min()
            else:
                gamma = 1e-6
        else:
            gamma = self.gamma
        if self.f_bits is None:
            # Use uniform distribution across whole data space to specify the costs of a vector
            all_max = X.max(0)
            all_min = X.min(0)
            distances = all_max - all_min
            non_zero_distances = distances[distances > 0]
            if len(non_zero_distances) > 0:
                f_bits = np.log2(non_zero_distances).mean() - np.log2(gamma)
            else:
                f_bits = 1
        else:
            f_bits = self.f_bits
        # Get initial clustering
        if y is None:
            assert n_clusters_init is not None, "n_clusters_init can not be None if y is None"
            n_clusters = n_clusters_init
            km = KMeans(n_clusters, random_state=random_state).fit(X)
            labels = km.labels_
        else:
            unique_labels, labels = np.unique(y, return_inverse=True)
            n_clusters = len(unique_labels)
        # Get outlier cost
        max_val = np.max(X, axis=0)
        min_val = np.min(X, axis=0)
        max_min_range = max_val - min_val
        max_min_range[max_min_range < gamma] = gamma
        prob_outlier = np.ones(X.shape[1]) / max_min_range
        costs_outlier = np.log2(1 / (prob_outlier * gamma)).sum()
        # Do Robust Fitting, get VAC
        all_vacs_list = []
        ids_in_each_cluster = []
        all_distributions = []
        labels_robust = np.zeros(n_total, dtype=np.int32)
        cluster_id = 0
        # Get VAC of each cluster
        for c in range(n_clusters):
            in_cluster = np.where(labels == c)[0]
            vac_c = VACCluster(n_total, gamma, f_bits, costs_outlier, self.add_cluster_parameter_costs)
            _, costs_inliers, costs_outliers = vac_c.robust_fitting(X[in_cluster], True)
            # Save relevant parameters
            if costs_inliers > 0:
                in_subcluster = in_cluster[vac_c.labels_ == 0]
                labels_robust[in_subcluster] = cluster_id
                cluster_id += 1
                ids_in_each_cluster.append(in_subcluster)
                all_vacs_list.append(costs_inliers)
                all_distributions.append(vac_c.distributions_)
            if costs_outliers > 0:
                in_subcluster = in_cluster[vac_c.labels_ == -1]
                labels_robust[in_subcluster] = cluster_id
                cluster_id += 1
                ids_in_each_cluster.append(in_subcluster)
                all_vacs_list.append(costs_outliers)
                all_distributions.append(["outliers"])
        # Transform to numpy array
        all_vacs = np.array(all_vacs_list)
        # Start merging
        labels, distributions = _merge_clusters(X, cluster_id, labels_robust, ids_in_each_cluster, all_vacs, all_distributions, 
                                 costs_outlier, gamma, f_bits, self.t_iterations,
                                 self.add_cluster_parameter_costs)
        # Save labels
        distributions_fixed = []
        for i, d in enumerate(distributions):
            if d == ["outliers"]:
                assert np.any(labels == i)
                labels[labels == i] = -1
            elif len(d) > 0:
                distributions_fixed.append(d)
            else:
                assert not np.any(labels == i)
        unique_labels, labels_fixed = np.unique(labels, return_inverse=True)
        if -1 in unique_labels:
            self.labels_ = labels_fixed - 1
            self.n_clusters_ = len(unique_labels) - 1
        else:
            self.labels_ = labels_fixed
            self.n_clusters_ = len(unique_labels)
        self.distributions_ = distributions_fixed
        self.n_features_in_ = X.shape[1]
        return self
