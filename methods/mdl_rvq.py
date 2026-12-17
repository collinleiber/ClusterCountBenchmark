import numpy as np
from sklearn.cluster import KMeans
from clustpy.utils.checks import check_parameters
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClusterMixin

class MDLRobustVectorQuantisation(ClusterMixin, BaseEstimator):

    def __init__(self, n_clusters_init, max_iter=300, vector_cost=None, precision=None, random_state=None):
        self.n_clusters_init = n_clusters_init
        self.max_iter = max_iter
        self.vector_cost = vector_cost
        self.precision = precision
        self.random_state = random_state

    def fit(self, X, y= None):
        X, _, random_state = check_parameters(X=X, y=y, random_state=self.random_state)
        assert self.n_clusters_init is None or self.max_iter > self.n_clusters_init, "max_iter has to be larger than n_clusters_init so that all clusters can potentially be merged."
        n, d = X.shape
        if self.n_clusters_init is not None and n < self.n_clusters_init:
            print("[WARNING] initial number of cluster for MDLRobustVectorQuantisation is too large and will be reduced. The number of samples ({n}) has te be at least as large as the number of initial clusters ({self.n_clusters_init}).")
            n_clusters_init = n
        else:
            n_clusters_init = self.n_clusters_init
        # Set precision
        if self.precision is None:
            features_sorted = np.sort(X, axis=0)
            features_distances = features_sorted[1:] - features_sorted[:-1]
            non_zero_distances = features_distances[features_distances!=0]
            if len(non_zero_distances) > 0:
                precision = non_zero_distances.min()
            else:
                precision = 1e-6
        else:
            precision = self.precision
        if self.vector_cost is None:
            # Use uniform distribution across whole data space to specify the costs of a vector
            all_max = X.max(0)
            all_min = X.min(0)
            distances = all_max - all_min
            non_zero_distances = distances[distances > 0]
            if len(non_zero_distances) > 0:
                vector_cost = np.log2(non_zero_distances).sum() - d * np.log2(precision)
            else:
                vector_cost = 1
        else:
            vector_cost = self.vector_cost
        # Get initial clustering
        if y is None:
            assert n_clusters_init is not None, "n_clusters_init can not be None if y is None"
            centers_idx = random_state.choice(np.arange(n), size=n_clusters_init, replace=False)
            centers = X[centers_idx]
        else:
            unique_labels = np.unique(y)
            centers = np.array([np.mean(X[y == l], axis=0) for l in unique_labels])
        # initialize inliers and labels
        is_inlier = np.ones(n, dtype=bool)
        labels = np.zeros(n, dtype=np.int32)
        # Start loop
        for iteration in range(self.max_iter):
            # Run clustering
            n_clusters = centers.shape[0]
            X_inliers = X[is_inlier]
            n_inliers = X_inliers.shape[0]
            km = KMeans(n_clusters, init=centers, random_state=random_state, n_init=1).fit(X_inliers)
            labels_inlier = km.labels_
            labels[is_inlier] = labels_inlier
            centers = km.cluster_centers_
            center_distances = cdist(X, centers, metric="sqeuclidean")
            variance = km.inertia_ / (d * max(1, n_inliers - n_clusters))
            if variance == 0:
                variance = 1e-6
            _, cluster_sizes = np.unique(labels_inlier, return_counts=True)
            # Remove potential vectors
            labels_inliers, cluster_sizes, deleted_cluster = self._remove_vector(labels_inlier, center_distances[is_inlier], cluster_sizes, variance, vector_cost)
            labels[is_inlier] = labels_inliers
            if deleted_cluster is not None:
                # Remove deleted cluster from arrays
                center_distances = np.delete(center_distances, deleted_cluster, axis=1)
                centers = np.delete(centers, deleted_cluster, axis=0)
                cluster_sizes = np.delete(cluster_sizes, deleted_cluster)
            # Remove outliers
            outlier_labels = center_distances[~is_inlier].argmin(1)
            labels[~is_inlier] = outlier_labels
            is_inlier = self._remove_outliers(d, labels, is_inlier, n_inliers, center_distances, cluster_sizes, variance, vector_cost, precision)
            labels[~is_inlier] = -1
            # Remove lost clusters
            lost_clusters = [c for c in range(centers.shape[0]) if c not in np.unique(labels)]
            for to_remove in lost_clusters[::-1]:
                centers = np.delete(centers, to_remove, axis=0)
                labels[labels >= to_remove] -= 1
            if iteration > 0 and np.array_equal(labels, labels_old):
                break
            else:
                labels_old = labels.copy()
        self.n_clusters_ = centers.shape[0]
        self.labels_ = labels
        self.cluster_centers_ = centers
        self.n_features_in_ = X.shape[1]
        return self

    def _remove_vector(self, labels_inliers, center_distances, cluster_sizes, variance, vector_cost):
        assert not -1 in labels_inliers
        # Eq. (8): delta_L_j = - K - n_j log_2(p_j) + sum_k n_jk log_2((n_k + n_jk)/|I|) + (sum_x dist(x, c_k) - dist(x, c_j)) / (2 ln(2) sigma)
        n_inliers = len(labels_inliers)
        n_clusters = len(cluster_sizes)
        deleted_cluster = None
        if n_clusters <= 1:
            return labels_inliers, cluster_sizes, deleted_cluster
        argsorted_distances = np.argsort(center_distances, axis=1)
        point_distances = np.array([[center_distances[i, argsorted_distances[i, 0]], center_distances[i, argsorted_distances[i, 1]]] for i in range(n_inliers)])
        closest_distance = point_distances[:, 0]
        second_closest_distance = point_distances[:, 1]
        # part 1
        potential_cluster_costs = np.zeros(n_clusters) - vector_cost
        for c in range(n_clusters):
            in_cluster = (labels_inliers == c)
            # part 2 (wrong sign in the paper)
            potential_cluster_costs[c] += cluster_sizes[c] * np.log2(cluster_sizes[c] / n_inliers)
            # part 3 (wrong sign in the paper)
            second_closest_cluster_ids, n_second_closest_cluster_ids = np.unique(argsorted_distances[in_cluster, 1], return_counts=True)
            cluster_sizes_tmp = cluster_sizes.copy()
            cluster_sizes_tmp[second_closest_cluster_ids] += n_second_closest_cluster_ids
            new_potential_assignments = n_second_closest_cluster_ids * np.log2(cluster_sizes_tmp[second_closest_cluster_ids] / n_inliers)
            potential_cluster_costs[c] -= new_potential_assignments.sum()
            # part 4
            potential_cluster_costs[c] += (second_closest_distance[in_cluster].sum() - closest_distance[in_cluster].sum()) / (2 * np.log(2) * variance)
        # Identify best candidate
        to_remove = np.argmin(potential_cluster_costs)
        if potential_cluster_costs[to_remove] <= 0:
            # Update labels and cluster sizes
            in_cluster = (labels_inliers == to_remove)
            new_labels = argsorted_distances[in_cluster, 1]
            labels_inliers[in_cluster] = new_labels
            labels_inliers[labels_inliers >= to_remove] -= 1
            new_labels_unique, new_labels_size = np.unique(new_labels, return_counts=True)
            cluster_sizes[new_labels_unique] += new_labels_size
            deleted_cluster = to_remove
        return labels_inliers, cluster_sizes, deleted_cluster

    def _remove_outliers(self, n_features, labels_wo_outliers, is_inlier, n_inliers, center_distances, cluster_sizes, variance, vector_cost, precision):
        # outliers Eq. (5): K < L((I-{y})(A))+L(y-c_i)+(|S|=1)?K
        n = len(labels_wo_outliers)
        assert n_inliers > 1
        # part 1 (cluster-wise)
        outlier_test_inlier = np.zeros(len(cluster_sizes))
        outlier_test_inlier[cluster_sizes > 1] = -np.log2((cluster_sizes[cluster_sizes > 1] - 1) / (n_inliers - 1))
        outlier_test_outlier = -np.log2((cluster_sizes + 1) / (n_inliers + 1))
        # part 3 (cluster-wise)
        outlier_test_inlier[cluster_sizes == 1] += vector_cost
        # part 2 (point-wise)
        point_distances = np.array([center_distances[i, labels_wo_outliers[i]] for i in range(n)])
        point_costs = point_distances / (2 * np.log(2) * variance) + n_features * np.log2(np.sqrt(2 * np.pi * variance)) - n_features * np.log2(precision)
        # combine everything
        point_costs[is_inlier] += outlier_test_inlier[labels_wo_outliers[is_inlier]]
        point_costs[~is_inlier] += outlier_test_outlier[labels_wo_outliers[~is_inlier]]
        # Compare costs
        is_outlier = vector_cost <= point_costs
        is_inlier = ~is_outlier
        return is_inlier
