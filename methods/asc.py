import numpy as np
import scipy.linalg as la
from scipy.spatial.distance import pdist, squareform
from sklearn.base import BaseEstimator, ClusterMixin
from methods.stsc import _get_laplacian
from methods.eigengap import compute_knn_affinity_matrix


def compute_affinity_matrix(X, sigma=1.0):
    distances = squareform(pdist(X, metric="sqeuclidean"))
    affinity_matrix = np.exp(-distances / (2 * (sigma ** 2)))
    np.fill_diagonal(affinity_matrix, 0)
    return affinity_matrix


def _determine_cluster_number(eigenvalues):
    eigengaps = eigenvalues[:-1] - eigenvalues[1:]
    optimal_k = 1
    for i in range(1, len(eigengaps) - 1):
        is_maximal_eigengap = np.all(eigengaps[i] > eigengaps[:i] + 1e-6) & (eigengaps[i] > eigengaps[i + 1] + 1e-6)
        if is_maximal_eigengap:
            optimal_k = i + 1
            break
    return optimal_k, eigengaps
    

def _get_labels(B, flag, optimal_k):
    n = B.shape[0]
    min_value = B.min()
    max_value = B.max()
    while True:
        labels = -np.ones(n, dtype=np.int32)
        n_clusters = 0
        for i in range(n):
            if labels[i] != -1:
                continue
            labels[i] = n_clusters
            connected_points = list(np.where(B[i] >= flag)[0])
            while len(connected_points) > 0:
                j = connected_points.pop()
                if labels[j] == -1:
                    labels[j] = n_clusters
                    connected_points += list(np.where((B[j] >= flag) & (labels == -1))[0])
            n_clusters += 1
        final_n_clusters = n_clusters
        if final_n_clusters == optimal_k:
            break
        else:
            if final_n_clusters < optimal_k:
                min_value = flag
            else:
                max_value = flag
            values_in_between = B[(B > min_value) & (B < max_value)]
            if len(values_in_between) > 1:
                flag_new = values_in_between.mean()
            else:
                break
            flag = flag_new
    return labels, final_n_clusters


class AutomaticSpectralClustering(BaseEstimator, ClusterMixin):

    def __init__(self, n_neighbors: int = 5, sigma: float= 1.0, init_flag: float = 0.3877, random_state: np.random.RandomState | int = None):
        self.n_neighbors = n_neighbors
        self.sigma = sigma
        self.init_flag = init_flag
        self.random_state = random_state

    def fit(self, X, y=None):
        affinity_matrix = compute_knn_affinity_matrix(X, self.n_neighbors, self.sigma)
        # affinity_matrix = compute_affinity_matrix(X, self.sigma)
        L_sym = _get_laplacian(affinity_matrix)
        # Extract Top Eigenvectors (Sorted descending)
        eigenvalues, eigenvectors = la.eigh(L_sym)
        eigenvectors = eigenvectors[:, ::-1]
        eigenvalues = eigenvalues[::-1]
        optimal_k, eigengaps = _determine_cluster_number(eigenvalues)
        X_embed = eigenvectors[:, :optimal_k]
        norms = la.norm(X_embed, axis=1)
        norm_pairs = norms.reshape((-1,1)) @ norms.reshape((1, -1))
        B = (X_embed @ X_embed.T) / norm_pairs
        labels, n_clusters = _get_labels(B, self.init_flag, optimal_k)
        self.n_clusters_ = n_clusters
        self.labels_ = labels
        self.n_features_in_ = X.shape[1]
        self.gaps_ = eigengaps
        return self
