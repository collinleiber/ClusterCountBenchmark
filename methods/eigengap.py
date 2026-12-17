from sklearn.neighbors import kneighbors_graph
import numpy as np
import scipy.linalg as la
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.utils import check_random_state
from sklearn.base import BaseEstimator, ClusterMixin


def compute_knn_affinity_matrix(X, n_neighbors=5, sigma=1.0):
    W = kneighbors_graph(X, n_neighbors=n_neighbors, mode="distance", include_self=False, n_jobs=-1)
    W.data = np.exp(- (W.data ** 2) / (2 * (sigma ** 2)))
    affinity_matrix = W.maximum(W.T)
    return affinity_matrix.toarray()


def _get_laplacian(affinity_matrix):
    n = affinity_matrix.shape[0]
    degrees = np.sum(affinity_matrix, axis=1)
    degrees[degrees == 0] = 1e-10  # Avoid division by zero
    d_inv_sqrt = 1.0 / np.sqrt(degrees)
    D_inv_sqrt = np.diag(d_inv_sqrt)
    L_sym = np.eye(n) - D_inv_sqrt @ affinity_matrix @ D_inv_sqrt
    return L_sym


def _estimate_k_eigengap(L_sym, max_n_clusters):
    eigenvalues, eigenvectors = la.eigh(L_sym)
    gaps = eigenvalues[1:max_n_clusters] - 2 * eigenvalues[:max_n_clusters-1]
    optimal_k = np.argmax(gaps) + 1
    return int(optimal_k), eigenvectors, gaps


class SpectralClusteringEigengap(BaseEstimator, ClusterMixin):

    def __init__(self, n_neighbors: int = 5, sigma: float= 1.0, max_n_clusters: int = np.inf, random_state: np.random.RandomState | int = None):
        self.n_neighbors = n_neighbors
        self.sigma = sigma
        self.max_n_clusters = max_n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        random_state = check_random_state(self.random_state)
        max_n_clusters = min(self.max_n_clusters, X.shape[0] - 1)
        affinity_matrix = compute_knn_affinity_matrix(X, self.n_neighbors, self.sigma)
        L_sym = _get_laplacian(affinity_matrix)
        optimal_k, eigenvectors, gaps = _estimate_k_eigengap(L_sym, max_n_clusters)
        X_embed = eigenvectors[:, :optimal_k]
        X_normalized = normalize(X_embed, norm='l2', axis=1)
        km = KMeans(optimal_k, random_state=random_state).fit(X_normalized)
        self.n_clusters_ = optimal_k
        self.labels_ = km.labels_
        self.gaps_ = gaps
        self.n_features_in_ = X.shape[1]
        return self
