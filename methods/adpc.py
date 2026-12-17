import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import pdist, squareform

class ADPC(BaseEstimator, ClusterMixin):
    """
    Pure Python implementation of Adaptive Density Peak Clustering.
    """
    def __init__(self, htype="rot", ac=3, alpha=0.1, max_n_clusters = 10):
        self.htype = htype
        self.ac = ac
        self.alpha = alpha
        self.max_n_clusters = max_n_clusters


    def _local_density_and_delta(self, X, D, h):
        n = X.shape[0]
        # Core Gaussian kernel distance
        X_adj = X / h.reshape((1, -1))
        D_adj = squareform(pdist(X_adj))
        # constant (2 * np.pi) ** (-d / 2) can be ignored
        k_x = np.exp(-D_adj ** 2 / 2)
        f = k_x.sum(1) / h.prod() / n
        
        order_desc = np.argsort(-f, kind="stable")
        delta = np.empty(n)
        idx_max_f = order_desc[0]
        delta[idx_max_f] = D[idx_max_f].max()
        for i in range(1, n):
            idx = order_desc[i]
            higher = order_desc[:i]
            delta[idx] = D[idx, higher].min()
        
        return f, delta

    def fit(self, X, y=None):
        assert 0 < self.alpha < 1, "alpha must be within larger than 0 and smaller than 1"
        assert self.ac in [1, 2, 3], "ac has to be 1 for AC1, 2 for AC2, or 3 for using both"
        n, d = X.shape
        D = squareform(pdist(X))
        # Bandwidth selection
        assert self.htype in ["rot", "amise"]
        sigma = np.sqrt(((X - X.mean(0)) ** 2).sum(0) / (n - 1))
        if self.htype == "rot":
            h_star = sigma * n ** (-1 / (d + 4))
        else:
            h_star = sigma * (4 / (d + 2)) ** (1 / (d + 4)) * n ** (-1 / (d + 4))
        h_seq = np.linspace(h_star / 3.0, h_star * 3.0, 10)
        h_seq[h_seq <= 0] = 1e-6
        best_sil = -np.inf
        # Grid search over h
        for h_val in h_seq:
            f, delta = self._local_density_and_delta(X, D, h_val)
            # AC1 preparations
            if self.ac in [3, 1]:
                f_alpha = np.quantile(f, self.alpha)
                delta_mask = delta.copy()
                delta_mask[f < f_alpha] = -np.inf
                order_desc_ac1 = np.argsort(-delta_mask, kind="stable")
            else:
                order_desc_ac1 = None
            # AC2 preparations
            if self.ac in [3, 2]:
                x0, x1 = np.min(f), np.max(f)
                y1, y0 = np.min(delta), np.max(delta)
                if not np.isclose(x0, x1):
                    segment = (y0 - y1) * f + (x1 - x0) * delta + (x0 * y1 - x1 * y0)
                    norm = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
                    q_dist = segment / norm
                else:
                    q_dist = f - x0
                order_desc_ac2 = np.argsort(-q_dist, kind="stable")
            else:
                order_desc_ac2 = None
            # Check different number of clusters
            for n_clusters in range(2, self.max_n_clusters + 1):
                for ordered_points in [order_desc_ac1, order_desc_ac2]:
                    if ordered_points is None:
                        continue
                    centers = ordered_points[:n_clusters]
                    labels = np.argmin(D[:, centers], axis=1)
                    sil = silhouette_score(D, labels, metric="precomputed")
                    if sil > best_sil:
                        best_sil = sil
                        self.labels_ = labels
                        self.centers_ = centers
                        self.best_h_ = h_val
                        self.n_clusters_ = n_clusters
        return self
