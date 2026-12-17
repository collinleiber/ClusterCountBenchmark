import numpy as np
import scipy.linalg as la
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
import torch
from sklearn.utils import check_random_state


def compute_affinity_matrix(X, n_neighbors=5):
    neighbors = NearestNeighbors(n_neighbors=n_neighbors)
    neighbors.fit(X)
    knn_distances, _ = neighbors.kneighbors()
    sigmas = knn_distances[:, -1]
    sigmas_combined = sigmas.reshape((-1, 1)) @ sigmas.reshape((1, -1)) + 1e-10
    distances = squareform(pdist(X, metric="sqeuclidean"))
    affinity_matrix = np.exp(-distances / sigmas_combined)
    np.fill_diagonal(affinity_matrix, 0)
    return affinity_matrix


def _get_laplacian(affinity_matrix):
    degrees = np.sum(affinity_matrix, axis=1)
    degrees[degrees == 0] = 1e-10  # Avoid division by zero
    d_inv_sqrt = 1.0 / np.sqrt(degrees)
    D_inv_sqrt = np.diag(d_inv_sqrt)
    L_norm = D_inv_sqrt @ affinity_matrix @ D_inv_sqrt
    return L_norm


def _get_R_from_thetas(n_clusters, ij_list, theta_list):
    R = np.eye(n_clusters)
    for idx, (i, j) in enumerate(ij_list):
        theta = theta_list[idx]
        c = np.cos(theta)
        s = np.sin(theta)
        # Apply rotation
        col_i = R[:, i].copy()
        col_j = R[:, j].copy()
        R[:, i] = c * col_i + s * col_j
        R[:, j] = -s * col_i + c * col_j
    return R


def _get_rotation_matrix_givens_rotations(X, theta_previous_round, random_state):
        """Optimizes the Givens rotation angles"""
        # Generate all valid pairs for Givens coordinate rotations
        n_clusters = X.shape[1]
        ij_list = [(i, j) for i in range(n_clusters - 1) for j in range(i + 1, n_clusters)]
        n_angles = len(ij_list)

        def cost_function(theta_list):
            # Reconstruct the orthogonal matrix R from Givens angles
            R = _get_R_from_thetas(n_clusters, ij_list, theta_list)
            Z = X @ R
            M = np.max(Z, axis=1, keepdims=True)
            return np.sum((Z / (M + 1e-10)) ** 2)
        
        # Initialize with zeroes or convert past theta elements for warm-start
        if theta_previous_round is None:
            theta_init = random_state.rand(n_angles) * np.pi
        elif len(theta_previous_round) < n_angles:
            # Pad past successful angles with zeros for the new dimensions
            padded = np.zeros(n_angles)
            padded[:len(theta_previous_round)] = theta_previous_round
            theta_init = padded
        # Optimize using standard SciPy Conjugate Gradient (CG)
        opt = minimize(cost_function, x0=theta_init, method='CG', options={'disp': False})
        cost_final = opt.fun
        theta_final = opt.x
        # Reconstruct the final optimized R matrix
        R_final = _get_R_from_thetas(n_clusters, ij_list, theta_final)
        return cost_final, R_final, theta_final


def _get_rotation_matrix_pytorch_svd(X_np, R_previous_round, max_iterations, learning_rate, max_iterations_no_improve, random_state):
    """
    Optimize rotation using Pytorch and SVD
    """
    device='cpu'
    X = torch.tensor(X_np, dtype=torch.float64, device=device)
    n_clusters = X.shape[1]
    # Initialize matrix
    if R_previous_round is None:
        if n_clusters == 2:
            theta = random_state.rand() * np.pi
            c = np.cos(theta)
            s = np.sin(theta)
            A_init = torch.tensor([[c, -s], [s, c]], dtype=torch.float64, device=device)
        else:
            A_init = torch.eye(n_clusters, dtype=torch.float64, device=device)
    else:
        A_init = torch.eye(n_clusters, dtype=torch.float64, device=device)
        A_init[:n_clusters-1, :n_clusters-1] = torch.tensor(R_previous_round, dtype=torch.float64, device=device)

    jitter = torch.from_numpy(random_state.normal(size=A_init.shape)).to(torch.float64) * 1e-4
    A_init = A_init + jitter
    A = A_init.detach().clone().requires_grad_(True)
    # Use Adam optimizer
    optimizer = torch.optim.Adam([A], lr=learning_rate)
    # Save best value
    best_cost = torch.inf
    best_R = None
    n_iterations_no_improve = 0
    for _ in range(max_iterations):
        optimizer.zero_grad()
        # SVD of A forces strictly orthogonal boundaries: R = U @ V^T
        U, _, Vh = torch.linalg.svd(A, full_matrices=False)
        R = U @ Vh
        # Calculate Z
        Z = X @ R
        # Compute STSC cost
        M, _ = torch.max(Z, dim=1, keepdim=True)
        cost = torch.sum((Z / (M + 1e-10)) ** 2)
        # Backpropagate
        cost.backward()
        optimizer.step()
        if cost.item() < best_cost:
            n_iterations_no_improve = 0
            best_cost = cost.item()
            best_R = R.detach().clone()
        else:
            n_iterations_no_improve += 1
            if n_iterations_no_improve >= max_iterations_no_improve:
                break
    return best_cost, best_R.cpu().numpy()


class SelfTuningSpectralClustering(BaseEstimator, ClusterMixin):
    """
    Self-Tuning Spectral Clustering (STSC) from Zelnik-Manor & Perona (NeurIPS 2004).
    """
    def __init__(self, n_neighbors=5, rotation_strategy="pytorch", max_n_clusters=np.inf, learning_rate=1e-1, max_iter=1000, 
                 max_iterations_no_improve=10, random_state: np.random.RandomState | int = None):
        self.n_neighbors = n_neighbors
        self.rotation_strategy = rotation_strategy
        self.max_n_clusters = max_n_clusters
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_iterations_no_improve = max_iterations_no_improve
        self.random_state = random_state

    def fit(self, X, y=None):
        random_state = check_random_state(self.random_state)
        assert self.rotation_strategy in ["pytorch", "givens"], f"rotation_strategy has to be 'pytorch' or 'givens'. Your input: {self.rotation_strategy}"
        max_n_clusters = min(self.max_n_clusters, X.shape[0] - 1)
        affinity_matrix = compute_affinity_matrix(X, self.n_neighbors)
        L_norm = _get_laplacian(affinity_matrix)
        # Extract Top Eigenvectors (Sorted descending)
        _, eigenvectors = la.eigh(L_norm)
        eigenvectors = eigenvectors[:, ::-1]
        eigenvectors = normalize(eigenvectors, norm='l2', axis=1)
        # Save best configuration
        best_cost = np.inf
        best_labels = None
        best_rotation = None
        optimal_k = None
        last_thetas = None
        R_opt = None
        self.all_costs_ = []
        # Search loop over potential cluster numbers
        for n_clusters in range(2, max_n_clusters + 1):
            # Grab the top n_clusters eigenvectors corresponding to the largest eigenvalues
            X_embed = eigenvectors[:, :n_clusters]
            # Run optimization with warm start
            if self.rotation_strategy == "pytorch":
                cost_val, R_opt = _get_rotation_matrix_pytorch_svd(X_embed, R_opt, self.max_iter, self.learning_rate, self.max_iterations_no_improve, random_state)
            else:
                cost_val, R_opt, last_thetas = _get_rotation_matrix_givens_rotations(X_embed, last_thetas, random_state)
            self.all_costs_.append(cost_val)
            # Apply rotation and obtain labels
            Z = X_embed @ R_opt
            labels = np.argmax(Z, axis=1)
            # Track the absolute minimum cost mapping across the search range
            if cost_val <= best_cost:
                best_cost = cost_val
                best_labels = labels
                optimal_k = n_clusters
                best_rotation = R_opt
        self.labels_ = best_labels
        self.cost_ = best_cost
        self.n_clusters_ = optimal_k
        self.rotation_ = best_rotation
        self.n_features_in_ = X.shape[1]
        return self
