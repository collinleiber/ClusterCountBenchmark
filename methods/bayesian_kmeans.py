import numpy as np
from scipy.special import gammaln, psi
from sklearn.utils import check_random_state

# Global state used to give each Bayesian cluster a unique identifier.
_bkm_mkclass_last_id = 0


class BkmCluster:
    """Encapsulates the Bayesian cluster statistics used by bkm_sm."""

    def __init__(self, data, xi, p1, p2, p3, p4, point_indices=None):
        self.data = np.asarray(data, dtype=float)
        self.xi = xi
        self.mu0 = np.asarray(p1, dtype=float).reshape(-1, 1)
        self.eta0 = float(p2)
        self.B0 = np.asarray(p3, dtype=float)
        self.phi0 = float(p4)

        self.D, self.Nc = self.data.shape
        self.updated = True
        self.id = self._next_id()
        
        # Track which original data point indices belong to this cluster.
        if point_indices is None:
            self.point_indices = np.arange(self.Nc, dtype=int)
        else:
            self.point_indices = np.asarray(point_indices, dtype=int)

        self.sum_x = np.sum(self.data, axis=1, keepdims=True)
        self.sum_xx = self.data @ self.data.T if self.Nc > 0 else np.zeros((self.D, self.D))

        self._compute_posterior_statistics()

    @staticmethod
    def _next_id():
        global _bkm_mkclass_last_id
        _bkm_mkclass_last_id += 1
        return _bkm_mkclass_last_id

    def _compute_posterior_statistics(self):
        """Compute the posterior cluster summary statistics used throughout the algorithm."""
        if self.Nc == 0:
            self.A = np.inf
            self.a = np.inf
            self.mc = np.zeros((self.D, 1))
            self.lambda_min = np.inf
            return

        x_bar = self.sum_x / self.Nc
        d = x_bar - self.mu0
        NcpXi = self.Nc + self.xi
        self.mc = (self.Nc * x_bar + self.xi * self.mu0) / NcpXi

        # Posterior scale matrix for the cluster.
        Bc = self.B0 + self.sum_xx - self.Nc * x_bar @ x_bar.T + (self.Nc * self.xi / NcpXi) * (d @ d.T)

        # Use a stable log-determinant.
        log_det_Bc = detln(Bc)
        etac = self.eta0 + self.Nc

        inv_Bc = np.linalg.inv(Bc)
        inv_Bc = 0.5 * (inv_Bc + inv_Bc.T)
        self.A = 0.5 * etac * inv_Bc

        sum_psi = np.sum(psi(0.5 * ((etac + 1) - np.arange(1, self.D + 1))))
        self.a = 0.5 * log_det_Bc - 0.5 * sum_psi + 0.5 * self.D / NcpXi - psi(self.Nc + self.phi0)

        if not np.all(np.isfinite(self.A)):
            self.lambda_min = np.inf
        else:
            det_A = np.linalg.det(self.A)
            if abs(det_A) <= 1.0e-10:
                self.lambda_min = 0.0
            elif self.D <= 12:
                self.lambda_min = np.min(np.linalg.eigvalsh(self.A))
            else:
                invA = np.linalg.inv(self.A)
                _, lambda_max = power_method(invA)
                self.lambda_min = 1.0 / lambda_max


def bkm_sm(data, use_kdtree=True, verbose=False, return_labels=False):
    """Run the Bayesian k-means split-and-merge algorithm.

    Parameters
    ----------
    data : np.ndarray
        Data matrix with shape (D, N) where D is dimension and N is number of points.
    use_kdtree : bool
        Placeholder for the original kd-tree support. In this Python port, kd-tree
        acceleration is not implemented and the baseline algorithm is used.
    verbose : bool
        If True, print algorithm progress messages.
    return_labels : bool
        If True, return cluster labels for each point instead of cluster data.
        If False (default), return list of cluster data matrices.

    Returns
    -------
    K : int
        Number of clusters found.
    clusters_or_labels : list of np.ndarray or np.ndarray
        If return_labels=False: list of cluster data matrices, each shape (D, Nc).
        If return_labels=True: array of cluster labels (0 to K-1) for each point, shape (N,).
    data : np.ndarray
        The original input data matrix.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError("data must be a 2D array with shape (D, N)")

    D, N = data.shape
    if N == 0:
        return 0, [], data

    S = np.cov(data, bias=False)
    b0r = bkm_b0r(data, S)
    xi = 0.1
    p1, p2, p3, p4, p5, p6 = bkm_prior_hyps(2, data, xi, b0r, S)
    mu0 = p1
    eta0 = p2
    B0 = p3

    if use_kdtree:
        kdtree = mkkdtree(data, 1000)
    else:
        kdtree = None

    # Start from one cluster containing all data.
    # Track original point indices: initially all points 0..N-1 are in cluster 0.
    classes = [BkmCluster(data, xi, p1, p2, p3, p4, point_indices=np.arange(N, dtype=int))]
    K = len(classes)

    F = bkm_Fc_stats(
        np.column_stack([cls.sum_x for cls in classes]),
        [cls.sum_xx for cls in classes],
        np.array([cls.Nc for cls in classes], dtype=float),
        p1,
        p2,
        p3,
        p4,
        p5,
    )
    total_F = np.sum(F) + bkm_term_K(N, K, 2, p6)

    if verbose:
        print("initial total_F", total_F)

    while True:
        K = len(classes)

        log_p_of_xn_given_c = np.zeros((K, N))
        for c_index, cluster in enumerate(classes):
            Nc = cluster.Nc
            Xbarc = cluster.sum_x / Nc
            Sc = cluster.sum_xx - Nc * Xbarc @ Xbarc.T
            NcpXi = Nc + xi
            mc = (Nc * Xbarc + xi * mu0) / NcpXi
            etac = eta0 + Nc
            Bc = B0 + Sc + (Nc * xi / NcpXi) * ((Xbarc - mu0) @ (Xbarc - mu0).T)
            prec = np.linalg.inv(Bc) * etac
            log_p_of_xn_given_c[c_index, :] = log_normal_dist(data, mc, prec)

        log_p_of_c_xn = np.log(np.array([cls.Nc for cls in classes], dtype=float).reshape(-1, 1) / N) + log_p_of_xn_given_c
        log_p_of_c_given_xn = lpt2lcpt(log_p_of_c_xn, 2)
        p_of_c_given_xn = np.exp(log_p_of_c_given_xn)

        candidates_merge = []
        for i in range(K - 1):
            for j in range(i + 1, K):
                v1 = p_of_c_given_xn[i, :].reshape(-1, 1)
                v2 = p_of_c_given_xn[j, :].reshape(-1, 1)
                score = vector_cosine(v1, v2)
                candidates_merge.append((i, j, score))

        if candidates_merge:
            candidates_merge.sort(key=lambda item: item[2], reverse=True)

        split_scores = jsplit(log_p_of_c_given_xn, log_p_of_xn_given_c)
        candidates_split = sorted(range(K), key=lambda i: split_scores[i], reverse=True)

        new_classes = classes
        new_total_F = total_F
        procedure = None

        for symbol in "sm":
            if symbol == "m":
                if verbose:
                    print("merge")
                for c_tuple in candidates_merge[:10]:
                    i, j, _ = c_tuple
                    tmp_classes = list(classes)
                    # Merge: combine data and indices from both clusters.
                    merged_data = np.concatenate((classes[i].data, classes[j].data), axis=1)
                    merged_indices = np.concatenate((classes[i].point_indices, classes[j].point_indices))
                    tmp_classes[i] = BkmCluster(merged_data, xi, p1, p2, p3, p4, point_indices=merged_indices)
                    tmp_classes.pop(j)
                    tmp_classes, tmp_F, kdtree = bkm_km(0, tmp_classes, 2, xi, p1, p2, p3, p4, use_kdtree, kdtree)
                    tmp_K = len(tmp_F)
                    tmp_total_F = np.sum(tmp_F) + bkm_term_K(N, tmp_K, 2, p6)
                    diff = tmp_total_F - total_F
                    if diff < 0 and abs(diff / total_F) > 1.0e-8:
                        new_classes = tmp_classes
                        new_total_F = tmp_total_F
                        procedure = "do merge"
                        break

                if new_total_F < total_F and abs((new_total_F - total_F) / total_F) > 1.0e-8:
                    break

            elif symbol == "s":
                if verbose:
                    print("split")
                for i in candidates_split[:10]:
                    if classes[i].Nc <= 1:
                        continue
                    data_i = classes[i].data
                    indices_i = classes[i].point_indices
                    data1, data2, assignment = km_split(data_i)
                    # Split: use assignment to partition the original indices correctly.
                    indices_1 = indices_i[assignment]
                    indices_2 = indices_i[~assignment]
                    tmp_classes = list(classes)
                    tmp_classes[i] = BkmCluster(data1, xi, p1, p2, p3, p4, point_indices=indices_1)
                    tmp_classes.append(BkmCluster(data2, xi, p1, p2, p3, p4, point_indices=indices_2))
                    tmp_classes, tmp_F, kdtree = bkm_km(0, tmp_classes, 2, xi, p1, p2, p3, p4, use_kdtree, kdtree)
                    tmp_K = len(tmp_F)
                    tmp_total_F = np.sum(tmp_F) + bkm_term_K(N, tmp_K, 2, p6)
                    diff = tmp_total_F - total_F
                    if diff < 0 and abs(diff / total_F) > 1.0e-8:
                        if tmp_total_F < new_total_F:
                            new_classes = tmp_classes
                            new_total_F = tmp_total_F
                            procedure = "do split"
                        break

                if new_total_F < total_F and abs((new_total_F - total_F) / total_F) > 1.0e-8:
                    break

        if new_total_F >= total_F:
            if verbose:
                print("done")
            break
        else:
            if verbose:
                print(procedure)

        total_F = new_total_F
        classes = new_classes
        K = len(classes)

        if verbose:
            print("new_total_F", total_F)
            print("cluster sizes", [cls.Nc for cls in classes])

    # Reconstruct output based on return_labels parameter.
    if return_labels:
        # Build label array from tracked point indices.
        labels = np.zeros(N, dtype=int)
        for cluster_id, cls in enumerate(classes):
            labels[cls.point_indices] = cluster_id
        return len(classes), labels, data
    else:
        # Return cluster data matrices as before.
        clusters = np.array([cls.data for cls in classes])
        return len(clusters), clusters, data


def bkm_b0r(data, S):
    """Approximate the prior scale hyperparameter b0r using random sample pairs.
    
    For N < 10, computes all pairwise distances.
    For N >= 10, samples approximately 10% random pairs.

    """
    D, N = data.shape
    std_dist = np.sqrt(np.trace(S))

    if N < 10:
        dists = []
        for i in range(N - 1):
            for j in range(i + 1, N):
                diff = data[:, i] - data[:, j]
                dists.append(np.linalg.norm(diff))
    else:
        sample_count = int(np.floor(N * 0.1))
        if sample_count < 1:
            sample_count = 1

        # Faithful to MATLAB's original range: columns 0 through N-2.
        # Use np.random.randint(0, N) instead if you want to include all columns.
        A = np.random.randint(0, N - 1, size=(2, sample_count))
        dists = []
        for i in range(sample_count):
            if A[0, i] == A[1, i]:
                continue
            diff = data[:, A[0, i]] - data[:, A[1, i]]
            dists.append(np.linalg.norm(diff))

    if len(dists) == 0:
        mean_min_d = std_dist
    else:
        dists = np.sort(np.array(dists))
        mean_min_d = np.mean(dists[: min(3, len(dists))])

    return (mean_min_d / std_dist) ** 2


def bkm_prior_hyps(mode, data, xi, b0r, S):
    """Generate the prior hyperparameters used by the Bayesian k-means model."""
    D, N = data.shape
    if mode == 2:
        mu0 = np.mean(data, axis=1, keepdims=True)
        eta0 = float(D)
        B0 = b0r * D * S
        phi0 = 2.0
        return mu0, eta0, B0, phi0, xi, phi0
    raise ValueError("Only mode=2 is implemented in this port.")


def bkm_Fc_stats(sum_x, sum_xx, Nc, p1, p2, p3, p4, p5):
    """Compute the per-cluster objective value used by the algorithm."""
    K = len(Nc)
    D = p1.shape[0]
    mu0 = np.tile(p1, (1, K))
    eta0 = np.full(K, p2, dtype=float)
    B0 = np.asarray(p3, dtype=float)
    phi0 = np.full(K, p4, dtype=float)
    xi = float(p5)

    Xbarc = sum_x / Nc
    NcpXi = Nc + xi
    mc = (sum_x + xi * mu0) / NcpXi

    Fc = np.zeros(K)
    log_det_B0 = detln(B0)
    for i in range(K):
        S_i = sum_xx[i]
        xbar_i = Xbarc[:, i : i + 1]
        mc_i = mc[:, i : i + 1]
        Nc_i = Nc[i]

        Sc = S_i - Nc_i * xbar_i @ xbar_i.T
        d = xbar_i - mu0[:, i : i + 1]
        Bc = B0 + Sc + (Nc_i * xi / NcpXi[i]) * (d @ d.T)
        log_det_Bc = detln(Bc)
        XbarcTmc = xbar_i @ mc_i.T
        Sc_conj = S_i + Nc_i * (-XbarcTmc - XbarcTmc.T + mc_i @ mc_i.T)
        d2 = mc_i - mu0[:, i : i + 1]
        tr_term = np.trace(np.linalg.solve(Bc, xi * (d2 @ d2.T) + Sc_conj + B0))

        etac = eta0[i] + Nc_i
        Fc[i] = (
            0.5 * D * Nc_i * np.log(np.pi)
            - 0.5 * np.log(xi / NcpXi[i])
            + 0.5 * etac * log_det_Bc
            - 0.5 * D * etac
            + gamma_multivariate_ln(0.5 * eta0[i], D)
            - gamma_multivariate_ln(0.5 * etac, D)
            + gammaln(phi0[i])
            - gammaln(Nc_i + phi0[i])
            + 0.5 * etac * tr_term
            - 0.5 * eta0[i] * log_det_B0
        )

    if np.any(np.isnan(Fc)) or np.any(np.isinf(Fc)) or np.any(~np.isreal(Fc)):
        raise ValueError(f"Fc is nan, inf or complex: {Fc}")

    return Fc


def bkm_term_K(N, K, mode, phi0):
    """Calculate the regularization term for the number of clusters."""
    if mode in (1, 2):
        return gammaln(N + K * phi0) - gammaln(K * phi0)
    if mode == 0:
        return gammaln(N + K) - gammaln(K)
    raise ValueError("invalid mode")


def bkm_km(K, classes, mode, xi, p1, p2, p3, p4, use_kd=False, kdtree=None):
    """Perform the internal cluster reassignment step used after merge or split.
    
    This function maintains point_indices tracking through reassignment.
    """
    if use_kd:
        return bkm_kmkd(K, classes, mode, xi, p1, p2, p3, p4, kdtree)

    D = p1.shape[0]
    K = len(classes)
    # Build data arrays and track original point indices.
    data_c = [cls.data for cls in classes]
    indices_c = [cls.point_indices for cls in classes]

    updated = np.ones(K, dtype=int)
    last_updated = np.ones(K, dtype=int) + 1
    while not np.array_equal(updated, last_updated):
        last_updated = updated.copy()
        cost_table = bkm_km_ct(data_c, mode, xi, p1, p2, p3, p4)
        new_data_c = [np.zeros((D, 0)) for _ in range(K)]
        new_indices_c = [np.zeros(0, dtype=int) for _ in range(K)]

        n = 0
        for old_c in range(K):
            data = data_c[old_c]
            indices = indices_c[old_c]
            for nc in range(data.shape[1]):
                x = data[:, nc : nc + 1]
                best_class = np.argmin(cost_table[:, n])
                if old_c != best_class:
                    updated[old_c] += 1
                    updated[best_class] += 1
                new_data_c[best_class] = np.concatenate((new_data_c[best_class], x), axis=1)
                new_indices_c[best_class] = np.concatenate((new_indices_c[best_class], [indices[nc]]))
                n += 1

        data_c = new_data_c
        indices_c = new_indices_c

    # Remove empty clusters and create BkmCluster objects with tracked indices.
    final_classes = []
    for i in range(K):
        if data_c[i].shape[1] > 0:
            final_classes.append(BkmCluster(data_c[i], xi, p1, p2, p3, p4, point_indices=indices_c[i]))
    
    classes = final_classes
    sum_xx_cell = [cls.sum_xx for cls in classes]
    F = bkm_Fc_stats(
        np.column_stack([cls.sum_x for cls in classes]),
        sum_xx_cell,
        np.array([cls.Nc for cls in classes], dtype=float),
        p1,
        p2,
        p3,
        p4,
        xi,
    )
    return classes, F, kdtree


def bkm_kmkd(K, classes, mode, xi, p1, p2, p3, p4, root):
    """Stub for kd-tree accelerated reassignment in the MATLAB version."""
    return bkm_km(K, classes, mode, xi, p1, p2, p3, p4, use_kd=False, kdtree=root)


def bkm_km_ct(classes, mode, xi, p1, p2, p3, p4):
    """Compute the reassignment cost for each point and each cluster."""
    A1, A2, Ncs, mcs = bkm_km_parameters(classes, mode, xi, p1, p2, p3, p4)
    total_points = int(sum(Ncs))
    cost_table = np.zeros((len(classes), total_points))
    n = 0
    for old_c, data_c in enumerate(classes):
        for nc in range(data_c.shape[1]):
            x = data_c[:, nc : nc + 1]
            for c_tmp in range(len(classes)):
                d = x - mcs[:, c_tmp : c_tmp + 1]
                A1_tmp = A1[c_tmp]
                A2_tmp = A2[c_tmp]
                if np.ndim(A1_tmp) == 0:
                    # Empty or invalid cluster; assign infinite cost.
                    value = float(A1_tmp) * float(np.sum(d * d)) + float(A2_tmp) if np.isfinite(A1_tmp) else np.inf
                else:
                    value = d.T @ A1_tmp @ d + A2_tmp
                    if isinstance(value, np.ndarray):
                        value = value.squeeze()
                cost_table[c_tmp, n] = float(value)
            n += 1
    return cost_table


def bkm_km_parameters(classes, mode, xi, p1, p2, p3, p4):
    """Compute the per-cluster parameters used in reassignment costs."""
    K = len(classes)
    D = p1.shape[0]
    mu0 = np.asarray(p1, dtype=float)
    A1 = []
    A2 = []
    Ncs = []
    mcs = np.zeros((D, 0))

    for c in classes:
        Nc = c.shape[1]
        Ncs.append(Nc)
        if Nc == 0:
            A1.append(np.inf)
            A2.append(np.inf)
            mcs = np.concatenate((mcs, np.zeros((D, 1))), axis=1)
            continue

        Xbarc = np.mean(c, axis=1, keepdims=True)
        Sc = np.cov(c, bias=False) * (Nc - 1)
        NcpXi = Nc + xi
        mc = (Nc * Xbarc + xi * mu0.reshape(-1, 1)) / NcpXi
        mcs = np.concatenate((mcs, mc), axis=1)

        if mode == 2:
            d = Xbarc - mu0.reshape(-1, 1)
            Bc = p3 + Sc + (Nc * xi / NcpXi) * (d @ d.T)
            log_det_Bc = np.log(np.linalg.det(Bc))
            etac = p2 + Nc
            inv_Bc = np.linalg.inv(Bc)
            A1.append(0.5 * etac * inv_Bc)
            sum_psi = np.sum(psi(0.5 * ((etac + 1) - np.arange(1, D + 1))))
            A2.append(0.5 * log_det_Bc - 0.5 * sum_psi + 0.5 * D / NcpXi - psi(Nc + p4))
        else:
            raise ValueError("Only mode=2 is supported for bkm_km_parameters in this port.")

    return A1, A2, np.array(Ncs, dtype=int), mcs


def jsplit(log_p_of_c_given_xn, log_p_of_xn_given_c):
    """Score each cluster by how promising its split candidate is."""
    N = log_p_of_xn_given_c.shape[1]
    p_of_c_given_xn = np.exp(log_p_of_c_given_xn)
    sum_n_p = np.sum(p_of_c_given_xn, axis=1, keepdims=True)
    normalized = p_of_c_given_xn / sum_n_p
    scores = np.sum(
        normalized
        * (
            log_p_of_c_given_xn
            - np.log(sum_n_p)
            - log_p_of_xn_given_c
        ),
        axis=1,
    )
    return scores


def log_normal_dist(x, nu, prec):
    """Compute log probability of multivariate normal with precision matrix."""
    x = np.asarray(x, dtype=float)
    nu = np.asarray(nu, dtype=float).reshape(-1, 1)
    D, N = x.shape
    d = x - nu
    if np.isscalar(prec):
        det_prec = prec
        logdet = np.log(det_prec)
        quad = np.sum(d * (prec * d), axis=0)
    else:
        d = x - nu
        sign, logdet = np.linalg.slogdet(prec)
        if sign <= 0:
            raise np.linalg.LinAlgError("precision matrix must be positive definite")
        quad = np.einsum("ij,ji->i", d.T, prec @ d)
    return (-D * 0.5) * np.log(2 * np.pi) + 0.5 * logdet - 0.5 * quad


def lpt2lcpt(lpt, dimension):
    """Convert a log-probability table into log conditional probabilities."""
    if dimension == 1:
        axis = 0
    elif dimension == 2:
        axis = 1
    else:
        raise ValueError("dimension must be 1 or 2")

    log_sum = log_sum_exp(lpt, axis=axis)
    return lpt - log_sum


def vector_cosine(v1, v2):
    """Cosine similarity between two vectors."""
    v1 = np.asarray(v1, dtype=float).reshape(-1)
    v2 = np.asarray(v2, dtype=float).reshape(-1)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


def km_split(data):
    """Split one cluster into two by principal direction.
    
    Returns
    -------
    class1 : np.ndarray
        First split cluster, shape (D, n1).
    class2 : np.ndarray
        Second split cluster, shape (D, n2).
    assignment : np.ndarray
        Boolean array of shape (N,) where True means point went to class1, False to class2.
    """
    data = np.asarray(data, dtype=float)
    D, N = data.shape
    if N <= 1:
        return data, np.zeros((D, 0)), np.ones(N, dtype=bool)

    # cov_mat = np.cov(data, bias=False)
    cov_mat = np.atleast_2d(np.cov(data, bias=False))
    eigvals, eigvecs = np.linalg.eigh(cov_mat)
    max_index = np.argmax(eigvals)
    diff = eigvecs[:, max_index : max_index + 1] * np.sqrt(max(eigvals[max_index], 0.0))
    center = np.mean(data, axis=1, keepdims=True)
    center1 = center + diff
    center2 = center - diff

    assignment = np.zeros(N, dtype=bool)
    class1 = np.zeros((D, 0))
    class2 = np.zeros((D, 0))
    for n in range(N):
        x = data[:, n : n + 1]
        if np.linalg.norm(center1 - x) < np.linalg.norm(center2 - x):
            assignment[n] = True
            class1 = np.concatenate((class1, x), axis=1)
        else:
            assignment[n] = False
            class2 = np.concatenate((class2, x), axis=1)
    return class1, class2, assignment


def log_sum_exp(x, axis=None, weights=None):
    """Stable log-sum-exp computation."""
    x = np.asarray(x, dtype=float)
    if axis is None:
        axis = tuple(range(x.ndim))
    max_x = np.max(x, axis=axis, keepdims=True)
    shifted = x - max_x
    if weights is not None:
        shifted = shifted + np.log(np.asarray(weights, dtype=float))
    exp_shifted = np.exp(shifted)
    sum_exp = np.sum(exp_shifted, axis=axis, keepdims=True)
    result = max_x + np.log(sum_exp)
    return result


def detln(X):
    """Compute a stable log determinant."""
    sign, logdet = np.linalg.slogdet(X)
    if sign <= 0:
        return -np.inf
    return float(logdet)


def gamma_multivariate_ln(x, p):
    """Multivariate gamma log, Gamma_p(x)."""
    x = np.asarray(x, dtype=float)
    x = x.reshape(-1)
    terms = [gammaln(x + 0.5 * (1 - j)) for j in range(1, p + 1)]
    value = p * (p - 1) / 4.0 * np.log(np.pi) + np.sum(terms, axis=0)
    if value.shape == ():
        return float(value)
    if value.size == 1:
        return float(value.ravel()[0])
    return value


def power_method(A, start=None, precision=1.0e-9):
    """Approximate the dominant eigenvalue and eigenvector by power iteration."""
    n = A.shape[0]
    if start is None:
        x = np.ones((n, 1), dtype=float)
    else:
        x = np.asarray(start, dtype=float).reshape(-1, 1)
    x = x / np.linalg.norm(x)
    diff = precision + 1.0
    while diff > precision:
        y = A @ x
        n2 = np.linalg.norm(y)
        if n2 == 0:
            break
        new_x = y / n2
        diff = np.linalg.norm(new_x - x)
        x = new_x
    return x, float(np.linalg.norm(A @ x) / np.linalg.norm(x))


def mkkdtree(data, leaf_max_n=1000):
    """Minimal kd-tree placeholder. KD-tree acceleration is not implemented."""
    data = np.asarray(data, dtype=float)
    D, N = data.shape
    return {
        "N": N,
        "lb": np.min(data, axis=1, keepdims=True),
        "ub": np.max(data, axis=1, keepdims=True),
        "leaf_max_n": leaf_max_n,
    }


class BayesianKMeans:
    def __init__(self, verbose=False, random_state=None):
        self.verbose = verbose
        self.random_state = random_state
    
    def fit(self, X, Y=None):
        if self.random_state is not None:
            random_state = check_random_state(self.random_state)
            np.random.seed(random_state.randint(0, 999999))
        try:
            K, labels, _ = bkm_sm(data=X.T, verbose=self.verbose, return_labels=True)
        except Exception as ex:
            print("[BayesianKMeans] Error", ex)
            K = 1
            labels = np.zeros(X.shape[0], dtype=np.int32)
        self.n_clusters_ = K
        self.labels_ = labels
        if self.verbose:
            print("Finished with K={}.".format(K))
        return self

    def fit_predict(self, X):
        self.fit(X)
        labels = self.labels_
        return labels
        



if __name__ == "__main__":
    from sklearn.datasets import make_blobs
    X, y = make_blobs(n_samples=100, centers=5, cluster_std=2.0, n_features=2, random_state=40, shuffle=False)
    bkm = BayesianKMeans(verbose=True)
    labels = bkm.fit_predict(X)
    print(labels)
