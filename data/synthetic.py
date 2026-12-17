from itertools import product

import numpy as np
from densired import datagen
from scipy.spatial.distance import cdist
from scipy.stats import ortho_group


def _validate_points_per_cluster(points_per_cluster, n_clusters):
    """
    Validate and normalize points_per_cluster.

    Returns
    -------
    points_per_cluster : ndarray of shape (n_clusters,)
        Number of points in each cluster.
    """

    # Case 1: single integer
    if np.isscalar(points_per_cluster):
        if not isinstance(points_per_cluster, (int, np.integer)):
            raise TypeError(
                "points_per_cluster must be an integer or a 1D array/list of integers."
            )

        if points_per_cluster < 1:
            raise ValueError("points_per_cluster must be at least 1.")

        return np.full(n_clusters, points_per_cluster, dtype=int)

    # Case 2: list/array-like
    points_per_cluster = np.asarray(points_per_cluster)

    if points_per_cluster.ndim != 1:
        raise ValueError("points_per_cluster must be a scalar integer or a 1D array/list.")

    if len(points_per_cluster) != n_clusters:
        raise ValueError(
            "If points_per_cluster is an array/list, its length must equal n_clusters. "
            f"Got length {len(points_per_cluster)} for n_clusters={n_clusters}."
        )

    if not np.issubdtype(points_per_cluster.dtype, np.integer):
        raise TypeError("All values in points_per_cluster must be integers.")

    if np.any(points_per_cluster < 1):
        raise ValueError("All values in points_per_cluster must be at least 1.")

    return points_per_cluster.astype(int)


def _validate_float_param_per_cluster( value, n_clusters):
    """
    Validate a float parameter that can be either scalar or per-cluster.

    Parameters
    ----------
    value : float or array-like of float
        Scalar value applied to all clusters, or one value per cluster.

    n_clusters : int
        Number of clusters. If value is array-like, its length must match this.

    Returns
    -------
    values : ndarray of shape (n_clusters,)
        Validated float values, one per cluster.
    """

    # Scalar case
    if np.isscalar(value):
        values = np.full(n_clusters, float(value), dtype=float)

    # Array-like case
    else:
        values_obj = np.asarray(value, dtype=object)

        if values_obj.ndim != 1:
            raise ValueError("The variable must be a scalar or a 1D array/list.")
        if len(values_obj) != n_clusters:
            raise ValueError(
                "If the variable is array-like, its length must equal n_clusters. "
                f"Got length {len(values_obj)} for n_clusters={n_clusters}."
            )
        values = values_obj.astype(float)
    if not np.all(np.isfinite(values)):
        raise ValueError("All values in the variable must be finite.")

    return values


def _sample_gaussian(
    rng,
    center,
    base_std,
    elongation_ratio,
    n_points,
    grid_dim,
    noise_std,
):
    """
    Sample an elongated Gaussian cluster in latent space.

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator.
    center : ndarray of shape (grid_dim,)
        Cluster center.
    base_std : float
        Base cluster standard deviation.
    elongation_ratio : float
        Stretch factor. 1.0 gives a round cluster.
    n_points : int
        Number of points to generate.
    grid_dim : int
        Latent dimensionality.    
    noise_std: float
        Additive Gaussian noise to latent cluster features.

    Returns
    -------
    samples : ndarray of shape (n_points, grid_dim)
        Generated latent points.
    """

    if n_points == 0:
        return np.empty((0, grid_dim))

    if grid_dim == 1 or elongation_ratio == 1.0:
        X = rng.normal(
            loc=center,
            scale=base_std,
            size=(n_points, grid_dim)
        )
        X += rng.normal(scale=noise_std, size=X.shape) # additive gaussia noise

        return X

    # Stretch first latent direction
    # apply normalization such that the volume is not changed by the scaling
    # s_1 = std * r^{(d-1)/d}, s_2 = ... s_d = std * r^{-1/d}
    scales = np.full(grid_dim, base_std / elongation_ratio ** (1 / grid_dim))
    scales[0] = base_std * elongation_ratio ** ((grid_dim - 1) / grid_dim)

    # Generate standard normal noise.
    noise = rng.normal(size=(n_points, grid_dim))

    # random rotation matrix
    theta = rng.uniform(0, 2 * np.pi)
    R = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta),  np.cos(theta)],
    ])

    # Apply anisotropic scaling and random rotation.
    elongated_noise = noise @ np.diag(scales) @ R.T

    X = center + elongated_noise 
    X += rng.normal(scale=noise_std, size=X.shape) # additive gaussia noise

    return X


def _sample_circle(n_points, center, radius, max_angle, noise_std, rng):
    """Generate points in a circle. 
    Deterministically generated points in range [0, max_angle] and find coordinates in the circle edge (unit circle).
    Add Gaussian noise to the deterministic coordinates and randomly rotate the circle.
    Scale and translate to the correct center.

    Parameters
    ----------
    n_points : int
        Number of points.
    center : array-like
        Center of a circle.
    radius : float
        Circle radius
    max_angle: float
        Maximum angle (in radians) for generating the points in the circle (e.g., max_angle=2*pi for full circle).
    noise_std: float
        Additive Gaussian noise to latent cluster features.
    rng : numpy.random._generator.Generator
        Nummpy random number generator.

    Returns
    -------
    X: array-like
        Generated points.
    """

    # generate angles of a half-circle
    alpha = np.linspace(0, max_angle, n_points, endpoint=False)
    x_coord = np.cos(alpha)
    y_coord = np.sin(alpha)
    X = np.vstack([x_coord, y_coord]).T
    # add random noise, we do this before scaling to keep the noise-radius ratio constant
    X += rng.normal(scale=noise_std, size=X.shape)

    # rotate the circle
    theta = rng.uniform(0, 2 * np.pi)
    R = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta),  np.cos(theta)],
    ])
    X = X @ R.T

    # scale and translate the circle and 
    X = X * radius
    X += center
    return X


def make_grid_clusters_2d(
    n_clusters,
    points_per_cluster=100,
    n_features=2,
    cluster_type="gaussian",
    overlap_ratio=0.1,
    outlier_ratio=0.0,
    additive_noise_std=0.0,
    elongation=1.0,
    noise_variables=0,
    n_global_outliers=0,
    global_outlier_margin=2.0,
    center_jitter=0.1,
    rotate_grid=True,
    pure_noise=None,
    random_state=None,
):
    """
    Generate synthetic clustering data using a hidden low-dimensional grid,
    then optionally embed it into a higher-dimensional observed space.

    Parameters
    ----------
    n_clusters: int
        Number of clusters.
    points_per_cluster: int or array-like, default=100
        Number of points per cluster. All clusters have equal size.
    n_features: int, default=2
        Number of observed output features.
    overlap_ratio: float or array-like
        Controls cluster spread relative to cell width in the latent grid.
    outlier_ratio: float or array like
        How large portion of the data should be outliers (generated uniformally on the cell).
    additive_noise_std: float
        Standard deviation for the Gaussian noise added to the latent cluster variables.
        Useful for injecting randomness to deterministic data generators (e.g., circle data).
    elongation: float
        Specifies a multiplier for one of the dimensions of a spherical Gaussian covariance matrix (value of 1 gives spherical clusters).
    rotate_grid: bool
        Should the whole generated dataset be rotated (to avoid bias caused by the grid structure).
    cluster_type: str
        Specify a cluster type ["gaussian", "circle", "half-circle"]
    n_global_outliers: int
        Number of global outliers (generated uniformly in and outside the grid).
    global_outlier_margin: float
        Margin for far outside the grid outliers can be created, e.g., value of 1.0 means outliers can extend one full cell width outside the grid.
    center_jitter: float
        Jitter strength for cluster center locations (e.g., value 0.1 means jitter is generated uniformly from [-0.1, 0.1] for all dimensions).
    pure_noise : None or str, default=None
        Generate data from a single noise distribution (possible models ["uniform", "gaussian"]).
        If None, generated data using the grid construction.
    random_state : int or None
        Random seed.

    Returns
    -------
    X : ndarray of shape (n_clusters * points_per_cluster, n_features)
        Generated observed data.

    y : ndarray of shape (n_clusters * points_per_cluster,)
        Ground-truth cluster labels.
    """

    grid_dim = 2

    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1.")

    if n_features < 1:
        raise ValueError("n_features must be at least 1.")
    
    if elongation < 1.0:
        raise ValueError("elongation should be between [1, inf).")
    
    if noise_variables < 0:
        raise ValueError("noise_variables should be an integer greater or equal to zero.")
    
    # validate the input. If points_per_cluster is an int, make it an array (e.g. n=10, k=2 -> [10, 10])
    points_per_cluster = _validate_points_per_cluster(points_per_cluster, n_clusters)

    # validate overlap
    overlap_ratio = _validate_float_param_per_cluster(overlap_ratio, n_clusters)
    for x in overlap_ratio:
        if x < 0.0:
            raise ValueError("overlap_ratio should be positive or zero.")

    # validate outliers
    outlier_ratio = _validate_float_param_per_cluster(outlier_ratio, n_clusters)
    for x in outlier_ratio:
        if x < 0.0 or x > 1.0:
            raise ValueError("outlier_ratio should be between 0 and 1.")
    
    rng = np.random.default_rng(random_state)

    if pure_noise is not None:
        if n_clusters != 1:
            raise ValueError("Pure noise data should have one cluster.")
        
        n_points = points_per_cluster[0]
        if pure_noise == "uniform":
            X = rng.uniform(size=(n_points, n_features))
            y = np.zeros(n_points)
            return X, y
        elif pure_noise == "gaussian":
            X = rng.standard_normal(size=(n_points, n_features))
            y = np.zeros(n_points)
            return X, y
        else:
            raise ValueError(f"Unknown noise model: {pure_noise}")

    # Build hidden grid only in grid_dim dimensions.
    grid_size = int(np.ceil(n_clusters ** (1 / grid_dim)))
    # n_grid_cells = grid_size ** grid_dim

    # Generate all latent grid cells.
    all_cells = np.array(list(product(range(grid_size), repeat=grid_dim)))

    # Select compact cells by distance to the center.
    grid_center = np.full(grid_dim, (grid_size - 1) / 2)
    distances_to_center = np.linalg.norm(all_cells - grid_center, axis=1)

    # Add tiny random tie-breaking noise to avoid deterministic directional bias.
    tie_break_noise = rng.normal(scale=1e-9, size=len(all_cells))
    order = np.argsort(distances_to_center + tie_break_noise)

    selected_cells = all_cells[order[:n_clusters]]

    # cell_width = 1.0 / grid_size
    cell_width = 1.0
    cluster_stds = overlap_ratio * cell_width

    n_outliers = np.floor(outlier_ratio * points_per_cluster).astype(int)
    n_inliers = points_per_cluster - n_outliers

    Z_parts = []
    y_parts = []
    latent_centers = []

    for cluster_id, cell in enumerate(selected_cells):
        # add jitter to cluster centers to break the grid regularity
        cluster_center_jitter = rng.uniform(-1, 1, size=grid_dim) * center_jitter
        center = (cell + 0.5) * cell_width + cluster_center_jitter
        latent_centers.append(center)

        if cluster_type == "circle":
            cluster_points = _sample_circle(n_inliers[cluster_id], center, cell_width * 0.5 * overlap_ratio[cluster_id], 2*np.pi, additive_noise_std, rng)
        elif cluster_type == "half-circle":
            cluster_points = _sample_circle(n_inliers[cluster_id], center, cell_width * 0.5 * overlap_ratio[cluster_id], np.pi, additive_noise_std, rng)
        elif cluster_type == "gaussian":
            cluster_points = _sample_gaussian(
                rng=rng,
                center=center,
                base_std=cluster_stds[cluster_id],
                elongation_ratio=elongation,
                n_points=n_inliers[cluster_id],
                grid_dim=grid_dim,
                noise_std=additive_noise_std,
            )
        else:
            raise TypeError(f"Unknown cluster_type={cluster_type}, should be one of ['gaussian', 'circle']")

        Z_parts.append(cluster_points)
        y_parts.append(np.full(n_inliers[cluster_id], cluster_id))


        cell_lower = cell * cell_width
        cell_upper = (cell + 1) * cell_width
        cell_outliers = rng.uniform(
            low=cell_lower,
            high=cell_upper,
            size=(n_outliers[cluster_id], grid_dim)
        )
        Z_parts.append(cell_outliers)
        y_parts.append(np.full(n_outliers[cluster_id], cluster_id))

    # find extremes of the grid using the centers
    used_centers = np.array(latent_centers)
    grid_lower = np.min(used_centers, axis=0) - 0.5*cell_width
    grid_upper = np.max(used_centers, axis=0) + 0.5*cell_width
    # outliers should be also outside the grid
    margin = global_outlier_margin * cell_width
    global_lower = grid_lower - margin
    global_upper = grid_upper + margin
    # generated outliers uniformly
    global_outliers = rng.uniform(
        low=global_lower,
        high=global_upper,
        size=(n_global_outliers, grid_dim)
    )
    Z_parts.append(global_outliers)
    y_parts.append(-np.ones(n_global_outliers))

    # Z is the latent low-dimensional data.
    Z = np.vstack(Z_parts)
    y = np.concatenate(y_parts)
    latent_centers = np.vstack(latent_centers)

    # Center the latent data before embedding.
    Z_centered = Z - Z.mean(axis=0)
    
    if rotate_grid:
        # optional: rotate the whole dataset using a random matrix
        theta = rng.uniform(0, 2 * np.pi)
        R = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)],
        ])
        Z_centered = Z_centered @ R.T

    if n_features == grid_dim:
        # the projection matrix is identity
        X = Z_centered
        Q = np.eye(grid_dim)
    else:
        # Create a random orthonormal projection from grid_dim to n_features.
        random_matrix = rng.normal(size=(n_features, grid_dim))
        Q, _ = np.linalg.qr(random_matrix)

        # Embed latent data into higher-dimensional feature space.
        X = Z_centered @ Q.T

    if noise_variables > 0:
        n_total = X.shape[0]
        noise = rng.standard_normal(size=(n_total, noise_variables))
        X = np.hstack([X, noise])

    # Shuffle samples.
    permutation = rng.permutation(len(X))
    X = X[permutation]
    y = y[permutation]

    return X, y


def generate_random_lattice_centers(n_centers, n_dim, rotate=True, jitter=0, rng=None):
    # add origin
    centers = [np.zeros(n_dim)]
    n_sampled = 1

    while n_sampled < n_centers:
        # generate a proposal
        s = rng.choice([1,-1])
        d = rng.choice(n_dim)
        e = np.zeros(n_dim)
        e[d] = s

        proposed_center = centers[rng.choice(n_sampled)] + e

        distances = cdist(centers, proposed_center.reshape(1, -1)).flatten()
        if np.all(distances>=1):
            centers.append(proposed_center)
            n_sampled += 1

    centers = np.array(centers)

    if rotate:
        random_matrix = rng.normal(size=(n_dim, n_dim))
        Q, _ = np.linalg.qr(random_matrix)
        centers = centers @ Q.T

    if jitter:
        for i in range(n_sampled):
            center_jitter = rng.uniform(-1, 1, size=n_dim) * jitter
            centers[i] = centers[i] + center_jitter

    return centers

def generate_random_centers(n_centers, n_dim, max_norm=1.0, tol=1e-12, rng=None):
    # add origin
    centers = [np.zeros(n_dim)]
    n_sampled = 1

    # target distance for cluster centers
    target_distance = 1 - tol

    while n_sampled < n_centers:
        # generate a proposal
        v = rng.normal(size=n_dim)
        v = v / np.linalg.norm(v) # unit vector
        u = rng.uniform(low=1, high=max_norm) # uniform norm between [1, max_norm]
        proposed_center = centers[rng.choice(n_sampled)] + u*v

        # compute squared distances
        centers_array = np.asarray(centers)
        sq_distances = np.sum((centers_array - proposed_center) ** 2, axis=1)
        
        # if the proposal is around distance 1 apart from all other centers add it to the list
        if np.all(sq_distances >= target_distance):
            centers.append(proposed_center)
            n_sampled += 1

    centers = np.asarray(centers)

    return centers

def _sample_multidimentional_gaussian(
    rng,
    center,
    base_std,
    elongation_ratio,
    n_points,
    noise_std,
):
    """
    Sample a Gaussian cluster.

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator.
    center : ndarray of shape (d,)
        Cluster center.
    base_std : float
        Base cluster standard deviation.
    elongation_ratio : float
        Stretch factor. 1.0 gives a round cluster.
    n_points : int
        Number of points to generate.
    noise_std: float
        Additive Gaussian noise to latent cluster features.

    Returns
    -------
    samples : ndarray of shape (n_points, d)
        Generated latent points.
    """

    n_dim = len(center)

    if n_points == 0:
        return np.empty((0, n_dim))

    if elongation_ratio == 1.0:
        X = rng.normal(
            loc=center,
            scale=base_std,
            size=(n_points, n_dim)
        )
        # if noise_std > 0:
        #     # additive gaussia noise
        #     X += rng.normal(scale=noise_std, size=X.shape)

        return X

    # Stretch first latent direction
    # apply normalization such that the volume is not changed by the scaling
    # s_1 = std * r^{(d-1)/d}, s_2 = ... s_d = std * r^{-1/d}
    scales = np.full(n_dim, base_std / elongation_ratio ** (1 / n_dim))
    scales[0] = base_std * elongation_ratio ** ((n_dim - 1) / n_dim)
    
    # # Generate gaussian noise
    Z = rng.normal(size=(n_points, n_dim))

    A = rng.normal(size=(n_dim, n_dim))
    Q, _ = np.linalg.qr(A)
    # apply transformation to the axis aligned scales
    transform = np.diag(scales) @ Q.T
    # multidimensional Gaussian points
    X = center + Z @ transform

    # if noise_std > 0:
    #     # additive gaussia noise
    #     X += rng.normal(scale=noise_std, size=X.shape)

    return X

def sample_student_t_cluster(rng, center, scale, df, n_points):
    center = np.asarray(center)
    d = len(center)

    Z = rng.normal(size=(n_points, d)) * scale
    W = rng.chisquare(df=df, size=(n_points, 1))

    X = center + Z / np.sqrt(W / df)
    return X

def sample_laplace_cluster(rng, center, scale, n_points):
    center = np.asarray(center)
    d = len(center)

    noise = rng.laplace(
        loc=0.0,
        scale=scale,
        size=(n_points, d),
    )

    return center + noise

def sample_rotated_cube_cluster(rng, center, half_width, n_points):
    center = np.asarray(center)
    d = len(center)

    noise = rng.uniform(-half_width, half_width, size=(n_points, d))

    A = rng.normal(size=(d, d))
    Q, _ = np.linalg.qr(A)

    return center + noise @ Q.T

def sample_rotated_rectangle_cluster(rng, center, half_width, ratio, n_points):
    center = np.asarray(center)
    d = len(center)
    upper = np.full(d, fill_value=half_width)
    upper[0] = upper[0] * ratio
    lower = -upper

    noise = rng.uniform(lower, upper, size=(n_points, d))

    A = rng.normal(size=(d, d))
    Q, _ = np.linalg.qr(A)

    return center + noise @ Q.T

def sample_shell_cluster(rng, center, inner_radius, outer_radius, n_points):
    center = np.asarray(center)
    d = len(center)

    directions = rng.normal(size=(n_points, d))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    u = rng.uniform(inner_radius, outer_radius, size=(n_points, 1))

    return center + u * directions

def sample_half_shell_cluster(
    rng,
    center,
    inner_radius,
    outer_radius,
    n_points,
):
    center = np.asarray(center, dtype=float)
    d = len(center)

    # Choose orientation of the half-shell.
    normal = rng.normal(size=d)
    normal = normal / np.linalg.norm(normal)

    # Sample directions uniformly on the full sphere.
    directions = rng.normal(size=(n_points, d))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    # Reflect directions into the selected hemisphere.
    dots = directions @ normal
    directions[dots < 0] *= -1
    
    u = rng.uniform(inner_radius, outer_radius, size=(n_points, 1))

    X = center + u * directions

    return X


def sample_two_moons_cluster(
    rng,
    center,
    inner_radius,
    outer_radius,
    n_points,
    inverse_data = False,
    rotate=False,
):
    center = np.asarray(center, dtype=float)
    d = len(center)

    # Sample directions uniformly on the 2D half-circle.
    directions = rng.normal(size=(n_points, 2))
    directions[:, 0] = np.abs(directions[:, 0])
    if inverse_data:
        directions[:, 0] = -directions[:, 0]
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    u = rng.uniform(inner_radius, outer_radius, size=(n_points, 1))
    # stretch ends of the moons
    directions[:, 0] = directions[:, 0] * 1.2
    if inverse_data:
        directions[:, 0] = directions[:, 0] + 0.2
    else:
        directions[:, 0] = directions[:, 0] - 0.2
    X_structure = center[:2] + u * directions
    if d > 2:
        X_noise = center[2:] + rng.uniform(0, outer_radius - inner_radius, size=(n_points, d - 2))
        X = np.c_[X_structure, X_noise]
    else:
        X = X_structure
    if rotate:
        random_rotation = ortho_group.rvs(d, random_state=rng)
        X = center + (X - center) @ random_rotation
    return X


def make_grid_clusters(
    n_clusters,
    points_per_cluster=100,
    n_features=2,
    cluster_type="gaussian",
    center_max_dist=1.0,
    overlap_ratio=0.1,
    outlier_ratio=0.0,
    additive_noise_std=0.0,
    elongation=1.0,
    noise_variables=0,
    n_global_outliers=0,
    global_outlier_margin=2.0,
    shell_ratio=0.8,
    pure_noise=None,
    random_state=None,
):
    """
    Generate synthetic clustering data in a multidimensional grid.

    Parameters
    ----------
    n_clusters: int
        Number of clusters.
    points_per_cluster: int or array-like, default=100
        Number of points per cluster. All clusters have equal size.
    n_features: int, default=2
        Number of observed output features.
    cluster_type: str
        Specify a cluster type ["gaussian", "shell", "half-shell", nested-shell]
    center_max_dist: int, default=1.0
        Maximum distance between cluster centers (centers have minimum distance of 1).
    overlap_ratio: float or array-like
        Controls cluster spread relative to cell width in the latent grid.
    outlier_ratio: float or array like
        How large portion of the data should be outliers (generated uniformally on the cell).
    additive_noise_std: float
        Standard deviation for the Gaussian noise added to the latent cluster variables.
        Useful for injecting randomness to deterministic data generators (e.g., circle data).
    elongation: float
        Specifies a multiplier for one of the dimensions of a spherical Gaussian covariance matrix (value of 1 gives spherical clusters).
    n_global_outliers: int
        Number of global outliers (generated uniformly in and outside the grid).
    global_outlier_margin: float
        Margin for far outside the grid outliers can be created, e.g., value of 1.0 means outliers can extend one full cell width outside the grid.
    shell_ratio: float
        Ratio of (thickness) of shell cluster: R_in / R_out. The ratio should be in (0, 1).
    pure_noise : None or str, default=None
        Generate data from a single noise distribution (possible models ["uniform", "gaussian"]).
        If None, generated data using the grid construction.
    random_state : int or None
        Random seed.

    Returns
    -------
    X : ndarray of shape (n_clusters * points_per_cluster, n_features)
        Generated observed data.

    y : ndarray of shape (n_clusters * points_per_cluster,)
        Ground-truth cluster labels.
    """

    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1.")

    if n_features < 1:
        raise ValueError("n_features must be at least 1.")
    
    if noise_variables < 0:
        raise ValueError("noise_variables should be an integer greater or equal to zero.")

    # validate overlap
    overlap_ratio = _validate_float_param_per_cluster(overlap_ratio, n_clusters)
    for x in overlap_ratio:
        if x < 0.0:
            raise ValueError("overlap_ratio should be positive or zero.")

    # validate outliers
    outlier_ratio = _validate_float_param_per_cluster(outlier_ratio, n_clusters)
    for x in outlier_ratio:
        if x < 0.0 or x > 1.0:
            raise ValueError("outlier_ratio should be between 0 and 1.")

    elongation_ratio = _validate_float_param_per_cluster(elongation, n_clusters)
    for x in elongation_ratio:
        if x <= 0:
            raise ValueError("elongation should be between (0, inf).")
    
    rng = np.random.default_rng(random_state)

    if cluster_type == "densired":
        skeleton_seed = rng.choice(99999999)
        sampling_seed = rng.choice(99999999)
        n_points = int(n_clusters * points_per_cluster)
        skeleton = datagen.densityDataGen(dim=n_features, clunum=n_clusters, clu_ratios=[1] * n_clusters, radius=1, step=1, min_dist=1.5, core_num=200, seed=skeleton_seed)
        data = skeleton.generate_data(data_num=n_points, seed=sampling_seed, equal=True)
        X = data[:,0:-1]
        y = data[:,-1].astype(int)
        return X, y

    # validate the input. If points_per_cluster is an int, make it an array (e.g. n=10, k=2 -> [10, 10])
    points_per_cluster = _validate_points_per_cluster(points_per_cluster, n_clusters)

    if pure_noise is not None:
        if n_clusters != 1:
            raise ValueError("Pure noise data should have one cluster.")
        
        n_points = points_per_cluster[0]
        if pure_noise == "uniform":
            X = rng.uniform(size=(n_points, n_features))
            y = np.zeros(n_points, dtype=int)
            return X, y
        elif pure_noise == "gaussian":
            X = rng.standard_normal(size=(n_points, n_features))
            y = np.zeros(n_points, dtype=int)
            return X, y
        else:
            raise ValueError(f"Unknown noise model: {pure_noise}")
        
    if cluster_type == "nested-shell" or cluster_type == "moons":
        n_centers = int(np.ceil(n_clusters / 2))
    else:
        n_centers = n_clusters
    
    centers = generate_random_centers(n_centers, n_features, center_max_dist, tol=1e-12, rng=rng)

    cluster_stds = overlap_ratio

    n_outliers = np.floor(outlier_ratio * points_per_cluster).astype(int)
    n_inliers = points_per_cluster - n_outliers

    if cluster_type == "random":
        cluster_types = rng.choice(["gaussian", "rectangle", "shell", "moons"], size=n_clusters, p=[0.7, 0.1, 0.1, 0.1])
        rotate_moons = True # rotate individual moons
    else:
        cluster_types = np.array([cluster_type]* n_clusters)
        rotate_moons = False # moons are rotated in pairs

    X_parts = []
    y_parts = []

    for cluster_id, center in enumerate(centers):
        if cluster_types[cluster_id] == "gaussian":
            cluster_points = _sample_multidimentional_gaussian(
                rng=rng,
                center=center,
                base_std=cluster_stds[cluster_id],
                elongation_ratio=elongation_ratio[cluster_id],
                n_points=n_inliers[cluster_id],
                noise_std=additive_noise_std,
            )
        elif cluster_types[cluster_id] == "cube": # uniform cube
            cluster_points = sample_rotated_cube_cluster(rng, center, cluster_stds[cluster_id], n_inliers[cluster_id])
        elif cluster_types[cluster_id] == "rectangle": # rectangle
            cluster_points = sample_rotated_rectangle_cluster(rng, center, cluster_stds[cluster_id], elongation_ratio[cluster_id], n_inliers[cluster_id])
        elif cluster_types[cluster_id] == "shell": # multidimensional shell-cluster with hollow core
            cluster_points = sample_shell_cluster(rng, center,cluster_stds[cluster_id]*shell_ratio*elongation_ratio[cluster_id], cluster_stds[cluster_id]*elongation_ratio[cluster_id], n_inliers[cluster_id])
        elif cluster_types[cluster_id] == "half-shell":
            cluster_points = sample_half_shell_cluster(rng, center,cluster_stds[cluster_id]*shell_ratio, cluster_stds[cluster_id], n_inliers[cluster_id])
        elif cluster_types[cluster_id] == "nested-shell": # nested shells
            cluster_points = sample_shell_cluster(rng, center,cluster_stds[cluster_id]*shell_ratio, cluster_stds[cluster_id], n_inliers[cluster_id])
        elif cluster_types[cluster_id] == "moons":
            cluster_points = sample_two_moons_cluster(rng, center,cluster_stds[cluster_id]*shell_ratio*elongation_ratio[cluster_id], cluster_stds[cluster_id]*elongation_ratio[cluster_id], n_inliers[cluster_id], rotate=rotate_moons)
        else:
            raise TypeError(f"Unknown cluster_type={cluster_types[cluster_id]}, should be one of ['gaussian', 'shell', 'half-shell', 'nested-shell']")

        X_parts.append(cluster_points)
        y_parts.append(np.full(n_inliers[cluster_id], cluster_id))

        # generate outliers within the cell uniformly
        # these points gets the same ground truth label as the inlier points
        cell_lower = center - 0.5
        cell_upper = center + 0.5
        cell_outliers = rng.uniform(
            low=cell_lower,
            high=cell_upper,
            size=(n_outliers[cluster_id], n_features)
        )
        X_parts.append(cell_outliers)
        y_parts.append(np.full(n_outliers[cluster_id], cluster_id))

    if cluster_types[cluster_id] == "nested-shell":
        clusters_remaining = max(0, n_clusters - n_centers)
        for i in range(clusters_remaining):
            cluster_id +=1
            # sample a smaller shell inside larger shell
            cluster_points = sample_shell_cluster(rng, centers[i],cluster_stds[cluster_id]*shell_ratio*0.3, cluster_stds[cluster_id]*0.3, n_inliers[cluster_id])
            X_parts.append(cluster_points)
            y_parts.append(np.full(n_inliers[cluster_id], cluster_id))
    elif cluster_types[cluster_id] == "moons":
        clusters_remaining = max(0, n_clusters - n_centers)
        for i in range(clusters_remaining):
            cluster_id += 1
            # sample a smaller shell inside larger shell
            inner_radius = cluster_stds[cluster_id] * shell_ratio
            outer_radius = cluster_stds[cluster_id]
            shifted_center = centers[i].copy()
            shifted_center[:2] = shifted_center[:2] + np.array([0, (inner_radius + outer_radius) / 2])
            cluster_points = sample_two_moons_cluster(rng, shifted_center,inner_radius, outer_radius, n_inliers[cluster_id], True)
            random_rotation = ortho_group.rvs(n_features, random_state=rng)
            rotated_new_cluster_points = centers[i] + (cluster_points - centers[i]) @ random_rotation
            rotated_orig_cluster_points = centers[i] + (X_parts[i * 2] - centers[i]) @ random_rotation # every second entry is noise
            X_parts.append(rotated_new_cluster_points)
            X_parts[i * 2] = rotated_orig_cluster_points
            y_parts.append(np.full(n_inliers[cluster_id], cluster_id))
        if n_centers > clusters_remaining and cluster_type != "random":
            # rotate the last remaining cluster
            i = clusters_remaining
            random_rotation = ortho_group.rvs(n_features, random_state=rng)
            rotated_orig_cluster_points = centers[i] + (X_parts[i * 2] - centers[i]) @ random_rotation
            X_parts[i * 2] = rotated_orig_cluster_points

    # find extremes of the grid using the centers
    grid_lower = np.min(centers, axis=0) - 0.5
    grid_upper = np.max(centers, axis=0) + 0.5
    # outliers should be also outside the grid
    margin = global_outlier_margin
    global_lower = grid_lower - margin
    global_upper = grid_upper + margin
    # generated outliers uniformly
    global_outliers = rng.uniform(
        low=global_lower,
        high=global_upper,
        size=(n_global_outliers, n_features)
    )

    X_parts.append(global_outliers)
    y_parts.append(-np.ones(n_global_outliers))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts).astype(int)

    if noise_variables > 0:
        n_total = X.shape[0]
        noise = rng.standard_normal(size=(n_total, noise_variables))
        X = np.hstack([X, noise])

    # Shuffle samples
    permutation = rng.permutation(len(X))
    X = X[permutation]
    y = y[permutation]

    return X, y