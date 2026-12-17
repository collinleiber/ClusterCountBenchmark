import numpy as np
from clustpy.data import (
    load_bbcsport,
    load_breast_cancer,
    load_coil100,
    load_gene_expression_cancer_rna_seq,
    load_multiple_features,
    load_nrletters,
    load_optdigits,
    load_pendigits,
    load_reuters21578,
    load_seeds,
    load_soybean_large,
    load_symbols,
)
from clustpy.data._utils import _load_image_data
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder

from data.synthetic import make_grid_clusters


def _standardize_feature_wise(X):
    stds = np.std(X, axis=0)
    X = (X[:, stds != 0] - np.mean(X[:, stds != 0], axis=0)) / stds[stds != 0]
    return X


def load_real_data(dataset):
    dataset = dataset.lower()
    if dataset == "optdigits":
        X, L = load_optdigits(return_X_y=True)
        X = (X - np.mean(X)) / np.std(X)
    elif dataset == "bbcsport":
        X, L = load_bbcsport(use_tfidf=True, use_stemming=False, use_stop_words=True, max_features=1000, return_X_y=True)
    elif dataset == "pendigits":
        X, L = load_pendigits(return_X_y=True)
        X = _standardize_feature_wise(X)
    elif dataset == "soybean":
        X, L = load_soybean_large(return_X_y=True)
        X = (X - np.mean(X)) / np.std(X)
    elif dataset == "symbols":
        X, L = load_symbols(return_X_y=True)
        X = _standardize_feature_wise(X)
    elif dataset == "multiple_features":
        X, L = load_multiple_features(return_X_y=True)
        X = _standardize_feature_wise(X)
    elif dataset == "seeds":
        X, L = load_seeds(return_X_y=True)
        X = _standardize_feature_wise(X)
    elif dataset == "breast_cancer":
        X, L = load_breast_cancer(return_X_y=True)
        X = _standardize_feature_wise(X)
    elif dataset == "nrletters":
        X, L = load_nrletters(return_X_y=True)
        L = L[:,0] * 100 + L[:, 1] * 10 + L[:, 2]
        LE = LabelEncoder()
        L = LE.fit_transform(L)
        X = (X - np.mean(X)) / np.std(X)
    elif dataset == "coil100":
        ds = load_coil100(False)
        L = ds.target
        X = np.zeros((ds.data.shape[0], 32 * 32 * 3))
        for i, img in enumerate(ds.images):
            #plot_image(img, is_color_channel_last=False)
            img_reshape = np.transpose(img, [1, 2, 0])
            # x_trans = _load_image_data(img_reshape, (32, 32), color_image=True)
            pil_image = Image.fromarray(img_reshape)
            pil_image = pil_image.convert("RGB")
            pil_image = pil_image.resize((32, 32))
            x_trans = np.array(pil_image).copy()
            x_flat = x_trans.flatten()
            X[i] = x_flat
            #plot_image(x_trans, is_color_channel_last=True)
        X = (X - np.mean(X)) / np.std(X)
    elif dataset == "geneexp":
        X, L = load_gene_expression_cancer_rna_seq(return_X_y=True)
        X = (X - np.mean(X)) / np.std(X)
    elif dataset == "reuters":
        X, L = load_reuters21578(use_tfidf=True, use_stemming=False, use_stop_words=True, max_features=1000, return_X_y=True)
    elif dataset == "synth":
        X, L = make_grid_clusters(n_clusters=5, points_per_cluster=100, n_features=10,
                                        outlier_ratio=0, noise_variables=0,
                                        overlap_ratio=0.1, elongation=3,
                                        n_global_outliers=0, global_outlier_margin=1,
                                        random_state=42)
    else:
        raise ValueError(f"Dataset {dataset} is not valid! Has to be optdigits, bbcsport, pendigits, soybean, symbols, mutiple_features, seeds, breast_cancer, nrletters, coil100, geneexp, reuters, or synth.")
    return X, L
    

def get_data_info(X, L, n_neighbors = 5):
    cluster_labels, cluster_sizes = np.unique(L, return_counts=True)
    if cluster_labels.min() < 0:
        n_outliers = (cluster_labels == -1).sum()
        cluster_sizes = cluster_sizes[cluster_labels >= 0]
        cluster_labels = cluster_labels[cluster_labels >= 0]
    else:
        n_outliers = 0
    n_clusters = len(cluster_labels)
    assert np.array_equal(np.arange(n_clusters), cluster_labels), "There are gaps in the cluster labels!"
    # Calculate density variation (using standard deviations) and elongations (using PCA singular values)
    standard_deviations = []
    elongations = []
    for l in cluster_labels:
        X_in_cluster = X[L == l]
        # get density variation
        std_clust = np.sqrt(((X_in_cluster - X_in_cluster.mean(0)) ** 2).mean())
        standard_deviations.append(std_clust)
        # Get elongation
        pca = PCA()
        pca.fit(X_in_cluster)
        singular_values = pca.singular_values_
        singular_values = singular_values[singular_values >= 1e-6]
        elongations.append(singular_values.max() / np.median(singular_values))
    # Calculate overlap (using nearest neighbors)
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(X)
    _, nrbs_indices = nbrs.kneighbors()
    n_neighbors_not_in_cluster = (L.reshape((-1, 1)) != L[nrbs_indices]).mean()
    # Prints
    print("N:", X.shape[0])
    print("outliers:", n_outliers)
    print("k:", n_clusters)
    print("d:", X.shape[1])
    print("Overlap:", n_neighbors_not_in_cluster)
    print("Density var:", np.max(standard_deviations) / np.min(standard_deviations))
    print("Imbalance:", cluster_sizes.max() / cluster_sizes.min())
    print("Elongation (mean / max / min):", np.mean(elongations),"/", np.max(elongations), "/", np.min(elongations))
    

if __name__ == "__main__":
    dataset = "coil100"
    X, L = load_real_data(dataset)

    print(dataset)
    get_data_info(X, L)
