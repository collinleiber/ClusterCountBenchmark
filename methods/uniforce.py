from clustpy.utils import dip_test, dip_pval

from typing import Any, Optional
import numpy as np
from enum import Enum, auto
from dataclasses import dataclass
from numpy import ndarray
import concurrent.futures
from functools import partial

from sklearn.cluster import KMeans

import networkx as nx
from networkx.utils import UnionFind
from scipy.sparse import lil_matrix
from sklearn.metrics import euclidean_distances


class Statistical_Test(Enum):
    DipTest = auto()


class Distribution(Enum):
    Default = auto()


class Algorithm_Spanning_Tree(Enum):
    Kruskal = auto()


class Algorithm_Over_Clustering(Enum):
    KmeansPp = auto()
    GlobalKMeansPp = auto()
    GlobalKMeansPpParallel = auto()


@dataclass
class SpanningTreeOptions:
    min_samples_per_sub_cluster: int = 25
    majority_n_tests: int = 11
    alpha: float = 1e-3
    statistical_test: Statistical_Test = Statistical_Test.DipTest
    distribution: Distribution = Distribution.Default
    specific_number_of_clusters: int = None


@dataclass
class UniforceOptions:
    algorithm_over_clustering: Algorithm_Over_Clustering = Algorithm_Over_Clustering.GlobalKMeansPp
    algorithm_spanning_tree: Algorithm_Spanning_Tree = Algorithm_Spanning_Tree.Kruskal
    number_of_clusters: int = 50
    spanning_tree_options: SpanningTreeOptions = SpanningTreeOptions


@dataclass
class MinimumSpanningTreeResult:
    labels: ndarray
    sub_labels: ndarray
    sub_cluster_centers: ndarray
    is_active: ndarray
    adjacency: ndarray
    clusters: list


@dataclass
class OverClusteringResult:
    labels: ndarray
    cluster_centers: ndarray


@dataclass
class UniforceResult:
    labels: ndarray
    sub_labels: ndarray
    sub_cluster_centers: ndarray
    adjacency: ndarray
    is_active: ndarray
    clusters: list
    n_clusters: int
    n_sub_clusters: int


@dataclass
class Cluster:
    cluster_centers: ndarray = None
    cluster_distance_space: ndarray = None
    labels: ndarray = None
    inertia: float = float('inf')


class GlobalKmeansPp:
    def __init__(self, number_of_clusters=2, n_init=100, max_iter=300, tol=1e-4, verbose=1):
        self.n_clusters = number_of_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose

    def fit(self, X) -> OverClusteringResult:
        current_cluster = self.__initial_fit(X)
        for k in range(2, self.n_clusters + 1):
            self.__print_progress(k)
            previous_cluster = current_cluster
            centroid_candidates = self.__fit_kmeans_pp(X, previous_cluster.cluster_distance_space)
            current_cluster = Cluster()
            for i, xi in enumerate(centroid_candidates):
                kmeans_result = self.__fit_kmeans(X, k, xi, previous_cluster, current_cluster.inertia)
                if kmeans_result is not None:
                    current_cluster = kmeans_result
        return OverClusteringResult(labels=current_cluster.labels,
                                    cluster_centers=current_cluster.cluster_centers)

    def fit_parallel(self, X) -> OverClusteringResult:
        current_cluster = self.__initial_fit(X)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            for k in range(2, self.n_clusters + 1):
                self.__print_progress(k)
                previous_cluster = current_cluster
                centroid_candidates = self.__fit_kmeans_pp(X, previous_cluster.cluster_distance_space)
                fit_partial = partial(self.__fit_kmeans_parallel, X, k, previous_cluster)
                results = list(executor.map(fit_partial, centroid_candidates))
                current_cluster = min(results, key=lambda result: result.inertia)
        return OverClusteringResult(labels=current_cluster.labels,
                                    cluster_centers=current_cluster.cluster_centers)

    def __fit_kmeans_pp(self, X, cluster_distance_space) -> ndarray:
        cluster_distance_space = np.power(cluster_distance_space, 2).flatten()
        sum_distance = np.sum(cluster_distance_space)
        selection_prob = cluster_distance_space / sum_distance
        selected_indexes = np.random.choice(X.shape[0], size=self.n_init, p=selection_prob, replace=False)
        kmeans_pp_selected_centroids = X[selected_indexes]
        return kmeans_pp_selected_centroids

    def __initial_fit(self, X) -> Cluster:
        kmeans = KMeans(n_clusters=1, init='random', n_init=1, tol=self.tol).fit(X)
        return Cluster(cluster_centers=kmeans.cluster_centers_,
                       cluster_distance_space=kmeans.transform(X).min(axis=1),
                       inertia=kmeans.inertia_,
                       labels=kmeans.labels_)

    def __fit_kmeans(self, X: ndarray, k: int, xi, cluster: Cluster, inertia: float) -> Optional[Cluster]:
        current_centroids = np.vstack((cluster.cluster_centers, xi))
        kmeans = KMeans(n_clusters=k, init=current_centroids, n_init=1, tol=self.tol)
        kmeans = kmeans.fit(X)
        if kmeans.inertia_ < inertia:
            return Cluster(
                cluster_centers=kmeans.cluster_centers_,
                cluster_distance_space=kmeans.transform(X).min(axis=1),
                labels=kmeans.labels_,
                inertia=kmeans.inertia_)
        else:
            return None

    def __fit_kmeans_parallel(self, X: ndarray, k: int, cluster: Cluster, xi) -> Cluster:
        current_centroids = np.vstack((cluster.cluster_centers, xi))
        kmeans = KMeans(n_clusters=k, init=current_centroids, n_init=1, tol=self.tol)
        kmeans = kmeans.fit(X)
        return Cluster(
            cluster_centers=kmeans.cluster_centers_,
            cluster_distance_space=kmeans.transform(X).min(axis=1),
            labels=kmeans.labels_,
            inertia=kmeans.inertia_)

    def __print_progress(self, k: int):
        if k != self.n_clusters:
            print(f"Solving {k}-means.", end='\r')
        else:
            print(f"Solving last {k}-means.", end='\n')


def over_clustering(
        data: ndarray,
        algorithm: Algorithm_Over_Clustering,
        number_of_clusters: int
) -> OverClusteringResult:
    match algorithm:
        case Algorithm_Over_Clustering.GlobalKMeansPp:
            return _execute_global_kmeans_pp(data, number_of_clusters)
        case Algorithm_Over_Clustering.GlobalKMeansPpParallel:
            return _execute_global_kmeans_pp_parallel(data, number_of_clusters)
        case Algorithm_Over_Clustering.KmeansPp:
            return _execute_sklearn_kmeans(data, number_of_clusters)


def _execute_global_kmeans_pp(data: ndarray, number_of_clusters: int) -> OverClusteringResult:
    return GlobalKmeansPp(number_of_clusters=number_of_clusters, n_init=10).fit(data)


def _execute_global_kmeans_pp_parallel(data: ndarray, number_of_clusters: int) -> OverClusteringResult:
    return GlobalKmeansPp(number_of_clusters=number_of_clusters, n_init=10).fit_parallel(data)


def _execute_sklearn_kmeans(data: ndarray, number_of_clusters: int) -> OverClusteringResult:
    selected_model = KMeans(n_clusters=number_of_clusters, n_init=10).fit(data)
    return OverClusteringResult(labels=selected_model.labels_, cluster_centers=selected_model.cluster_centers_)


class Kruskal:
    __sub_predictions: ndarray
    __sub_cluster_centers: ndarray
    __sub_cluster_sizes: ndarray
    __adjacency_matrix: lil_matrix
    __index_map: dict[tuple, int]
    __sub_cluster_sizes: ndarray
    __is_active: ndarray[Any, np.dtype[np.bool_]]
    __active_sub_clusters: ndarray
    __union_find: UnionFind
    __edges: list[tuple[tuple, tuple]]

    def __init__(
            self,
            number_of_clusters: int = 2,
            n_init: int = 100,
            max_iter: int = 300,
            tol: float = 1e-4,
            verbose: int = 1
    ):
        self.n_clusters = number_of_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.adjacency_matrix = None

    def fit(
            self,
            data: ndarray,
            sub_predictions: ndarray,
            sub_cluster_centers: ndarray,
            number_of_sub_clusters: int,
            options: SpanningTreeOptions
    ) -> MinimumSpanningTreeResult:
        self._initialize(number_of_sub_clusters, sub_cluster_centers, sub_predictions,
                         options.min_samples_per_sub_cluster)
        self._initialize_edges(sub_cluster_centers)
        self._reassign_inactive_sub_cluster_samples(data, options.min_samples_per_sub_cluster, sub_cluster_centers)
        self._recalculate_sub_cluster_centers(number_of_sub_clusters, data)

        self._connect_edges(data, options)

        clusters = [cluster for cluster in self.__union_find.to_sets()]
        predictions = np.array(
            [self._connected_components_index(clusters, self.__sub_predictions[i]) for i in range(data.shape[0])])

        return MinimumSpanningTreeResult(predictions, self.__sub_predictions, self.__sub_cluster_centers,
                                         self.__is_active,
                                         self.__adjacency_matrix.toarray(),
                                         clusters)

    def _initialize(
            self,
            number_of_sub_clusters: int,
            sub_cluster_centers: ndarray,
            sub_predictions: ndarray,
            min_samples_per_sub_cluster: int
    ) -> None:
        self.__adjacency_matrix = lil_matrix(np.zeros([number_of_sub_clusters, number_of_sub_clusters], dtype=float))
        self.__index_map = {tuple(sub_cluster_centers[i].tolist()): i for i in range(number_of_sub_clusters)}
        self.__sub_cluster_sizes = np.unique(sub_predictions, return_counts=True)[1]
        self.__is_active = (self.__sub_cluster_sizes >= min_samples_per_sub_cluster)
        self.__active_sub_clusters = np.nonzero(self.__is_active)[0]
        self.__union_find = nx.utils.UnionFind(self.__active_sub_clusters)
        self.__sub_cluster_centers = sub_cluster_centers
        self.__sub_predictions = sub_predictions

    def _initialize_edges(
            self,
            sub_cluster_centers: ndarray
    ) -> None:
        print("Initializing edges...")
        self.__edges = [
            (tuple(sub_cluster_centers[i].tolist()), tuple(sub_cluster_centers[j].tolist()))
            for i in self.__active_sub_clusters
            for j in self.__active_sub_clusters if i < j
        ]
        # Sorting edges by their length in
        print("Sorting edges...")
        self.__edges = sorted(self.__edges,
                              key=lambda edge: (edge[0][0] - edge[1][0]) ** 2 + (edge[0][1] - edge[1][1]) ** 2)

    def _reassign_inactive_sub_cluster_samples(
            self,
            data: ndarray,
            min_samples_per_sub_cluster: int,
            sub_cluster_centers: ndarray
    ) -> None:
        print("Reassigning inactive sub clusters...")
        is_inactive = (self.__sub_cluster_sizes < min_samples_per_sub_cluster)
        inactive_sub_clusters = np.nonzero(is_inactive)[0]
        remaining_samples_indices = np.nonzero(np.isin(self.__sub_predictions, inactive_sub_clusters))[0]
        if remaining_samples_indices.shape[0] > 0:
            self.__sub_predictions[remaining_samples_indices] = self.__active_sub_clusters[
                np.argmin(
                    euclidean_distances(data[remaining_samples_indices],
                                        sub_cluster_centers[self.__active_sub_clusters]),
                    axis=1)]

    def _recalculate_sub_cluster_centers(
            self,
            number_of_sub_clusters: int,
            data: ndarray
    ) -> None:
        print("Recalculating sub cluster centers...")
        for j in range(number_of_sub_clusters):
            if self.__is_active[j]:
                self.__sub_cluster_centers[j, :] = np.average(data[np.where(self.__sub_predictions == j)[0]], axis=0)

    def _reached_target_number_of_clusters(
            self,
            specific_number_of_clusters: int
    ) -> bool:
        return (specific_number_of_clusters is not None
                and len([cluster for cluster in self.__union_find.to_sets()]) <= specific_number_of_clusters)

    def _distribution_calculation(
            self,
            distribution: Distribution,
            data: ndarray,
            i: int,
            j: int,
            alpha: float,
            statistical_method: Statistical_Test
    ) -> None:
        match distribution:
            case Distribution.Default:
                if self._axis_split(data, self.__sub_cluster_centers[i], self.__sub_cluster_centers[j], alpha,
                                    statistical_method):
                    self.__adjacency_matrix[i, j] -= 1
                else:
                    self.__adjacency_matrix[i, j] += 1

    def _connect_edges(
            self,
            data: ndarray,
            options: SpanningTreeOptions
    ) -> None:
        print("Connecting edges...")
        for edge in self.__edges:
            i: int = self.__index_map[edge[0]]
            j: int = self.__index_map[edge[1]]
            if not self._in_same_tree(i, j):
                # Samples of sub clusters i and j
                samples_sub_cluster_i: ndarray = np.where(self.__sub_predictions == i)[0]
                samples_sub_cluster_j: ndarray = np.where(self.__sub_predictions == j)[0]
                # samples_indexes: ndarray = np.concatenate((samples_sub_cluster_i, samples_sub_cluster_j))
                # X, y = data[samples_indexes], sub_predictions[samples_indexes]
                final_i, final_j = self._sorting_sub_clusters_by_sample_size(
                    samples_sub_cluster_i,
                    samples_sub_cluster_j,
                    i,
                    j,
                    data,
                    options.majority_n_tests,
                    options.distribution,
                    options.statistical_test,
                    options.alpha
                )

                self.__adjacency_matrix[final_j, final_i] = self.__adjacency_matrix[final_i, final_j]
                if self.__adjacency_matrix[final_i, final_j] > 0:
                    self.__union_find.union(final_i, final_j)
                #self.__adjacency_matrix[j, i] = self.__adjacency_matrix[i, j]
                #if self.__adjacency_matrix[i, j] > 0:
                #    self.__union_find.union(i, j)

            # Early termination
            if self._reached_target_number_of_clusters(options.specific_number_of_clusters):
                break

    def _sorting_sub_clusters_by_sample_size(
            self,
            samples_sub_cluster_i: ndarray,
            samples_sub_cluster_j: ndarray,
            i: int,
            j: int,
            data: ndarray,
            majority_n_tests: int, distribution: Distribution,
            statistical_method: Statistical_Test,
            alpha: float
    ) -> tuple[int, int]: 
        n_i = samples_sub_cluster_i.shape[0]
        n_j = samples_sub_cluster_j.shape[0]
        if n_j < n_i:
            temp = samples_sub_cluster_i
            samples_sub_cluster_i = samples_sub_cluster_j
            samples_sub_cluster_j = temp

            temp = n_i
            n_i = n_j
            n_j = temp

            temp = i
            i = j
            j = temp
        for ii in range(majority_n_tests):
            sub_indexes = np.random.choice(n_j, size=n_i, replace=False)
            samples_indexes = np.concatenate((samples_sub_cluster_i, samples_sub_cluster_j[sub_indexes]))
            x, _ = data[samples_indexes], self.__sub_predictions[samples_indexes]
            self._distribution_calculation(distribution, x, i, j, alpha, statistical_method)
        return i, j 

    def _in_same_tree(
            self,
            i: int,
            j: int
    ) -> bool:
        for this_set in self.__union_find.to_sets():
            if i in this_set and j in this_set:
                return True
        return False

    # Uni modality Testing
    def _axis_split(
            self,
            X: ndarray,
            c_i: ndarray,
            c_j: ndarray,
            alpha: float,
            method: Statistical_Test):
        # hyperplane equation wx + b = 0
        w = c_j - c_i
        b = - np.dot(c_i, c_i)
        un_normalized_algebraic_distances_to_hyperplane = np.dot(X, w) + b
        p_val = self._statistical_test(method, un_normalized_algebraic_distances_to_hyperplane)
        condition = p_val < alpha
        return condition

    @staticmethod
    def _statistical_test(
            method: Statistical_Test,
            un_normalized_algebraic_distances_to_hyperplane: ndarray
    ) -> float:
        match method:
            case Statistical_Test.DipTest:
                dip = dip_test(un_normalized_algebraic_distances_to_hyperplane, False, True)
                p_val = dip_pval(dip, len(un_normalized_algebraic_distances_to_hyperplane))
                #_, p_val = diptest(un_normalized_algebraic_distances_to_hyperplane, boot_pval=False, n_boot=10 ** 4)
                return p_val

    @staticmethod
    def _connected_components_index(
            cc_list: list,
            node: ndarray
    ) -> Optional[int]:
        for i, cc in enumerate(cc_list):
            if node in cc:
                return i
        return None



def spanning_tree(data: ndarray, algorithm: Algorithm_Spanning_Tree, labels: ndarray, cluster_centers: ndarray,
                  number_of_sub_clusters: int, options: SpanningTreeOptions) -> MinimumSpanningTreeResult:
    match algorithm:
        case Algorithm_Spanning_Tree.Kruskal:
            return Kruskal().fit(data=data, sub_predictions=labels, sub_cluster_centers=cluster_centers,
                                 number_of_sub_clusters=number_of_sub_clusters, options=options)


class Uniforce:

    def __init__(self, options=UniforceOptions):
        self._options = options

    def fit(self, X: ndarray) -> Optional[UniforceResult]:
        print(f"Starting Over Clustering ({self._options.algorithm_over_clustering.name})...")
        over_clustering_result: OverClusteringResult = over_clustering(
            data=X,
            algorithm=self._options.algorithm_over_clustering,
            number_of_clusters=self._options.number_of_clusters)
        print("Finished Over Clustering.")

        print(f"Starting Minimum Spanning Tree ({self._options.algorithm_spanning_tree.name})...")
        spanning_tree_result: MinimumSpanningTreeResult = spanning_tree(
            data=X,
            algorithm=self._options.algorithm_spanning_tree,
            labels=over_clustering_result.labels,
            cluster_centers=over_clustering_result.cluster_centers,
            number_of_sub_clusters=self._options.number_of_clusters,
            options=self._options.spanning_tree_options
        )
        print("Finished Minimum Spanning Tree.")

        return UniforceResult(
            labels=spanning_tree_result.labels,
            sub_labels=spanning_tree_result.sub_labels,
            sub_cluster_centers=spanning_tree_result.sub_cluster_centers,
            adjacency=spanning_tree_result.adjacency,
            is_active=spanning_tree_result.is_active,
            clusters=spanning_tree_result.clusters,
            n_clusters=len(spanning_tree_result.clusters),
            n_sub_clusters=spanning_tree_result.sub_cluster_centers.shape[0]
        )


"""
Wrapper
"""


class My_UniForCE:
    
    def __init__(self, init_n_clusters = 50, significance= 1e-3, min_samples_per_sub_cluster: int = 25, majority_n_tests: int = 11):
        uniforce_options = UniforceOptions
        uniforce_options.number_of_clusters = init_n_clusters
        uniforce_options.spanning_tree_options.alpha = significance
        uniforce_options.spanning_tree_options.min_samples_per_sub_cluster = min_samples_per_sub_cluster
        uniforce_options.spanning_tree_options.majority_n_tests = majority_n_tests
        self.options_ = uniforce_options
        
    def fit(self, X, y = None):
        if X.shape[0] < self.options_.number_of_clusters * self.options_.spanning_tree_options.min_samples_per_sub_cluster:
            print("[WARNING] initial number of cluster for UniForCE is too large and will be reduced. The number of samples ({X.shape[0]}) has te be at least as large as the number of initial clusters ({self.options_.number_of_clusters}) times the minimum cluster size ({self.options_.spanning_tree_options.min_samples_per_sub_cluster}).")
            self.options_.number_of_clusters = X.shape[0] // self.options_.spanning_tree_options.min_samples_per_sub_cluster
        uniforce = Uniforce(self.options_)
        uniforce_result = uniforce.fit(X)
        self.labels_ = uniforce_result.labels
        self.n_clusters_ = uniforce_result.n_clusters
        return self
