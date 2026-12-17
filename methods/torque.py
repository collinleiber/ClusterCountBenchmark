"""
Torque Clustering Module

This module implements the Torque Clustering algorithm as described in the paper
by Jie Yang and Chin-Teng Lin, “Autonomous clustering by fast find of mass
and distance peaks” published in IEEE Transactions on Pattern Analysis
and Machine Intelligence (2025).

Key Features:
- Defines a Node data structure to represent connections between clusters.
- Provides functions to convert cluster labels into sets of nodes.
- Implements the Torque Clustering algorithm, which clusters data points based
  on their distances and weights.
- Includes visualization capabilities for clusters in 2D space using Matplotlib.
- Allows for noise handling in the clustering process.

Classes:
- Node: Represents a connection between clusters with associated metrics.
- TorqueClustering: Main class for performing torque clustering on input data.

Functions:
- labels_to_clusters: Converts a list of cluster labels into a list of clusters.
- _plot_clusts_2d: Plots clusters in 2D and saves the figure to a file.
- plot_clusts_2d: Wrapper function to plot clusters based on predicted labels.

Usage:
1. Instantiate the TorqueClustering class.
2. Call the fit_predict method with input data to perform clustering.
3. Optionally, visualize the clusters and save results to files.

"""

import datetime
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.spatial.distance import pdist, squareform


@dataclass
class Node:
    """Represents a connection between clusters in the Torque Clustering algorithm (TSCL-table row).

    This class is used to store information about the connections between clusters,
    including their identifiers, weights, and metrics related to the connection.

    Attributes:
        clust_from_id (int): The identifier for the source cluster in the connection.
        clust_from_mass (int): The weight of the source cluster.
        clust_to_id (int): The identifier for the target cluster in the connection.
        clust_to_mass (int): The weight of the target cluster.
        conn_nodes (tuple[int, int]): A pair of specific nodes representing the connection.
        conn_flag (str): A flag indicating the reason for connection decline:
                         'W' if the weight of the source cluster ("from") is greater than the target ("to"),
                         'E' if the connection ("to", "from") already exists.
        conn_id (int): The identifier for the established connection, default is -999 for uninitialized.
        conn_mass (int): The estimated mass of the connection (= w_clust_from * w_clust_to), default is -999.
        conn_dist (float): The estimated distance between clusters (= min dist. between clusters), default is -999.0.
        conn_torq (float): The estimated torque of the connection (= conn_mass * conn_dist), default is -999.0.
    """

    clust_from_id: int
    clust_from_mass: int

    clust_to_id: int
    clust_to_mass: int

    conn_nodes: tuple[int, int]
    conn_flag: str = ""

    conn_id: int = -999
    conn_mass: int = -999
    conn_dist: float = -999.0
    conn_torq: float = -999.0


def labels_to_clusters(labels: list[int]) -> list[set[int]]:
    """Converts a list of cluster labels into a list of clusters.

    This function takes a list of integer cluster labels and groups the indices
    of the data points into sets based on their corresponding labels.

    Args:
        labels (list[int]): A list of cluster labels where each label corresponds
                            to a data point.

    Returns:
        list[set[int]]: A list of sets, where each set contains the indices of
                         data points that belong to the same cluster.
    """

    # 1. Getting the list of reference cluster labels and the number of clusters
    clust_labels = list(set(labels))
    n_clust = len(clust_labels)

    # 2. Grouping nodes into clusters for the list of clusters
    clusters = [set() for i_labels in range(n_clust)]
    for inode, label_node in enumerate(labels):
        idx_cluster = clust_labels.index(label_node)
        clusters[idx_cluster].add(inode)

    return clusters


def _plot_clusts_2d(clusts: list[set[int]], img_file: str, in_data: np.ndarray) -> None:
    """Plots clusters in 2D space and saves the figure to a file.

    This function creates a scatter plot for each cluster using the provided data points
    and saves the resulting figure to the specified image file.

    Args:
        clusts (list[set[int]]): A list of sets, where each set contains the indices of
                                 data points belonging to a cluster.
        img_file (str): The file path (including filename) where the plot image will be saved.
        in_data (np.ndarray): The input data array, where each row represents a data point
                              and columns represent the x and y coordinates.

    Returns:
        None
    """

    plt.ioff()

    fig = plt.figure()

    for nodes_clust in clusts:
        x_nodes = [in_data[i_node, 0] for i_node in nodes_clust]
        y_nodes = [in_data[i_node, 1] for i_node in nodes_clust]

        plt.scatter(x=np.asarray(x_nodes), y=np.asarray(y_nodes))

    fig.savefig(img_file)
    plt.clf()
    plt.close()


def plot_clusts_2d(clusts: list[int], img_file: str, in_data: np.ndarray) -> None:
    """Wrapper function to plot clusters based on predicted labels.

    This function converts a list of cluster labels into cluster sets and then
    plots the clusters in 2D space, saving the figure to a file.

    Args:
        clusts (list[int]): A list of cluster labels where each label corresponds
                            to a data point.
        img_file (str): The file path (including filename) where the plot image will be saved.
        in_data (np.ndarray): The input data array, where each row represents a data point
                              and columns represent the x and y coordinates.

    Returns:
        None
    """

    pred_clusters = labels_to_clusters(clusts)

    _plot_clusts_2d(
        pred_clusters,
        img_file,
        in_data,
    )


class TorqueClustering:
    """Implements the Torque Clustering algorithm for autonomous clustering.

    This class performs clustering based on the algorithm described in the paper
    by Jie Yang and Chin-Teng Lin, “Autonomous clustering by fast find of mass
    and distance peaks” published in IEEE Transactions on Pattern Analysis and
    Machine Intelligence (TPAMI), DOI: 10.1109/TPAMI.2025.3535743.

    Attributes:
        noise_in_data (bool): Whether to handle noise in the data during clustering.
        verbose (bool): Whether to enable verbose output and save intermediate files.
        verbosedir (str): Directory path for saving verbose output files.

    Methods:
        __init__(noise_in_data=False, verbose=False, verbosedir="."): Initializes the clustering instance.
        _clusterdist(dist_matr, nodes_clust_from, nodes_clust_to): Static method to calculate distance between clusters.
        _write_tscl_to_file(tscl_tabl, filename, form): Static method to write TSCL table to file.
        _torc(dist_matr, in_data=None): Performs the Torque Clustering algorithm.
        fit_predict(in_data): Fits the model and predicts cluster labels for the input data.
    """

    def __init__(
        self, noise_in_data: bool = False, verbose: bool = False, verbosedir: str = "."
    ) -> None:
        self.noise_in_data = noise_in_data
        self.verbose = verbose
        self.verbosedir = verbosedir

    @staticmethod
    def _clusterdist(
        dist_matr: np.ndarray, nodes_clust_from: list[int], nodes_clust_to: list[int]
    ) -> tuple[tuple[int, int], float]:
        """Calculates the distance between two clusters as the minimum distance between their nodes.

        This method computes the smallest Euclidean distance between any node in the 'from' cluster
        and any node in the 'to' cluster, based on the provided distance matrix. It also identifies
        the pair of nodes achieving this minimum distance.

        Args:
            dist_matr (np.ndarray): A square distance matrix where dist_matr[i, j] is the distance
                                    between nodes i and j.
            nodes_clust_from (list[int]): List of node indices belonging to the source cluster.
            nodes_clust_to (list[int]): List of node indices belonging to the target cluster.

        Returns:
            tuple[tuple[int, int], float]: A tuple containing:
                - The pair of nodes (from_node, to_node) with the minimum distance.
                - The minimum distance value.
        """

        # Minimum distance between nodes of two sets: between "from" and "to"
        min_dist: float = -999.0

        # Pair of nodes between which the minimum distance is determined
        min_nodes: tuple[int, int] = (int(-999), int(-999))

        # Searching for the minimum distance from all "from" nodes to each "to" node
        for node_to in nodes_clust_to:
            idx_min_node_from = np.argmin(dist_matr[nodes_clust_from, node_to])
            dist = dist_matr[nodes_clust_from[idx_min_node_from], node_to]

            if min_dist < 0:
                min_dist = dist
                min_nodes = (nodes_clust_from[idx_min_node_from], node_to)
            else:
                if dist < min_dist:
                    min_dist = dist
                    min_nodes = (nodes_clust_from[idx_min_node_from], node_to)

        return min_nodes, min_dist

    @staticmethod
    def _write_tscl_to_file(tscl_tabl: list[Node], filename: str, form: str) -> None:
        """Writes the TSCL table to a file in the specified format.

        This method exports the list of Node objects representing connections in the TSCL table
        to a text file. The output format can be either 'full' (including all details) or 'general'
        (simplified view).

        Args:
            tscl_tabl (list[Node]): A list of Node objects containing connection data.
            filename (str): The path and name of the file to write to.
            form (str): The format of the output file, either "full" or "general".

        Returns:
            None
        """

        with open(filename, "w", encoding="utf-8") as f:
            match form:
                case "full":
                    f.write(
                        "(Clust_from, Clust_to) (wClust_from, wClust_to) Conn_ID (Node_from, Node_to)   Mass      Dist        Torq    Flag\n"
                    )
                    for conn in tscl_tabl:
                        f.write(
                            f"({conn.clust_from_id:10d}, {conn.clust_to_id:8d}) ({conn.clust_from_mass:11d}, {conn.clust_to_mass:9d}) {conn.conn_id:7d} ({conn.conn_nodes[0]:9d}, {conn.conn_nodes[1]:7d}) {conn.conn_mass:6d} {conn.conn_dist:10.4f} {conn.conn_torq:11.4f}   {conn.conn_flag}\n"
                        )
                case "general":
                    f.write(
                        "Conn_ID (Node_from, Node_to)   Mass      Dist        Torq\n"
                    )
                    for conn in tscl_tabl:
                        f.write(
                            f"{conn.conn_id:7d} ({conn.conn_nodes[0]:9d}, {conn.conn_nodes[1]:7d}) {conn.conn_mass:6d} {conn.conn_dist:10.4f} {conn.conn_torq:11.4f}\n"
                        )

    def _torc(
        self,
        dist_matr: np.ndarray,
        in_data: np.ndarray | None = None,
    ) -> list[set[int]]:
        """Performs the Torque Clustering algorithm to identify clusters from a distance matrix.

        This method implements the core Torque Clustering algorithm, which iteratively builds
        connections between clusters based on distance and mass metrics, removes invalid connections,
        and optionally handles noise in the data. It returns the final list of clusters as sets
        of node indices.

        Args:
            dist_matr (np.ndarray): A square distance matrix where dist_matr[i, j] is the distance
                                    between nodes i and j.
            in_data (np.ndarray | None): Optional input data array for visualization purposes.
                                         If provided and verbose mode is enabled, intermediate
                                         cluster plots are saved.

        Returns:
            list[set[int]]: A list of sets, where each set contains the indices of nodes
                            belonging to the same cluster.
        """

        n_nodes = dist_matr.shape[0]

        # Initialization of the starting set of clusters (1 node = 1 cluster)
        #   and their weights (each cluster has only 1 node, so the weight of each cluster = 1)
        i_iter = 0

        clusts: dict[int, list[set[int]]] = {}
        clusts[i_iter] = [{i} for i in range(n_nodes)]

        clust_weights: dict[int, list[int]] = {}
        clust_weights[i_iter] = [1 for i in range(n_nodes)]

        # Initialization of the TSCL table for recording established connections,
        #   their metrics and for excluding invalid connections
        tscl_tabl: list[Node] = []

        # Graph initialization: at the start consists only of nodes, no connections yet
        graph_clust = nx.Graph()
        graph_clust.add_nodes_from(list(range(n_nodes)))

        # Drawing clusters
        if self.verbose and in_data is not None and in_data.shape[1] == 2:
            _plot_clusts_2d(
                clusts[i_iter],
                os.path.join(self.verbosedir, "clusts_iter_" + str(i_iter) + ".png"),
                in_data,
            )

        # Initialization of the counter for the sequential number (identifier) of the connection
        i_conn = 0

        # === Building all connections ===
        while len(clusts[i_iter]) > 2:
            i_iter = i_iter + 1

            if self.verbose:
                now = datetime.datetime.now()
                now_time = now.strftime("%d.%m.%Y %H:%M:%S")
                print(f"[{now_time}]: Start iter {i_iter}")

            # Estimating distances from all clusters to all
            clusts_conn: list[tuple[int, int]] = []
            nodes_conn: list[tuple[int, int]] = []
            clust_dist: list[float] = []

            for i_clust_from, nodes_clust_from in enumerate(clusts[i_iter - 1]):
                nodes_clust_from_list = list(nodes_clust_from)
                nodes_clust_from_list.sort()

                # Distance to the nearest cluster
                min_dist = -999
                min_clust_to = -999
                min_dist_nodes: tuple[int, int] = (int(-999), int(-999))

                for i_clust_to, nodes_clust_to in enumerate(clusts[i_iter - 1]):
                    if i_clust_from != i_clust_to:
                        # Determining the minimum distance between clusters "from" and "to"
                        nodes_clust_to_list = list(nodes_clust_to)
                        nodes_clust_to_list.sort()

                        node_from_to, dist = self._clusterdist(
                            dist_matr, nodes_clust_from_list, nodes_clust_to_list
                        )

                        # Are these the closest clusters to each other?
                        if min_dist < 0:
                            min_dist = dist
                            min_clust_to = i_clust_to
                            min_dist_nodes = node_from_to
                        else:
                            if dist < min_dist:
                                min_dist = dist
                                min_clust_to = i_clust_to
                                min_dist_nodes = node_from_to

                # Connection is established only if the mass of the "from" cluster <= mass of the "to" cluster
                if (
                    clust_weights[i_iter - 1][i_clust_from]
                    <= clust_weights[i_iter - 1][min_clust_to]
                ):
                    # If there is no connection between these nodes (clusters) yet, then create it
                    if min_dist_nodes[::-1] not in nodes_conn:
                        clusts_conn.append((i_clust_from, min_clust_to))
                        nodes_conn.append(min_dist_nodes)
                        clust_dist.append(min_dist)

                        # Adding a new connection to the TSCL table
                        tscl_tabl.append(
                            Node(
                                clust_from_id=i_clust_from,
                                clust_from_mass=clust_weights[i_iter - 1][i_clust_from],
                                clust_to_id=min_clust_to,
                                clust_to_mass=clust_weights[i_iter - 1][min_clust_to],
                                conn_id=i_conn,
                                conn_nodes=min_dist_nodes,
                                conn_mass=clust_weights[i_iter - 1][i_clust_from]
                                * clust_weights[i_iter - 1][min_clust_to],
                                conn_dist=min_dist,
                                conn_torq=clust_weights[i_iter - 1][i_clust_from]
                                * clust_weights[i_iter - 1][min_clust_to]
                                * min_dist,
                            )
                        )

                        i_conn = i_conn + 1
                    else:
                        # If the connection already exists, then make an entry in the TSCL table
                        #   without assigning a connection number and with a mark that the connection already exists ("E")
                        # Adding a new connection to the TSCL table
                        tscl_tabl.append(
                            Node(
                                clust_from_id=i_clust_from,
                                clust_from_mass=clust_weights[i_iter - 1][i_clust_from],
                                clust_to_id=min_clust_to,
                                clust_to_mass=clust_weights[i_iter - 1][min_clust_to],
                                conn_flag="E",
                                conn_nodes=min_dist_nodes,
                                conn_dist=min_dist,
                            )
                        )
                else:
                    # If the mass of the "from" cluster > mass of the "to" cluster,
                    #   then make an entry in the TSCL table without assigning a connection number
                    #   and with a mark that the connection is not established due to weight ("W")
                    tscl_tabl.append(
                        Node(
                            clust_from_id=i_clust_from,
                            clust_from_mass=clust_weights[i_iter - 1][i_clust_from],
                            clust_to_id=min_clust_to,
                            clust_to_mass=clust_weights[i_iter - 1][min_clust_to],
                            conn_flag="W",
                            conn_nodes=min_dist_nodes,
                            conn_dist=min_dist,
                        )
                    )

            # Update the graph
            graph_clust.add_edges_from(nodes_conn)

            # Get connected components from graph (will give new number and composition of clusters)
            # Update information about cluster weights:
            #   add info to dictionaries clusts[i_iter] and clust_weights[i_iter]
            clusts[i_iter] = list(nx.connected_components(graph_clust))
            clust_weights[i_iter] = [len(i_clust) for i_clust in clusts[i_iter]]

            #   Drawing clusters
            if self.verbose and in_data is not None and in_data.shape[1] == 2:
                _plot_clusts_2d(
                    clusts[i_iter],
                    os.path.join(
                        self.verbosedir, "clusts_iter_" + str(i_iter) + ".png"
                    ),
                    in_data,
                )

        # Output the resulting connections table (tscl_tabl) to file
        if self.verbose:
            self._write_tscl_to_file(
                tscl_tabl,
                os.path.join(self.verbosedir, "tscl_table_0_full.txt"),
                form="full",
            )

        # Excluding connections without a number (unestablished connections)
        tscl_tabl = [conn for conn in tscl_tabl if conn.conn_id != -999]

        if self.verbose:
            self._write_tscl_to_file(
                tscl_tabl,
                os.path.join(self.verbosedir, "tscl_table_0_orig.txt"),
                form="general",
            )

        # === Excluding invalid connections ===
        tscl_len = len(tscl_tabl)
        tscl_tabl.sort(reverse=True, key=lambda conn: conn.conn_torq)

        # Output of the connections table (tscl_tabl) after sorting
        if self.verbose:
            self._write_tscl_to_file(
                tscl_tabl,
                os.path.join(self.verbosedir, "tscl_table_1_sort.txt"),
                form="general",
            )

        # Calculation of average values of connection metrics in the TSCL table
        mean_tscl_mass = np.mean([conn.conn_mass for conn in tscl_tabl])
        mean_tscl_dist = np.mean([conn.conn_dist for conn in tscl_tabl])
        mean_tscl_torq = np.mean([conn.conn_torq for conn in tscl_tabl])

        # Determining ordinal indices in the sorted TSCL table
        #   for connections with the highest metrics of mass, distance, and torque
        large_conn = [
            idx_tscl
            for idx_tscl, conn in enumerate(tscl_tabl)
            if (
                conn.conn_mass >= mean_tscl_mass
                and conn.conn_dist >= mean_tscl_dist
                and conn.conn_torq >= mean_tscl_torq
            )
        ]
        
        if not large_conn:
            large_conn_len = 0
        else:
            # large_conn_len = len(large_conn)
            large_conn_len = large_conn[-1]

        # Calculation of gaps between neighboring connections in the TSCL table:
        #  torc[i] / torc[i+1]
        tgap = np.array(
            [
                tscl_tabl[idx].conn_torq / tscl_tabl[idx + 1].conn_torq
                for idx in range(tscl_len - 1)
            ]
        )
        #   multiplying the first large connections by w_i = idx_i / len(large_conn),
        #       where idx_i ranges from 1 to len(large_conn)
        for idx in range(large_conn_len - 1):
            tgap[idx] = tgap[idx] * (idx + 1) / large_conn_len
        #   other connections (after large_conn_len) remain unchanged

        # Determining the index of the maximum tgap value
        #   and removing connections from zero to it inclusive in the ordered TSCL table
        max_tgap_idx = np.argmax(tgap)

        # Removing from the graph all connections with indices in TSCL from 0 to max_tgap_idx inclusive
        for idx in range(max_tgap_idx + 1):
            graph_clust.remove_edge(
                tscl_tabl[idx].conn_nodes[0], tscl_tabl[idx].conn_nodes[1]
            )

        # Removing in TSCL elements with indices from 0 to max_tgap_idx inclusive
        del tscl_tabl[0 : max_tgap_idx + 1]

        # Output of the connections table (tscl_tabl) after removing invalid connections
        if self.verbose:
            self._write_tscl_to_file(
                tscl_tabl,
                os.path.join(self.verbosedir, "tscl_table_2_no_wrong_conn.txt"),
                form="general",
            )

        # Forming the list of clusters after excluding invalid connections
        clusters: list[set[int]] = list(nx.connected_components(graph_clust))

        #   Drawing clusters
        if self.verbose and in_data is not None and in_data.shape[1] == 2:
            _plot_clusts_2d(
                clusters,
                os.path.join(self.verbosedir, "clusts_iter_conn-del.png"),
                in_data,
            )

        # === Excluding connections with noise ===
        if self.noise_in_data:
            # Calculation of average values of connection metrics in the TSCL table after removing invalid connections
            mean_tscl_mass = np.mean([conn.conn_mass for conn in tscl_tabl])
            mean_tscl_dist = np.mean([conn.conn_dist for conn in tscl_tabl])

            tscl_dist_div_mass = np.array(
                [conn.conn_dist / conn.conn_mass for conn in tscl_tabl]
            )
            mean_tscl_dist_div_mass = np.mean(tscl_dist_div_mass)

            # Determining the list of indices in the TSCL table of connections that can be attributed to noise
            noise_conn = [
                idx_tscl
                for idx_tscl, conn in enumerate(tscl_tabl)
                if (
                    conn.conn_mass <= mean_tscl_mass
                    and conn.conn_dist >= mean_tscl_dist
                    and tscl_dist_div_mass[idx_tscl] >= mean_tscl_dist_div_mass
                )
            ]

            # Removing from the graph all connections with indices in TSCL from the noise_conn list
            for idx in noise_conn:
                graph_clust.remove_edge(
                    tscl_tabl[idx].conn_nodes[0], tscl_tabl[idx].conn_nodes[1]
                )

            # Removing in TSCL elements with indices from the noise_conn list
            for idx in noise_conn[::-1]:
                del tscl_tabl[idx]

            # Output of the connections table (tscl_tabl) after removing noise
            if self.verbose:
                self._write_tscl_to_file(
                    tscl_tabl,
                    os.path.join(self.verbosedir, "tscl_table_3_no_noise.txt"),
                    form="general",
                )

            # Forming the list of clusters after excluding noise
            noise_nodes: list[int] = []
            clusters_no_noise: list[set[int]] = list(
                nx.connected_components(graph_clust)
            )
            for idx in range(len(clusters_no_noise) - 1, -1, -1):
                if len(clusters_no_noise[idx]) == 1:
                    noise_nodes.append(list(clusters_no_noise.pop(idx))[0])

            clusters = clusters_no_noise

            # Drawing clusters after removing noise
            if self.verbose and in_data is not None and in_data.shape[1] == 2:
                _plot_clusts_2d(
                    clusters,
                    os.path.join(self.verbosedir, "clusts_iter_noise-del.png"),
                    in_data,
                )

        return clusters

    def fit_predict(self, in_data: np.ndarray) -> np.ndarray:
        """Fits the Torque Clustering model to the input data and predicts cluster labels.

        This method computes the distance matrix from the input data, performs the Torque Clustering
        algorithm to identify clusters, and assigns cluster labels to each data point.

        Args:
            in_data (np.ndarray): The input data array, where each row represents a data point
                                  and columns represent features.

        Returns:
            np.ndarray: An array of integer cluster labels, where each element corresponds to
                        the cluster assignment of the respective data point.
                        Value -1 indicates noise.
        """

        dist_matr = squareform(pdist(in_data, "sqeuclidean"))

        clusters = self._torc(
            dist_matr,
            in_data=in_data,
        )

        # Forming cluster labels for each point
        labels = np.full(in_data.shape[0], -1, dtype=int)
        for clust_id, cluster in enumerate(clusters):
            for node_id in cluster:
                labels[node_id] = clust_id

        return labels
    
    def fit(self, X, y=None):
        labels = self.fit_predict(X)
        self.labels_ = labels
        return self