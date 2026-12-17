# ClusterCountEstimationBenchmark
Benchmark for methods that estimate the number of clusters in a dataset

## Installing instructions
```
# clone the repository and install packages
conda create -n test_clust python=3.11
conda activate test_clust
pip install numpy scikit-learn pandas kneed hdbscan matplotlib pyclustering kneeliverse torch torchvision tqdm easycython clustpy

# install DPA
pip install git+https://github.com/dsmfreire/DPA

# DONE
```
 ## Execution example

### Use the experiments script
The easiest way to run the separate experiments of the benchmark is to use the experiments.py file. Examples:
```
python experiments.py -e base -o benchmark_base.csv
python experiments.py -e clusters -o benchmark_clusters.csv
python experiments.py -e features -o benchmark_feature.csv
python experiments.py -e samples -o benchmark_samples.csv
python experiments.py -e regularity -o benchmark_regularity.csv
python experiments.py -e variance -o benchmark_variance.csv
python experiments.py -e elongation -o benchmark_elongation.csv
python experiments.py -e outliers -o benchmark_outliers.csv
python experiments.py -e noise -o benchmark_noise.csv
python experiments.py -e unbalance -o benchmark_unbalance.csv
python experiments.py -e density -o benchmark_density.csv
python experiments.py -e one -o benchmark_one.csv
python experiments.py -e non-gaussian -o benchmark_non_gaussian.csv
python experiments.py -e realworld -o benchmark_realworld.csv
python experiments.py -e runtime-samples -o benchmark_runtime_samples.csv
python experiments.py -e runtime-features -o benchmark_runtime_features.csv
python experiments.py -e runtime-clusters -o benchmark_runtime_clusters.csv
python experiments.py -e hardness -o benchmark_hardness.csv
```
The results will be saved in a csv file. The output path of this file is defined by the -o parameter.
The setting of the experiments can be adjusted by the following parameters:
- '-e' chooses the type of experiment
- '-o' defines where the output file should be saved
- '-d' the dataset indices to evaluate. E.g., '-d 7 8 9' only evaluates the datasets with the number 7, 8, and 9 for each factor level (see '--n-datasets')
- '-n' defines a subset of levels to use. Specifies the names of the data for the real-world (e.g., optdigits, symbols, ...), non-gaussian (e.g., shell, moons, ...), and single cluster (gaussian, uniform) experiments. The default is to use all available names
- '-v' defines the values to use for an experiment. E.g., '-e clusters -v 10 20 30' runs the experiment with a varying number of clusters, where the number of clusters is 10, 20, and 30
- '-m' run a single method that is defined by its itendifier which can be found in the experiments.py file. E.g., '-m 30' runs ony GMeans
- '--n_datasets' defines the number of datasets that should be created for the same factor level
- '--n_repeats' defines the number of repetitions per dataset
- '--posthoc' only runs the post-hoc methods
- '--acm' only runs the automatic clustering methods

### Set up everything manually
Alternatively, the benchmark can be run by manually setting up a list of post-hoc methods (see the posthoc list in experiments.py) and a list of automatic clustering methods (see the acms list in experiments.py):
```
from sklearn.cluster import HDBSCAN, OPTICS
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import davies_bouldin_score, silhouette_score
from benchmark import (
    ACM,
    PostHoc,
    benchmark_elongation,
    benchmark_n_clusters,
    benchmark_n_features
)

kmax = 150
n_neighbors = 5
n_rep = 10
n_data = 10
n_kmeans_rep = 10

posthocs = [
        CVIMeasure("ControlARI", ari, True, use_gt=True),
        CVIMeasure("SIL", silhouette_score, True, True),
        CVIMeasure("DB", davies_bouldin_score, False, True)
]
acms = [
        ACM("OPTICS", OPTICS, True, {"min_samples": n_neighbors}),
        ACM("HDBSCAN", HDBSCAN, True, {"min_cluster_size": n_neighbors})
]

out_path = "benchmark_increase_d.csv"
df = benchmark_n_features(acms, posthocs, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

out_path = "benchmark_increase_k.csv"
df = benchmark_n_clusters(acms, posthocs, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)

out_path = "benchmark_elongation.csv"
df = benchmark_elongation(acms, posthocs, kmax=kmax, df_path=out_path, quiet=False, n_repetitions=n_rep, n_same_data_setting=n_data, kmeans_repetitions=n_kmeans_rep, random_state=42)
```