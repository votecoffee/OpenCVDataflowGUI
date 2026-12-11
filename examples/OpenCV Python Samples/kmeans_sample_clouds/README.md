# Compare K-means fits on five point clouds

Open [kmeans_sample_clouds.json](kmeans_sample_clouds.json) and click **Run**.
Select **Compare three, five and seven** to see the three plots on the same
axes. Color marks the fitted cluster. Crosses mark the centers.

| Clusters | What the plot shows |
| --- | --- |
| 3 | The two clouds on the left merge. The two clouds on the right merge. |
| 5 | One center per source cloud. The cluster counts in left-to-right order are 96, 80, 104, 88, and 72. |
| 7 | Extra centers split two of the source clouds into smaller clusters. |

Each branch exposes **Centers**, **Counts**, **Labels**, and **Compactness**.
Compactness is the sum of the squared distances from samples to their
assigned centers. Allowing more centers can reduce it even when that splits
a known group. Change **Clusters** on any branch with the same input to try
a different count.

A single **Vector data** block holds all 440 two-feature samples. The
[fixture record](assets/mixture_truth.json) gives the generating Gaussian means,
covariances, counts and component IDs in input order. All three branches use
10 attempts with K-means++ initialization, up to 30 iterations and a 0.1
center-movement tolerance. The samples and saved graph are MIT.

Adapted from [OpenCV's K-means sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/kmeans.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
