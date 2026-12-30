import numpy as np
import matplotlib.pyplot as plt
import math

rng = np.random.default_rng(42) # Seeded for replicability

# Named constants
cluster_x_range = 100
cluster_y_range = 100

# "scale" is used in the Normal Distribution using the Central Point,
# it expands the range of the Normal Distribution
x_normal_scale = cluster_x_range / 3
y_normal_scale = cluster_y_range / 3
# About 99.7% of the generated values land within 3 * scale (on either side) of the Central Point,
# use that to calculate an appropriate scale for your intended range

# I initially intended to have most points in the Cluster to be within the partition,
# scale = (cluster_range / 2) / 3,
# but letting the Normal Distribution overlap,
# with around `cluster_range` to each side of the Central Point is interesting,
# scale = cluster_range / 3

points_per_label = 100

labels = np.array([0, 1, 2, 3, 4, 5, 6, 7]) # arbitrary
n_labels = len(labels) # repeatedly used
X = np.empty(shape = (n_labels * points_per_label, 2)) # all 2D points for the dataset
Y = np.empty(shape = (n_labels * points_per_label, ), dtype = np.int32) # label for each ith point in X
# Y is explicitly typed as "np.int32",
# labels are intended to be whole-number categories,
# and `np.empty(...)`'s default is "np.float64"

# --------- "Partition Array" ---------
# The "Partition Array" will be sized 2^(exp) by 2^(exp),
# centered at the origin,
# designed so that there will be an even and equal number of partitions across all Quadrants

# Find nearest `exp`,
# s.t. 2^(exp) * 2^(exp) >= n_labels,
# to sure that there will be >= n_labels partitions:
exp = math.ceil(math.log(n_labels, 4)) # simplified 2^(exp) * 2^(exp) to 4^(exp)

partition_array_side_dim = int(math.pow(2, exp))

partition_shape = (partition_array_side_dim, partition_array_side_dim)

partition_array = np.ones(shape = partition_shape) * (-1)
# I multiplied by (-1),
# so that `partition_array` can later be filled with indices of `labels`,
# assigned to each partition

# The partition with
# x = [0, cluster_x_range]
# y = [0, cluster_y_range]
base_partition_row = int(math.pow(2, exp - 1)) - 1
base_partition_col = int(math.pow(2, exp - 1))

# --------- Generation of Clusters per Label ---------

for i, label in enumerate(labels):
    # Debug
    # print("Label:", i, label)

    # Randomly choose a non-occupied partition that this `label` will be assigned to
    valid_partitions = np.nonzero(partition_array == (-1)) # returns (array([rows]), array([cols]))

    nonzero_index = rng.integers(low = 0, high = len(valid_partitions[0]))
    # I only need to choose an index from one sequence,
    # because np.nonzero() returns paired indices for each axis

    partition_row = valid_partitions[0][nonzero_index]
    partition_col = valid_partitions[1][nonzero_index]

    # Debug
    # print("\tPartition:", partition_row, partition_col, partition_array[partition_row, partition_col])
    
    partition_array[partition_row, partition_col] = i # mark occupied by ith `label`

    # Determine the bounds of the Cluster in this partition
    d_x = partition_col - base_partition_col # directly gives intended signed step, because both the x-axis and column indices grow the same way
    d_y = base_partition_row - partition_row # must flip to get the intended signed step, because the y-axis and row indices grow opposite ways

    # Calculate Cluster bounds from signed `d_x` and `d_y`
    x_low = d_x * cluster_x_range
    y_low = d_y * cluster_y_range

    x_high = x_low + cluster_x_range
    y_high = y_low + cluster_y_range

    # Debug
    # print("\tx:", x_low, x_high)
    # print("\ty:", y_low, y_high)

    # Generate the Central Point,
    # simple midpoint
    x_0 = x_low + ((x_high - x_low) / 2)
    y_0 = y_low + ((y_high - y_low) / 2)

    # Generate this `label`'s Cluster of `points_per_label`,
    # makes use of a Normal Distribution around the Central Point,
    # the farther from the Central Point, the lesser the chance of a value being picked,
    # the range of values around the Central Point depend on "scale"
    x_coords = rng.normal(loc = x_0, size = points_per_label, scale = x_normal_scale)
    y_coords = rng.normal(loc = y_0, size = points_per_label, scale = y_normal_scale)

    # Debug
    # print(x_coords[0:10])
    # print(y_coords[0:10])

    # Store the ith label's points in the dataset
    X[i * points_per_label : (i + 1) * points_per_label, 0] = x_coords
    X[i * points_per_label : (i + 1) * points_per_label, 1] = y_coords
    Y[i * points_per_label : (i + 1) * points_per_label] = label
    # Array arithmetic because X and Y contains all points_per_label contiguously

# --------- Scatter-plot ---------

fig, ax = plt.subplots(figsize = (7, 7))
points = ax.scatter(X[:, 0], X[:, 1], c = Y, cmap = "tab10", s = 12)
ax.legend(*points.legend_elements(), title = "Label", loc = "center left", bbox_to_anchor = (1, 0.5))
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_aspect("equal") # same scale on both axes
fig.savefig("scatter_plot.png", dpi = 150, bbox_inches = "tight")
