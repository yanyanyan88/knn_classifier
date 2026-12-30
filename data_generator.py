import numpy as np
import math

rng = np.random.default_rng(42) # Seeded for replicability

# Named constants
cluster_x_range = 100
cluster_y_range = 100
points_per_label = 100

labels = np.array([0, 1, 2, 3, 4, 5, 6, 7]) # arbitrary
n_labels = len(labels) # repeatedly used
X = np.empty(shape = (n_labels * points_per_label, 2)) # all 2D points for the dataset
Y = np.empty(shape = (n_labels * points_per_label, )) # label for each ith point in X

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

# --------- Quadrants ---------
# The "Partition Array" will be further divided into 4 Quadrants,
# each Quadrant is sized 2^(exp - 1) by 2^(exp - 1) (natural consequence from size of "Partition Array")

quadrant_side_dim = int(math.pow(2, exp - 1))

# np.arange(low, high) is [low, high)
quadrant_i_rows = np.arange(0, quadrant_side_dim)
quadrant_i_cols = np.arange(quadrant_side_dim, 2 * quadrant_side_dim)
quadrant_ii_rows = np.arange(0, quadrant_side_dim)
quadrant_ii_cols = np.arange(0, quadrant_side_dim)
quadrant_iii_rows = np.arange(quadrant_side_dim, 2 * quadrant_side_dim)
quadrant_iii_cols = np.arange(0, quadrant_side_dim)
quadrant_iv_rows = np.arange(quadrant_side_dim, 2 * quadrant_side_dim)
quadrant_iv_cols = np.arange(quadrant_side_dim, 2 * quadrant_side_dim)

# Map of { Quadrant: [[rows], [cols]] },
# where any combination of row-col is within that Quadrant
quadrant_map = {
    1: np.array([quadrant_i_rows, quadrant_i_cols]),
    2: np.array([quadrant_ii_rows, quadrant_ii_cols]),
    3: np.array([quadrant_iii_rows, quadrant_iii_cols]),
    4: np.array([quadrant_iv_rows, quadrant_iv_cols])
}

# Debug
# print("Quadrant map:")
# for i in quadrant_map:
#     print(i, quadrant_map[i])

# I think this could be written better, but this will be enough, for now

# --------- Generation of Clusters per Label ---------

for i, label in enumerate(labels):
    # Debug
    print("Label:", i, label)

    # Randomly choose a non-occupied partition that this `label` will be assigned to
    valid_partitions = np.nonzero(partition_array == (-1)) # returns (array([rows]), array([cols]))

    nonzero_index = rng.integers(low = 0, high = len(valid_partitions[0]))
    # I only need to choose an index from one sequence,
    # because np.nonzero() returns paired indices for each axis

    partition_row = valid_partitions[0][nonzero_index]
    partition_col = valid_partitions[1][nonzero_index]

    # Debug
    print("\tPartition:", partition_row, partition_col, partition_array[partition_row, partition_col])
    
    partition_array[partition_row, partition_col] = i # mark occupied by ith `label`

    # Figure out the Quadrant of this partition
    quadrant = 1
    for j in quadrant_map:
        if (
            partition_row in quadrant_map[j][0]
            and partition_col in quadrant_map[j][1]
        ):
            quadrant = j
            break

    # Debug
    print("\tQuadrant:", quadrant)

    # Determine the bounds of the Cluster in this partition
    d_x = abs(partition_col - base_partition_col)
    d_y = abs(partition_row - base_partition_row)

    # Sign `d_x` and `d_y` based on the Quadrant
    match quadrant:
        case 1:
            d_x = d_x
            d_y = d_y
        case 2:
            d_x = -(d_x)
            d_y = d_y
        case 3:
            d_x = -(d_x)
            d_y = -(d_y)
        case 4:
            d_x = d_x
            d_y = -(d_y)

    # Calculate Cluster bounds from signed `d_x` and `d_y`
    x_low = d_x * cluster_x_range
    y_low = d_y * cluster_y_range

    x_high = x_low + cluster_x_range
    y_high = y_low + cluster_y_range

    # Debug
    print("\tx:", x_low, x_high)
    print("\ty:", y_low, y_high)

    # Generate this `label`'s Cluster of `points_per_label`
    x_coords = rng.choice(np.linspace(x_low, x_high, 5000), points_per_label, replace = False)
    y_coords = rng.choice(np.linspace(y_low, y_high, 5000), points_per_label, replace = False)
    # Is there a way to emulate the Real Coordinate Space,
    # rather than a linear space of 5000 points?

    # Debug
    print(x_coords[0:10])
    print(y_coords[0:10])

    # Store the points in the dataset
    for j in range(points_per_label):
        X[j + (i * points_per_label)] = np.array([x_coords[j], y_coords[j]])
        Y[j + (i * points_per_label)] = label
        # Array arithmetic because X and Y contains all points_per_label contiguously
