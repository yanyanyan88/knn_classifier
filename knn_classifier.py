from data_preprocessor import X_train, X_test, Y_train, Y_test
import numpy as np
import math

# Calculate the respective distances from X_test[0] to each point in X_train

squared_differences = np.square(X_train - X_test[0])
# Works because X_test[0].shape = (2,) is broadcastable to X_train.shape = (640, 2),
# returns a (640, 2) array of squared differences x,y-wise

squares_sum = np.sum(a = squared_differences, axis = 1)
# `axis = 1` to get the sum of the columns in the context of per row,
# returns a (640,) array of sums of squared differences

distances = np.sqrt(squares_sum) 
# Returns a (640,) array of each point in X_train's distance to X_test[0]

# Debug
print("squared_differences.shape:", squared_differences.shape)
print("squares_sum.shape:", squares_sum.shape)
print("distances.shape:", distances.shape)
print("Manual Calculation:", math.sqrt(math.pow(X_train[0, 0] - X_test[0, 0], 2) + math.pow(X_train[0, 1] - X_test[0, 1], 2)))
print("distances[0]:", distances[0])

# Predict the label of X_test[0] using the `k` nearest neighbours

k = 10

sorted_distances_indices = np.argsort(distances)
# Returns the indices of the sorted (ascending, by default) distances

labels_of_k_nearest_neighbours = Y_train[sorted_distances_indices[0 : k]]
# sorted_distances_indices[0 : k] hold the indices of the k closest points,
# Y_train[sorted_distances_indices[0 : k]] holds their labels

possible_labels, possible_labels_counts = np.unique(labels_of_k_nearest_neighbours, return_counts = True)
# np.unique(..., return_counts = True) returns both the unique labels, and their counts in the same order

labels_with_highest_count = possible_labels[possible_labels_counts == np.max(possible_labels_counts)]
# We can use the mask from possible_labels_counts because they correspond with possible_labels

label = -1 # -1, by assumption, is not in the range of labels so it's a usable error flag
for y in labels_of_k_nearest_neighbours:
    if (y in labels_with_highest_count):
        label = y
        break
# In the case of a tie (default is a "tie" of 1),
# check among the labels involved (labels_with_highest_count),
# which appears first in the k nearest neighbours

# Debug
print("possible_labels:", possible_labels)
print("possible_labels_counts:", possible_labels_counts)
print("Predicted:", label)
print("Actual label:", Y_test[0])
print("Label of closest:", Y_train[sorted_distances_indices[0]])
