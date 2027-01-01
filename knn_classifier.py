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

possible_labels, possible_labels_counts = np.unique(Y_train[sorted_distances_indices[0 : k]], return_counts = True)
# sorted_distances_indices[0 : k] hold the indices of the k closest points
# Y_train[sorted_distances_indices[0 : k]] holds their labels
# np.unique(..., return_counts = True) returns both the unique labels, and their counts in the same order

label = possible_labels[np.argmax(possible_labels_counts)]
# np.argmax(...) returns the index of the highest count (corresponds with possible_labels),
# the label is the one with the highest count

# Debug
print("Predicted:", label)
print("Actual label:", Y_test[0])
print("Label of closest:", Y_train[sorted_distances_indices[0]])
