from data_preprocessor import X_train, X_test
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
