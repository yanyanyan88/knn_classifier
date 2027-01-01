from data_generator import X, Y
import numpy as np

rng = np.random.default_rng(42)

n_points = Y.size # easier to do as each point has a one-to-one label

# Shuffle the data,
# by indices because X, Y share context via paired indices
shuffled_indices = rng.permutation(n_points)
X_shuffled = X[shuffled_indices, : ]
Y_shuffled = Y[shuffled_indices]

# Debug
# print("shuffled_indices[0]:", shuffled_indices[0])
# print("X_shuffled[0]:", X_shuffled[0])
# print("Y_shuffled[0]:", Y_shuffled[0])
# print("X[shuffled_indices[0]]:", X[shuffled_indices[0]])
# print("Y[shuffled_indices[0]]:", Y[shuffled_indices[0]])

# Split the data into partitions for-training and for-testing
train_split = .80
train_split_stop = int(n_points * train_split)

# Split X
X_train = X_shuffled[0 : train_split_stop, : ]
X_test = X_shuffled[train_split_stop : , : ]
# works because the inclusivity of slice notation is [start, stop)

# Split Y
Y_train = Y_shuffled[0 : train_split_stop]
Y_test = Y_shuffled[train_split_stop : ]

# Debug
# print("X_train:", X_train.shape, X_train[-1])
# print("X_test:", X_test.shape, X_test[0])
# print("Y_train:", Y_train.shape, Y_train[-1])
# print("Y_test:", Y_test.shape, Y_test[0])
