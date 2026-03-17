import numpy as np
import matplotlib.pyplot as plt
import scipy.io
import networkx as nx
import func_lib as fl

####################################################
### Test
####################################################
### Random data
# N = 50 # number of graph nodes
# M = 10000 # number of time samples
# np.random.seed(0)
# X = np.random.randn(N, M)


### EEG data
data = scipy.io.loadmat('./s10.mat') #  EEG data (one subject)
# X = data['eeg']['movement_left'][0,0]
X = data['eeg']
motion_left = X[0][0][3]
motion_right = X[0][0][4]
X = np.vstack((motion_left, motion_right))
N = X.shape[0]
M = X.shape[1]

###############################################
### Initialization

### Random
# W_init = np.abs(np.random.randn(N, N)) # positivity constraint
# W_init = (W_init + W_init.T) / 2
# L_init = np.diag(W_init.sum(axis = 1)) - W_init


### Use methods in connectomics
W_init, L_init = fl.fdr_threshold(X)

###############################################

# mask
H = np.eye(N) - np.ones((N,N))

X = X - np.reshape(X.mean(axis = 1), (-1,1)) @ np.ones((1, M))
S = (X @ X.T) / M
# S = S / np.trace(S) # normalize covariance

###############################################
### Estimators

_, W1, err_history1 = fl.learn_graph_weights(X, H, W_init)
_, W2, _, err_history2 = fl.learn_graph_laplacian(X, H, L_init)

### Create and link Matlab engine
# eng = fl.link_to_matlab()
# A_mask = np.ones((N,N)) - np.eye(N)
# L, _, cnvg = eng.cgl_est_python(S, A_mask, 0.0, 1e-4, 1e-6, 40, 1, nargout = 3)
# L = np.array(L)


###############################################
# Plots
###############################################

# fig, ax = plt.subplots(figsize = (8, 6))
# im = ax.imshow(L)
# ax.tick_params(axis = 'both', labelsize = 16)
# ax.set_title(f'Learned Laplacian for {N} nodes', fontsize = 16)
# cbar = fig.colorbar(im, ax = ax)
# cbar.set_label('Values')
# plt.show(block = False)

# fig, ax = plt.subplots(figsize = (8, 6))
# ax.plot(range(len(obj_history)), obj_history)
# ax.set_xlabel('Iteration', fontsize = 16)
# ax.set_title(f'Objective Function', fontsize = 16)
# ax.grid(alpha = 0.75)
# plt.show(block = False)

# fig, ax = plt.subplots(figsize = (8, 6))
# ax.plot(range(len(err_history)), err_history)
# ax.set_xlabel('Iteration', fontsize = 16)
# ax.set_title(f'Relative Error', fontsize = 16)
# ax.grid(alpha = 0.75)
# # plt.xscale('log')
# plt.yscale('log')
# plt.show(block = False)

fig, ax = plt.subplots(figsize = (8, 6))
ax.plot(range(len(err_history1)), err_history1, label='Weights', color='blue')
ax.plot(range(len(err_history2)), err_history2, label='Laplacian', color='red')
ax.set_xlabel('Iteration', fontsize = 16)
ax.set_title(f'Relative Error', fontsize = 16)
ax.legend(loc = 'upper right')
ax.grid(alpha = 0.75)
# plt.xscale('log')
plt.yscale('log')
plt.show(block = False)

# A = np.diag(np.diag(L)) - L
# G = nx.from_numpy_array(W)
# fl.visualize_graph(G, 'Underlying Graph')

print(f'\nEnd of code!\n')
