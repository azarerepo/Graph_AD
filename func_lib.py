import numpy as np


############################################
# Projection to Laplacian matrix
############################################
def project_laplacian(L):
    # project onto the space of valid Laplacians

    # enforce symmetry
    L = (L + L.T) / 2

    # enforce negative off-diagonal and 0 diagonal
    off_diag = np.minimum(L, 0)
    np.fill_diagonal(off_diag, 0)

    # enforce zero row sums
    diag = -np.sum(off_diag, axis = 1)
    L = off_diag
    np.fill_diagonal(L, diag)

    return L

############################################
# Pseudo determinant (for monitoring)
############################################
def log_pseudo_det(L):

    eigvals = np.linalg.eigvalsh(L)
    eigvals = eigvals[eigvals > 1e-10]

    return np.sum(np.log(eigvals))

############################################
# Soft-thresholding proximal operator
############################################
def soft_threshold(Y, eta, alpha2, H):

    tau = eta * alpha2 * H # threshold

    mask = ~np.eye(Y.shape[0], dtype = bool)
    Z = Y.copy()
    Z[mask] = np.sign(Y[mask]) * np.maximum(np.abs(Y[mask]) - tau[mask], 0)

    return Z

############################################
# Objective function
############################################
def objective(L, X, alpha1, alpha2, H):

    term1 = np.trace(X.T @ L @ X)
    term2 = -alpha1 * log_pseudo_det(L)
    term3 = alpha2 * np.sum(np.abs(H * L))

    return term1 + term2 + term3

############################################
# KKT Residual
############################################
def kkt_residual(L, S, alpha1, alpha2, H):

    L_pinv = np.linalg.pinv(L)

    subgrad = np.sign(L)

    R = S - alpha1 * L_pinv + alpha2 * (H * subgrad)

    return np.linalg.norm(R, "fro")

############################################
# Proximal Gradient Descent
############################################
def learn_graph_laplacian(X, H, L_init,
        alpha1 = None,
        alpha2 = 0.5,
        max_iter = 5000,
        tol = 1e-3):

    N = X.shape[0]
    M = X.shape[1]

    # sample covariance matrix
    X = X - np.reshape(X.mean(axis = 1), (-1,1)) @ np.ones((1, M))
    S = (X @ X.T) / M
    S = S / np.trace(S) # normalize covariance

    # choose alpha1 if not provided
    if alpha1 is None:
        alpha1 = np.trace(S) / N
        # alpha1 = alpha1/10

    # step size
    eta = 1 / np.linalg.norm(S, 2)

    # initialize Laplacian
    L = L_init
    L = project_laplacian(L)

    obj_history = [objective(L, X, alpha1, alpha2, H)]
    err_history = [tol + 1]
    t = 1
    for k in range(max_iter):

        # gradient of smooth part
        L_pinv = np.linalg.pinv(L)
        Grad_smooth = S - alpha1 * L_pinv

        # gradient step
        Y = L - eta * Grad_smooth

        # proximal gradient step
        L_new = soft_threshold(Y, eta, alpha2, H)
        L_new = project_laplacian(L_new) # projection

        # FISTA acceleration (Fast Iterative Shrinkage-Thresholding Algorithm)
        t_new = (1 + np.sqrt(1 + 4*t**2)) / 2
        Y = L_new + ((t - 1) / t_new) * (L_new - L)
        t = t_new

        # convergence criterion
        err_rel = np.linalg.norm(L_new - L, 'fro') / np.linalg.norm(L, 'fro')
        err_history.append(err_rel)

        L = L_new.copy()

        # obj = objective(L, X, alpha1, alpha2, H)
        # obj_history.append(obj)

        if err_rel < tol or kkt_residual(L, S, alpha1, alpha2, H) < 1e-5:
            break

    D = np.diag(np.diag(L))
    W = D - L
    return L, W, obj_history, err_history


############################################
# Proximal gradient for weights
############################################
def learn_graph_weights(X, H, W_init,
        alpha1 = None,
        alpha2 = 0.5,
        max_iter = 5000,
        tol = 1e-3):

    N = X.shape[0]
    M = X.shape[1]

    # sample covariance matrix
    X = X - np.reshape(X.mean(axis = 1), (-1,1)) @ np.ones((1, M))
    S = (X @ X.T) / M
    S = S / np.trace(S) # normalize covariance

    # choose alpha1 if not provided
    if alpha1 is None:
        alpha1 = np.trace(S) / N
        # alpha1 = alpha1/10

    # step size
    eta = 1 / np.linalg.norm(S, 2)

    # initialize weights
    W = W_init
    W = (W + W.T)/2

    err_history = [tol + 1]
    for k in range(max_iter):

        W_old = W.copy()

        # Laplacian
        D = np.diag(W.sum(axis = 1))
        L = D - W

        # L_pinv = np.linalg.pinv(L)
        # G_L = S - alpha1 * L_pinv
        L_inv_term = np.linalg.inv(L + 1e-5*np.eye(N))
        G_L = S - alpha1 * L_inv_term

        d = np.diag(G_L)
        grad = d[:, None] + d[None, :] - G_L - G_L.T + alpha2 * H
        grad = (grad + grad.T)/2
        np.fill_diagonal(grad, 0)

        # grad = np.zeros_like(W)
        # for i in range(N):
        #     for j in range(i+1, N):
        #         grad_ij = (
        #             G_L[i,i] + G_L[j,j]
        #             - G_L[i,j] - G_L[j,i]
        #             + alpha2 * H[i,j]
        #         )
        #         grad[i,j] = grad_ij
        #         grad[j,i] = grad_ij

        
        # gradient + proximal gradient + positivity constraint
        W = np.maximum(0, W - eta * grad)
        np.fill_diagonal(W, 0)

        err_rel = np.linalg.norm(W - W_old, 'fro') / np.linalg.norm(W_old, 'fro')
        err_history.append(err_rel)

        if err_rel < tol:
            break

    D = np.diag(W.sum(axis = 1))
    L = D - W

    return L, W, err_history


########################################################
# methods of Laplacian Learning used in Brain connectomics
########################################################

def graph_learn_corr(X, tau):
    # use predetermined threshold to form edges

    W = np.abs(np.corrcoef(X))
    np.fill_diagonal(W, 0)
    W[W < tau] = 0
    L = np.diag(np.diag(W)) - W

    return W, L

######################################

def proportional_threshold(X, density = 0.1):
    # Keep the top density% strongest edges

    C = np.abs(np.corrcoef(X))
    n = C.shape[0]
    iu = np.triu_indices(n, k = 1)
    vals = np.abs(C[iu])
    
    k = int(np.floor(density * len(vals)))
    thresh = np.sort(vals)[-k] if k > 0 else np.inf
    
    W = np.where(np.abs(C) >= thresh, C, 0.0)
    L = np.diag(np.diag(W)) - W

    return W, L

######################################

def significance_threshold(X, alpha = 0.05):
    # Statistical significance threshold (Pearson p-values)

    from scipy.stats import pearsonr

    n = X.shape[0]
    W = np.zeros((n,n))
    for i in range(n):
        for j in range(i+1, n):
            r, p = pearsonr(X[i], X[j])
            if p < alpha:
                W[i,j] = r
                W[j,i] = r
    L = np.diag(np.diag(W)) - W

    return W, L

######################################

def fdr_threshold(X, alpha = 0.05):
    # Statistical significance threshold (Pearson p-values)
    # with False Discovery Rate (FDR) correction

    from scipy.stats import pearsonr
    from statsmodels.stats.multitest import fdrcorrection

    n = X.shape[0]
    rmat = np.zeros((n,n))
    pvals = []
    pairs = []
    for i in range(n):
        for j in range(i+1, n):
            r,p = pearsonr(X[i], X[j])
            rmat[i,j] = r
            rmat[j,i] = r
            pvals.append(p)
            pairs.append((i,j))
    
    rej_null, _ = fdrcorrection(pvals, alpha = alpha)
    W = np.zeros((n,n))
    for (i,j), keep in zip(pairs, rej_null):
        if keep:
            W[i,j] = rmat[i,j]
            W[j,i] = rmat[i,j]
    
    L = np.diag(np.diag(W)) - W
    return W, L

######################################



############################################
# Visualize graph
############################################
def visualize_graph(graph, ttl):
    import matplotlib.pyplot as plt
    import networkx as nx
    
    plt.figure(figsize = (8,6))
    plt.title(ttl, fontsize = 16)
    nx.draw(graph, with_labels=True, node_size = 500, node_color = 'skyblue', 
    font_size = 14)
    plt.show(block = False)


############################################
# Link to Matlab engine
############################################
def link_to_matlab():

    import sys
    import os

    folder_path = 'C:/Users/Ali/anaconda3/envs/matlab_env' # Matlab engine installation path

    # Add the main folder to the PYTHONPATH environment variable
    if folder_path not in sys.path:
        sys.path.append(folder_path)

    # Add subfolders
    for root, dirs, files in os.walk(folder_path):
        for dir_name in dirs:
            subfolder_path = os.path.join(root, dir_name)
            if subfolder_path not in sys.path:
                sys.path.append(subfolder_path)

    import matlab.engine
    eng = matlab.engine.start_matlab()

    return eng