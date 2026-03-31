
import numpy as np


##############################################
### Sigmoid function (firing rate)
###############################################
def sigmoid(v, v0 = 6.0, e0 = 2.5, r = 0.56):
    # v0: half-activation potential (firing threshold)
    # e0: max firing rate (saturation level)
    # r: slope (gain,sensitivity)

    return 2 * e0 / (1 + np.exp(r * (v0 - v)))


##############################################
### Interpolate between CN and AD parameters
###############################################
def interpolate_params(severity, healthy, ad):
    # creates a continuous disease trajectory
    # severity: 0 for healthy, 1 for AD
    # healthy: tuple containing healthy parameters
    # ad: tuple of same length containing AD parameters

    return tuple((1 - severity) * h + severity * a
        for h, a in zip(healthy, ad))

##############################################
### Jansen–Rit EEG simulator
###############################################
def simulate_jansen_rit(t, dt, params):

    A, B, a, b, C1, C2, C3, C4, noise_level = params
    
    # A: excitatory gain
    # B: average synaptic gain of inhibitory neurons. Controls
    # the amplitude of inhibitory input to pyramidal neurons
    # a: speed
    # b: inhibitory synaptic time constant

    # The model includes 3 populations:
    # Pyramidal cells (main EEG output),
    # excitatory interneurons, and
    # inhibitory interneurons.
    # C1 - C4 : connectivity constants. Define how strongly different
    # neuronal populations are connected within a cortical column.
    # C1 = C (pyramidal to excitatory interneurons), Controls recurrent excitation
    # C2: excitatory interneurons to pyramidal. Important for oscillation generation (alpha rhythm)
    # C3: pyramidal to inhibitory interneurons. Enables negative feedback (stabilization)
    # C4: inhibitory interneurons to pyramidal. Controls oscillation damping and balance

    # External input (input variability)
    p = 120 + noise_level * np.random.randn(len(t))

    # States
    y0 = np.zeros(len(t))
    y1 = np.zeros(len(t))
    y2 = np.zeros(len(t))
    y3 = np.zeros(len(t))
    y4 = np.zeros(len(t))
    y5 = np.zeros(len(t))

    # Numerical integration (Euler method)
    for i in range(len(t) - 1):

        S1 = sigmoid(y1[i] - y2[i])
        S2 = sigmoid(C1 * y0[i])

        # ODE system
        y0[i+1] = y0[i] + dt * y3[i]
        y3[i+1] = y3[i] + dt * (A*a*S1 - 2*a*y3[i] - a**2 * y0[i])

        y1[i+1] = y1[i] + dt * y4[i]
        y4[i+1] = y4[i] + dt * (A*a * (p[i] + C2 * S2) - 2*a*y4[i] - a**2 * y1[i])

        y2[i+1] = y2[i] + dt * y5[i]
        y5[i+1] = y5[i] + dt * (B*b*C4 * sigmoid(C3 * y0[i]) - 2*b*y5[i] - b**2 * y2[i])

    return y1 - y2   # EEG output


##############################################
### Network Jansen–Rit EEG simulator
###############################################
def simulate_network_JR(W, t, dt, params):

    A, B, a, b, C1, C2, C3, C4, noise_level = params

    # A: excitatory gain
    # B: average synaptic gain of inhibitory neurons. Controls
    # the amplitude of inhibitory input to pyramidal neurons
    # a: speed
    # b: inhibitory synaptic time constant

    # The model includes 3 populations:
    # Pyramidal cells (main EEG output),
    # excitatory interneurons, and
    # inhibitory interneurons.
    # C1 - C4 : connectivity constants. Define how strongly different
    # neuronal populations are connected within a cortical column.
    # C1 = C (pyramidal to excitatory interneurons), Controls recurrent excitation
    # C2: excitatory interneurons to pyramidal. Important for oscillation generation (alpha rhythm)
    # C3: pyramidal to inhibitory interneurons. Enables negative feedback (stabilization)
    # C4: inhibitory interneurons to pyramidal. Controls oscillation damping and balance

    # W: brain connectivity matrix

    N = W.shape[0] # number of brain regions

    # States: shape (N, time)
    y0 = np.zeros((N, len(t)))
    y1 = np.zeros((N, len(t)))
    y2 = np.zeros((N, len(t)))
    y3 = np.zeros((N, len(t)))
    y4 = np.zeros((N, len(t)))
    y5 = np.zeros((N, len(t)))

    # External input (input variability
    p = 120 + noise_level * np.random.randn(N, len(t))

    # Numerical integration (Euler method)
    for i in range(len(t) - 1):

        S_out = sigmoid(y1[:, i] - y2[:, i])

        # Network coupling (neighbors of regions affect them)
        coupling = W @ S_out

        for n in range(N):

            S1 = sigmoid(y1[n, i] - y2[n, i])
            S2 = sigmoid(C1 * y0[n, i] + coupling[n])

            y0[n, i+1] = y0[n, i] + dt * y3[n, i]
            y3[n, i+1] = y3[n, i] + dt * (A*a*S1 - 2*a*y3[n, i] - a**2*y0[n, i])

            y1[n, i+1] = y1[n, i] + dt * y4[n, i]
            y4[n, i+1] = y4[n, i] + dt * (A*a*(p[n, i] + C2*S2) - 2*a*y4[n, i] - a**2*y1[n, i])

            y2[n, i+1] = y2[n, i] + dt * y5[n, i]
            y5[n, i+1] = y5[n, i] + dt * (B*b*C4*sigmoid(C3*y0[n, i]) - 2*b*y5[n, i] - b**2*y2[n, i])

    return y1 - y2  # EEG per region


##############################################
### Brain connectivity matrices
###############################################
def create_rand_connectivity(N, strength):

    W = np.random.rand(N, N)
    np.fill_diagonal(W, 0)

    return strength * W


