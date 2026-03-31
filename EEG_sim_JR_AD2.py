### EEG signal generation based on the model in:
# Jansen, Ben H., and Vincent G. Rit. "Electroencephalogram and visual evoked potential generation in a mathematical model of coupled cortical columns." Biological cybernetics 73.4 (1995): 357-366.

### Additionally, brain network structure has been incorporated into
# the Jansen-Ritz model
# This model assumes knowledge of brain connectivity


import numpy as np
import matplotlib.pyplot as plt
import func_lib_EEG as fl


dt = 0.001
T = 5
t = np.arange(0, T, dt)

N = 60  # number of brain regions

# Connectivity per condition
W_cn  = fl.create_rand_connectivity(N, 0.3)
W_mci = fl.create_rand_connectivity(N, 0.2)
W_ad  = fl.create_rand_connectivity(N, 0.1)

######################################
### Parameters
C = 135.0

healthy_params = (3.25, 22, 100, 50, C, 0.8*C, 0.25*C, 0.25*C, 30)
ad_params = (2.0, 22, 80, 50, 0.7*C, 0.6*C, 0.2*C, 0.2*C, 50)
severity = 0.4 # 0 - 1, 0 for healthy, 1 for AD
mci_params = fl.interpolate_params(severity, healthy_params, ad_params)

######################################
### Generate EEG data
eeg_cn  = fl.simulate_network_JR(W_cn, t, dt, healthy_params)
eeg_mci = fl.simulate_network_JR(W_mci, t, dt, mci_params)
eeg_ad  = fl.simulate_network_JR(W_ad, t, dt, ad_params)

######################################
### Plot one region
plt.figure(figsize = (12,6))
plt.plot(t, eeg_cn[0], label = "CN")
plt.plot(t, eeg_mci[0], label = "MCI")
plt.plot(t, eeg_ad[0], label = "AD")
plt.legend()
plt.title("Network EEG Simulation")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.show(block = False)

print(f'\nEnd of code!\n')