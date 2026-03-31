
### EEG signal generation based on the model in:
# Jansen, Ben H., and Vincent G. Rit. "Electroencephalogram and visual evoked potential generation in a mathematical model of coupled cortical columns." Biological cybernetics 73.4 (1995): 357-366.

import numpy as np
import matplotlib.pyplot as plt
import func_lib_EEG as fl


######################################
### Simulation parameters

dt = 0.001
T = 10
t = np.arange(0, T, dt)

C = 135.0 # ideal connectivity

######################################
### Healthy parameters
healthy_params = (
    3.25,   # A (excitatory gain : normal excitation for healthy)
    22.0,   # B: inhibitory unchanged 
    100.0,  # a: no slowing
    50.0,   # b: inhibitory synaptic time constant
    C,
    0.8*C,
    0.25*C,
    0.25*C,
    30.0    # noise
)

######################################
### Alzheimer's parameters
ad_params = (
    2.0,    # lower excitatory gain
    22.0,
    80.0,   # lower speed (slower dynamics)
    50.0, # sometimes slightly reduced
    0.7*C,  # lower connectivity
    0.6*C,
    0.2*C,
    0.2*C,
    50.0    # increased noise
)

######################################
### MCI parameters
severity = 0.5 # 0 to 1
mci_params = fl.interpolate_params(severity,
                                healthy_params,
                                ad_params)
# mci_params = (
#     2.8,    # A: mildly reduced excitation (2.6-2.9)
#     22.0,   # B: inhibitory unchanged (often assumed)
#     90.0,   # a: mild slowing (85-95)
#     50.0,   # b
#     0.815*C,  # C1: reduced connectivity (100-115)
#     0.7*C,
#     0.22*C,
#     0.22*C,
#     40.0    # noise: slightly increased (35-45)
# )



######################################
### Generate EEG signals
eeg_healthy = fl.simulate_jansen_rit(t, dt, healthy_params)
eeg_mci = fl.simulate_jansen_rit(t, dt, mci_params)
eeg_ad = fl.simulate_jansen_rit(t, dt, ad_params)

######################################
### Plots
plt.figure(figsize = (12,5))
plt.subplot(3,1,1)
plt.plot(t, eeg_healthy)
plt.title("Healthy EEG (Jansen-Rit)")
plt.subplot(3,1,2)
plt.plot(t, eeg_mci)
plt.title("MCI EEG (Jansen-Rit)")
plt.subplot(3,1,3)
plt.plot(t, eeg_ad)
plt.title("Alzheimer's EEG")
plt.tight_layout()
plt.show(block = False)


print(f'\nEnd of code!\n')