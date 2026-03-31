
import numpy as np
import matplotlib.pyplot as plt

# Generate synthetic EEG data based on the method in:
# Wang, Yuan, Hernando Ombao, and Moo K. Chung. "Topological data analysis of single-trial electroencephalographic signals." The annals of applied statistics 12.3 (2018): 1506.

###############################################
### Generate synthetic EEG
###############################################
def generate_eeg(t, noise_level = 0.5):

    """
    Simulated EEG = sum of rhythms + noise
    
    Inputs:
    t: time
    noise_level: standard deviation of Gaussian noise
    """
    # Typical EEG bands (Google search)
    delta = 1.5 * np.sin(2 * np.pi * 2 * t)     # 2 Hz (from range 0.5–4 Hz)
    theta = 1.0 * np.sin(2 * np.pi * 6 * t)     # 6 Hz (from range 4–8 Hz)
    alpha = 2.0 * np.sin(2 * np.pi * 10 * t)    # 10 Hz (from range 8–13 Hz)
    beta  = 0.8 * np.sin(2 * np.pi * 20 * t)    # 20 Hz (from range 13–30 Hz)

    signal = delta + theta + alpha + beta
    noise = noise_level * np.random.randn(len(t))

    return signal + noise


###############################################
### Weighted Fourier Series
###############################################
def weighted_fourier_series(t, f, k, sigma, T):
    """
    Implements equation (7) from the paper:
    mu_hat^k(t) = a0 + sum_{j=1}^k exp(-(j*pi/T)^2 * sigma) * (a_j cos(j*pi*t/T) + b_j sin(j*pi*t/T))
    """

    dt = t[1] - t[0]
    a0 = (1 / (2*T)) * np.sum(f) * dt

    mu_hat = a0 * np.ones_like(t)

    for j in range(1, k+1):

        cos_term = np.cos(j * np.pi * t / T)
        sin_term = np.sin(j * np.pi * t / T)

        a_j = (1/T) * np.sum(f*cos_term) * dt
        b_j = (1/T) * np.sum(f*sin_term) * dt

        weight = np.exp(-((j * np.pi / T)**2) * sigma)

        mu_hat += weight * (a_j * cos_term + b_j * sin_term)

    return mu_hat


###############################################
### Simulation
###############################################
# Time axis
fs = 100  # sampling frequency (at least twice the highest frequency in EEG)
T = 5 # total time window [0, 2T]
t = np.linspace(0, 2*T, 2*fs*T)

# Generate raw EEG
raw_eeg = generate_eeg(t, noise_level = 0.8)

# WFS smoothing
k = 50        # number of harmonics
sigma = 0.01  # smoothing parameter
denoised_eeg = weighted_fourier_series(t, raw_eeg, k, sigma, T)


### Plots
plt.figure(figsize = (8, 4))
plt.plot(t, raw_eeg, label = "Raw EEG", alpha = 0.5)
plt.plot(t, denoised_eeg, label = "WFS Denoised EEG", linewidth = 2)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("EEG Simulation using Weighted Fourier Series (WFS)")
plt.legend()
plt.show()

print(f'\nEnd of code!\n')