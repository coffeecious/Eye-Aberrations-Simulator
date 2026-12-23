import numpy as np
import matplotlib.pyplot as plt

from zernike import make_pupil_grid
from wavefront import wavefront

N = 512
rho, theta, pupil = make_pupil_grid(N)

# Example patient: coefficients in micrometres (OSA/ANSI indices)
coeffs = {
    (2, -2): 0.20,   # oblique astigmatism
    (2, 0): -0.30,   # defocus
    (2, 2): 0.10,    # vertical astigmatism
    (3, -1): 0.15,   # vertical coma
    (3, 1): 0.05,    # horizontal coma
    (4, 0): 0.08,    # primary spherical
}

W = wavefront(coeffs, rho, theta, pupil)

rms_map = np.sqrt(np.nanmean(W**2))
rms_theory = np.sqrt(sum(c**2 for c in coeffs.values()))
print(f"RMS from the map:           {rms_map:.4f} um")
print(f"RMS from the coefficients:  {rms_theory:.4f} um")

limit = np.nanmax(np.abs(W))
plt.imshow(W, cmap="RdBu_r", extent=[-1, 1, -1, 1], origin="lower",
           vmin=-limit, vmax=limit)
plt.colorbar(label="Wavefront error (µm)")
plt.title(f"Wavefront map, RMS = {rms_map:.3f} µm")
plt.xlabel("Normalized pupil x")
plt.ylabel("Normalized pupil y")
plt.show()