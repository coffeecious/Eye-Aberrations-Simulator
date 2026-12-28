import numpy as np
import matplotlib.pyplot as plt

from zernike import make_pupil_grid
from wavefront import wavefront
from psf import compute_psf, psf_pixel_arcmin
from mtf import compute_mtf, mtf_frequency_axis

N = 512
PAD = 4
D_MM = 6.0
WAVELENGTH_UM = 0.555

rho, theta, pupil = make_pupil_grid(N)

coeffs = {
    (2, -2): 0.20,
    (2, 0): -0.30,
    (2, 2): 0.10,
    (3, -1): 0.15,
    (3, 1): 0.05,
    (4, 0): 0.08,
}

W_ideal = wavefront({}, rho, theta, pupil)
W = wavefront(coeffs, rho, theta, pupil)

psf_ideal = compute_psf(W_ideal, pupil, WAVELENGTH_UM, PAD)
psf = compute_psf(W, pupil, WAVELENGTH_UM, PAD)

mtf_ideal = compute_mtf(psf_ideal)
mtf = compute_mtf(psf)

# Frequency axis (non-negative half only)
n = psf.shape[0]
c = n // 2
pixel = psf_pixel_arcmin(N, PAD, D_MM, WAVELENGTH_UM)
freqs = mtf_frequency_axis(n, pixel)[c:]

# Theoretical MTF of a diffraction-limited circular pupil
fc = (D_MM / (WAVELENGTH_UM * 1e-3)) * np.pi / 180   # cycles per degree
print(f"Cutoff frequency: {fc:.1f} cycles/degree")
x = np.clip(freqs / fc, 0, 1)
mtf_theory = (2 / np.pi) * (np.arccos(x) - x * np.sqrt(1 - x**2))

plt.plot(freqs, mtf_theory, "k--", label="Theory (diffraction-limited)")
plt.plot(freqs, mtf_ideal[c, c:], label="Computed, no aberrations")
plt.plot(freqs, mtf[c, c:], label="Aberrated, horizontal")
plt.plot(freqs, mtf[c:, c], label="Aberrated, vertical")
plt.axvline(30, color="gray", linewidth=0.8)
plt.text(31, 0.9, "30 c/deg (20/20)", color="gray")
plt.xlim(0, 120)
plt.ylim(0, 1.05)
plt.xlabel("Spatial frequency (cycles/degree)")
plt.ylabel("MTF")
plt.title("Modulation transfer function")
plt.legend()
plt.show()