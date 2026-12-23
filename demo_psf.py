import numpy as np
import matplotlib.pyplot as plt

from zernike import make_pupil_grid
from wavefront import wavefront
from psf import compute_psf, psf_pixel_arcmin

N = 512
PAD = 4
D_MM = 6.0  # pupil diameter the coefficients refer to

rho, theta, pupil = make_pupil_grid(N)

coeffs = {
    (2, -2): 0.20,
    (2, 0): -0.30,
    (2, 2): 0.10,
    (3, -1): 0.15,
    (3, 1): 0.05,
    (4, 0): 0.08,
}

W_ideal = wavefront({}, rho, theta, pupil)   # no aberrations
W = wavefront(coeffs, rho, theta, pupil)

psf_ideal = compute_psf(W_ideal, pupil, pad_factor=PAD)
psf = compute_psf(W, pupil, pad_factor=PAD)

strehl = psf.max() / psf_ideal.max()
pixel = psf_pixel_arcmin(N, PAD, D_MM)
print(f"PSF pixel size: {pixel:.3f} arcmin")
print(f"Strehl ratio:   {strehl:.4f}")

# Show the central part of each PSF
c = psf.shape[0] // 2   # index of the centre pixel
h = 100                 # half-width of the crop, in pixels
half = h * pixel        # half-width in arcmin

fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
panels = [
    (psf_ideal, "Diffraction-limited"),
    (psf, f"With aberrations (Strehl = {strehl:.3f})"),
]
for ax, (data, title) in zip(axes, panels):
    crop = data[c - h:c + h, c - h:c + h]
    ax.imshow(crop, cmap="inferno", origin="lower",
              extent=[-half, half, -half, half])
    ax.set_title(title)
    ax.set_xlabel("arcmin")
    ax.set_ylabel("arcmin")
plt.show()