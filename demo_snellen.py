import matplotlib.pyplot as plt

from zernike import make_pupil_grid
from wavefront import wavefront
from psf import compute_psf, psf_pixel_arcmin
from snellen import make_snellen_chart, blur_image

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

W = wavefront(coeffs, rho, theta, pupil)
psf = compute_psf(W, pupil, WAVELENGTH_UM, PAD)
pixel = psf_pixel_arcmin(N, PAD, D_MM, WAVELENGTH_UM)

chart, row_labels = make_snellen_chart(pixel)
blurred = blur_image(chart, psf)

fig, axes = plt.subplots(1, 2, figsize=(10, 12), layout="constrained")
axes[0].imshow(chart, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Snellen chart (ideal image)")
axes[1].imshow(blurred, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Simulated retinal image")

width = chart.shape[1]
for ax in axes:
    ax.text(10, 100, "Decimal", ha="left", va="center", fontsize=8)
    ax.text(width - 10, 100, "Snellen", ha="right", va="center", fontsize=8)
    for acuity, snellen, y in row_labels:
        # decimal acuity on the left, Snellen fraction on the right
        ax.text(10, y, f"{acuity:.1f}", ha="left", va="center", fontsize=8)
        ax.text(width - 10, y, snellen, ha="right", va="center", fontsize=8)
    ax.axis("off")

plt.show()