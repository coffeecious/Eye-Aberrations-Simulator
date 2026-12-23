import numpy as np
import matplotlib.pyplot as plt

from zernike import MODES

N = 512  # number of grid points across the pupil diameter
x = np.linspace(-1, 1, N)
X, Y = np.meshgrid(x, x)

rho = np.sqrt(X**2 + Y**2)
theta = np.arctan2(Y, X)
pupil = rho <= 1

fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")

for ax, ((n, m), (name, func)) in zip(axes.flat, MODES.items()):
    mode = np.where(pupil, func(rho, theta), np.nan)
    im = ax.imshow(mode, cmap="RdBu_r", extent=[-1, 1, -1, 1],
                   origin="lower", vmin=-3, vmax=3)
    ax.set_title(f"Z({n},{m}): {name}")
    ax.axis("off")

fig.colorbar(im, ax=axes, shrink=0.7, label="Mode value (dimensionless)")
plt.show()


for (n, m), (name, func) in MODES.items():
    values = func(rho, theta)[pupil]
    rms = np.sqrt(np.mean(values**2))
    print(f"Z({n},{m}) {name}: RMS = {rms:.3f}")