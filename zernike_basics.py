import numpy as np
import matplotlib.pyplot as plt

N = 256  # number of grid points across the pupil diameter
x = np.linspace(-1, 1, N)
X, Y = np.meshgrid(x, x)

rho = np.sqrt(X**2 + Y**2)    # distance from the pupil centre
theta = np.arctan2(Y, X)      # polar angle in radians
pupil = rho <= 1              # True inside the pupil, False outside

# Zernike defocus, OSA/ANSI index (n=2, m=0)
defocus = np.sqrt(3) * (2 * rho**2 - 1)
defocus = np.where(pupil, defocus, np.nan)  # blank outside the pupil

plt.imshow(defocus, cmap="RdBu_r", extent=[-1, 1, -1, 1], origin="lower")
plt.colorbar(label="Mode value (dimensionless)")
plt.title("Zernike mode Z(2,0): defocus")
plt.xlabel("Normalized pupil x")
plt.ylabel("Normalized pupil y")
plt.show()