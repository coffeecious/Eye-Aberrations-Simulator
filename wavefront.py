import numpy as np

from zernike import MODES


def wavefront(coeffs, rho, theta, pupil):
    """Wavefront error map in micrometres.

    coeffs: dict {(n, m): coefficient in micrometres}
    Points outside the pupil are set to NaN.
    """
    W = np.zeros_like(rho)
    for (n, m), c in coeffs.items():
        _, func = MODES[(n, m)]
        W += c * func(rho, theta)
    return np.where(pupil, W, np.nan)