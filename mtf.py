import numpy as np


def compute_mtf(psf):
    """Modulation transfer function from a PSF normalized to sum 1.

    Returns a 2D array with zero frequency in the centre.
    """
    otf = np.fft.fftshift(np.fft.fft2(psf))
    return np.abs(otf)


def mtf_frequency_axis(n_pixels, pixel_arcmin):
    """Spatial frequencies in cycles per degree, zero in the centre."""
    pixel_deg = pixel_arcmin / 60
    return np.fft.fftshift(np.fft.fftfreq(n_pixels, d=pixel_deg))