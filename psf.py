import numpy as np


def compute_psf(W_um, pupil, wavelength_um=0.555, pad_factor=4):
    """Point spread function from a wavefront error map.

    W_um: wavefront error map in micrometres (NaN outside the pupil)
    pupil: boolean pupil mask
    Returns the PSF normalized so that its values sum to 1.
    """
    N = W_um.shape[0]
    N_pad = N * pad_factor

    # Pupil function: amplitude (mask) times phase factor
    phase = 2 * np.pi * np.nan_to_num(W_um) / wavelength_um
    field = pupil * np.exp(1j * phase)

    # Place the pupil in the centre of a larger array of zeros
    padded = np.zeros((N_pad, N_pad), dtype=complex)
    start = (N_pad - N) // 2
    padded[start:start + N, start:start + N] = field

    # Fourier transform, then intensity = |amplitude|^2
    amplitude = np.fft.fftshift(np.fft.fft2(padded))
    psf = np.abs(amplitude) ** 2
    return psf / psf.sum()


def psf_pixel_arcmin(N, pad_factor, pupil_diameter_mm, wavelength_um=0.555):
    """Angular size of one PSF pixel, in arcminutes."""
    dx_mm = pupil_diameter_mm / (N - 1)
    wavelength_mm = wavelength_um * 1e-3
    pixel_rad = wavelength_mm / (N * pad_factor * dx_mm)
    return np.degrees(pixel_rad) * 60