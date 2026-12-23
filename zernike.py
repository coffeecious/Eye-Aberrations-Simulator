import numpy as np


def oblique_astigmatism(rho, theta):
    """Z(2,-2): oblique astigmatism."""
    return np.sqrt(6) * rho**2 * np.sin(2 * theta)


def defocus(rho, theta):
    """Z(2,0): defocus."""
    return np.sqrt(3) * (2 * rho**2 - 1)


def vertical_astigmatism(rho, theta):
    """Z(2,2): vertical astigmatism."""
    return np.sqrt(6) * rho**2 * np.cos(2 * theta)


def vertical_coma(rho, theta):
    """Z(3,-1): vertical coma."""
    return np.sqrt(8) * (3 * rho**3 - 2 * rho) * np.sin(theta)


def horizontal_coma(rho, theta):
    """Z(3,1): horizontal coma."""
    return np.sqrt(8) * (3 * rho**3 - 2 * rho) * np.cos(theta)


def primary_spherical(rho, theta):
    """Z(4,0): primary spherical aberration."""
    return np.sqrt(5) * (6 * rho**4 - 6 * rho**2 + 1)


# Lookup table: (n, m) -> (name, function), using OSA/ANSI indices
MODES = {
    (2, -2): ("Oblique astigmatism", oblique_astigmatism),
    (2, 0): ("Defocus", defocus),
    (2, 2): ("Vertical astigmatism", vertical_astigmatism),
    (3, -1): ("Vertical coma", vertical_coma),
    (3, 1): ("Horizontal coma", horizontal_coma),
    (4, 0): ("Primary spherical", primary_spherical),
}