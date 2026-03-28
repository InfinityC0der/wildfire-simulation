import numpy as np
from scipy.ndimage import gaussian_filter

def _compute_gradients(Z):
    """
    Compute terrain gradients.

    Returns:
        dzdx -> derivative in +col direction
        dzdy -> derivative in +row direction
    """

    dZ_drow, dZ_dcol = np.gradient(Z)

    dzdx = dZ_dcol  # horizontal slope
    dzdy = dZ_drow  # vertical slope

    return dzdx, dzdy


def terrain_flat(X, Y):
    Z = np.full_like(X, 3.0, dtype=float)
    dzdx = np.zeros_like(Z)
    dzdy = np.zeros_like(Z)
    return Z, dzdx, dzdy


def terrain_slope(X, Y):
    # X is col, Y is row
    Z = 1.4 * X
    dzdx, dzdy = _compute_gradients(Z)
    return Z, dzdx, dzdy


def terrain_valley(X, Y):
    Z = -((X - 5)**2 + (Y - 5)**2) / 10 + 71
    dzdx, dzdy = _compute_gradients(Z)
    return Z, dzdx, dzdy


def terrain_waves(X, Y):
    Z = 5.5 * np.sin(X) + 5.5 * np.cos(Y)
    dzdx, dzdy = _compute_gradients(Z)
    return Z, dzdx, dzdy


def terrain_random(X, Y, seed=42):
    rng = np.random.default_rng(seed)

    # Multi-scale noise layers
    base = rng.normal(0, 1, X.shape)
    medium = rng.normal(0, 1, X.shape)
    fine = rng.normal(0, 1, X.shape)

    # Smooth each scale differently
    base_smooth = gaussian_filter(base, sigma=6)
    medium_smooth = gaussian_filter(medium, sigma=3)
    fine_smooth = gaussian_filter(fine, sigma=1)

    # Combine scales (weighted)
    Z = (
        3.5 * base_smooth +
        1.5 * medium_smooth +
        0.5 * fine_smooth
    )

    # Normalize terrain height
    Z = (Z - Z.min()) / (Z.max() - Z.min())
    Z = Z * 20  # scale elevation amplitude

    dzdx, dzdy = _compute_gradients(Z)

    return Z, dzdx, dzdy


terrain_map = {
    "flat surface": terrain_flat,
    "slope": terrain_slope,
    "valley": terrain_valley,
    "waves": terrain_waves,
    "random": terrain_random,
}


def get_terrain(name, X, Y):
    """
    Returns:
        Z, dzdx, dzdy

    Conventions:
        Z[row, col]
        dzdx = ∂Z/∂col
        dzdy = ∂Z/∂row
    """

    if name not in terrain_map:
        raise ValueError(
            f"Unknown terrain '{name}'. "
            f"Options: {list(terrain_map.keys())}"
        )

    return terrain_map[name](X, Y)

