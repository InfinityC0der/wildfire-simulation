import numpy as np


def get_wind_vector(magnitude, theta_deg):

    theta = np.deg2rad(theta_deg)

    # (x, y) = (col, row)
    wind_vector = np.array(
        [np.cos(theta), np.sin(theta)],
        dtype=float
    )

    return magnitude * wind_vector

