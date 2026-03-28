import numpy as np


def ignition_pressure(
    row,
    col,
    burning_grid,
    dzdx,
    dzdy,
    wind_vector,
    slope_scale=1.5,
    wind_scale=1.0,
):
    """
    Input:
    row, col (int) coordinates of cell
    burning_grid (2D array): 0 = unburned, 1 = burning
    dzdx, dzdy (2D arrays): terrain gradients(x = col, y = row)
    wind_vector (2D array): (wind in col(x), wind in row(y))
    slope_scale and wind_scale (float): Decide how much slope and wind affect ignition pressure


    Output: H (float) ignition pressure(Chances of the cell igniting)
    """

    rows, cols = burning_grid.shape
    H = 0.0

    # 8-neighborhood (row, col)
    neighbors = [
        (-1,  0),
        ( 1,  0),
        ( 0,  1),
        ( 0, -1),
        (-1, -1),
        (-1,  1),
        ( 1, -1),
        ( 1,  1),
    ]

    burning_neighbor = False

    for drow, dcol in neighbors:

        nrow = row + drow
        ncol = col + dcol

        # Bounds check
        if not (0 <= nrow < rows and 0 <= ncol < cols):
            continue

        if burning_grid[nrow, ncol] != 1:
            continue

        burning_neighbor = True

        # Direction vector (geometric space)
        # (x, y) = (col, row)
        d_vec = np.array(
            [col-ncol, row-nrow],  # (Δcol, Δrow)
            dtype=float,
        )

        norm = np.linalg.norm(d_vec)
        if norm == 0:
            continue

        d_hat = d_vec / norm

        # SLOPE
        # Gradient must match (col, row)
        # dzdx -> +col direction
        # dzdy -> +row direction
        grad = np.array(
            [dzdx[row, col], dzdy[row, col]],
            dtype=float,
        )

        slope_raw = np.dot(grad, d_hat)

        # Only uphill slope adds to probability
        if slope_raw > 0: 
            slope_effect = slope_scale * slope_raw 
        else:
            slope_effect = 0.0


        # WIND
        # wind_vector expected in (col, row)
        wind_raw = np.dot(wind_vector, d_hat)
        if wind_raw > 0: 
            wind_effect = wind_scale * wind_raw 
        else:
            wind_effect = 0.0

        H += 1.0 + slope_effect + wind_effect

    if not burning_neighbor:
        return 0.0

    return H


def ignition_probability(H, k, theta):
    """
    Logistic ignition probability.
    """
    if H <= 0:
        return 0.0

    return 1.0 / (1.0 + np.exp(-k * (H - theta)))

