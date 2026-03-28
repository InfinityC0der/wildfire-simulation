import numpy as np
import matplotlib.pyplot as plt

from elevation import get_terrain
from wind import get_wind_vector
from fire import ignition_pressure, ignition_probability


# Seeded RNGs

rng_global = np.random.default_rng(123)
rng_time_desync = np.random.default_rng(456)
rng_theta = np.random.default_rng(789)
rng_fire = np.random.default_rng(101112)


# USER INPUT

print("\n2D Fire Spread Simulation with Terrain Coloring")
terrains = {
    "1": "flat surface",
    "2": "slope",
    "3": "valley",
    "4": "waves",
    "5": "random"
}

print("Choose terrain:")
for k, v in terrains.items():
    print(f"  {k}. {v}")

choice = None
while choice not in terrains:
    choice = input("\nEnter terrain number (1–5): ").strip()

terrain_type = terrains[choice]
print(f"\nTerrain selected: {terrain_type}")

while True:
    try:
        wind_speed_mph = float(input("\nEnter wind speed (mph): "))
        break
    except ValueError:
        print("Number only.")

while True:
    try:
        wind_dir_deg = float(input("Enter wind direction (0° = East, CCW positive): "))
        break
    except ValueError:
        print("Number only.")

print(f"\nWind: {wind_speed_mph} mph @ {wind_dir_deg}°")
print("\nIgniting...\n")


# GRID

N = 25
grid = np.zeros((N, N))
grid[N // 2, N // 2] = 1

X, Y = np.meshgrid(np.arange(N), np.arange(N))


# TERRAIN

Z, dzdx_field, dzdy_field = get_terrain(terrain_type, X, Y)


# WIND VECTOR

wind_vec = get_wind_vector(wind_speed_mph, wind_dir_deg) * np.tanh(wind_speed_mph / 20.0)


# FIRE PARAMETERS

timesteps = 20
slope_scale = 10
wind_scale = 6
k = 1.2
theta = 5.0


# VISUALIZATION SETUP

plt.ion()
fig, ax = plt.subplots(figsize=(6, 6))

facecolors = np.full((N, N, 3), [0.0, 0.3, 0.0])
img = ax.imshow(np.flipud(facecolors), origin="lower")
ax.invert_yaxis()


ax.set_xticks(np.arange(-0.5, N, 1), minor=True)
ax.set_yticks(np.arange(-0.5, N, 1), minor=True)
ax.grid(which="minor", color="black", linewidth=0.5)

ax.set_xlabel("X (columns →)", fontsize=11, fontweight="bold")
ax.set_ylabel("Y (rows ↑)", fontsize=11, fontweight="bold")


ax.set_yticks(np.arange(N))
ax.set_yticklabels(np.arange(N))
ax.set_xticks(np.arange(N))  # positions 0-24
ax.set_xticklabels(np.arange(N))  # labels 24-0 to match inverted axis

plt.show()
plt.pause(1)


# SIMULATION LOOP

for t in range(timesteps):
    next_grid = grid.copy()

    for row in range(N):
        for col in range(N):
            if rng_time_desync.random() < 0.2:
                continue

            if grid[row, col] == 0:
                H = ignition_pressure(
                    row, col,
                    grid,
                    dzdx_field, dzdy_field,
                    wind_vec,
                    slope_scale=slope_scale,
                    wind_scale=wind_scale
                )

                theta_local = theta + rng_theta.uniform(-0.8, 0.8)
                P = ignition_probability(H, k, theta_local)

                if rng_fire.random() < P:
                    next_grid[row, col] = 1

    grid = next_grid

    facecolors[:, :, :] = [0.0, 0.3, 0.0]
    burning_cells = grid == 1
    facecolors[burning_cells] = [1.0, 0.0, 0.0]

    img.set_data(facecolors)  # flip vertically before plotting
    ax.set_title(f"Fire Spread – Step {t+1}")
    plt.draw()
    plt.pause(0.4)

plt.ioff()
plt.show()
print("\n2D Simulation complete.")