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

#  USER INPUT 
print("\nFire Spread Simulation with Terrain Coloring (3D)")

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

wind_speed_mph = float(input("\nEnter wind speed (mph): "))
wind_dir_deg = float(input("Enter wind direction (0° = East, CCW positive): "))
print(f"\nWind: {wind_speed_mph} mph @ {wind_dir_deg}°\nIgniting...\n")

# GRID
N = 25
grid = np.zeros((N, N))
grid[N // 2, N // 2] = 1  # ignite center

X, Y = np.meshgrid(np.arange(N), np.arange(N))

# TERRAIN 
Z, dzdx_field, dzdy_field = get_terrain(terrain_type, X, Y)

#WIND VECTOR
wind_vec = get_wind_vector(wind_speed_mph, wind_dir_deg) * np.tanh(wind_speed_mph / 20.0)

#FIRE PARAMETERS 
timesteps = 20
slope_scale = 10
wind_scale = 6
k = 1.2
theta = 5.0

#3D VISUALIZATION SETUP
plt.ion()
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')


facecolors = np.full(X.shape + (4,), [0.0, 0.3, 0.0, 1.0])
terrain_surface = ax.plot_surface(
    X, Y, Z,                
    facecolors=facecolors,
    linewidth=0,
    antialiased=False,
    shade=False
)

# Sparse ticks for clarity
ax.set_xticks(np.arange(0, N, 5))
ax.set_xticklabels(np.arange(0, N, 5))
ax.set_yticks(np.arange(0, N, 5))
ax.set_yticklabels(np.arange(0, N, 5))


ax.set_xlabel("X (cols →)")
ax.set_ylabel("Y (rows ↓)")
ax.set_zlabel("Elevation")

# Fixed camera
ax.view_init(elev=60, azim=-60)

plt.show()
plt.pause(1)

# SIMULATION LOOP
for t in range(timesteps):
    next_grid = grid.copy()

    for row in range(N):  # rows = y
        for col in range(N):  # cols = x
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

    # Update facecolors
    facecolors[:, :, :] = [0.0, 0.3, 0.0, 1.0]  # reset terrain
    burning_cells = grid == 1
    facecolors[burning_cells] = [1.0, 0.0, 0.0, 1.0]  # fire = red

    # Remove old surface and redraw
    terrain_surface.remove()
    terrain_surface = ax.plot_surface(
        X, Y, Z,            
        facecolors=facecolors,
        linewidth=0,
        antialiased=False,
        shade=False
    )

    ax.set_title(f"Fire Spread – Step {t+1}")
    ax.set_zlim(Z.min(), Z.max() + 3)
    plt.draw()
    plt.pause(0.4)

plt.ioff()
plt.show()
print("\n3D Simulation complete.")