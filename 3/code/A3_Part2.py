from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DATA_FILE = HERE.parent / "iris" / "iris.data"  
IMG_DIR = HERE.parent / "images"                
IMG_DIR.mkdir(exist_ok=True)

# Reads all data into a table as a string
raw = np.genfromtxt(DATA_FILE, delimiter=",", dtype=str)
# Remove any blank trailing lines
raw = raw[raw[:, 0] != ""]
# Converts column indexes 0-3 as floating point from string
data = raw[:, :4].astype(float)
# Retains the last column index as text
labels = raw[:, 4]

fig, ax = plt.subplots(figsize=(6.5, 5))
# Returns 3 different species and loops through each
for species in np.unique(labels):
    # True for rows that are the current species, False otherwise
    is_species = labels == species
    ax.scatter(data[is_species, 2], data[is_species, 3], label=species, linewidth=0.4)

# Plot the results
ax.set_xlabel("Petal length (cm)")
ax.set_ylabel("Petal width (cm)")
ax.set_title("2D marginal: Petal length vs Petal width")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(IMG_DIR / "P2_petal_2d.png", dpi=150)
plt.show()
