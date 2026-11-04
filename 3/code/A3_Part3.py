from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


HERE = Path(__file__).resolve().parent
DATA_FILE = HERE.parent / "iris" / "iris.data"
IMG_DIR = HERE.parent / "images"
IMG_DIR.mkdir(exist_ok=True)

# Load the data (same as Part 2)
raw = np.genfromtxt(DATA_FILE, delimiter=",", dtype=str)
raw = raw[raw[:, 0] != ""]
data = raw[:, :4].astype(float)
labels = raw[:, 4]
features = ["Sepal length", "Sepal width", "Petal length", "Petal width"]

# Keep the 4 features to their original scale.
pca = PCA(n_components=4)
scores = pca.fit_transform(data) 

# Print the vectors that describe each PCA axis
for i in range(4):
    # Direction
    vec = pca.components_[i]
    # Eigenvalue
    var = pca.explained_variance_[i]
    print("PC", i + 1, np.round(vec, 4), round(var, 4))

# 1D (PC1)
fig, ax = plt.subplots(figsize=(8, 3.5))
bins = np.linspace(scores[:, 0].min(), scores[:, 0].max(), 30)
for species in np.unique(labels):
    # True for rows that are the current species, False otherwise
    is_species = labels == species
    ax.hist(scores[is_species, 0], bins=bins, label=species)

ax.set_xlabel("PC1")
ax.set_ylabel("Count")
ax.set_title("Iris projected onto the major axis (PC1)")
ax.legend()
fig.tight_layout()
fig.savefig(IMG_DIR / "P3_pca_1d.png", dpi=150)

# 2D (PC1, PC2)
fig, ax = plt.subplots(figsize=(6.5, 5))
for species in np.unique(labels):
    is_species = labels == species
    ax.scatter(scores[is_species, 0], scores[is_species, 1], label=species, linewidth=0.4)

ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("Iris projected onto the top 2 PCs")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(IMG_DIR / "P3_pca_2d.png", dpi=150)

# 3D (PC1, PC2, PC3)
fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(projection="3d")
for species in np.unique(labels):
    is_species = labels == species
    ax.scatter(scores[is_species, 0], scores[is_species, 1], scores[is_species, 2], label=species, linewidth=0.4)

ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
ax.set_title("Iris projected onto the top 3 PCs")
ax.legend()
fig.tight_layout()
fig.savefig(IMG_DIR / "P3_pca_3d.png", dpi=150)
plt.show()
