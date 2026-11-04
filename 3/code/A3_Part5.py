from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import Isomap
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score


HERE = Path(__file__).resolve().parent
DATA_FILE = HERE.parent / "iris" / "iris.data"
IMG_DIR = HERE.parent / "images"
IMG_DIR.mkdir(exist_ok=True)

# Load the data (same as Parts 2-4)
raw = np.genfromtxt(DATA_FILE, delimiter=",", dtype=str)
raw = raw[raw[:, 0] != ""]
data = raw[:, :4].astype(float)
labels = raw[:, 4]

# ISOMAP with 3 nearest neighbours, reduced to 2 dimensions
isomap = Isomap(n_neighbors=3, n_components=2)
iso_scores = isomap.fit_transform(data)

# PCA to 2 dimensions, for comparison (same as Part 3)
pca_scores = PCA(n_components=2).fit_transform(data)

# Plot PCA and ISOMAP 
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, scores, title in [(axes[0], pca_scores, "PCA (first 2 PCs)"), (axes[1], iso_scores, "ISOMAP (k = 3 neighbours)")]:
    for species in np.unique(labels):
        is_species = labels == species
        ax.scatter(scores[is_species, 0], scores[is_species, 1], label=species,linewidth=0.4)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(IMG_DIR / "P5_isomap_vs_pca.png", dpi=150)
plt.show()

# Check for classification accuracy
knn = KNeighborsClassifier(n_neighbors=5)
pca_acc = cross_val_score(knn, pca_scores, labels, cv=10)
iso_acc = cross_val_score(knn, iso_scores, labels, cv=10)
print(f"PCA accuracy:    {pca_acc.mean():.3f} ± {pca_acc.std():.3f}")
print(f"ISOMAP accuracy: {iso_acc.mean():.3f} ± {iso_acc.std():.3f}")