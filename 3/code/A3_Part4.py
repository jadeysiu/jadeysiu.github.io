from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


HERE = Path(__file__).resolve().parent
DATA_FILE = HERE.parent / "iris" / "iris.data"
IMG_DIR = HERE.parent / "images"
IMG_DIR.mkdir(exist_ok=True)

# Load the data (same as Parts 2 and 3)
raw = np.genfromtxt(DATA_FILE, delimiter=",", dtype=str)
raw = raw[raw[:, 0] != ""]
data = raw[:, :4].astype(float)
#
n, d = data.shape

# Centered data matrix X_c (d x n): each column is one centered sample (slide 114)
X_c = (data - data.mean(axis=0)).T

# Sample covariance with 1/n 
# @ = matrix multiplication
sigma = (X_c @ X_c.T) / n

# Eigenvalues of sigma, largest first (eigvalsh returns them smallest first)
lam = np.linalg.eigvalsh(sigma)[::-1]

# Frobenius norm relationship to variance proof
frob_sq = np.linalg.norm(X_c, "fro") ** 2
print("||X_c||_F^2 / n =", round(frob_sq / n, 4))
print("tr(sigma)       =", round(np.trace(sigma), 4))
print("sum(lambda_i)   =", round(np.sum(lam), 4))

# Fraction of variance
PC_share = lam / np.sum(lam)
running_total = np.cumsum(PC_share)

# Results summary
for PC in range(d):
    print(f"PC{PC+1}  lambda = {lam[PC]:.4f}   share = {100 * PC_share[PC]:.2f}%   cumulative = {100 * running_total[PC]:.2f}%")
print("Q1: r_2 =", round(100 * running_total[1], 2), "%")
print("Q2: PCs needed for 50%:", np.argmax(running_total >= 0.5) + 1)

# Plot variance results
fig, ax = plt.subplots(figsize=(6.5, 4.5))
pcs = np.arange(1, d + 1)
ax.bar(pcs, 100 * PC_share, color="blue", label="Individual PC")
ax.plot(pcs, 100 * running_total, marker="o", color="black", label="Cumulative $r_k$")
ax.axhline(50, color="red", linestyle="--", label="50%")
# Adds the cummulative percentages to each point
for k in range(d):
    ax.annotate(f"{100 * running_total[k]:.1f}%", (pcs[k], 100 * running_total[k]), textcoords="offset points", xytext=(0, 8), ha="center")

# Denotes each x value with its corresponding PC name
ax.set_xticks(pcs)
ax.set_xticklabels([f"PC{k}" for k in pcs])
ax.set_ylabel("Variance explained (%)")
ax.set_ylim(0, 110)
ax.set_title("Variance for principal component")
ax.legend()
fig.tight_layout()
fig.savefig(IMG_DIR / "P4_variance_explained.png", dpi=150)
plt.show()
