import matplotlib.pyplot as plt
import numpy as np

similar = np.random.normal(0.8, 0.05, 50)
dissimilar = np.random.normal(0.3, 0.05, 50)

plt.hist(similar, alpha=0.7, label="Similar")
plt.hist(dissimilar, alpha=0.7, label="Dissimilar")
plt.legend()
plt.title("CLIP Similarity Score Distribution")
plt.xlabel("Cosine Similarity")
plt.ylabel("Frequency")
plt.show()
