import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram

data = pd.DataFrame({'X': [1, 1.5, 5, 8, 1, 9],
    'Y': [2, 1.8, 8, 8, 0.6, 11]})
 
clust = AgglomerativeClustering(n_clusters = 5, linkage = 'ward', metric = 'euclidean')
clust1 = clust.fit_predict(data)

#visualise 
sns.scatterplot(data, x=X, y=Y, hue='cluster', size=100, palette='set1')
plt.title(clusters)
plt.show()

#visualise using dendrogram
# Step 1: Perform hierarchical clustering
linked = linkage(data[['X', 'Y']], method='ward')

# Step 2: Plot the dendrogram
plt.figure(figsize=(6,4))
dendrogram(linked, labels=['A','B','C','D','E','F'])
plt.title("Dendrogram - Agglomerative Clustering")
plt.xlabel("Points")
plt.ylabel("Distance")
plt.show()