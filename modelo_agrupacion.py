import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
np.random.seed(42)
df = pd.DataFrame({'inclinacion_grados': np.random.uniform(0, 45, 500), 'parpadeo_ppm': np.random.uniform(5, 30, 500), 'ojos_cerrados_ms': np.random.uniform(200, 4000, 500), 'hora': np.random.randint(0, 24, 500)})
df.to_csv('dataset_somnolencia_simulado.csv', index=False)
df_scaled = StandardScaler().fit_transform(df)
pca = PCA(n_components=2)
df_pca = pd.DataFrame(pca.fit_transform(df_scaled), columns=['C1', 'C2'])
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_pca['Cluster'] = kmeans.fit_predict(df_scaled)
plt.figure(figsize=(10, 6))
sns.scatterplot(x='C1', y='C2', hue='Cluster', palette=['#2ecc71', '#f39c12', '#e74c3c'], data=df_pca, s=100)
plt.scatter(pca.transform(kmeans.cluster_centers_)[:, 0], pca.transform(kmeans.cluster_centers_)[:, 1], c='black', s=200, marker='X')
plt.savefig('grafica_clusters.png', dpi=150)
