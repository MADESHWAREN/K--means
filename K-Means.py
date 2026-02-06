import numpy as np
import matplotlib.pyplot as plt

##Generate Synthetic 2D Dataset (4 clusters) 

def generate_data():
    np.random.seed(42)

    cluster_1 = np.random.randn(100, 2) + np.array([2, 2])
    cluster_2 = np.random.randn(100, 2) + np.array([-2, -2])
    cluster_3 = np.random.randn(100, 2) + np.array([2, -2])
    cluster_4 = np.random.randn(100, 2) + np.array([-2, 2])

    data = np.vstack((cluster_1, cluster_2, cluster_3, cluster_4))
    return data

## K-Means Implementation From Scratch (NumPy only)

class KMeansFromScratch:
    def __init__(self, k, max_iters=100):
        self.k = k
        self.max_iters = max_iters

    def initialize_centroids(self, X):
        random_idx = np.random.choice(len(X), self.k, replace=False)
        return X[random_idx]

    def assign_clusters(self, X, centroids):
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        return np.argmin(distances, axis=1)

    def update_centroids(self, X, labels):
        return np.array([X[labels == i].mean(axis=0) for i in range(self.k)])

    def fit(self, X):
        self.centroids = self.initialize_centroids(X)

        for _ in range(self.max_iters):
            self.labels = self.assign_clusters(X, self.centroids)
            new_centroids = self.update_centroids(X, self.labels)

            if np.allclose(self.centroids, new_centroids):
                break

            self.centroids = new_centroids

        return self.labels, self.centroids

    def sse(self, X):
        total_sse = 0
        for i in range(self.k):
            cluster_points = X[self.labels == i]
            total_sse += np.sum((cluster_points - self.centroids[i]) ** 2)
        return total_sse

##Elbow Method (K = 2 to 7)
data = generate_data()
sse_values = []

K_range = range(2, 8)

for k in K_range:
    kmeans = KMeansFromScratch(k)
    kmeans.fit(data)
    sse_values.append(kmeans.sse(data))

plt.plot(K_range, sse_values, marker='o')
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Sum of Squared Errors (SSE)")
plt.title("Elbow Method for Optimal K")
plt.show()

##Silhouette Score (Custom Implementation)
def silhouette_score(X, labels):
    unique_labels = np.unique(labels)
    silhouette_values = []

    for i in range(len(X)):
        same_cluster = X[labels == labels[i]]
        other_clusters = [X[labels == l] for l in unique_labels if l != labels[i]]

        a = np.mean(np.linalg.norm(same_cluster - X[i], axis=1))
        b = min([np.mean(np.linalg.norm(cluster - X[i], axis=1)) for cluster in other_clusters])

        silhouette_values.append((b - a) / max(a, b))

    return np.mean(silhouette_values)

##Validate with Optimal K = 4 (5 Random Initializations)
silhouette_scores = []

for i in range(5):
    kmeans = KMeansFromScratch(4)
    labels, centroids = kmeans.fit(data)
    score = silhouette_score(data, labels)
    silhouette_scores.append(score)

print("Silhouette Scores from 5 runs:", silhouette_scores)
print("Average Silhouette Score:", np.mean(silhouette_scores))

##Final Cluster Visualization
plt.scatter(data[:, 0], data[:, 1], c=labels, cmap='viridis')
plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200)
plt.title("Final K-Means Clustering Result (K=4)")
plt.show()
