import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations

def euclidean_distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def compute_distance(cluster1, cluster2, method='single'):
    if method == 'single':
        return min(euclidean_distance(a, b) for a in cluster1 for b in cluster2)
    elif method == 'complete':
        return max(euclidean_distance(a, b) for a in cluster1 for b in cluster2)
    else:
        raise ValueError("Invalid method. Use 'single' or 'complete'.")

def hierarchical_clustering(data, method='single', k=2):
    clusters = [[point] for point in data]

    while len(clusters) > k:
        min_dist = float('inf')
        to_merge = (0, 0)
        for i, j in combinations(range(len(clusters)), 2):
            dist = compute_distance(clusters[i], clusters[j], method)
            if dist < min_dist:
                min_dist = dist
                to_merge = (i, j)

        i, j = to_merge
        merged = clusters[i] + clusters[j]
        new_clusters = [c for idx, c in enumerate(clusters) if idx not in (i, j)]
        new_clusters.append(merged)
        clusters = new_clusters

    return clusters

def visualize_clusters(clusters, title):
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan']
    plt.figure(figsize=(6, 6))
    for idx, cluster in enumerate(clusters):
        cluster = np.array(cluster)
        plt.scatter(cluster[:, 0], cluster[:, 1], c=colors[idx % len(colors)], label=f'Cluster {idx+1}')
    plt.title(title)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)
    plt.legend()
    plt.show()

data = [(1, 1), (2, 1), (1, 2), (5, 8), (8, 5), (8, 8)]
for method in ['single', 'complete']:
    clusters = hierarchical_clustering(data, method=method, k=2)
    visualize_clusters(clusters, f'Hierarchical Clustering ({method.capitalize()} Linkage)')
