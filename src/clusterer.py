from sklearn.cluster import AgglomerativeClustering
import numpy as np

def perform_clustering(embeddings, distance_threshold=0.4):
    """
    Groups articles into events using Agglomerative Clustering.
    """
    print(f"Analyzing mathematical patterns in {len(embeddings)} articles...")
    
    # We use 'cosine' distance because it's the standard for text similarity
    model = AgglomerativeClustering(
        n_clusters=None, 
        distance_threshold=distance_threshold, 
        metric='cosine', 
        linkage='average'
    )
    
    cluster_labels = model.fit_predict(embeddings)
    unique_events = len(set(cluster_labels))
    
    print(f"AI has identified {unique_events} distinct news events.")
    return cluster_labels