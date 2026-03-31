import os
import pandas as pd
import joblib
from src.data_loader import load_news_data
from src.embedder import generate_embeddings
from src.clusterer import perform_clustering
from src.visualizer import plot_event_timeline

def run_pipeline():
    # This finds the folder where main.py actually lives
    base_path = os.path.dirname(os.path.abspath(__file__))
    
    # This builds the path correctly regardless of where you run it from
    path = os.path.join(base_path, "data", "News_Category_Dataset_v3.json")
    target_year = 2022
    df = load_news_data(path, target_year=target_year)
    
    if df is not None:
        # 2. GENERATE/LOAD EMBEDDINGS
        # To save time, load the math vectors already created!
        # A better way to name saved files
        embedding_path = f'models/news_embeddings_{target_year}.joblib'

        if os.path.exists(embedding_path):
            print("Loading existing math vectors from memory...")
            embeddings = joblib.load(embedding_path)
        else:
            # If no saved file, generate them and SAVE them
            embeddings = generate_embeddings(df['full_content'].tolist())
            os.makedirs('models', exist_ok=True)
            joblib.dump(embeddings, embedding_path)
            print(f"Saved embeddings to {embedding_path}")
        
        # 3. CLUSTER (GROUP INTO EVENTS)
        print("\n--- Starting Phase 3: Event Clustering ---")
        df['cluster'] = perform_clustering(embeddings, distance_threshold=0.4)
        
        # 4. SHOW THE RESULTS
        print("\n--- TOP 5 DISCOVERED EVENTS ---")
        # Find clusters with more than 3 articles to see "Major Events"
        top_events = df['cluster'].value_counts()
        top_events = top_events[top_events > 3].head(5)
        
        for cluster_id, count in top_events.items():
            print(f"\nEVENT ID {cluster_id}: ({count} related articles found)")
            # Show the headlines grouped in this event
            headlines = df[df['cluster'] == cluster_id]['headline'].head(4).values
            for h in headlines:
                print(f" ➔ {h}")

        # 5. SAVE FINAL RESULT
        df.to_csv('data/final_news_clusters.csv', index=False)
        print("\nDONE! Open 'data/final_news_clusters.csv' to see all groupings.")
        return df
    return None

if __name__ == "__main__":
    # Execute the pipeline
    df_result = run_pipeline()
    
    if df_result is not None:
        print("\n--- PHASE 4: VISUALIZATION ---")
        
        # PRO UPGRADE: Automatically find the Event ID with the most articles
        # .value_counts() sorts them from highest to lowest, .index[0] grabs the top ID
        biggest_event_id = df_result['cluster'].value_counts().index[0]
        
        print(f"Automatically visualizing the biggest event (ID: {biggest_event_id})...")
        plot_event_timeline(df_result, biggest_event_id)