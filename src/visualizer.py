import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def plot_event_timeline(df, cluster_id):
    """
    Creates a chronological timeline for a specific event cluster.
    """
    # Filter data for the specific event
    event_data = df[df['cluster'] == cluster_id].sort_values('date')
    
    if event_data.empty:
        print(f"No data found for Event ID {cluster_id}")
        return

    print(f"Generating timeline for Event ID {cluster_id}...")

    plt.figure(figsize=(12, 6))
    
    # Create a simple scatter plot over time
    sns.scatterplot(data=event_data, x='date', y=[1]*len(event_data), 
                    s=200, color='teal', marker='o')

    # Annotate each point with the headline
    for i, row in event_data.iterrows():
        # Shorten headline for display
        label = (row['headline'][:40] + '..') if len(row['headline']) > 40 else row['headline']
        plt.text(row['date'], 1.02, label, rotation=45, ha='left', fontsize=9)

    plt.title(f"Evolution of Event ID {cluster_id}", fontsize=15)
    plt.ylim(0.95, 1.2)
    plt.xlabel("Timeline", fontsize=12)
    plt.yticks([]) # Hide Y axis
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    
    # Save the chart
    os.makedirs('results', exist_ok=True)
    save_path = f"results/event_{cluster_id}_timeline.png"
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Timeline chart saved to: {save_path}")
    plt.show()