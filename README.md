# News Event Clustering & Timeline Construction

## 📌 Project Overview
This project uses state-of-the-art NLP (Natural Language Processing) to automatically group news articles into distinct "events" and visualize their progression over time.

## 🛠️ Technical Architecture
1. **Data Loading**: Processes the Kaggle News Category Dataset, filtering for the year 2022 to focus on major global events.
2. **Feature Engineering**: Combines headlines and short descriptions to provide the AI with full context.
3. **Embeddings (The Math)**: Uses the `all-MiniLM-L6-v2` Transformer model to convert text into 384-dimensional vectors.
4. **Clustering**: Employs **Agglomerative Clustering** with **Cosine Similarity**. 
   - *Logic*: If two articles have a cosine distance < 0.4, they are linked as the same event.
5. **Timeline Construction**: Generates chronological scatter plots showing the evolution of specific stories (e.g., Hurricane Fiona).

## 🚀 How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the pipeline: `python main.py`
3. View results in: `/results` and `data/final_news_clusters.csv`