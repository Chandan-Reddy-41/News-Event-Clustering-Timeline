from sentence_transformers import SentenceTransformer

# Load the model once globally
# This is where VS Code might show a warning if the library isn't indexed yet
print("Loading AI Model (MiniLM)...")
MODEL = SentenceTransformer('all-MiniLM-L6-v2')

def generate_embeddings(text_list):
    """
    Turns headlines + descriptions into math vectors.
    """
    print(f"Converting {len(text_list)} articles to math...")
    return MODEL.encode(text_list, show_progress_bar=True)

if __name__ == "__main__":
    test_data = ["Global markets are rising", "New AI technology released"]
    vectors = generate_embeddings(test_data)
    print(f"Success! Vector shape: {vectors.shape}")