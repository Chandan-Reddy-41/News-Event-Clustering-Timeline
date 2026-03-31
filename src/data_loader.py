import pandas as pd
import os

def load_news_data(file_path, target_year=2022):
    """
    Specifically configured for the News Category Dataset (Kaggle).
    Now accepts target_year as a parameter.
    """
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found. Please put the dataset in the /data folder.")
        return None

    # 1. Load the dataset 
    try:
        # lines=True is required for the specific Kaggle JSON format
        df = pd.read_json(file_path, lines=True)
    except Exception:
        # Fallback in case the user converted it to CSV
        df = pd.read_csv(file_path)

    # 2. This line removes exact duplicate headlines
    df = df.drop_duplicates(subset=['headline']).reset_index(drop=True)
    
    # 2. Data Cleaning
    df = df.dropna(subset=['headline', 'date'])
    df['date'] = pd.to_datetime(df['date'])
    
    # 3. Feature Engineering: The "Full Context" column
    # Using .get() prevents crashes if 'short_description' is missing
    df['full_content'] = df['headline'] + " " + df.get('short_description', '')
    
    # 4. Filter by Year
    # We use the 'target_year' variable here instead of hardcoding '2022'
    df = df[df['date'].dt.year == target_year].reset_index(drop=True)
    
    print(f"Successfully loaded {len(df)} articles from the year {target_year}.")
    return df

if __name__ == "__main__":
    # Test block
    path = "data/News_Category_Dataset_v3.json" 
    
    # You can now easily change the year here when testing!
    test_df = load_news_data(path, target_year=2022)
    
    if test_df is not None:
        print(test_df[['date', 'headline']].head())