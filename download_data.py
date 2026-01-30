import pandas as pd

# Titanic dataset URL
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

print(f"Downloading Titanic dataset from {url}...")

try:
    # Load the dataset
    df = pd.read_csv(url)

    # Save the dataset
    df.to_csv("titanic.csv", index=False)

    print("✅ Download complete! Saved as 'titanic.csv'")
    print(f"Data Shape: {df.shape}")
    print("\n--- Preview ---")
    print(df.head())

except Exception as e:
    print(f"❌ Error downloading data: {e}")