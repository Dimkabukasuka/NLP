import os
import pandas as pd
import urllib.request
import zipfile

DATA_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
DATA_DIR = "data/imdb_full"

# Download and extract the dataset
def download_and_extract():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)
    archive_path = os.path.join(DATA_DIR, "aclImdb_v1.tar.gz")
    if not os.path.exists(archive_path):
        print("Скачивание датасета IMDb...")
        urllib.request.urlretrieve(DATA_URL, archive_path)
        print("Распаковка архива...")
        import tarfile
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=DATA_DIR)
        print("Готово!")
    else:
        print("Архив уже скачан.")

def create_csv_from_imdb():
    base_path = os.path.join(DATA_DIR, "aclImdb")
    reviews = []
    for split in ["train", "test"]:
        for sentiment in ["pos", "neg"]:
            dir_path = os.path.join(base_path, split, sentiment)
            for fname in os.listdir(dir_path):
                if fname.endswith(".txt"):
                    with open(os.path.join(dir_path, fname), encoding="utf-8") as f:
                        text = f.read().replace("\n", " ").strip()
                        reviews.append({"review": text, "sentiment": "positive" if sentiment == "pos" else "negative"})
    df = pd.DataFrame(reviews)
    df.to_csv(os.path.join(DATA_DIR, "imdb_full.csv"), index=False)
    print(f"Сохранено {len(df)} отзывов в imdb_full.csv")

if __name__ == "__main__":
    download_and_extract()
    create_csv_from_imdb()
