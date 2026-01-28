import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import os
# Визуализация
import matplotlib.pyplot as plt
import seaborn as sns
# ...existing code...
# Импорт NLTK и загрузка ресурсов
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

# Загрузка ресурсов NLTK (однократно)
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')

# Использовать полный IMDb датасет, если он есть, иначе sample
full_imdb_path = os.path.join('data', 'imdb_full', 'imdb_full.csv')
sample_path = os.path.join('data', 'imdb_sample.csv')
if os.path.exists(full_imdb_path):
    print('Загружается полный IMDb датасет...')
    df = pd.read_csv(full_imdb_path)
else:
    print('Загружается sample IMDb датасет...')
    df = pd.read_csv(sample_path)

# Визуализация распределения классов
plt.figure(figsize=(5,3))
sns.countplot(x=df['sentiment'])
plt.title('Распределение классов')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# Продвинутая предобработка текста
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()

def preprocess_text(text):
    text = str(text).lower()
    # Удаление спецсимволов и цифр
    text = re.sub(r'[^a-z\s]', '', text)
    # Токенизация
    tokens = text.split()
    # Удаление стоп-слов
    tokens = [w for w in tokens if w not in stop_words]
    # Лемматизация и стемминг
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    tokens = [stemmer.stem(w) for w in tokens]
    return ' '.join(tokens)

df['review'] = df['review'].apply(preprocess_text)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['review'], df['sentiment'], test_size=0.2, random_state=42, stratify=df['sentiment']
)

# Vectorization
vectorizer = TfidfVectorizer(max_features=20000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model training
model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)

# Evaluation
y_pred = model.predict(X_test_vec)
print('Accuracy:', accuracy_score(y_test, y_pred))
print('\nClassification Report:\n', classification_report(y_test, y_pred))

# Example prediction
example = ["This movie was amazing, I enjoyed every minute!"]
example_proc = [preprocess_text(e) for e in example]
example_vec = vectorizer.transform(example_proc)
pred = model.predict(example_vec)
print(f'Example review: "{example[0]}"')
print(f'Predicted sentiment: {pred[0]}')

# Confusion matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred, labels=['positive', 'negative'])
plt.figure(figsize=(4,3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['positive','negative'], yticklabels=['positive','negative'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.show()

# Важность признаков (top words)
def plot_top_features(vectorizer, model, n=15):
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    top_pos = coefs.argsort()[-n:][::-1]
    top_neg = coefs.argsort()[:n]
    plt.figure(figsize=(10,4))
    plt.barh([feature_names[i] for i in top_pos], coefs[top_pos], color='green')
    plt.barh([feature_names[i] for i in top_neg], coefs[top_neg], color='red')
    plt.title('Top words by importance (green=positive, red=negative)')
    plt.xlabel('Coefficient')
    plt.tight_layout()
    plt.show()

plot_top_features(vectorizer, model, n=15)
