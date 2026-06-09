import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle


def train_and_save_model():
    data = pd.read_csv('gender_dataset.csv')
    X = data['name'].astype(str).str.strip().str.lower()
    y = data['gender'].astype(str).str.strip().str.title()

    vectorizer = CountVectorizer(analyzer='char_wb', ngram_range=(2, 4))
    X_vectorized = vectorizer.fit_transform(X)

    model = MultinomialNB()
    model.fit(X_vectorized, y)

    with open('model.pkl', 'wb') as model_file:
        pickle.dump(model, model_file)

    with open('vectorizer.pkl', 'wb') as vectorizer_file:
        pickle.dump(vectorizer, vectorizer_file)

    print('Model trained successfully and saved to model.pkl and vectorizer.pkl')


if __name__ == '__main__':
    train_and_save_model()
