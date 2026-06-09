import csv
import os
import pickle
from flask import Flask, render_template, request

MODEL_PATH = 'model.pkl'
VECTORIZER_PATH = 'vectorizer.pkl'
DATA_PATH = 'gender_dataset.csv'
app = Flask(__name__)
model = None
vectorizer = None
MODEL_MTIME = None
VECTORIZER_MTIME = None
GENDER_MAP = {}


def load_dataset_labels():
    global GENDER_MAP
    if not GENDER_MAP and os.path.exists(DATA_PATH):
        with open(DATA_PATH, newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                name = str(row.get('name', '')).strip().lower()
                gender = str(row.get('gender', '')).strip().title()
                if name and gender:
                    GENDER_MAP[name] = gender


def load_model():
    global model, vectorizer, MODEL_MTIME, VECTORIZER_MTIME
    load_dataset_labels()

    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            'Model files not found. Run python train_model.py first to create model.pkl and vectorizer.pkl.'
        )

    current_model_mtime = os.path.getmtime(MODEL_PATH)
    current_vectorizer_mtime = os.path.getmtime(VECTORIZER_PATH)
    should_reload = (
        model is None or
        vectorizer is None or
        MODEL_MTIME != current_model_mtime or
        VECTORIZER_MTIME != current_vectorizer_mtime
    )

    if should_reload:
        with open(MODEL_PATH, 'rb') as model_file:
            model = pickle.load(model_file)
        with open(VECTORIZER_PATH, 'rb') as vectorizer_file:
            vectorizer = pickle.load(vectorizer_file)
        MODEL_MTIME = current_model_mtime
        VECTORIZER_MTIME = current_vectorizer_mtime


def rule_based_prediction(name_lower):
    if name_lower in GENDER_MAP:
        return GENDER_MAP[name_lower]

    female_suffixes = (
        'a', 'i', 'e', 'ya', 'ia', 'na', 'sha', 'ta', 'ra', 'ja', 'ma', 'ni', 'li', 'vi'
    )
    male_suffixes = (
        'sh', 'esh', 'an', 'am', 'ar', 'in', 'it', 'ik', 'aj', 'av', 'us', 'el', 'on', 'an', 'ish'
    )
    male_exceptions = {
        'ravi', 'sai', 'kiran', 'arjun', 'rahul', 'vikram', 'ramesh', 'rohan', 'kumar', 'amit'
    }
    strong_female_suffixes = ('ia', 'ya', 'na', 'sha', 'ita', 'ini', 'ika', 'ini', 'iya')

    if any(name_lower.endswith(suffix) for suffix in strong_female_suffixes) and name_lower not in male_exceptions:
        return 'Female'
    if any(name_lower.endswith(suffix) for suffix in female_suffixes) and name_lower not in male_exceptions:
        return 'Female'
    if any(name_lower.endswith(suffix) for suffix in male_suffixes):
        return 'Male'
    return None


@app.route('/', methods=['GET'])
def home():
    return render_template('index.html', prediction=None, name=None)


@app.route('/predict', methods=['POST'])
def predict():
    load_model()
    name = request.form.get('name', '').strip()
    prediction = None

    if name:
        normalized_name = name.lower()
        prediction = rule_based_prediction(normalized_name)
        if prediction is None:
            features = vectorizer.transform([normalized_name])
            prediction = model.predict(features)[0]

    return render_template('index.html', prediction=prediction, name=name)


if __name__ == '__main__':
    app.run(debug=True)
