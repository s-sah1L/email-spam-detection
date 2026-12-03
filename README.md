# Email Spam Detector (Flask + scikit-learn)

## Structure
```
spam-detector/
├── app.py              # Flask app (web page + /api/predict)
├── train_model.py      # trains TF-IDF + Naive Bayes, saves model
├── requirements.txt
├── data/spam.csv       # small sample dataset (label,text)
├── model/              # spam_model.joblib is created here
├── templates/index.html
└── static/style.css
```

## Run
```
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train_model.py           # optional; app.py trains automatically if no model exists
python app.py
```
Open http://127.0.0.1:5000

## API
```
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "You won a free prize, click here"}'
```

## Better accuracy
The bundled dataset is tiny (40 rows) so results are only a demo. Download the
"SMS Spam Collection" (Kaggle) or an email spam dataset, save it as `data/spam.csv`
(columns `label,text`, or Kaggle's `v1,v2`), delete `model/spam_model.joblib`,
and run `python train_model.py` again.
