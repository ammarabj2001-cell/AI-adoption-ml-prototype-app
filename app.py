import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
HERE = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(HERE, 'ai_adoption_model.pkl'))
scaler = joblib.load(os.path.join(HERE, 'scaler.pkl'))

FIELDS = [  # form name, model column, label, question
    ('trust', 'TRUST', 'Trust', 'Do people believe the AI is reliable?'),
    ('usefulness', 'PERCEIVED_USEFULNESS', 'Usefulness', 'Does it help them do better?'),
    ('ease_of_use', 'PERCEIVED_EASE_OF_USE', 'Ease of use', 'Is it effortless to use?'),
    ('risk', 'PERCEIVED_RISK', 'Perceived risk', 'How risky does it feel?'),
    ('fin_lit', 'FINANCIAL_LITERACY', 'Financial literacy', 'How well do they understand money?'),
    ('tech_awareness', 'TECHNICAL_AWARENESS', 'Technical awareness', 'How familiar are they with the tech?'),
]
COLS = [f[1] for f in FIELDS]
GRID = np.linspace(1, 5, 41).round(1)

def proba(rows):
    return model.predict_proba(scaler.transform(pd.DataFrame(rows, columns=COLS)))[:, 1]

@app.route('/')
def home():
    fields = [dict(name=n, label=l, hint=h, mean=round(float(m), 1), weight=round(float(w) * 100))
              for (n, _, l, h), m, w in zip(FIELDS, scaler.mean_, model.feature_importances_)]
    return render_template('index.html', fields=fields)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        x = [float(request.form[f[0]]) for f in FIELDS]
        if not all(1 <= v <= 5 for v in x):
            raise ValueError('Every score must be between 1 and 5.')
        rows = [x]
        for i in range(len(x)):
            for g in GRID:
                rows.append(x[:i] + [g] + x[i + 1:])
        p = proba(rows)
        curves = p[1:].reshape(len(x), len(GRID))
        moves = []
        for i, f in enumerate(FIELDS):
            best = curves[i].max()
            if best - p[0] > 0.005:
                options = GRID[curves[i] >= best - 1e-9]
                to = float(options[np.abs(options - x[i]).argmin()])
                moves.append(dict(name=f[0], label=f[2], start=x[i], to=to, prob=float(best)))
        moves.sort(key=lambda m: -m['prob'])
        return jsonify(success=True, probability=float(p[0]),
                       feasible=bool(model.predict(scaler.transform(pd.DataFrame([x], columns=COLS)))[0] == 1),
                       curves=curves.round(4).tolist(), moves=moves[:3])
    except (KeyError, ValueError) as e:
        return jsonify(success=False, error=str(e)), 400

if __name__ == '__main__':
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1')
