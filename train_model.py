import os, json, numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from features import extract, synth_signal

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data', 'eeg_ai_dataset.csv')
OUT = os.path.join(BASE, 'model')
MODEL_PATH, META_PATH, TEST_PATH = [os.path.join(OUT, n) for n in ('rf_model.pkl', 'meta.json', 'test.csv')]

def load_dataset():
    if os.path.exists(DATA):
        df = pd.read_csv(DATA)
        if df['label'].dtype == object:
            df['label'] = df['label'].str.lower().isin(['seizure', '1', 'true']).astype(int)
        return df, False
    rng = np.random.default_rng(7)
    rows = []
    for i in range(1500):
        y = int(rng.random() < 0.3)
        rows.append({'id': i, **extract(synth_signal(y, i)), 'label': y})
    return pd.DataFrame(rows), True

def train():
    os.makedirs(OUT, exist_ok=True)
    df, demo = load_dataset()
    if 'id' not in df: df.insert(0, 'id', range(len(df)))
    feats = [c for c in df.select_dtypes('number').columns if c not in ('label', 'id', 'segment')]
    tr, te = train_test_split(df, test_size=0.25, stratify=df['label'], random_state=42)
    clf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
    clf.fit(tr[feats], tr['label'])
    pred = clf.predict(te[feats])
    y = te['label']
    meta = {'demo': demo, 'features': feats, 'n_train': len(tr), 'n_test': len(te),
            'metrics': {'accuracy': accuracy_score(y, pred), 'precision': precision_score(y, pred, zero_division=0),
                        'recall': recall_score(y, pred, zero_division=0), 'f1': f1_score(y, pred, zero_division=0)},
            'confusion': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            'importance': sorted(zip(feats, clf.feature_importances_.round(4).tolist()), key=lambda a: -a[1])}
    joblib.dump(clf, MODEL_PATH)
    json.dump(meta, open(META_PATH, 'w'))
    te.to_csv(TEST_PATH, index=False)
    return meta

if __name__ == '__main__':
    print(train()['metrics'])
