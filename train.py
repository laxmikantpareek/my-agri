"""Train and evaluate the crop classifier on a stratified holdout split."""
from pathlib import Path
import argparse
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']


def train(dataset=ROOT / 'data' / 'Crop_recommendation.csv', output=ROOT / 'models'):
    dataset, output = Path(dataset), Path(output)
    df = pd.read_csv(dataset)
    missing = set(FEATURES + ['label']) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    df = df[FEATURES + ['label']].copy()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['label'] = df['label'].astype('string').str.strip().str.lower()
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df['label'] != '']
    if df['label'].nunique() < 2 or df['label'].value_counts().min() < 2:
        raise ValueError('At least two classes with two valid rows each are required.')
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df['label'], test_size=0.2, random_state=42, stratify=df['label'])
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight='balanced')
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    labels = list(model.classes_)
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    metrics = {
        'accuracy': accuracy_score(y_test, predictions),
        'precision_macro': precision_score(y_test, predictions, average='macro', zero_division=0),
        'recall_macro': recall_score(y_test, predictions, average='macro', zero_division=0),
        'train_rows': len(X_train), 'test_rows': len(X_test), 'usable_rows': len(df),
        'labels': labels, 'confusion_matrix': matrix.tolist(),
        'classification_report': classification_report(y_test, predictions, output_dict=True, zero_division=0),
        'dataset_sha256': hashlib.sha256(dataset.read_bytes()).hexdigest(),
        'sklearn_version': sklearn.__version__, 'split': '80/20 stratified; random_state=42',
    }
    # These summaries are descriptive, not agronomic advice, and use training rows only.
    train_df = X_train.copy()
    train_df['label'] = y_train
    crop_stats = {}
    for label, group in train_df.groupby('label'):
        crop_stats[str(label)] = {col: {'min': float(group[col].min()), 'max': float(group[col].max()), 'median': float(group[col].median())} for col in FEATURES}
    ranges = {c: {'min': float(X_train[c].min()), 'max': float(X_train[c].max())} for c in FEATURES}
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': model, 'features': FEATURES, 'crop_stats': crop_stats, 'training_ranges': ranges, 'sklearn_version': sklearn.__version__}, output / 'crop_model.joblib')
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    pd.DataFrame(matrix, index=labels, columns=labels).rename_axis('actual / predicted').to_csv(output / 'confusion_matrix.csv')
    print(f"Accuracy: {metrics['accuracy']:.4f} | Macro precision: {metrics['precision_macro']:.4f} | Macro recall: {metrics['recall_macro']:.4f}")
    print(f"Holdout: {len(X_test)} rows; confusion matrix: {output / 'confusion_matrix.csv'}")
    print(pd.DataFrame(matrix, index=labels, columns=labels).to_string())
    return metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data' / 'Crop_recommendation.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'models')
    args = parser.parse_args()
    train(args.dataset, args.output)
