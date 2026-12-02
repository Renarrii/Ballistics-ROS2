import argparse
import os
from typing import List, Optional
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

REQUIRED_COLUMNS = {'dip', 'release', 'is_good'}

def train_model(
    dataset_path: str,
    model_path: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Loads a CSV dataset, trains a RandomForestClassifier, prints metrics, and saves the model."""
    if not os.path.isfile(dataset_path):
        raise FileNotFoundError(f'Dataset file not found: {dataset_path}')

    df = pd.read_csv(dataset_path)
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f'Missing required columns: {sorted(missing_cols)}')

    X = df[['dip', 'release']]
    y = df['is_good']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_split=5,
        class_weight='balanced',
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')
    print('Confusion Matrix:')
    print(confusion_matrix(y_test, y_pred))
    print('Classification Report:')
    print(classification_report(y_test, y_pred))

    parent_dir = os.path.dirname(model_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    joblib.dump(model, model_path)
    print(f'Model saved: {model_path}')

    return model

def main(args: Optional[List[str]] = None) -> None:
    """CLI entry point for training the shot classification model."""
    parser = argparse.ArgumentParser(description='Train basketball shot RandomForest model.')
    parser.add_argument('--dataset', default='/ros2_ws/dataset.csv', help='Path to input CSV dataset.')
    parser.add_argument('--output', default='/ros2_ws/model.pkl', help='Path to save trained model.')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test split fraction.')
    parser.add_argument('--random-state', type=int, default=42, help='Random seed.')
    parsed = parser.parse_args(args)

    train_model(
        dataset_path=parsed.dataset,
        model_path=parsed.output,
        test_size=parsed.test_size,
        random_state=parsed.random_state,
    )

if __name__ == '__main__':
    main()
