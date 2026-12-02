from pathlib import Path
import joblib
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from ballistics.train_model import train_model

def test_train_model_missing_dataset_raises(tmp_path: Path) -> None:
    """Raises FileNotFoundError when the input CSV does not exist."""
    missing_csv = tmp_path / 'missing.csv'
    model_path = tmp_path / 'model.pkl'

    with pytest.raises(FileNotFoundError):
        train_model(str(missing_csv), str(model_path))

def test_train_model_missing_columns_raises(tmp_path: Path) -> None:
    """Raises ValueError when required feature or label columns are missing."""
    bad_csv = tmp_path / 'bad_dataset.csv'
    pd.DataFrame({'dip': [110.0, 120.0], 'release': [160.0, 155.0]}).to_csv(bad_csv, index=False)
    model_path = tmp_path / 'model.pkl'

    with pytest.raises(ValueError, match='Missing required columns'):
        train_model(str(bad_csv), str(model_path))

def test_train_model_saves_valid_classifier(tmp_path: Path) -> None:
    """Trains a RandomForestClassifier on a valid CSV and saves a loadable model file."""
    dataset_path = tmp_path / 'dataset.csv'
    model_path = tmp_path / 'models' / 'model.pkl'

    rows = [
        {'dip': 105.0 + i, 'release': 165.0 + i * 0.5, 'is_good': 1}
        for i in range(10)
    ] + [
        {'dip': 145.0 + i, 'release': 125.0 + i * 0.5, 'is_good': 0}
        for i in range(10)
    ]
    pd.DataFrame(rows).to_csv(dataset_path, index=False)

    trained = train_model(str(dataset_path), str(model_path), test_size=0.25, random_state=42)

    assert isinstance(trained, RandomForestClassifier)
    assert model_path.is_file()

    loaded = joblib.load(model_path)
    assert isinstance(loaded, RandomForestClassifier)

    sample = pd.DataFrame([[110.0, 168.0]], columns=['dip', 'release'])
    prediction = loaded.predict(sample)[0]
    assert prediction in (0, 1)
