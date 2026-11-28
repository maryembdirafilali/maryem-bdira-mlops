"""Tests unitaires de model_pipeline.py.

Pour chaque fonction : un cas normal et au moins un cas limite.
Les tests utilisent un petit CSV factice (meme colonnes que Churn_Modelling.csv)
et des dossiers temporaires : ils n'ecrasent ni ton modele ni ton scaler.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)

N_ROWS = 200
# colonnes restantes apres prepare_data : CreditScore, Gender, Age, Tenure,
# Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
N_FEATURES = 9


def make_churn_dataframe(n=N_ROWS, seed=0):
    """Petit jeu de donnees factice au format de Churn_Modelling.csv."""
    rng = np.random.RandomState(seed)
    return pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(15000000, 15000000 + n),
            "Surname": ["Test"] * n,
            "CreditScore": rng.randint(350, 850, n),
            "Geography": rng.choice(["France", "Spain", "Germany"], n),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.randint(18, 90, n),
            "Tenure": rng.randint(0, 11, n),
            "Balance": rng.uniform(0, 200000, n),
            "NumOfProducts": rng.randint(1, 5, n),
            "HasCrCard": rng.randint(0, 2, n),
            "IsActiveMember": rng.randint(0, 2, n),
            "EstimatedSalary": rng.uniform(10000, 200000, n),
            "Exited": rng.randint(0, 2, n),
        }
    )


class FixedModel:
    """Faux modele qui renvoie toujours les reponses qu'on lui donne."""

    def __init__(self, answers):
        self.answers = answers

    def predict(self, features):
        return self.answers


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "churn.csv"
    make_churn_dataframe().to_csv(path, index=False)
    return str(path)


@pytest.fixture
def data(csv_path, tmp_path, monkeypatch):
    # prepare_data ecrit scaler.joblib dans le dossier courant : on isole
    monkeypatch.chdir(tmp_path)
    return prepare_data(csv_path)


@pytest.fixture
def model(data):
    x_train, _, y_train, _ = data
    return train_model(x_train, y_train)


@pytest.fixture
def model_file(model, tmp_path):
    path = str(tmp_path / "model.joblib")
    save_model(model, path)
    return path


# ------------------------------------------------------------ prepare_data
def test_prepare_data_normal(data, tmp_path):
    x_train, x_test, y_train, y_test = data
    assert x_train.shape == (160, N_FEATURES)  # 80 % de 200 lignes
    assert x_test.shape == (40, N_FEATURES)  # 20 % de 200 lignes
    assert len(y_train) == 160 and len(y_test) == 40
    # les donnees d'entrainement sont centrees par le StandardScaler
    assert np.allclose(x_train.mean(axis=0), 0, atol=1e-6)
    assert np.isfinite(x_train).all() and np.isfinite(x_test).all()
    assert (tmp_path / "scaler.joblib").exists()


def test_prepare_data_edge_missing_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


def test_prepare_data_edge_drops_rows_with_missing_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = make_churn_dataframe()
    df.loc[0, "CreditScore"] = np.nan  # une ligne incomplete
    path = tmp_path / "with_nan.csv"
    df.to_csv(path, index=False)
    x_train, x_test, _, _ = prepare_data(str(path))
    assert len(x_train) + len(x_test) == N_ROWS - 1


# ------------------------------------------------------------- train_model
def test_train_model_normal(model, data):
    _, x_test, _, _ = data
    assert isinstance(model, RandomForestClassifier)
    assert len(model.estimators_) == 100
    assert len(model.predict(x_test)) == len(x_test)


def test_train_model_edge_empty_data(data):
    x_train, _, y_train, _ = data
    with pytest.raises(ValueError):
        train_model(x_train[:0], y_train[:0])


def test_train_model_edge_length_mismatch(data):
    x_train, _, y_train, _ = data
    with pytest.raises(ValueError):
        train_model(x_train, y_train[:10])


# ---------------------------------------------------------- evaluate_model
def test_evaluate_model_normal(model, data, capsys):
    _, x_test, _, y_test = data
    accuracy = evaluate_model(model, x_test, y_test)
    assert 0.0 <= accuracy <= 1.0
    assert "Accuracy:" in capsys.readouterr().out


def test_evaluate_model_edge_perfect_and_worst_predictions(data):
    _, _, _, y_test = data
    answers = y_test.to_numpy()
    assert evaluate_model(FixedModel(answers), None, y_test) == 1.0
    assert evaluate_model(FixedModel(1 - answers), None, y_test) == 0.0


def test_evaluate_model_edge_empty_test_set(model, data):
    _, x_test, _, y_test = data
    with pytest.raises(ValueError):
        evaluate_model(model, x_test[:0], y_test[:0])


# -------------------------------------------------------------- save_model
def test_save_model_normal(model, tmp_path, capsys):
    path = tmp_path / "model.joblib"
    save_model(model, str(path))
    assert path.exists() and path.stat().st_size > 0
    assert "Model saved to" in capsys.readouterr().out


def test_save_model_edge_unknown_folder(model, tmp_path):
    with pytest.raises(OSError):
        save_model(model, str(tmp_path / "dossier_absent" / "model.joblib"))


# -------------------------------------------------------------- load_model
def test_load_model_normal(model, model_file, data):
    _, x_test, _, _ = data
    loaded = load_model(model_file)
    assert list(loaded.predict(x_test)) == list(model.predict(x_test))


def test_load_model_edge_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "absent.joblib"))


# ----------------------------------------------------------------- predict
def test_predict_normal(model_file, data):
    _, x_test, _, _ = data
    predictions = predict(x_test, model_file)
    assert len(predictions) == len(x_test)
    assert set(predictions) <= {0, 1}  # churn : reste (0) ou part (1)


def test_predict_edge_wrong_number_of_features(model_file, data):
    _, x_test, _, _ = data
    with pytest.raises(ValueError):
        predict(x_test[:, :3], model_file)


def test_predict_edge_empty_input(model_file, data):
    _, x_test, _, _ = data
    with pytest.raises(ValueError):
        predict(x_test[:0], model_file)


def test_predict_edge_missing_model_file(data, tmp_path):
    _, x_test, _, _ = data
    with pytest.raises(FileNotFoundError):
        predict(x_test, str(tmp_path / "absent.joblib"))
