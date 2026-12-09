import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from dataset import ChurnDataset
from model import build_model_pipeline



def _cols():
    _, _, _, _, num_cols, cat_cols = ChurnDataset().split()
    return num_cols, cat_cols


def test_logreg_hyperparameters_override_the_default_max_iter():
    num_cols, cat_cols = _cols()
    clf = build_model_pipeline(
        num_cols, cat_cols, "logreg", {"C": 0.1, "max_iter": 200}
    )
    model = clf.named_steps["model"]
    assert isinstance(model, LogisticRegression)
    assert model.C == 0.1
    assert model.max_iter == 200


def test_random_forest_uses_the_given_hyperparameters():
    num_cols, cat_cols = _cols()
    clf = build_model_pipeline(
        num_cols, cat_cols, "random_forest", {"n_estimators": 10, "max_depth": 3}
    )
    model = clf.named_steps["model"]
    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 10
    assert model.max_depth == 3


def test_unknown_model_type_raises():
    num_cols, cat_cols = _cols()
    with pytest.raises(ValueError):
        build_model_pipeline(num_cols, cat_cols, "rfandom_forest", {})