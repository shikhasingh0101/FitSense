import pytest

from src.predict import predict_window
from src.data import load_data, load_split


def test_wrong_shape():
    with pytest.raises(ValueError):
        predict_window([0] * 12)


def test_invalid_split():
    with pytest.raises(ValueError):
        load_split("validation")


def test_dataset_shapes_and_subjects():
    X_train, X_test, y_train, y_test, subjects_train, subjects_test = load_data()

    assert X_train.shape == (7352, 561)
    assert X_test.shape == (2947, 561)

    assert len(y_train) == 7352
    assert len(y_test) == 2947

    assert subjects_train.nunique() == 21
    assert subjects_test.nunique() == 9

    assert set(y_train.unique()) == set(y_test.unique())
