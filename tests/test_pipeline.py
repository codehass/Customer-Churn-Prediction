import pandas as pd
import pytest
import numpy as np
from pipeline import split_data

df = pd.read_csv("./data/data-68e11476082f9096032105.csv")


@pytest.fixture
def features_and_labels():
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    return X, y


def test_x_y_length(features_and_labels):
    X, y = features_and_labels

    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X) == len(y)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
