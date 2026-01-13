
import pandas as pd

def encode_features(X):
    categorical_cols = X.select_dtypes(include="object").columns
    return pd.get_dummies(X, columns=categorical_cols, drop_first=True)
