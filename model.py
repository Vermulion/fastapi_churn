from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

def fit_preprocessor(X_train, num_cols, cat_cols):
    preprocess = build_preprocessor(num_cols, cat_cols)
    preprocess.fit(X_train)
    return preprocess