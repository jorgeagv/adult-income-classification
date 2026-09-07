import numpy as np
import pandas as pd


def stratified_split(X, y, test_size=0.2, random_state=42):
    """Divide X e y conservando la proporción de clases en ambos grupos."""
    rng = np.random.default_rng(random_state)
    train_indices = []
    test_indices = []

    for class_value in np.unique(y):
        class_indices = np.flatnonzero(y.to_numpy() == class_value)
        rng.shuffle(class_indices)

        test_count = int(round(len(class_indices) * test_size))

        test_indices.extend(class_indices[:test_count])
        train_indices.extend(class_indices[test_count:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    return (
        X.iloc[train_indices],
        X.iloc[test_indices],
        y.iloc[train_indices],
        y.iloc[test_indices],
    )


def encode(data, numerical_cols, categorical_cols, means, stds):
    """Estandariza variables numéricas y codifica variables categóricas."""
    numeric = (data[numerical_cols] - means) / stds

    categorical = pd.concat(
        [
            pd.get_dummies(data[column], prefix=column, dtype=float)
            for column in categorical_cols
        ],
        axis=1,
    )

    return pd.concat([numeric, categorical], axis=1)


def preprocess_data(df, oversample_ratio=0.35):
    """Limpia, divide y transforma los datos."""
    df = df.drop_duplicates().copy()

    X = df.drop('income', axis=1).drop('education', axis=1)
    y = df['income'].map({'<=50K': 0, '>50K': 1})

    X_train_val, X_test, y_train_val, y_test = stratified_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train, X_val, y_train, y_val = stratified_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42
    )

    columns_with_unknowns = [
        'workclass',
        'occupation',
        'native.country'
    ]

    modes = {
        column: X_train[column]
        .replace('?', np.nan)
        .mode()
        .iloc[0]
        for column in columns_with_unknowns
    }

    for data in (X_train, X_val, X_test):
        for column, mode in modes.items():
            data[column] = data[column].replace('?', mode)

        data['age_squared'] = data['age'] ** 2
        data['hours_squared'] = data['hours.per.week'] ** 2

    numerical_cols = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = X_train.select_dtypes(
        include='object'
    ).columns.tolist()

    means = X_train[numerical_cols].mean()
    stds = X_train[numerical_cols].std().replace(0, 1)

    X_train_processed = encode(
        X_train,
        numerical_cols,
        categorical_cols,
        means,
        stds
    )

    X_val_processed = encode(
        X_val,
        numerical_cols,
        categorical_cols,
        means,
        stds
    ).reindex(
        columns=X_train_processed.columns,
        fill_value=0
    )

    X_test_processed = encode(
        X_test,
        numerical_cols,
        categorical_cols,
        means,
        stds
    ).reindex(
        columns=X_train_processed.columns,
        fill_value=0
    )

    y_train_processed = y_train.loc[X_train_processed.index].reset_index(drop=True)
    X_train_processed = X_train_processed.reset_index(drop=True)
    positive_rows = np.flatnonzero(y_train_processed.to_numpy() == 1)
    negative_count = (y_train_processed == 0).sum()
    desired_positive_count = int(negative_count * oversample_ratio)
    extra_count = max(0, desired_positive_count - len(positive_rows))
    rng = np.random.default_rng(42)
    extra_rows = rng.choice(positive_rows, size=extra_count, replace=True)
    X_train_processed = pd.concat(
        [X_train_processed, X_train_processed.iloc[extra_rows]],
        ignore_index=True,
    )
    y_train_processed = pd.concat(
        [y_train_processed, y_train_processed.iloc[extra_rows]],
        ignore_index=True,
    )

    return {
        'X_train': X_train_processed,
        'X_val': X_val_processed,
        'X_test': X_test_processed,
        'y_train': y_train_processed,
        'y_val': y_val.loc[X_val_processed.index],
        'y_test': y_test.loc[X_test_processed.index],
    }