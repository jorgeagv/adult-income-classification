import matplotlib.pyplot as plt
import seaborn as sns


def run_eda(df):
    """Ejecuta el análisis exploratorio del conjunto Adult Census Income."""
    print(df.head())
    df.info()
    print(df.describe())
    print(df.isna().sum())
    print("Recuento de valores '?':")
    print(df.isin(['?']).sum())
    print(f"Filas duplicadas: {df.duplicated().sum()}")

    plt.figure(figsize=(8, 5))
    sns.countplot(x='income', data=df)
    plt.title('Distribution of Income')
    plt.xlabel('Income')
    plt.ylabel('Count')
    plt.show()

    numerical_cols = df.select_dtypes(exclude='object').columns
    plt.figure(figsize=(15, 10))
    for index, column in enumerate(numerical_cols):
        plt.subplot(2, 3, index + 1)
        sns.histplot(df[column], kde=True)
        plt.title(f'Distribution of {column}')
        plt.xlabel(column)
        plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(18, 12))
    for i, col in enumerate(numerical_cols):
        plt.subplot(2, 3, i + 1)
        sns.boxplot(x='income', y=col, data=df, palette='pastel', hue='income', legend=False)
        plt.title(f'{col} vs. Income')
        plt.xlabel('Income')
        plt.ylabel(col)
    plt.tight_layout()
    plt.show()

    categorical_cols = df.select_dtypes(include='object').columns
    for column in categorical_cols:
        print(f"\n{column}")
        print(df[column].value_counts())

    plt.figure(figsize=(20, 25))
    for index, column in enumerate(categorical_cols):
        plt.subplot(5, 3, index + 1)
        sns.countplot(y=df[column], order=df[column].value_counts().index)
        plt.title(f'Distribution of {column}')
        plt.xlabel('Count')
        plt.ylabel(column)
    plt.tight_layout()
    plt.show()

    categorical_features = categorical_cols.drop('income')
    rows = (len(categorical_features) + 2) // 3
    plt.figure(figsize=(20, rows * 7))
    for index, column in enumerate(categorical_features):
        proportion_high = df.groupby(column)['income'].apply(
            lambda values: (values == '>50K').mean()
        )
        proportions = proportion_high.to_frame('>50K')
        proportions['<=50K'] = 1 - proportions['>50K']
        melted = proportions.reset_index().melt(
            id_vars=column, var_name='Income_Group', value_name='Proportion'
        )
        plt.subplot(rows, 3, index + 1)
        sns.barplot(
            y=column,
            x='Proportion',
            hue='Income_Group',
            data=melted,
            order=proportions.sort_values('>50K', ascending=False).index,
        )
        plt.title(f'Proportion of Income by {column}')
        plt.xlabel('Proportion')
        plt.ylabel(column)
    plt.tight_layout()
    plt.show()
