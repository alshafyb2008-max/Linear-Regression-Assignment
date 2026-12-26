
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)




df = pd.read_csv("Expanded_data_with_more_features.csv")

print("First 10 Rows:")
print(df.head(10))

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Description:")
print(df.describe(include="all"))

print("\nColumns:")
print(df.columns.to_list())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())




df["NrSiblings"] = df["NrSiblings"].fillna(
    df["NrSiblings"].median()
)

# Handle missing categorical values

categorical_columns = df.select_dtypes(
    include=["object", "str"]
).columns

for col in categorical_columns:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(
            df[col].mode()[0]
        )

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nFinal Dataset Shape:")
print(df.shape)




X = df.drop(columns=["MathScore", "Unnamed: 0"])
y = df["MathScore"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)




X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining and Testing Shapes:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)




ordinal_columns = [
    "ParentEduc",
    "PracticeSport",
    "WklyStudyHours"
]

nominal_columns = [
    "Gender",
    "EthnicGroup",
    "LunchType",
    "TestPrep",
    "ParentMaritalStatus",
    "IsFirstChild",
    "TransportMeans"
]

ordinal_categories = [
    [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree"
    ],
    [
        "never",
        "sometimes",
        "regularly"
    ],
    [
        "< 5",
        "5 - 10",
        "> 10"
    ]
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "ordinal",
            OrdinalEncoder(
                categories=ordinal_categories
            ),
            ordinal_columns
        ),
        (
            "nominal",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            nominal_columns
        )
    ],
    remainder="passthrough"
)

# Fit on training data only

X_train_encoded = preprocessor.fit_transform(X_train)

# Transform testing data

X_test_encoded = preprocessor.transform(X_test)

print("\nEncoded Data Shapes:")
print("X_train_encoded:", X_train_encoded.shape)
print("X_test_encoded:", X_test_encoded.shape)




plt.figure(figsize=(8, 5))

sns.histplot(
    y,
    bins=30,
    kde=True
)

plt.title("Distribution of MathScore")
plt.xlabel("Math Score")
plt.ylabel("Frequency")

plt.savefig(
    "mathscore_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# Correlation Matrix

numeric_df = df.select_dtypes(include=np.number)

numeric_df = numeric_df.drop(
    columns=["Unnamed: 0"]
)

correlation_matrix = numeric_df.corr()

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Matrix")

plt.savefig(
    "correlation_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()




model = LinearRegression()

model.fit(
    X_train_encoded,
    y_train
)

print("\nModel Training Completed Successfully!")


y_pred = model.predict(X_test_encoded)

print("\nFirst 10 Actual Values:")
print(y_test.head(10).values)

print("\nFirst 10 Predicted Values:")
print(y_pred[:10])




mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results")
print("------------------------")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)




plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.5
)

plt.plot(
    [0, 100],
    [0, 100],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual MathScore")
plt.ylabel("Predicted MathScore")

plt.title("Actual vs Predicted MathScore")

plt.savefig(
    "actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nAll Tasks Completed Successfully!")
