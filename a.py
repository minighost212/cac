import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.feature_selection import mutual_info_regression, SelectKBest

from sklearn.ensemble import ExtraTreesRegressor, VotingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error

# ======================
# 1. Load dataset
# ======================
df = pd.read_csv("dataset.csv")  
# dataset cần có các cột giống bài báo

# Target
y = df["effort"]   # story points

# Feature
X = df.drop(columns=["effort"])


# ======================
# 2. Phân loại cột
# ======================
categorical_cols = X.select_dtypes(include=["object"]).columns
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns


# ======================
# 3. Preprocessing
# ======================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)


# ======================
# 4. Feature Selection
# ======================
selector = SelectKBest(score_func=mutual_info_regression, k=5)


# ======================
# 5. Models
# ======================
et = ExtraTreesRegressor(n_estimators=100, random_state=42)

knn = KNeighborsRegressor(n_neighbors=5)

mlp = MLPRegressor(hidden_layer_sizes=(100,), max_iter=500, random_state=42)


# ======================
# 6. Ensemble
# ======================
ensemble = VotingRegressor([
    ("et", et),
    ("knn", knn),
    ("mlp", mlp)
])


# ======================
# 7. Pipeline
# ======================
model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("feature_selection", selector),
    ("regressor", ensemble)
])


# ======================
# 8. Train/Test split
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ======================
# 9. Train
# ======================
model.fit(X_train, y_train)


# ======================
# 10. Predict
# ======================
y_pred = model.predict(X_test)


# ======================
# 11. Evaluation
# ======================
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)