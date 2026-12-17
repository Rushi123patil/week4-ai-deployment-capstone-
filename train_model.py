# week4-ai-deployment-capstone-
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load dataset
data = fetch_california_housing()
X, y = data.data, data.target

# 2. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Build preprocessing and model pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
])

# 4. Train the model
pipeline.fit(X_train, y_train)

# 5. Evaluate the model
predictions = pipeline.predict(X_test)
print(f"Mean Squared Error: {mean_squared_error(y_test, predictions):.4f}")
print(f"R2 Score: {r2_score(y_test, predictions):.4f}")

# 6. Serialize the model pipeline using Joblib
joblib.dump(pipeline, "housing_model.joblib")
print("Model saved successfully as housing_model.joblib")
