# 1. Import libraries
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# 2. Load data
df = pd.read_csv("First app/cars.csv")

# 3. Explore data
print(df.head())
print("Shape:", df.shape)
print("Missing values:")
print(df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())

# 4. Clean data
df = df.drop_duplicates()
print("Shape after cleaning:", df.shape)

# 5. Separate features (X) and target (y)
X = df.drop(columns="price_lakh")
y = df["price_lakh"]

# 6. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Define preprocessing for each column type
text_columns = ["brand", "model"]
number_columns = ["year", "mileage_km", "engine_cc"]

preprocess = ColumnTransformer(
    [
        ("text", OneHotEncoder(handle_unknown="ignore"), text_columns),
        ("number", SimpleImputer(strategy="median"), number_columns),
    ]
)

# 8. Join preprocessing and model in one pipeline
model = Pipeline(
    [
        ("preprocess", preprocess),
        ("forest", RandomForestRegressor(n_estimators=100, random_state=42)),
    ]
)

# 9. Train the model
model.fit(X_train, y_train)

# 10. Evaluate the model
predictions = model.predict(X_test)
print("Train R2:", round(model.score(X_train, y_train), 3))
print("Test R2:", round(r2_score(y_test, predictions), 3))
print("Test MAE (lakh):", round(mean_absolute_error(y_test, predictions), 2))

# 11. Predict the price of a new car
new_car = pd.DataFrame(
    [
        {
            "brand": "Toyota",
            "model": "Corolla",
            "year": 2020,
            "mileage_km": 50000,
            "engine_cc": 1300,
        }
    ]
)
print("Predicted price (lakh):", round(model.predict(new_car)[0], 2))

# 12. Save the whole pipeline
joblib.dump(model, "car_model.joblib")
print("Model saved")
