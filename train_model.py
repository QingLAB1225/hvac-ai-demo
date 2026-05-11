import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

df = pd.read_csv("hvac_data.csv")

X = df[["indoor_temp", "humidity", "people", "outdoor_temp"]]
y = df["fan_power"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = MLPRegressor(
    hidden_layer_sizes=(64, 64),
    activation="relu",
    max_iter=500,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("模型训练完成！")
print(f"平均绝对误差 MAE: {mae:.2f}")
print(f"R2 得分: {r2:.4f}")

joblib.dump(model, "hvac_model.pkl")
print("模型已保存为 hvac_model.pkl")