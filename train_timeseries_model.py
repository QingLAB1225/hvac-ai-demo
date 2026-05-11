import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

df = pd.read_csv("hvac_timeseries_data.csv")

features = ["indoor_temp", "humidity", "people", "outdoor_temp"]
target = "optimal_power"

window_size = 10

X = []
y = []

for i in range(window_size, len(df)):
    window = df.loc[i-window_size:i-1, features].values.flatten()
    X.append(window)
    y.append(df.loc[i, target])

X = np.array(X)
y = np.array(y)

print("时序输入维度:", X.shape)
print("目标维度:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = MLPRegressor(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    max_iter=500,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_pred = np.clip(y_pred, 0, 100)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("===== 时序节能AI训练完成 =====")
print(f"MAE: {mae:.2f}")
print(f"R2: {r2:.4f}")

joblib.dump(model, "hvac_timeseries_model.pkl")
print("模型已保存为 hvac_timeseries_model.pkl")