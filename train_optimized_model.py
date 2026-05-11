import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# 读取优化数据
df = pd.read_csv("hvac_optimized_data.csv")

# 输入特征
X = df[[
    "indoor_temp",
    "humidity",
    "people",
    "outdoor_temp"
]]

# 新目标：学习节能后的 optimal_power
y = df["optimal_power"]

# 划分训练测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 模型
model = MLPRegressor(
    hidden_layer_sizes=(64, 64),
    activation="relu",
    max_iter=500,
    random_state=42
)

# 训练
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)

# 评价
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("===== 节能AI训练完成 =====")
print(f"MAE: {mae:.2f}")
print(f"R2: {r2:.4f}")

# 保存模型
joblib.dump(model, "hvac_optimized_model.pkl")

print("模型已保存为 hvac_optimized_model.pkl")