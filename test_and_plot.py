import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score

# 读取数据和模型
df = pd.read_csv("hvac_data.csv")
model = joblib.load("hvac_model.pkl")

X = df[["indoor_temp", "humidity", "people", "outdoor_temp"]]
y_true = df["fan_power"]

# 模型预测
y_pred = model.predict(X)
y_pred = [max(0, min(100, v)) for v in y_pred]

# 评价
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

print("===== 批量测试结果 =====")
print(f"MAE 平均绝对误差: {mae:.2f}")
print(f"R2 得分: {r2:.4f}")

# 只取前200个点画图，避免太密
sample_size = 200

plt.figure(figsize=(12, 6))
plt.plot(y_true.values[:sample_size], label="Rule Target")
plt.plot(y_pred[:sample_size], label="AI Prediction")
plt.xlabel("Sample Index")
plt.ylabel("Fan Power (%)")
plt.title("HVAC Control: Rule Target vs AI Prediction")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("prediction_compare.png", dpi=300)
# plt.show()

print("图像已保存为 prediction_compare.png")