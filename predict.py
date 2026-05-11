import joblib
import pandas as pd

# 加载模型
model = joblib.load("hvac_model.pkl")

print("=== 暖通AI控制系统 ===")

# 用户输入
indoor_temp = float(input("请输入室温: "))
humidity = float(input("请输入湿度: "))
people = int(input("请输入人数: "))
outdoor_temp = float(input("请输入室外温度: "))

# 构造输入数据
input_data = pd.DataFrame([[
    indoor_temp,
    humidity,
    people,
    outdoor_temp
]], columns=[
    "indoor_temp",
    "humidity",
    "people",
    "outdoor_temp"
])

# 模型预测
predicted_power = model.predict(input_data)[0]

# 限制范围
predicted_power = max(0, min(100, predicted_power))

print("\n===== AI控制结果 =====")
print(f"推荐风机功率: {predicted_power:.2f}%")