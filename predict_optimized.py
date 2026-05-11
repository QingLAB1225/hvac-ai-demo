import joblib
import pandas as pd

model = joblib.load("hvac_optimized_model.pkl")

print("=== 暖通节能AI控制系统 ===")

indoor_temp = float(input("请输入室温: "))
humidity = float(input("请输入湿度: "))
people = int(input("请输入人数: "))
outdoor_temp = float(input("请输入室外温度: "))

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

ai_power = model.predict(input_data)[0]
ai_power = max(0, min(100, ai_power))

print("\n===== 节能AI控制结果 =====")
print(f"推荐节能风机功率: {ai_power:.2f}%")