import pandas as pd
import joblib

df = pd.read_csv("hvac_data.csv")
model = joblib.load("hvac_model.pkl")

X = df[["indoor_temp", "humidity", "people", "outdoor_temp"]]

rule_power = df["fan_power"]
ai_power = model.predict(X)
ai_power = pd.Series([max(0, min(100, v)) for v in ai_power])

avg_rule = rule_power.mean()
avg_ai = ai_power.mean()

saving_rate = (avg_rule - avg_ai) / avg_rule * 100

print("===== 节能对比 =====")
print(f"规则算法平均功率: {avg_rule:.2f}%")
print(f"AI算法平均功率: {avg_ai:.2f}%")
print(f"估算节能率: {saving_rate:.2f}%")