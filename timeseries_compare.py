import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

df = pd.read_csv("hvac_timeseries_data.csv")
model = joblib.load("hvac_timeseries_model.pkl")

features = ["indoor_temp", "humidity", "people", "outdoor_temp"]
window_size = 10

X = []
index_list = []

for i in range(window_size, len(df)):
    window = df.loc[i-window_size:i-1, features].values.flatten()
    X.append(window)
    index_list.append(i)

X = np.array(X)

ai_power = model.predict(X)
ai_power = np.clip(ai_power, 0, 100)

compare_df = df.iloc[index_list].copy()
compare_df["ai_timeseries_power"] = ai_power

avg_rule = compare_df["rule_power"].mean()
avg_optimal = compare_df["optimal_power"].mean()
avg_ai = compare_df["ai_timeseries_power"].mean()

theory_saving = (avg_rule - avg_optimal) / avg_rule * 100
ai_saving = (avg_rule - avg_ai) / avg_rule * 100

print("===== 时序AI批量节能对比 =====")
print(f"原规则平均功率: {avg_rule:.2f}%")
print(f"理论优化平均功率: {avg_optimal:.2f}%")
print(f"时序AI平均功率: {avg_ai:.2f}%")
print()
print(f"理论节能率: {theory_saving:.2f}%")
print(f"时序AI估算节能率: {ai_saving:.2f}%")

compare_df.to_csv("hvac_timeseries_compare_result.csv", index=False)
print("\n结果已保存为 hvac_timeseries_compare_result.csv")

sample_size = 300

plt.figure(figsize=(12, 6))
plt.plot(compare_df["rule_power"].values[:sample_size], label="Rule Power")
plt.plot(compare_df["optimal_power"].values[:sample_size], label="Optimal Target")
plt.plot(compare_df["ai_timeseries_power"].values[:sample_size], label="Timeseries AI Prediction")

plt.xlabel("Time Step")
plt.ylabel("Fan Power (%)")
plt.title("HVAC Timeseries Energy Saving Control Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("hvac_timeseries_compare.png", dpi=300)

print("图像已保存为 hvac_timeseries_compare.png")