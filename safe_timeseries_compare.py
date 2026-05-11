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

raw_ai_power = model.predict(X)
raw_ai_power = np.clip(raw_ai_power, 0, 100)

compare_df = df.iloc[index_list].copy()
compare_df["raw_ai_power"] = raw_ai_power


def safety_constraint(row):
    ai = row["raw_ai_power"]
    indoor_temp = row["indoor_temp"]
    humidity = row["humidity"]
    people = row["people"]
    outdoor_temp = row["outdoor_temp"]

    min_power = 0

    # 温度安全下限：比上一版更温和
    if indoor_temp > 31:
        min_power = max(min_power, 65)
    elif indoor_temp > 29:
        min_power = max(min_power, 50)
    elif indoor_temp > 27:
        min_power = max(min_power, 35)
    elif indoor_temp > 25:
        min_power = max(min_power, 15)

    # 湿度安全下限
    if humidity > 80:
        min_power = max(min_power, 50)
    elif humidity > 70:
        min_power = max(min_power, 30)

    # 人流安全下限
    if people > 45:
        min_power = max(min_power, 45)
    elif people > 30:
        min_power = max(min_power, 30)

    # 室外温度安全下限
    if outdoor_temp > 34:
        min_power = max(min_power, 40)
    elif outdoor_temp > 30:
        min_power = max(min_power, 25)

    safe_power = max(ai, min_power)
    safe_power = np.clip(safe_power, 0, 100)

    return safe_power


compare_df["safe_ai_power"] = compare_df.apply(safety_constraint, axis=1)

avg_rule = compare_df["rule_power"].mean()
avg_optimal = compare_df["optimal_power"].mean()
avg_raw_ai = compare_df["raw_ai_power"].mean()
avg_safe_ai = compare_df["safe_ai_power"].mean()

theory_saving = (avg_rule - avg_optimal) / avg_rule * 100
raw_ai_saving = (avg_rule - avg_raw_ai) / avg_rule * 100
safe_ai_saving = (avg_rule - avg_safe_ai) / avg_rule * 100

print("===== 带安全约束的时序AI节能对比 =====")
print(f"原规则平均功率: {avg_rule:.2f}%")
print(f"理论优化平均功率: {avg_optimal:.2f}%")
print(f"原始时序AI平均功率: {avg_raw_ai:.2f}%")
print(f"安全约束AI平均功率: {avg_safe_ai:.2f}%")
print()
print(f"理论节能率: {theory_saving:.2f}%")
print(f"原始时序AI估算节能率: {raw_ai_saving:.2f}%")
print(f"安全约束AI估算节能率: {safe_ai_saving:.2f}%")

compare_df.to_csv("hvac_safe_timeseries_compare_result.csv", index=False)
print("\n结果已保存为 hvac_safe_timeseries_compare_result.csv")

sample_size = 300

plt.figure(figsize=(12, 6))
plt.plot(compare_df["rule_power"].values[:sample_size], label="Rule Power")
plt.plot(compare_df["optimal_power"].values[:sample_size], label="Optimal Target")
plt.plot(compare_df["raw_ai_power"].values[:sample_size], label="Raw AI")
plt.plot(compare_df["safe_ai_power"].values[:sample_size], label="Safe AI")

plt.xlabel("Time Step")
plt.ylabel("Fan Power (%)")
plt.title("HVAC Timeseries AI with Softer Safety Constraint")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("hvac_safe_timeseries_compare.png", dpi=300)

print("图像已保存为 hvac_safe_timeseries_compare.png")