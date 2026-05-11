import pandas as pd
import numpy as np

n_samples = 10000
data = []

for _ in range(n_samples):
    indoor_temp = np.random.uniform(18, 35)
    humidity = np.random.uniform(30, 90)
    people = np.random.randint(0, 50)
    outdoor_temp = np.random.uniform(10, 40)

    # 原规则策略
    rule_power = 20

    if indoor_temp > 30:
        rule_power += 40
    elif indoor_temp > 26:
        rule_power += 25
    elif indoor_temp > 22:
        rule_power += 10

    if humidity > 75:
        rule_power += 20
    elif humidity > 60:
        rule_power += 10

    rule_power += people * 0.5
    rule_power += (outdoor_temp - 20) * 0.8
    rule_power += np.random.normal(0, 3)
    rule_power = max(0, min(100, rule_power))

    # ===== 节能优化策略 =====
    # 思路：在不过度牺牲舒适度的前提下，尽量压低功率
    optimal_power = rule_power

    # 舒适区附近可以适当降功率
    if indoor_temp < 24 and humidity < 65:
        optimal_power -= 15
    elif indoor_temp < 26 and humidity < 70:
        optimal_power -= 10
    elif indoor_temp < 28 and humidity < 75:
        optimal_power -= 6

    # 人少时进一步节能
    if people < 10:
        optimal_power -= 8
    elif people < 25:
        optimal_power -= 4

    # 室外温度不高时也可以节能
    if outdoor_temp < 25:
        optimal_power -= 6
    elif outdoor_temp < 30:
        optimal_power -= 3

    # 高温高湿高人流时不能乱降
    if indoor_temp > 30 or humidity > 80 or people > 40:
        optimal_power = max(optimal_power, rule_power - 3)

    optimal_power += np.random.normal(0, 2)
    optimal_power = max(0, min(100, optimal_power))

    data.append([
        indoor_temp,
        humidity,
        people,
        outdoor_temp,
        rule_power,
        optimal_power
    ])

df = pd.DataFrame(data, columns=[
    "indoor_temp",
    "humidity",
    "people",
    "outdoor_temp",
    "rule_power",
    "optimal_power"
])

df.to_csv("hvac_optimized_data.csv", index=False)

print("优化数据生成完成！")
print(df.head())
print("\n平均原规则功率:", df["rule_power"].mean())
print("平均优化目标功率:", df["optimal_power"].mean())
print("理论节能率:", (df["rule_power"].mean() - df["optimal_power"].mean()) / df["rule_power"].mean() * 100, "%")