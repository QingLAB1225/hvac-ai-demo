import numpy as np
import pandas as pd

np.random.seed(42)

n_steps = 5000
data = []

# 初始状态
indoor_temp = 25.0
humidity = 55.0
people = 10
outdoor_temp = 28.0

for t in range(n_steps):
    hour = (t // 12) % 24  # 假设每步5分钟，12步=1小时

    # 室外温度：白天高、夜间低
    outdoor_temp = 26 + 8 * np.sin((hour - 8) / 24 * 2 * np.pi) + np.random.normal(0, 1)

    # 人数：白天多，夜间少
    if 8 <= hour <= 18:
        people = np.random.randint(10, 60)
    else:
        people = np.random.randint(0, 15)

    # 湿度缓慢变化
    humidity += np.random.normal(0, 2)
    humidity = np.clip(humidity, 35, 90)

    # 原规则控制功率
    rule_power = 20

    if indoor_temp > 30:
        rule_power += 45
    elif indoor_temp > 27:
        rule_power += 30
    elif indoor_temp > 24:
        rule_power += 15

    if humidity > 75:
        rule_power += 15
    elif humidity > 60:
        rule_power += 8

    rule_power += people * 0.4
    rule_power += max(0, outdoor_temp - 25) * 1.0
    rule_power = np.clip(rule_power, 0, 100)

    # 节能优化目标：舒适范围附近降低功率
    optimal_power = rule_power

    if 22 <= indoor_temp <= 26 and humidity < 70:
        optimal_power -= 12
    elif 20 <= indoor_temp < 28 and humidity < 75:
        optimal_power -= 7

    if people < 10:
        optimal_power -= 6

    if outdoor_temp < 27:
        optimal_power -= 5

    # 高负载时不能降太多
    if indoor_temp > 29 or humidity > 80 or people > 45:
        optimal_power = max(optimal_power, rule_power - 3)

    optimal_power = np.clip(optimal_power, 0, 100)

    # 记录当前状态和控制目标
    data.append([
        t,
        hour,
        indoor_temp,
        humidity,
        people,
        outdoor_temp,
        rule_power,
        optimal_power
    ])

    # ===== 模拟下一时刻室温变化 =====
    # 外界温度拉动室温上升/下降
    environment_effect = 0.04 * (outdoor_temp - indoor_temp)

    # 人越多，室温越容易上升
    people_heat = 0.015 * people

    # 风机功率越高，室温下降越明显
    cooling_effect = -0.025 * rule_power

    # 噪声
    noise = np.random.normal(0, 0.15)

    indoor_temp += environment_effect + people_heat + cooling_effect + noise
    indoor_temp = np.clip(indoor_temp, 16, 36)

df = pd.DataFrame(data, columns=[
    "time_step",
    "hour",
    "indoor_temp",
    "humidity",
    "people",
    "outdoor_temp",
    "rule_power",
    "optimal_power"
])

df.to_csv("hvac_timeseries_data.csv", index=False)

print("时序数据生成完成！")
print(df.head())
print()
print("数据规模:", df.shape)
print("原规则平均功率:", df["rule_power"].mean())
print("优化目标平均功率:", df["optimal_power"].mean())
print("理论节能率:", (df["rule_power"].mean() - df["optimal_power"].mean()) / df["rule_power"].mean() * 100, "%")