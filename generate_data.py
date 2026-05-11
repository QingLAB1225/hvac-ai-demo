import pandas as pd
import numpy as np

# 生成数据数量
n_samples = 10000

data = []

for _ in range(n_samples):

    # 随机生成环境参数
    indoor_temp = np.random.uniform(18, 35)      # 室温
    humidity = np.random.uniform(30, 90)         # 湿度
    people = np.random.randint(0, 50)            # 人数
    outdoor_temp = np.random.uniform(10, 40)     # 室外温度

    # ===== 人工规则（专家策略）=====
    fan_power = 20

    # 室温影响
    if indoor_temp > 30:
        fan_power += 40
    elif indoor_temp > 26:
        fan_power += 25
    elif indoor_temp > 22:
        fan_power += 10

    # 湿度影响
    if humidity > 75:
        fan_power += 20
    elif humidity > 60:
        fan_power += 10

    # 人数影响
    fan_power += people * 0.5

    # 室外温度影响
    fan_power += (outdoor_temp - 20) * 0.8

    # 加一点随机噪声
    fan_power += np.random.normal(0, 3)

    # 限制范围
    fan_power = max(0, min(100, fan_power))

    data.append([
        indoor_temp,
        humidity,
        people,
        outdoor_temp,
        fan_power
    ])

# 保存成DataFrame
df = pd.DataFrame(data, columns=[
    "indoor_temp",
    "humidity",
    "people",
    "outdoor_temp",
    "fan_power"
])

# 保存CSV
df.to_csv("hvac_data.csv", index=False)

print("数据生成完成！")
print(df.head())