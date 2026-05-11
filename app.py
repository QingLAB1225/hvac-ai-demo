import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

st.set_page_config(
    page_title="HVAC Energy Saving AI Demo",
    layout="wide"
)

st.title("HVAC Energy Saving AI Demo")

st.write("基于时序传感器数据的暖通节能 AI 控制 demo")

# 读取数据
df = pd.read_csv("hvac_safe_timeseries_compare_result.csv")

# ===== KPI =====

avg_rule = df["rule_power"].mean()
avg_optimal = df["optimal_power"].mean()
avg_raw_ai = df["raw_ai_power"].mean()
avg_safe_ai = df["safe_ai_power"].mean()

theory_saving = (avg_rule - avg_optimal) / avg_rule * 100
raw_ai_saving = (avg_rule - avg_raw_ai) / avg_rule * 100
safe_ai_saving = (avg_rule - avg_safe_ai) / avg_rule * 100

st.subheader("节能结果")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "原规则平均功率",
    f"{avg_rule:.2f}%"
)

col2.metric(
    "理论优化平均功率",
    f"{avg_optimal:.2f}%",
    f"{theory_saving:.2f}%"
)

col3.metric(
    "原始AI平均功率",
    f"{avg_raw_ai:.2f}%",
    f"{raw_ai_saving:.2f}%"
)

col4.metric(
    "安全AI平均功率",
    f"{avg_safe_ai:.2f}%",
    f"{safe_ai_saving:.2f}%"
)

# ===== 曲线图 =====

st.subheader("功率曲线对比")

sample_size = st.slider(
    "显示时间步数量",
    50,
    1000,
    300
)

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    df["rule_power"].values[:sample_size],
    label="Rule Power"
)

ax.plot(
    df["optimal_power"].values[:sample_size],
    label="Optimal Target"
)

ax.plot(
    df["raw_ai_power"].values[:sample_size],
    label="Raw AI"
)

ax.plot(
    df["safe_ai_power"].values[:sample_size],
    label="Safe AI"
)

ax.set_xlabel("Time Step")
ax.set_ylabel("Fan Power (%)")
ax.set_title("HVAC Timeseries AI Control")
ax.legend()
ax.grid(True)

st.pyplot(fig)

# ===== 单点推理 =====

st.subheader("单点 HVAC 控制建议")

indoor_temp = st.number_input(
    "室温 indoor_temp",
    value=26.0
)

humidity = st.number_input(
    "湿度 humidity",
    value=60.0
)

people = st.number_input(
    "人数 people",
    value=20
)

outdoor_temp = st.number_input(
    "室外温度 outdoor_temp",
    value=30.0
)

model = joblib.load("hvac_optimized_model.pkl")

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
ai_power = np.clip(ai_power, 0, 100)

# ===== 安全约束 =====

min_power = 0

if indoor_temp > 31:
    min_power = max(min_power, 65)
elif indoor_temp > 29:
    min_power = max(min_power, 50)
elif indoor_temp > 27:
    min_power = max(min_power, 35)
elif indoor_temp > 25:
    min_power = max(min_power, 15)

if humidity > 80:
    min_power = max(min_power, 50)
elif humidity > 70:
    min_power = max(min_power, 30)

if people > 45:
    min_power = max(min_power, 45)
elif people > 30:
    min_power = max(min_power, 30)

if outdoor_temp > 34:
    min_power = max(min_power, 40)
elif outdoor_temp > 30:
    min_power = max(min_power, 25)

safe_power = max(ai_power, min_power)
safe_power = np.clip(safe_power, 0, 100)

st.write(f"原始 AI 推荐功率：{ai_power:.2f}%")
st.write(f"安全约束后推荐功率：{safe_power:.2f}%")

# ===== 数据预览 =====

st.subheader("数据预览")

st.dataframe(df.head(100))