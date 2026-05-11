import pandas as pd
import joblib
import matplotlib.pyplot as plt

# 读取优化数据
df = pd.read_csv("hvac_optimized_data.csv")

# 加载节能AI模型
model = joblib.load("hvac_optimized_model.pkl")

X = df[["indoor_temp", "humidity", "people", "outdoor_temp"]]

# 原规则功率
rule_power = df["rule_power"]

# 理论优化目标
optimal_power = df["optimal_power"]

# AI预测功率
ai_power = model.predict(X)
ai_power = pd.Series([max(0, min(100, v)) for v in ai_power])

# 计算平均功率
avg_rule = rule_power.mean()
avg_optimal = optimal_power.mean()
avg_ai = ai_power.mean()

# 计算节能率
theory_saving = (avg_rule - avg_optimal) / avg_rule * 100
ai_saving = (avg_rule - avg_ai) / avg_rule * 100

print("===== 批量节能对比 =====")
print(f"原规则平均功率: {avg_rule:.2f}%")
print(f"理论优化平均功率: {avg_optimal:.2f}%")
print(f"AI预测平均功率: {avg_ai:.2f}%")
print()
print(f"理论节能率: {theory_saving:.2f}%")
print(f"AI估算节能率: {ai_saving:.2f}%")

# 保存结果表
result_df = df.copy()
result_df["ai_power"] = ai_power
result_df["rule_minus_ai"] = result_df["rule_power"] - result_df["ai_power"]

result_df.to_csv("hvac_batch_compare_result.csv", index=False)
print("\n结果已保存为 hvac_batch_compare_result.csv")

# 画前200个样本对比
sample_size = 200

plt.figure(figsize=(12, 6))
plt.plot(rule_power.values[:sample_size], label="Rule Power")
plt.plot(optimal_power.values[:sample_size], label="Optimal Target")
plt.plot(ai_power.values[:sample_size], label="AI Prediction")

plt.xlabel("Sample Index")
plt.ylabel("Fan Power (%)")
plt.title("HVAC Energy Saving Control Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("hvac_energy_compare.png", dpi=300)
print("图像已保存为 hvac_energy_compare.png")