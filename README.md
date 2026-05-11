\# HVAC Energy Saving AI Demo



一个简化版暖通 HVAC 节能寻优 demo。



\---



\# 项目目标



用模拟传感器时序数据训练 AI 模型，根据过去一段时间的环境状态预测节能控制功率，并加入安全约束层，避免模型为了节能过度降低功率。



\---



\# 当前功能



\- 生成模拟 HVAC 时序数据

\- 构造原规则控制策略

\- 构造优化节能目标

\- 训练时序 AI 控制模型

\- 批量评估节能率

\- 加入安全约束兜底

\- 输出对比图和 CSV 结果

\- Streamlit Dashboard 可视化



\---



\# 当前结果



| 策略 | 平均功率 | 节能率 |

|---|---:|---:|

| 原规则策略 | 38.13% | - |

| 理论优化目标 | 33.70% | 11.61% |

| 原始时序 AI | 32.43% | 14.93% |

| 安全约束 AI | 34.98% | 8.24% |



原始 AI 节能率更高，但存在过度节能风险；加入安全约束后节能率降低，但更符合实际工业控制中的稳定与安全要求。



\---



\# 技术路线



```text

模拟传感器时序数据

↓

规则策略生成

↓

节能目标构造

↓

时序窗口特征

↓

MLP 模型训练

↓

AI 控制功率预测

↓

安全约束兜底

↓

节能率评估与可视化

```



\---



\# 项目结构



```text

暖通/

├── README.md

├── app.py

│

├── 数据生成

│   ├── generate\_data.py

│   ├── generate\_optimized\_data.py

│   └── generate\_timeseries\_data.py

│

├── 模型训练

│   ├── train\_model.py

│   ├── train\_optimized\_model.py

│   └── train\_timeseries\_model.py

│

├── 推理与测试

│   ├── predict.py

│   └── predict\_optimized.py

│

├── 批量评估与可视化

│   ├── test\_and\_plot.py

│   ├── batch\_compare.py

│   ├── timeseries\_compare.py

│   └── safe\_timeseries\_compare.py

│

├── 数据文件

│   ├── hvac\_data.csv

│   ├── hvac\_optimized\_data.csv

│   ├── hvac\_timeseries\_data.csv

│   ├── hvac\_batch\_compare\_result.csv

│   ├── hvac\_timeseries\_compare\_result.csv

│   └── hvac\_safe\_timeseries\_compare\_result.csv

│

├── 模型文件

│   ├── hvac\_model.pkl

│   ├── hvac\_optimized\_model.pkl

│   └── hvac\_timeseries\_model.pkl

│

└── 图像结果

&#x20;   ├── prediction\_compare.png

&#x20;   ├── hvac\_energy\_compare.png

&#x20;   ├── hvac\_timeseries\_compare.png

&#x20;   └── hvac\_safe\_timeseries\_compare.png

```



\---



\# 文件说明



| 文件 | 功能 |

|---|---|

| generate\_data.py | 生成基础 HVAC 单点数据 |

| generate\_optimized\_data.py | 生成节能优化数据 |

| generate\_timeseries\_data.py | 生成 HVAC 时序数据 |

| train\_model.py | 训练基础 HVAC 控制模型 |

| train\_optimized\_model.py | 训练节能优化模型 |

| train\_timeseries\_model.py | 训练时序 HVAC 模型 |

| predict.py | 基础 AI 推理 |

| predict\_optimized.py | 节能 AI 推理 |

| test\_and\_plot.py | 基础预测效果评估 |

| batch\_compare.py | 节能策略批量比较 |

| timeseries\_compare.py | 时序 HVAC 节能评估 |

| safe\_timeseries\_compare.py | 安全约束时序评估 |

| app.py | Streamlit Dashboard |



\---



\# 可视化 Dashboard



运行：



```bash

streamlit run app.py

```



Dashboard 功能：



\- 展示节能指标

\- 展示功率曲线

\- 单点控制建议

\- 数据表预览



\---



\# 运行环境



推荐环境：



\- Python 3.10+

\- Windows / Linux



\---



\# 安装依赖



```bash

pip install pandas numpy matplotlib scikit-learn joblib streamlit

```



\---



\# 项目意义



本项目主要用于验证：



\- AI 是否能够学习 HVAC 控制策略

\- AI 是否能够实现节能寻优

\- 时序信息是否能够提升控制效果

\- 安全约束是否能够提升工业可落地性



当前项目仍为模拟环境 demo。



\---



\# 后续方向



未来可继续扩展：



\- 接入真实传感器数据

\- 使用 LSTM / Transformer

\- 加入强化学习（RL）

\- 增加舒适度评分系统

\- 增加设备寿命约束

\- 构建 HVAC 数字孪生系统

\- 多区域 HVAC 联动控制

\- 天气预测接入

\- 动态电价优化

\- GPU 加速训练

\- 在线学习（Online Learning）

\- LLM 运维分析与策略解释

\- Agent 化 HVAC 控制系统

