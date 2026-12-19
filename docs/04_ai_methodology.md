# AI 建模方法与权重可解释性说明 (`04_ai_methodology.md`)

> **核心定位**：不盲目堆砌“黑盒深度学习”，而是用**物理意义清晰的少量特征 + 确定性岭回归（Ridge Regression）**，把面团发酵规律固化为一个人类可读、100% 可重复、前端网页可直接推理的 JSON 权重文件（`models/model_weights.json`）。

---

## 1. 为什么选“物理特征 + 岭回归”而不是深度神经网络？

1. **小样本防过拟合**：寒假 12 批独立建模面团属于典型的“物理实验小样本”场景。深度神经网络（CNN/大型 MLP）动辄成千上万个参数，在 12 批数据上极易死记硬背杯子反光或背景噪声；而 3 特征岭回归仅含 **3 个权重 + 1 个偏置（共 4 个参数）**，并通过 L2 正则化抑制共线性，泛化能力远更可靠。
2. **规律可直接沉淀在权重中**：每个标准化权重 $w_i$ 的正负号和绝对值大小都对应明确的生物/物理规律，高中生在综评面试时可以直接指着权重讲清机理。
3. **100% 确定性可复现**：岭回归拥有精确的线性代数闭式解（无梯度下降随机初始化波动），任何人在任何电脑上用同一份 CSV 跑 `src/train_model.py`，都会得到一字不差的 `models/model_weights.json`。

---

## 2. 严格因果边界：只用第 20 分钟前已知的 3 个特征

为了模拟真实的家庭厨房使用场景，模型在预测时刻 $t_{\text{pred}}$（默认 20 分钟；若 Day 1 锁定则 16 分钟）**严禁偷看任何未来数据**（如整场平均温度、最终膨胀高度等），仅输入：

| 特征名 | 公式 / 来源 | 物理含义 | 预期权重符号 |
|---|---|---|---|
| `T_avg_early` | $t \in [0, t_{\text{pred}}]$ 空气温度均值 (℃) | 决定酵母酶促反应与产气速度的宏观环境驱动力 | **负（−）**：温度越高，剩余时间越短 |
| `R_early` | $H(t_{\text{pred}}) / H_0$ | 当前已完成的膨胀进度，直接减少剩余需膨胀距离 $(1.80 - R)$ | **负（−）**：早期涨得越高，剩余时间越短 |
| `slope_early` | $(R(t_{\text{pred}}) - R(t_{\text{mid}})) / (t_{\text{pred}} - t_{\text{mid}})$ | 当前面团的真实膨胀加速度/产气活力（捕捉同温下的批次个体差异） | **负（−）**：当前涨得越快，剩余时间越短 |

- **训练标签（答案）**：剩余发酵分钟数 $y = T_{1.8} - t_{\text{pred}}$
- **输出换算**：预测总耗时 $\hat{T}_{1.8} = t_{\text{pred}} + \hat{y}$；若人工读图花了 2–3 分钟（当前已过时间 $t_{\text{now}}$），则界面提示“从现在起还需等待 $\max(0, \hat{T}_{1.8} - t_{\text{now}})$ 分钟”。

---

## 3. 数学原理与防泄露验证流程

### 3.1 标准化 + 闭式岭回归方程
由于温度（~30℃）、高度比（~1.18）与速率（~0.01/min）量纲差异巨大，先做零均值单位方差标准化：
$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$
再求解带 L2 惩罚的最小二乘闭式解（与 `scikit-learn` 的 `Pipeline([StandardScaler(), Ridge(alpha)])` 数学上完全等价，误差 $< 10^{-12}$）：
$$b = \bar{y}, \quad \mathbf{w} = (\mathbf{Z}^\top \mathbf{Z} + \alpha \mathbf{I})^{-1} \mathbf{Z}^\top (\mathbf{y} - b)$$
推理单次新面团时，只需做 3 次减法、3 次除法和 3 次乘加：
$$\hat{y} = b + \sum_{j=1}^{3} w_j \cdot \frac{x_j - \mu_j}{\sigma_j}$$
其中每一项 $c_j = w_j \cdot z_j$ 就是该物理因素相对“平均面团”让等待时间**提前（负值）或推迟（正值）了多少分钟**！

### 3.2 按实验日分组交叉验证（Leave-One-Group-Out CV）
同一实验日并排做的两杯面团共享相同的室温背景和同一袋新开酵母。如果把它们随机拆到训练集和验证集，就会造成“同日信息泄露”，虚高模型分数。  
因此 `src/train_model.py` 在挑选正则化系数 $\alpha \in \{0.1, 1.0, 10.0\}$ 时，严格采用 **按 `experiment_day_id` 分组的留一日验证（6 折）**：
- 每次完整留出 1 个实验日的 2 批面团，只用其余 5 天（10 批）重新计算 $\mu, \sigma$ 和权重 $\mathbf{w}, b$；
- 预测留出日 2 批的剩余时间；
- 6 天轮换完毕后比较平均绝对误差（MAE），选出最优 $\alpha$，最后用全部 12 批建模数据重新拟合一次并导出 `models/model_weights.json`。

---

## 4. 四种预测方法同台公平对比

所有方法均仅从 12 批建模数据确定参数，并在全新 3 天的 **6 批独立检验** 上盲测：

- **方法 A（固定计时）**：取 12 批建模数据 $T_{1.8}$ 的中位数，代表“死板照抄菜谱时间”。
- **方法 B（温度查表）**：按 26/30/34℃ 分别取 4 批建模数据的中位数，新面团按最近温度档查表。
- **方法 C（当前速度外推）**：假设第 10–20 分钟的膨胀速率保持不变，计算 $\hat{T} = t_{\text{pred}} + (1.80 - R_{\text{early}})/s$。若 $s \le 0$ 或高度增量 $< 2.0\text{ mm}$ 标记为无效。
- **方法 D（物理特征岭回归，主 AI）**：加载 `models/model_weights.json` 推理；若预测出负剩余时间或总时长 $> 240\text{ min}$ 标记原始预测无效（保留原始判断，不偷偷用查表值覆盖计入 AI 误差）。

> **科学诚实原则**：不预设方法 D 必然完胜方法 B。如果真实实验里温度本身已解释 95% 变异、方法 B 与 D 误差接近，报告中应如实呈报并分析原因（例如恒温箱控温太稳导致同温个体差异很小，而在室温波动的真实厨房中早期膨胀速率的修正价值更大）。

---

## 5. 一键复现与推理命令

```bash
# 1. 运行自动化单元测试（验证无数据泄露、数学闭式解与确定性）
pytest tests/test_pipeline.py -v

# 2. 用寒假前合成示例数据跑通训练（验证环境）
python3 src/train_model.py \
  --data data/demo_sample_data.csv \
  --out models/model_weights.json \
  --version v0.1-demo-synthetic

# 3. Day 8 寒假真实 12 批建模数据采集完毕后，冻结正式模型权重！
python3 src/train_model.py \
  --data data/experiment_records.csv \
  --out models/model_weights.json \
  --version v1.0-winter2027

# 4. Day 9-11 独立检验时，第 20 分钟现场实时推理
python3 src/predict.py \
  --weights models/model_weights.json \
  --temp 30.1 --h0 32.0 --h-mid 34.1 --h-early 37.6 --elapsed 22

# 5. Day 11 检验完成后，一键重绘 4 张高清论文/PPT图表
python3 src/generate_charts.py \
  --data data/experiment_records.csv \
  --weights models/model_weights.json \
  --out-dir assets/charts
```
