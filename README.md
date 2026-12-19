# dough-fermentation-ai

> Physics-informed ML for predicting home mantou dough fermentation time from temperature & early expansion—complete with 4-week protocols, datasets, weights, and web demo.

本项目是一套专为**4 周寒假（每周 3 天 × 每次 ≤ 2 小时，共 12 个实验日）**打造的高中研究性学习 / 上海综合素质评价开源工程：以**不额外加糖的白馒头面团第一次发酵**为研究对象，用低成本家庭器材采集温度与早期膨胀数据，通过**物理特征 + 确定性岭回归（Ridge Regression）**将发酵规律固化到人类可读的 `models/model_weights.json` 权重文件中，并配套交互式导引网页、研究论文模板与 14 页答辩 PPT。

---

## 快速入口

- **交互式导引主页 & 在线预测器**：打开仓库根目录 [`index.html`](index.html)（开启 GitHub Pages 后可直接在线访问 `https://threeleafzerg.github.io/dough-fermentation-ai/`）
- **01 采购清单（一步到位）**：[`docs/01_procurement_list.md`](docs/01_procurement_list.md)（预估 ~620–825 元，附搜索词与避坑验收）
- **02 4 周实验操作手册**：[`docs/02_experiment_protocol.md`](docs/02_experiment_protocol.md)（12 天日程 + 2 小时并行双杯 SOP）
- **03 实验数据总结与实蒸记录**：[`docs/03_experiment_summary.md`](docs/03_experiment_summary.md)
- **04 AI 建模与权重原理解析**：[`docs/04_ai_methodology.md`](docs/04_ai_methodology.md)
- **05 上海综评研究论文模板**：[`docs/05_research_paper_template.md`](docs/05_research_paper_template.md)
- **06 答辩 PPT 讲稿与高频追问**：[`docs/06_defense_slides_outline.md`](docs/06_defense_slides_outline.md) & [`presentation/defense_deck.pptx`](presentation/defense_deck.pptx)

---

## 核心亮点

1. **4 周硬控 2 小时/天**：优化三档温度为 **26℃ / 30℃ / 34℃**，单日同温双杯独立并行和面，严格控制在 2 小时内收工。
2. **12 + 6 严格科研闭环**：12 批建模（按实验日分组 Leave-One-Group-Out 选参，杜绝同日泄露）+ 全新 3 天 6 批独立盲测 + Day 12 真实蒸白馒头验证。
3. **规律沉淀在透明权重中**：仅用前 20 分钟已知的 3 个物理特征（`T_avg_early`, `R_early`, `slope_early`），纯 NumPy 闭式岭回归导出人类可读的 `models/model_weights.json`，100% 确定性复现。
4. **四方法公平同台 PK**：A 固定计时 vs B 温度查表 vs C 速度外推 vs D 物理特征岭回归，不预设 AI 必胜。
5. **零后端网页在线预测**：`index.html` 直接读取 `models/model_weights.json` 在浏览器中实时推理并拆解每个物理特征贡献的分钟数。

---

## 环境配置与一键复现

```bash
pip install -r requirements.txt

# 1. 运行自动化单元测试
pytest tests/test_pipeline.py -v

# 2. 训练模型并导出权重 JSON（寒假前先用合成调试数据验证流程）
python3 src/train_model.py \
  --data data/demo_sample_data.csv \
  --out models/model_weights.json \
  --version v0.1-demo-synthetic

# 3. 命令行单次实时预测
python3 src/predict.py \
  --weights models/model_weights.json \
  --temp 30.0 --h0 32.0 --h-mid 34.2 --h-early 37.8 --elapsed 22

# 4. 自动生成 4 张高清论文/PPT 图表
python3 src/generate_charts.py \
  --data data/demo_sample_data.csv \
  --weights models/model_weights.json \
  --out-dir assets/charts

# 5. 重新生成 14 页答辩 PPT（嵌入最新图表）
python3 presentation/build_defense_deck.py
```

> **寒假正式实验切换提示**：完成 Day 7 的 12 批真实数据采集后，将数据填入 `data/experiment_records.csv`，把上面命令里的 `--data` 换为 `data/experiment_records.csv`、`--version` 换为 `v1.0-winter2027`，即可自动切换到真实模型权重（`is_demo_weights` 自动变为 `false`，图表与网页同步去除 DEMO 提示）。

---

## 目录结构（全英文命名）

```text
dough-fermentation-ai/
├── index.html                        # 交互式项目总导引页 + 在线发酵时间预测器
├── README.md                         # 项目首页与一键复现指南
├── requirements.txt                  # Python 极简依赖
├── docs/
│   ├── 01_procurement_list.md        # 一步到位采购清单
│   ├── 02_experiment_protocol.md     # 4周12天×2小时实验手册
│   ├── 03_experiment_summary.md      # 数据总结与实蒸验证模板
│   ├── 04_ai_methodology.md          # AI建模原理与权重解释
│   ├── 05_research_paper_template.md # 上海综评小论文模板
│   └── 06_defense_slides_outline.md  # 14页答辩大纲与高频追问
├── data/
│   ├── experiment_records.csv        # 寒假21行主记录表（空白模板）
│   ├── photo_heights_template.csv    # 单批5点照片高度读数模板
│   └── demo_sample_data.csv          # 合成调试数据（仅用于跑通流程）
├── src/
│   ├── train_model.py                # 按日LOGO交叉验证 + 闭式Ridge训练与导出
│   ├── predict.py                    # 命令行4方法实时推理工具
│   └── generate_charts.py            # 一键绘制4张高清图表
├── tests/
│   └── test_pipeline.py              # 自动化单元测试（防泄露/确定性/数值检验）
├── models/
│   └── model_weights.json            # 模型权重、标准化参数与基线规则
├── presentation/
│   ├── build_defense_deck.py         # python-pptx 自动化PPT生成脚本
│   └── defense_deck.pptx             # 14页综评答辩PPT模板
└── assets/
    ├── charts/                       # 自动生成的4张高清PNG图表
    └── photos/                       # 寒假实拍面团与馒头切面照片目录
```
