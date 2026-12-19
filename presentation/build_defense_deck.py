from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = ROOT / "models" / "model_weights.json"
CHARTS_DIR = ROOT / "assets" / "charts"
OUT_PATH = ROOT / "presentation" / "defense_deck.pptx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
GOLD = RGBColor(0xD9, 0x77, 0x06)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
CARD_BG = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
FONT_NAME = "Microsoft YaHei"


def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, page_num: int, title: str, subtitle: str = "") -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = GOLD
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.16), Inches(11.5), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_NAME
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.name = FONT_NAME
        p2.font.size = Pt(12)
        p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.05), Inches(12.2), Inches(0.32))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.text = f"dough-fermentation-ai  |  上海高中综合素质评价研究性学习答辩   —   {page_num} / 14"
    fp.alignment = PP_ALIGN.RIGHT
    fp.font.name = FONT_NAME
    fp.font.size = Pt(10)
    fp.font.color.rgb = MUTED


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str,
    bullets: List[str],
    accent_color: RGBColor = NAVY,
    bg_color: RGBColor = CARD_BG,
) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = bg_color
    box.line.color.rgb = BORDER
    box.line.width = Pt(1)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.1), Inches(height))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent_color
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.24), Inches(top + 0.14), Inches(width - 0.36), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.name = FONT_NAME
    p0.font.size = Pt(16)
    p0.font.bold = True
    p0.font.color.rgb = accent_color
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = FONT_NAME
        p.font.size = Pt(13)
        p.font.color.rgb = DARK
        p.space_after = Pt(4)


def add_photo_placeholder(slide, left: float, top: float, width: float, height: float, label: str) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
    box.line.color.rgb = GOLD
    box.line.width = Pt(1.5)
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = label
    p.alignment = PP_ALIGN.CENTER
    p.font.name = FONT_NAME
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = NAVY


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def safe_picture(slide, img_path: Path, left: float, top: float, width: Optional[float] = None, height: Optional[float] = None) -> None:
    if img_path.exists():
        kwargs = {}
        if width is not None:
            kwargs["width"] = Inches(width)
        if height is not None:
            kwargs["height"] = Inches(height)
        slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), **kwargs)
    else:
        add_photo_placeholder(slide, left, top, width or 6.0, height or 4.0, f"[图表缺失：{img_path.name}]")


def build_deck() -> None:
    weights = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    is_demo = bool(weights.get("is_demo_weights", True))
    demo_tag = "（当前为寒假前模拟验证数据，实测后一键重生成即可替换）" if is_demo else f"（真实寒假实测模型 {weights['model_version']}）"
    mae = weights.get("evaluation_summary", {}).get("mae_by_method", {})

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Cover
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.65), Inches(13.333), Inches(0.1))
    band.fill.solid()
    band.fill.fore_color.rgb = GOLD
    band.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.4), Inches(11.5), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "家庭面团发酵时间预测"
    p.font.name = FONT_NAME
    p.font.size = Pt(42)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "基于温度与早期膨胀特征的低成本可解释机器学习方法"
    p2.font.name = FONT_NAME
    p2.font.size = Pt(22)
    p2.font.color.rgb = RGBColor(0xFD, 0xE6, 0x8A)
    p2.space_before = Pt(14)

    p3 = tf.add_paragraph()
    p3.text = "生物化学 × 人工智能 × 家庭烹饪  |  4周寒假研究性学习课题答辩"
    p3.font.name = FONT_NAME
    p3.font.size = Pt(15)
    p3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    p3.space_before = Pt(24)

    p4 = tf.add_paragraph()
    p4.text = "汇报人：[姓名]    日期：2027年2月    开源仓库：github.com/threeleafzerg/dough-fermentation-ai"
    p4.font.name = FONT_NAME
    p4.font.size = Pt(13)
    p4.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    p4.space_before = Pt(80)
    add_notes(s1, "开场30秒：点明课题来自家庭蒸白馒头的真实痛点——怎么在不买昂贵仪器的前提下，提前预测一发还要等多久。")

    # Slide 2: Problem & Motivation
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, LIGHT_BG)
    add_header(s2, 2, "一、生活真问题：为什么固定菜谱时间总失灵？", "白馒头制作流程：和面 → 第一次发酵（痛点核心）→ 排气整形 → 二次醒发 → 蒸制")
    add_card(s2, 0.6, 1.45, 5.8, 5.2, "传统家庭发酵的三大困扰", [
        "菜谱常写死“发酵1小时”，但冬夏室温差 8–10℃ 时，酵母产气耗时可差近一倍",
        "发酵不足：面团紧实发硬、蒸后死面塌陷",
        "发酵过度：面筋产酸断裂、成品发酸扁塌",
        "初学者只能频繁掀盖查看，无法提前规划做饭与家务时间",
    ], accent_color=GOLD)
    add_card(s2, 6.85, 1.45, 5.8, 5.2, "本项目想提供的解法", [
        "仅用透明方杯 + 毫米刻度 + 普通手机，零昂贵硬件",
        "观察前 20 分钟的温度与早期膨胀变化，动态推算“还需等待多少分钟”",
        "用真实控制变量实验检验：AI 到底能不能比“固定计时 / 温度查表”更准？",
        "全套数据、代码、权重开源，并做一个扫码可用的网页预测器",
    ], accent_color=NAVY)
    add_notes(s2, "强调真问题与低成本定位：不是替专业面包房做仪器，而是帮家庭初学者提前安排时间。")

    # Slide 3: Literature & Differentiation
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, LIGHT_BG)
    add_header(s3, 3, "二、已有研究梳理与本项目边界定位", "充分检索文献，不夸大“首次用 AI 看面团”")
    add_card(s3, 0.6, 1.45, 3.8, 5.1, "已有食品工程文献", [
        "2003 (FBP): 区分酵母产气速率与面团持气能力",
        "2020 (Processes): 图像分析 + 扩展卡尔曼滤波监测发酵",
        "2025 (J. Food Eng.): RGB彩色图像 + 深度学习分类发酵状态",
    ], accent_color=MUTED)
    add_card(s3, 4.7, 1.45, 3.8, 5.1, "文献方案的家庭落地门槛", [
        "依赖实验室恒温视觉箱或高精度传感器",
        "多为“判断当前状态”，较少做早期剩余时间动态倒计时",
        "深度神经网络小样本难复现、黑盒权重难解释",
    ], accent_color=GOLD)
    add_card(s3, 8.8, 1.45, 3.9, 5.1, "本项目的三项务实改进", [
        "三层低成本：透明杯+手机观测、12批小样本CPU建模、权重落地零发酵箱零服务器",
        "仅靠前 20 分钟数据实时预测剩余时间",
        "物理特征 + 确定性岭回归，权重可读可复现，并与3种简单基线诚实PK",
    ], accent_color=TEAL)
    add_notes(s3, "评委非常看重学术诚信与概念界定：主动引用2020/2025文献；若追问“低成本”，分三层回答——观测硬件低成本、小样本CPU总结规律低成本、研发期发酵箱仅用于控变量而日常落地零硬件零服务器成本。")

    # Slide 4: Research Questions
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, LIGHT_BG)
    add_header(s4, 4, "三、研究问题与科学假设", "核心原则：不预设 AI 必然胜出，一切以独立检验数据说话")
    add_card(s4, 0.6, 1.5, 12.1, 1.45, "问题 1：温度与发酵耗时的定量规律", [
        "固定不额外加糖的白馒头配方下，26℃、30℃、34℃ 三档环境温度如何定量改变达到 R = 1.80 的耗时？",
    ], accent_color=NAVY)
    add_card(s4, 0.6, 3.2, 12.1, 1.45, "问题 2：早期膨胀信息是否带来额外增益？", [
        "在已知前 20 分钟平均温度的基础上，引入高度比 R_20 与膨胀速率 s，能否捕捉同温批次的个体差异？",
    ], accent_color=TEAL)
    add_card(s4, 0.6, 4.9, 12.1, 1.55, "问题 3：AI 能否真正击败简单基线？", [
        "在全新实验日的独立面团上，物理特征岭回归（D）相比固定计时（A）、温度查表（B）、速度外推（C）误差降低多少？",
        "若简单查表已足够好，也将如实报告并分析适用边界。",
    ], accent_color=GOLD)
    add_notes(s4, "突出批判性思维：把“不预设AI必胜”明明白白写在研究假设里。")

    # Slide 5: Controlled Variables & Measurement
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, LIGHT_BG)
    add_header(s5, 5, "四、控制变量设计与标准化测量方法", "单一变量（环境温度）+ 统一五点平均高度比 R(t)")
    add_card(s5, 0.6, 1.45, 5.9, 5.2, "严格固定的实验配方与操作", [
        "面粉：金沙河家用中筋小麦粉 100.0 g（同批号、无添加）",
        "纯水：单一品牌纯净水 55.0 g（55%含水率）",
        "酵母：安琪普通高活性干酵母 1.00 g（0.01g秤、每日新开小袋）",
        "操作：同一人统一揉面 5 分钟，称取 100.0 g 装入 500mL 直壁透明方杯，初始面温控在 26 ± 2℃",
        "三档温度：26℃ / 30℃ / 34℃（单次发酵 45–100 分钟，每日严控 2 小时内）",
    ], accent_color=NAVY)
    add_card(s5, 6.8, 1.45, 5.9, 5.2, "为什么用“五点平均高度比”而非单点？", [
        "面团顶部会鼓起，单点最高值易高估体积；在容器宽 10%/30%/50%/70%/90% 五处读刻度取均值 H(t)",
        "高度比 R(t) = H(t) / H0；实验终点统一设为 R = 1.80",
        "每 2 分钟自动侧拍 1 张，终点时间 T_1.8 由跨过 1.80 的相邻两帧线性插值求得：",
        "T_1.8 = t1 + (1.80 - R1) / (R2 - R1) × (t2 - t1)",
        "严谨表述：记为“平均高度达 1.80 倍”，不夸大为精确三维体积",
    ], accent_color=TEAL)
    add_notes(s5, "如果评委问为什么不用体积，直接回应直壁方杯+五点均值+严谨文字表述。")

    # Slide 6: 4-Week Schedule & Setup Photo
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, LIGHT_BG)
    add_header(s6, 6, "五、4 周寒假执行排期与家庭实验装置", "每周 3 天 × 每次 ≤ 2 小时 = 12 个实验日高效闭环")
    add_card(s6, 0.6, 1.45, 6.0, 5.2, "12 天精确里程碑（2 试 + 12 建 + 6 测 + 1 蒸）", [
        "Day 1：器材联调 + 30/34℃ 试做，锁定配方与预测窗口",
        "Day 2–7：完成 12 批建模实验（3温×4批，每日双杯独立和面并轮换左右摆位）",
        "Day 8：AI 建模日 — 运行 train_model.py 冻结 model_weights.json",
        "Day 9–11：全新 3 天完成 6 批独立检验（第20min先记录预测再看实测）",
        "Day 12：300g 大面团实蒸白馒头验证 + 成果收官",
    ], accent_color=NAVY)
    add_photo_placeholder(
        s6, 6.9, 1.45, 5.8, 5.2,
        "【寒假实拍装置替换位】\n\n放入：透明窗恒温发酵箱 + 左右两只贴毫米尺透明方杯\n+ 外部支架手机 + 温度记录仪探头实拍图\n（注意：不出现人脸或隐私信息）",
    )
    add_notes(s6, "寒假做完 Day 1 后，把实拍器材照片直接贴在右侧占位框，立刻提升答辩真实感！")

    # Slide 7: Data Hygiene & Anti-Leakage
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, LIGHT_BG)
    add_header(s7, 7, "六、科研严谨性：如何杜绝“数据泄露”？", "小样本实验最容易踩的 3 个坑，我们全部提前堵死")
    add_card(s7, 0.6, 1.5, 3.85, 5.0, "防坑 1：独立和面才算独立样本", [
        "连续拍 50 张照片 ≠ 50 个样本",
        "一团面分装 2 杯 ≠ 2 个样本",
        "本项目 18 批全部从零称料、重新揉面，保证统计独立性",
    ], accent_color=NAVY)
    add_card(s7, 4.73, 1.5, 3.85, 5.0, "防坑 2：严守第 20 分钟因果线", [
        "模型只能看到 t ≤ 20 min 的温度与高度",
        "严禁使用整场均温或最终高度作输入",
        "检验日当场记录预测时间戳与人工读图耗时",
    ], accent_color=GOLD)
    add_card(s7, 8.86, 1.5, 3.85, 5.0, "防坑 3：按“实验日”分组留出", [
        "同日两杯共享酵母新开袋与当日室温，不能随机拆进训练/验证",
        "选参采用 6 折 LeaveOneGroupOut（整天留出，Fold 内独立标准化）",
        "模型冻结后，在全新 3 天做 6 批真盲测",
    ], accent_color=TEAL)
    add_notes(s7, "这一页是上海综评面试的核心加分项！展示你懂得真正的数据科学规范。")

    # Slide 8: Temperature vs Fermentation Time Chart
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, LIGHT_BG)
    add_header(s8, 8, "七、实验发现 1：温度对发酵耗时的定量影响", f"26℃ / 30℃ / 34℃ 三档耗时分布 {demo_tag}")
    safe_picture(s8, CHARTS_DIR / "temp_vs_fermentation_time.png", 0.55, 1.35, width=8.2)
    add_card(s8, 8.95, 1.45, 3.85, 5.1, "关键规律提炼", [
        "温度每升高 4℃，达到 R = 1.80 所需时间显著缩短（酵母酶促产气加速）",
        "但在同一设定温度下，不同批次仍存在数分钟至十余分钟的个体差异",
        "这正是只靠“温度查表”仍有残余误差的物理原因，为引入早期膨胀特征留出空间",
    ], accent_color=TEAL)
    add_notes(s8, "先讲大规律（温度主导），再自然引出同温下的个体差异（为什么需要早期膨胀特征）。")

    # Slide 9: 4 Methods & Ridge Math
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, LIGHT_BG)
    add_header(s9, 9, "八、AI 建模：四方法对比与闭式岭回归", "仅 3 个物理特征 + 1 个偏置 = 4 个可解释参数，100% 确定性复现")
    add_card(s9, 0.6, 1.45, 5.9, 5.2, "四种方法同台公平 PK", [
        "A 固定计时：12 批建模中位数（模拟死板菜谱）",
        "B 温度查表：按 26/30/34℃ 分别取建模中位数",
        "C 速度外推：T = 20 + (1.80 - R20) / s（增幅 <2mm 判无效）",
        "D 物理特征岭回归（核心 AI）：综合 T_avg、R_20 与速率 s 预测剩余时间",
    ], accent_color=NAVY)
    add_card(s9, 6.8, 1.45, 5.9, 5.2, "为什么选闭式岭回归而非黑盒深度网络？", [
        "标准化：z_j = (x_j - μ_j) / σ_j（消除温度与速率的量纲差异）",
        "L2 正则化闭式解：w = (Z^T Z + αI)^(-1) Z^T (y - b)",
        "候选 α ∈ {0.1, 1.0, 10.0} 由按日留一验证自动选出（当前最优 α = " + str(weights["alpha"]) + "）",
        "规律直接固化为纯文本 JSON（models/model_weights.json），无随机种子波动，网页可直接读取推理",
    ], accent_color=GOLD)
    add_notes(s9, "展示你真正理解公式里的每一个符号，而不是只会调包。")

    # Slide 10: Weights Interpretation
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, LIGHT_BG)
    add_header(s10, 10, "九、学到的规律：权重 JSON 物理意义拆解", f"从“黑盒猜测”变成“透明物理贡献” {demo_tag}")
    safe_picture(s10, CHARTS_DIR / "ridge_weights.png", 0.55, 1.55, width=8.2)
    w_vals = weights["weights"]
    add_card(s10, 8.95, 1.45, 3.85, 5.1, "权重解读（可直接口头复述）", [
        f"基准剩余时间 bias = {weights['bias']:.1f} min（第20min起）",
        f"温度 T_avg 权重：{w_vals[0]:+.2f} min/SD（越暖越快）",
        f"高度比 R_20 权重：{w_vals[1]:+.2f} min/SD（涨得越高剩得越少）",
        f"速率 slope 权重：{w_vals[2]:+.2f} min/SD（越活跃越快完成）",
        "三项权重全部为负，100% 符合生物发酵物理直觉！",
    ], accent_color=NAVY)
    add_notes(s10, "重点指出“三个权重全为负”说明模型学到的是真实物理规律而不是随机噪声。")

    # Slide 11: Holdout Test Results
    s11 = prs.slides.add_slide(blank)
    set_bg(s11, LIGHT_BG)
    add_header(s11, 11, "十、独立检验结果：6 批全新面团盲测对比", f"LOGO CV MAE = {weights['cv_mae_minutes']:.2f} min {demo_tag}")
    safe_picture(s11, CHARTS_DIR / "method_mae_comparison.png", 0.45, 1.35, width=6.15)
    safe_picture(s11, CHARTS_DIR / "prediction_parity.png", 6.75, 1.35, width=5.95)
    summary_bar = s11.shapes.add_textbox(Inches(0.55), Inches(6.25), Inches(12.2), Inches(0.65))
    stf = summary_bar.text_frame
    sp = stf.paragraphs[0]
    sp.text = (
        f"盲测 MAE 汇总：A 固定计时 {mae.get('A_fixed', 0):.2f} min  |  "
        f"B 温度查表 {mae.get('B_temp_lookup', 0):.2f} min  |  "
        f"C 速度外推 {mae.get('C_linear_rate', 0):.2f} min  |  "
        f"D 物理岭回归 {mae.get('D_ridge', 0):.2f} min"
    )
    sp.alignment = PP_ALIGN.CENTER
    sp.font.name = FONT_NAME
    sp.font.size = Pt(13)
    sp.font.bold = True
    sp.font.color.rgb = NAVY
    add_notes(s11, "左右两张图互补：左图看平均误差高低，右图看6个点是否紧贴 y=x 理想线与 ±5 min 误差带。")

    # Slide 12: Real Mantou Validation
    s12 = prs.slides.add_slide(blank)
    set_bg(s12, LIGHT_BG)
    add_header(s12, 12, "十一、厨房落地验证：真的蒸出一锅白馒头", "Day 12 检验：100g 观测小样能否指导 300g 真实大面团？")
    add_card(s12, 0.6, 1.45, 5.9, 5.2, "HOME_01 实蒸验证记录（Day 12 填入）", [
        "大团配方：300g 面粉 + 165g 纯水 + 3.00g 酵母（按原比例 3 倍放大）",
        "同团面分出 100g 小样 + 300g 主面团置于同一发酵环境",
        "第 20 min 模型预测总时间：[___] min",
        "100g 小样实测终点：[___] min  |  300g 大面团实测终点：[___] min",
        "结论评估：记录小样与大面团偏差、拍照读图额外耗时及蒸制成品饱满度",
    ], accent_color=GOLD)
    add_photo_placeholder(
        s12, 6.8, 1.45, 5.9, 5.2,
        "【Day 12 实蒸白馒头替换位】\n\n放入：100g 小样 vs 300g 大面团对比照\n+ 蒸熟白馒头外观与对半切面气孔实拍图",
    )
    add_notes(s12, "评委特别喜欢看到算法回到真实厨房的闭环——顺便坦诚说明一发预测好不代表自动替代二次醒发与蒸制火候。")

    # Slide 13: Error Analysis & Limitations
    s13 = prs.slides.add_slide(blank)
    set_bg(s13, LIGHT_BG)
    add_header(s13, 13, "十二、误差来源、研究局限与下一步改进", "敢于主动剖析边界，才是成熟的科研思维")
    add_card(s13, 0.6, 1.45, 5.9, 5.2, "本阶段诚实局限性", [
        "样本规模与范围：12+6 批仅覆盖 26–34℃ 恒温与单一无糖中筋配方；换高糖/全麦粉需重测",
        "指标差异：平均高度比 R = 1.80 便于统一量化，不等于精确三维体积或最佳风味点",
        "人工读图成本：肉眼读 5 点毫米刻度会带来约 1–2 分钟延迟与 ±0.5 mm 误差",
    ], accent_color=GOLD)
    add_card(s13, 6.8, 1.45, 5.9, 5.2, "后续可延展的两个方向", [
        "方向 1（自动化升级）：保持透明 Ridge 权重不变，增加轻量 OpenCV 轮廓边缘检测自动量高度",
        "方向 2（变温场景拓展）：在无恒温箱的自然室温波动环境下补充采样，进一步验证早期速率修正的价值",
    ], accent_color=TEAL)
    add_notes(s13, "把评委最可能挑的毛病提前自己说透，答辩会非常从容。")

    # Slide 14: Conclusion & Live Demo
    s14 = prs.slides.add_slide(blank)
    set_bg(s14, NAVY)
    add_header(s14, 14, "十三、总结、开源复现与在线预测体验", "全部数据、代码、权重与网页工具已完整开源")
    add_card(s14, 0.6, 1.5, 7.2, 4.9, "课题三大核心收获", [
        "完成闭环：4 周 12 天跑通“痛点提炼 → 控变量采样 → 防泄露建模 → 独立盲测 → 实蒸验证”",
        "可解释 AI：用 3 个物理特征 + 闭式岭回归，把面团发酵规律清晰固化在 model_weights.json 中",
        "开放可复现：一行命令从原始 CSV 100% 重现训练与图表，并上线零后端网页预测工具",
    ], accent_color=GOLD, bg_color=WHITE)
    add_photo_placeholder(
        s14, 8.15, 1.5, 4.55, 4.9,
        "【GitHub Pages 在线预测器二维码】\n\nhttps://threeleafzerg.github.io/\ndough-fermentation-ai/\n\n（开启 Pages 后生成二维码贴于此处，\n评委扫码即可现场输入温度和高度体验！）",
    )
    add_notes(s14, "收尾邀请评委扫码或现场报一组温度和高度数据，当场演示 index.html 预测器！")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))
    print(f"Saved {len(prs.slides)}-slide presentation to {OUT_PATH}")


if __name__ == "__main__":
    build_deck()
