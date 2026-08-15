# -*- coding: utf-8 -*-
"""
plot_common.py —— 论文绘图统一样式模块（Wong/Okabe-Ito 色盲友好版，v2）
======================================================================
配色依据：colorscheme.m 的 Wong(2011)/Okabe-Ito 色盲友好调色板。
语义映射（用户确认，2026-08-14）：
    蓝   = 可容许谱 / 凹 / 满足    （正面，本文主结果）
    朱红 = 递增谱   / 凸 / 违反    （异常）
    蓝绿 = 非单调 / 中性 / 第三类
    红紫/橙/黄 = 辅助
跨图语义完全一致，消除旧版「曲线图红=可容许 vs 热图红=凸」的冲突。

规范要点：
1. 统一 palette（Wong 7 色 + 明度梯度），跨图同语义同色
2. 字号 >= 8pt（tick 8 / axis 9 / legend 8 / panel 10），Times New Roman
3. 尺寸：单栏 8.5cm / 双栏 17cm / 横排大图 15cm（figsize 用 FIG.CM）
4. 面板标签 (a)(b)(c) 放子图上方外部、左对齐加粗（不与内容重叠）
5. 导出：300dpi PNG + 矢量 PDF 双格式
6. 网格极淡（alpha 0.15），参考线虚线专属色
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------- 固定研究纪元（TLE 传播可复现） ----------------
import datetime as _dt
RESEARCH_EPOCH = _dt.datetime(2026, 8, 10, 6, 0, 0, tzinfo=_dt.timezone.utc)

def epoch_jd():
    from sgp4.conveniences import jday
    e = RESEARCH_EPOCH
    return jday(e.year, e.month, e.day, e.hour, e.minute, e.second)

# ---------------- 路径 ----------------
PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR   = os.path.join(PAPER_DIR, "figures")       # PNG 预览
PDFDIR   = os.path.join(PAPER_DIR, "figures_pdf")   # PDF 投稿包
DATADIR  = os.path.join(PAPER_DIR, "figures_data")
for _d in (FIGDIR, PDFDIR, DATADIR):
    os.makedirs(_d, exist_ok=True)

# ---------------- 尺寸 ----------------
FIG = type('FIG', (), {'CM': 1 / 2.54})()
W_FULL = 17.0   # 双栏全宽 cm
W_HALF = 8.5    # 单栏 cm
W_LAND = 15.0   # 横排大图 cm

# ---------------- 配色 palette（Wong 2011 / Okabe-Ito 色盲友好） ----------------
class C:
    # 语义主色
    ADM   = '#0072B2'   # 深蓝：可容许谱 / 凹 / 满足（正面）
    INC   = '#D55E00'   # 朱红：递增谱 / 凸 / 违反（异常）
    TIE   = '#009E73'   # 蓝绿：非单调 / 中性 / 第三类
    # 辅助色（Wong 其余）
    SKY   = '#56B4E9'   # 天蓝
    PURPLE= '#CC79A7'   # 红紫
    ORANGE= '#E69F00'   # 橙
    YELLOW= '#F0E442'   # 黄
    BLACK = '#000000'
    GREY  = '#808080'   # 灰
    GRID  = '#BBBBBB'   # 网格
    REF   = '#333333'   # 参考线（深灰虚线）

# 可容许谱 4 条曲线：蓝色系明度梯度（深→浅）
ADM_RAMP = ['#003f5c', '#0072B2', '#2E86C1', '#85C1E9']
# 递增谱 3 条曲线：红色系明度梯度（深→浅）
INC_RAMP = ['#C24A00', '#D55E00', '#F0A45A']

# 热图三色（凹 / 凸 / 非单调）—— 与语义主色一致
HEATMAP_3 = ['#0072B2', '#D55E00', '#009E73']   # 蓝=凹 红=凸 绿=非单调

# ---------------- 全局样式（统一绝对字号，不随图宽缩放） ----------------
def style(scale=1.0):
    """统一样式上下文。字号为绝对 pt（打印尺寸固定，不随导出宽度缩放）。"""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8.5,
        'axes.labelsize': 9.5,
        'axes.titlesize': 9.5,
        'xtick.labelsize': 8.0,
        'ytick.labelsize': 8.0,
        'legend.fontsize': 8.0,
        'axes.linewidth': 0.8,
        'lines.linewidth': 1.1,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'axes.spines.top': True,
        'axes.spines.right': True,
        'axes.axisbelow': True,
    })


# ---------------- 导出（PDF + PNG 双格式） ----------------
def export(fig, name, width_cm, png_dir=FIGDIR, pdf_dir=PDFDIR):
    png_path = os.path.join(png_dir, f"fig{name}.png")
    pdf_path = os.path.join(pdf_dir, f"fig{name}.pdf")
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"  saved: {os.path.basename(png_path)} ({width_cm:.1f}cm) + PDF")
    return png_path, pdf_path


# ---------------- 布局工具 ----------------
def panel_label(ax, label, desc=None, fs=10.5, color='black'):
    """面板标签 (a)(b)(c) 放子图上方外部、左对齐（不与图内容重叠）。
    desc 可选：面板描述，并入标签字符串（可指定语义色）。"""
    title = f"({label})" + (f"  {desc}" if desc else "")
    ax.set_title(title, loc='left', fontsize=fs, pad=4, color=color)
    return ax.title


def panel_label_inside(ax, label, x=0.02, y=0.94, fs=10):
    """备用：图内左上角标签（仅在确实需要时用）。"""
    ax.text(x, y, f"({label})", transform=ax.transAxes, fontsize=fs,
            va='top', ha='left', zorder=10)


def legend_top(ax, ncol=None, fs=8.0, y_off=1.18):
    """图例放图上方横排，不遮数据。"""
    ncol = ncol or len(ax.get_legend_handles_labels()[0])
    leg = ax.legend(loc='upper center', bbox_to_anchor=(0.5, y_off),
                    ncol=ncol, frameon=False, fontsize=fs,
                    columnspacing=1.2, handlelength=1.5, handletextpad=0.4,
                    borderaxespad=0.0)
    return leg


def legend_inside(ax, loc='best', fs=8.0, frameon=False, ncol=1):
    """图例放图内（自动选择不遮数据的角落）。"""
    return ax.legend(loc=loc, frameon=frameon, fontsize=fs, ncol=ncol,
                     handlelength=1.4, handletextpad=0.4, borderaxespad=0.3,
                     columnspacing=0.9)


def ref_line(ax, x=None, y=None, color=C.REF, ls='--', lw=1.2, alpha=0.9):
    """参考线：虚线 + 专属色（与数据视觉分离）。"""
    if x is not None:
        ax.axvline(x, color=color, ls=ls, lw=lw, alpha=alpha, zorder=3)
    if y is not None:
        ax.axhline(y, color=color, ls=ls, lw=lw, alpha=alpha, zorder=3)


def ref_annot(ax, text, x, y, fs=8.0, gap=0.008, color=C.REF, ha='left'):
    """参考线文字标注：va='bottom' 放线上方留间隙，不压线。"""
    ax.text(x, y + gap, text, fontsize=fs, color=color,
            va='bottom', ha=ha, zorder=5)


def grid_on(ax, axis='both', alpha=0.15):
    """极淡网格（不喧宾夺主）。"""
    ax.grid(True, ls=':', color=C.GRID, alpha=alpha, lw=0.7, axis=axis)


# ---------------- 程序化验证 ----------------
def check_fig(png_path, pdf_path, min_size_bytes=15000, expect_w_cm=None):
    ok = True
    msgs = []
    for p, tag in ((png_path, 'PNG'), (pdf_path, 'PDF')):
        if not os.path.exists(p):
            return False, [f"MISSING {tag}: {p}"]
        sz = os.path.getsize(p)
        if sz < min_size_bytes:
            ok = False
            msgs.append(f"{tag} 过小: {sz}B")
        if p.endswith('.pdf'):
            with open(p, 'rb') as fh:
                head = fh.read(5)
            if head != b'%PDF-':
                ok = False
                msgs.append(f"PDF 头无效: {head}")
    if ok and not msgs:
        msgs.append("files OK")
    return ok, msgs
