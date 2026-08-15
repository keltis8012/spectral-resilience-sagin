# -*- coding: utf-8 -*-
"""
论文图表重绘 v2（Wong/Okabe-Ito 色盲友好版）：
Fig. 3  公理体系与金融对比（原创紫 / 移植绿 / 结构橙）—— 双栏 17cm
Fig. S9 公理验证矩阵（6 公理 × 7 谱，蓝=满足 红=违反）—— 双栏 17cm
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (C, FIG, W_FULL, style, export, check_fig, FIGDIR, PDFDIR)

# ================= Fig. 3 公理-金融对比 =================
def fig_3():
    style()
    axioms = [
        ('A1', 'Profile monotonicity',      'Monotonicity (flipped)',       'translated'),
        ('D1', 'Hetero law-invariance',     'Law-invariance (generalized)', 'original'),
        ('A2', 'Fatou continuity',          'Fatou property',               'translated'),
        ('D2', 'Standby redundancy',        'Translation invariance',       'original'),
        ('P1', 'Scaling invariance (Φ-A)',  'Positive homogeneity',         'translated'),
        ('A3', 'Subadditivity (structural)','Subadditivity (substantive)',  'structural'),
        ('A4', 'Redundancy concavity',      '— (no analogue)',              'original'),
    ]
    colors = {'original': C.PURPLE, 'translated': C.TIE, 'structural': C.ORANGE}

    fig, ax = plt.subplots(figsize=(W_FULL * FIG.CM, 5.6 * FIG.CM))
    n = len(axioms)
    for i, (aid, nm, fin, typ) in enumerate(axioms):
        yy = n - 1 - i
        ax.barh(yy, 1, height=0.62, color=colors[typ], alpha=0.85, zorder=2,
                edgecolor='white', lw=0.6)
        ax.text(0.015, yy, f'{aid}', va='center', fontsize=9.5,
                color='white', zorder=3)
        ax.text(0.085, yy, nm, va='center', fontsize=9, color='white',
                zorder=3)
        ax.text(0.52, yy, '$\\Leftarrow$', va='center', ha='center', fontsize=12,
                color='white', zorder=3)
        ax.text(0.565, yy, fin, va='center', fontsize=8.5, color='white',
                zorder=3)
    ax.set_xlim(0, 1.18)
    ax.set_ylim(-0.6, n - 0.4)
    ax.axis('off')

    leg = [Patch(color=C.PURPLE, label='Original (network-specific)'),
           Patch(color=C.TIE, label='Translated from finance'),
           Patch(color=C.ORANGE, label='Structural (no fin. burden)')]
    ax.legend(handles=leg, loc='lower center', frameon=False, fontsize=8.5,
              bbox_to_anchor=(0.5, -0.06), ncol=3, columnspacing=1.4)
    fig.tight_layout()
    png, pdf = export(fig, '3_axioms_vs_finance', W_FULL)
    return png, pdf

# ================= Fig. S9 公理验证矩阵 =================
def fig_S9():
    style()
    matrix = np.array([
        [1, 1, 1, 1, 1, 1, 1],  # A1
        [1, 1, 1, 1, 1, 1, 1],  # D1
        [1, 1, 1, 1, 1, 1, 1],  # A2
        [1, 1, 1, 1, 1, 1, 1],  # D2
        [1, 1, 1, 1, 1, 1, 1],  # A3
        [1, 1, 1, 1, 0, 0, 0],  # A4
    ], int)
    sp_labels = ['$2(1{-}q)$', '$1$', '$3(1{-}q)^2$',
                 '$1.5\\sqrt{1{-}q}$', '$2q$', '$3q^2$', '$e^{3q}$']
    ax_labels = ['A1', 'D1', 'A2', 'D2', 'A3', 'A4']

    fig, ax = plt.subplots(figsize=(W_FULL * FIG.CM, 5.2 * FIG.CM))
    cmap = mcolors.ListedColormap([C.INC, C.ADM])   # 0=违反(红) 1=满足(蓝)
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i in range(6):
        for j in range(7):
            mark = '$\\checkmark$' if matrix[i, j] else '$\\times$'
            ax.text(j, i, mark, ha='center', va='center', fontsize=11,
                    color='white')
    ax.set_xticks(range(7))
    ax.set_xticklabels(sp_labels, fontsize=9, rotation=15, ha='right')
    ax.set_yticks(range(6))
    ax.set_yticklabels(ax_labels, fontsize=9.5)
    ax.axvline(3.5, color='white', lw=2.4)      # 可容许/递增分隔
    ax.set_xlabel('Spectrum $\\varphi(q)$')
    ax.set_ylabel('Axiom / Definition')

    fig.text(0.50, 0.965, 'A4 is the only axiom discriminating admissibility',
             fontsize=9, ha='center', color=C.REF)
    fig.text(0.295, 0.02, 'admissible (non-increasing)', fontsize=8.5,
             ha='center', color=C.ADM, style='italic')
    fig.text(0.705, 0.02, 'increasing (inadmissible)', fontsize=8.5,
             ha='center', color=C.INC, style='italic')
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1], fraction=0.03, pad=0.02)
    cbar.ax.set_yticklabels(['violated', 'satisfied'], fontsize=8)
    fig.subplots_adjust(top=0.90, bottom=0.12)
    png, pdf = export(fig, 'S9_axiom_matrix', W_FULL)
    return png, pdf

if __name__ == '__main__':
    ok_all = True
    for fn in (fig_3, fig_S9):
        png, pdf = fn()
        ok, msgs = check_fig(png, pdf)
        print(f"  check: {msgs}")
        ok_all = ok_all and ok
    print('All saved | OK' if ok_all else 'FAIL')
