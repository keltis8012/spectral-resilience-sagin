# -*- coding: utf-8 -*-
"""Figure style for the application-side drafts (Wong / Okabe-Ito palette,
8.5 pt serif, 300 dpi raster + vector PDF), matching the manuscript style."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIG = type('FIG', (), {'CM': 1 / 2.54})()
W_FULL = 17.0
W_HALF = 8.5


class C:
    ADM = '#0072B2'
    INC = '#D55E00'
    TIE = '#009E73'
    SKY = '#56B4E9'
    PURPLE = '#CC79A7'
    ORANGE = '#E69F00'
    YELLOW = '#F0E442'
    BLACK = '#000000'
    GREY = '#808080'
    GRID = '#BBBBBB'
    REF = '#333333'


ADM_RAMP = ['#003f5c', '#0072B2', '#2E86C1', '#85C1E9']
INC_RAMP = ['#C24A00', '#D55E00', '#F0A45A']


def style():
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
        'lines.linewidth': 1.2,
        'figure.dpi': 110,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'axes.axisbelow': True,
    })


def panel_label(ax, label, desc=None, fs=10.0):
    ax.set_title('(' + label + ')' + ('  ' + desc if desc else ''), loc='left',
                 fontsize=fs, pad=4)


def grid_on(ax, axis='both'):
    ax.grid(True, ls=':', color=C.GRID, alpha=0.35, lw=0.6, axis=axis)


def export(fig, name, outdir):
    png = os.path.join(outdir, name + '.png')
    pdf = os.path.join(outdir, name + '.pdf')
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    print('  saved:', png, 'and', pdf)
    return png, pdf
