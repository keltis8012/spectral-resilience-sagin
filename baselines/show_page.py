# -*- coding: utf-8 -*-
"""Print page context around keyword hits."""
import io, os, sys, re
sys.stdout.reconfigure(encoding='utf-8')
D = r"D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\new20261117\02_experiments\baselines\formula_sources"

def show(fn, page_1based, before=28, after=28):
    txt = io.open(os.path.join(D, fn), encoding='utf-8', errors='ignore').read()
    pages = txt.split('\f')
    p = pages[page_1based-1]
    lines = p.split('\n')
    print("="*110)
    print(fn, "PAGE", page_1based, f"({len(lines)} lines)")
    print("="*110)
    for i,l in enumerate(lines):
        print(f"{i:4d}| {l}")

if __name__ == '__main__':
    fn = sys.argv[1]; pg = int(sys.argv[2])
    show(fn, pg)
