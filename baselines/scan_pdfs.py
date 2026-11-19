# -*- coding: utf-8 -*-
"""Scan extracted PDF text for metric definitions with page numbers."""
import re, io, os, sys
sys.stdout.reconfigure(encoding='utf-8')

D = r"D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\new20261117\02_experiments\baselines\formula_sources"
files = ["Guo2025_TCOMM.txt", "Zhou2025_IoTJ.txt", "Xiao2025_SST.txt"]

PAT = re.compile(r"(resilience|robustness|entropy|efficiency|integrity|connectivity|index|metric)", re.I)

for fn in files:
    txt = io.open(os.path.join(D, fn), encoding='utf-8', errors='ignore').read()
    pages = txt.split('\f')
    print("=" * 110)
    print(fn, "pages:", len(pages))
    for pi, p in enumerate(pages):
        lines = p.split('\n')
        hits = []
        for i, l in enumerate(lines):
            s = l.strip()
            if len(s) < 6:
                continue
            if re.search(r"(defined as|is defined|we define|formulated as|given by|expressed as|=\s*$|\bR\s*=|\bE\s*=)", s, re.I) and PAT.search(s):
                hits.append((i, s))
        if hits:
            print(f"--- page {pi+1} ---")
            for i, s in hits[:14]:
                print(f"  L{i}: {s[:170]}")
