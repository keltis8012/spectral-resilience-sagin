# -*- coding: utf-8 -*-
import io, os, sys, re
sys.stdout.reconfigure(encoding='utf-8')
D = r"D:\Paper\Theory of Resilience Metrics for Heterogeneous Nodes\new20261117\02_experiments\baselines\formula_sources"

def pages_of(fn):
    txt = io.open(os.path.join(D, fn), encoding='utf-8', errors='ignore').read()
    return txt.split('\f')

def grep(fn, pattern, maxhits=60):
    pages = pages_of(fn)
    rx = re.compile(pattern, re.I)
    n=0
    for pi,p in enumerate(pages):
        for li,l in enumerate(p.split('\n')):
            if rx.search(l):
                print(f"p{pi+1:>3d} L{li:>3d}: {l.strip()[:180]}")
                n+=1
                if n>=maxhits: return
    print(f"[{n} hits]")

if __name__ == '__main__':
    fn, pat = sys.argv[1], sys.argv[2]
    grep(fn, pat, int(sys.argv[3]) if len(sys.argv)>3 else 60)
