import argparse,json,hashlib,csv
from pathlib import Path
import numpy as np
from hyperplane_sweep.benchmarks.inference import paired_tests
from hyperplane_sweep.benchmarks.visualization import holm_plot
p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('cohort');p.add_argument('output',type=Path);a=p.parse_args()
with np.load(a.input,allow_pickle=False) as z:
    v=z['values']; g=z['graphs']; assert len(g)==len(v) and len(set(g.tolist()))==len(g)
rows=paired_tests(v,a.cohort);a.output.mkdir(parents=True,exist_ok=True)
with (a.output/'pairwise.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
holm_plot(rows,a.output/'holm')
(a.output/'manifest.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),graphs=g.tolist(),starts=v.shape[1],cohort=a.cohort,coverage='caller must independently audit full intended cohort'),indent=2))
