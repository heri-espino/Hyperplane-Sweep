import argparse,json
from pathlib import Path
from hyperplane_sweep.benchmarks.biqmac import audit_archive
p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('output');a=p.parse_args();Path(a.output).write_text(json.dumps(audit_archive(a.archive),indent=2)+'\n')
