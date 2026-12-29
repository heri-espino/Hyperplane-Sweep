"""Two-slot immutable checkpoint; manifest is committed last. Single writer only."""
from pathlib import Path
import json, os
import numpy as np
from ..benchmarks.persistence import atomic_json,sha256,atomic_replace

def save_checkpoint(folder,y,state):
    root=Path(folder);root.mkdir(parents=True,exist_ok=True)
    receipt=root/'checkpoint.json'
    current=json.loads(receipt.read_text())['slot'] if receipt.exists() else 1
    slot=1-current; dest=root/f'factor-{slot}.npy'; temp=root/f'factor-{slot}.tmp.npy'
    mm=np.lib.format.open_memmap(temp,mode='w+',dtype=y.dtype,shape=y.shape)
    for i in range(0,len(y),4096): mm[i:i+4096]=y[i:i+4096]
    mm.flush(); del mm
    # Windows _commit (os.fsync) requires a writable descriptor.
    # The memmap is already flushed and closed; reopen without truncating.
    with open(temp,'r+b') as f: os.fsync(f.fileno())
    atomic_replace(temp,dest)
    atomic_json(receipt,{'slot':slot,'sha256':sha256(dest),'state':state})

def load_checkpoint(folder,identity):
    root=Path(folder); rec=json.loads((root/'checkpoint.json').read_text()); p=root/f"factor-{rec['slot']}.npy"
    if rec['state']['identity']!=identity or sha256(p)!=rec['sha256']: raise ValueError('Checkpoint identity or checksum mismatch')
    return np.load(p,mmap_mode='r',allow_pickle=False),rec['state']
