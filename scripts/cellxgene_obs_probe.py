import warnings; warnings.filterwarnings('ignore')
import sys, numpy as np, h5py
from collections import Counter
sys.path.insert(0,'.')
from cellxgene_probe import RangeFile, read_group_col
url, label = sys.argv[1], sys.argv[2]
f = RangeFile(url); h = h5py.File(f,'r')
g = h['obs']
print('==', label); print('obs columns:', list(g.keys()))
for col in ['cell_type','donor_id','assay','sex','disease','suspension_type']:
    v = read_group_col(g, col)
    if v is None: continue
    c = Counter(v)
    print(f'\n-- {col}: {len(c)} levels')
    for k,n in c.most_common(14): print(f'    {n:>9}  {k}')
h.close()
