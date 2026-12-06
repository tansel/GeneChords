import json, sys, warnings
warnings.filterwarnings('ignore')
import h5py, numpy as np, requests, io

class RangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP range requests, with a block cache."""
    def __init__(self, url, block=1<<22):
        self.url, self.block, self.pos = url, block, 0
        self.sess = requests.Session()
        h = self.sess.head(url, allow_redirects=True, timeout=60)
        self.url = h.url
        self.size = int(h.headers['Content-Length'])
        self.cache = {}
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence==0 else (self.pos+off if whence==1 else self.size+off)
        return self.pos
    def _block(self, i):
        if i not in self.cache:
            s = i*self.block; e = min(s+self.block, self.size)-1
            r = self.sess.get(self.url, headers={'Range': f'bytes={s}-{e}'}, timeout=120)
            r.raise_for_status()
            self.cache[i] = r.content
        return self.cache[i]
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            i = self.pos // self.block
            off = self.pos % self.block
            b = self._block(i)[off:off+n]
            if not b: break
            out += b; self.pos += len(b); n -= len(b)
        return bytes(out)
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

from collections import Counter

def decode(a):
    return [x.decode() if isinstance(x,(bytes,np.bytes_)) else str(x) for x in a]

def read_group_col(g, name):
    """read a categorical or plain array column from an anndata dataframe group"""
    if name not in g: return None
    d = g[name]
    if isinstance(d, h5py.Group) and 'categories' in d:
        cats = decode(d['categories'][:])
        codes = d['codes'][:]
        return np.array(cats, dtype=object)[codes]
    return np.array(decode(d[:]), dtype=object)

def probe(url, label):
    f = RangeFile(url)
    h = h5py.File(f, 'r')
    out = {'dataset': label, 'url': url}
    for varname in ['var','raw/var']:
        if varname not in h: continue
        g = h[varname]
        cols = list(g.keys())
        idxkey = g.attrs.get('_index', b'_index')
        if isinstance(idxkey, bytes): idxkey = idxkey.decode()
        ids = read_group_col(g, idxkey)
        bt  = read_group_col(g, 'feature_biotype')
        nm  = read_group_col(g, 'feature_name')
        filt= read_group_col(g, 'feature_is_filtered')
        rec = {'n_features': int(len(ids)), 'columns': cols}
        if bt is not None: rec['biotype_counts'] = dict(Counter(bt).most_common())
        ft = read_group_col(g, 'feature_type')
        if ft is not None: rec['type_counts'] = dict(Counter(ft).most_common(30))
        if filt is not None:
            fl = np.array([str(x) in ('True','1','true') for x in filt])
            rec['n_filtered_flagged'] = int(fl.sum())
        # what the ids look like
        rec['id_example'] = list(ids[:3])
        rec['ids'] = set(ids)
        rec['names'] = set(nm) if nm is not None else set()
        out[varname] = rec
    h.close(); f.close()
    return out

if __name__ == '__main__':
    url, label = sys.argv[1], sys.argv[2]
    r = probe(url, label)
    targets = json.load(open('targets.json'))
    print('='*70); print(label)
    for vn in ['var','raw/var']:
        if vn not in r: continue
        rec = r[vn]
        print(f"  [{vn}] {rec['n_features']} features  cols={rec['columns']}")
        print(f"      example ids: {rec['id_example']}")
        if 'biotype_counts' in rec: print(f"      feature_biotype: {rec['biotype_counts']}")
        if 'type_counts' in rec:
            tc=rec['type_counts']; print(f"      feature_type (GENCODE biotype), {len(tc)} classes:")
            for k,v in tc.items(): print(f"          {k:<34} {v}")
        if 'n_filtered_flagged' in rec: print(f"      feature_is_filtered=True: {rec['n_filtered_flagged']}")
        pool = rec['ids'] | rec['names']
        hit = [t for t in targets['ensg'] if t in pool]
        nmh = [t for t in targets['named'] if t in pool]
        print(f"      novel ENSG-only chord members present: {len(hit)}/{len(targets['ensg'])}  {hit[:8]}")
        print(f"      named lncRNA chord members present:    {len(nmh)}/{len(targets['named'])}  {nmh}")
