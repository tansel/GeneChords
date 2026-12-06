"""Download the GSE99254 (Guo 2018 NSCLC, SMART-seq2 full-length) processed TPM matrix from GEO and
report its format, so the replication script can parse genes, cells and cell-type labels correctly.
TPM matrix only (tens of MB), not the ~3 TB raw reads."""
import gzip, os, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data"); os.makedirs(DATA, exist_ok=True)
URL = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE99nnn/GSE99254/suppl/"
       "GSE99254_NSCLC.TCell.S12346.TPM.txt.gz")
DST = os.path.join(DATA, "GSE99254_NSCLC.TCell.TPM.txt.gz")


def main():
    if not os.path.exists(DST):
        print("downloading", URL, flush=True)
        urllib.request.urlretrieve(URL, DST)
    print("size MB:", round(os.path.getsize(DST) / 1e6, 1), flush=True)
    with gzip.open(DST, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
        print("columns:", len(header), "| first 6:", header[:6], flush=True)
        rows = [f.readline().rstrip("\n").split("\t")[0] for _ in range(5)]
        print("first gene-id column header:", header[0], "| sample gene rows:", rows, flush=True)
    # cell-type label encoding is in the cell names (Guo: e.g. 'CD4_...' / 'CD8_...' / majorCluster);
    # the replication script derives labels from these prefixes or a provided annotation.
    print("\nNOTE: cell columns encode patient/tissue/cluster; sample names above show the encoding.",
          flush=True)


if __name__ == "__main__":
    main()
