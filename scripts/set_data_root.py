"""Point the teachers' index files at the local repository.

The index files (B_T_<n>/dataset_index_*.csv) store the paths used on Google Colab, e.g.
/content/drive/MyDrive/NewProject/codes/experiments/<folder>/data/test/x.wav, where <folder> is the teacher's code
identifier. The segment teacher (B0) opens these paths as written. Outside that Colab layout, run
scripts/link_code_names.sh and then

    python scripts/set_data_root.py

to replace the prefix in place with this repository, so the paths reach B_T_<n>/data/ through the links.
`git checkout -- 'B_T_*/dataset_index_*.csv'` restores the originals.
"""
import argparse
import glob
import os

COLAB_PREFIX = "/content/drive/MyDrive/NewProject/codes/experiments/"
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=REPO, help="folder that holds the links made by scripts/link_code_names.sh (default: this repository)")
    ap.add_argument("--old", default=COLAB_PREFIX, help="prefix to replace (default: the Colab prefix)")
    args = ap.parse_args()
    new = os.path.abspath(args.root).replace("\\", "/").rstrip("/") + "/"
    links = sorted(glob.glob(os.path.join(args.root, "Mark4.[1-8]")))
    if len(links) != 8:
        raise SystemExit(f"[STOP] {args.root} has {len(links)} of the 8 links; run scripts/link_code_names.sh first")
    files = sorted(glob.glob(os.path.join(REPO, "B_T_[1-8]", "dataset_index_*.csv")))
    total = 0
    for path in files:
        with open(path, encoding="utf-8", newline="") as handle:
            text = handle.read()
        n = text.count(args.old)
        if n:
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write(text.replace(args.old, new))
        total += n
        print(f"{os.path.relpath(path, REPO)}: {n} paths")
    if not total:
        raise SystemExit(f"[STOP] no path starts with {args.old} (already rewritten? git checkout restores the originals)")
    print(f"[OK] {total} paths now start with {new}")


if __name__ == "__main__":
    main()
