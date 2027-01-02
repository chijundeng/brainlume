"""Command line: encelux plot | subcortex | atlases | order | import-unc"""
import argparse
import csv
import sys


def read_values(path, column=None, name=None):
    """CSV/TSV/TXT: a plain column of numbers, or name + value columns."""
    import numpy as np
    if str(path).lower().endswith(('.nii', '.nii.gz', '.mgz', '.mgh')): return path
    if str(path).endswith('.npy'): return np.load(path)
    with open(path, encoding='utf-8-sig') as f: txt = f.read().strip().splitlines()
    rows = [r for r in csv.reader(txt, delimiter='\t' if txt and '\t' in txt[0] else ',') if r]
    if not rows: sys.exit(f'{path}: the file is empty')
    missing = ('', 'na', 'n/a', 'nan', 'null', 'none', '.')

    def num(s):
        """A number, NaN for an empty or NA cell, None for any other text."""
        if s.strip().lower() in missing: return float('nan')
        try: return float(s)
        except ValueError: return None

    def val(r, c):
        x = num(r[c]) if c < len(r) else float('nan')
        if x is None: sys.exit(f'{path}: {r[c]!r} is not a number (row {", ".join(r)})')
        return x
    x0 = [num(c) for c in rows[0]]      # a header has no number in it; "L_insula,0.3" is already data
    head = rows[0] if x0[-1] is None and not any(v is not None and v == v for v in x0) else None; body = rows[1:] if head else rows
    cols = ', '.join(rows[0])
    if column and not (head and column in head): sys.exit(f'{path}: no column {column!r} (first row: {cols})')
    if name and not (head and name in head): sys.exit(f'{path}: no column {name!r} (first row: {cols})')
    if len(rows[0]) == 1: return np.array([val(r, 0) for r in body], float)
    if head and (column or 'value' in head):
        c = head.index(column or 'value'); k = head.index(name) if name else next((i for i, h in enumerate(head) if h.lower() in ('region', 'name', 'label', 'structure', 'roi')), 0)
    elif len(rows[0]) == 2 and body and num(body[0][0]) is None: k, c = 0, 1
    else: sys.exit(f'{path}: choose the value column with --column (columns: {cols})')
    out = {}
    for r in body:
        if r[k] in out: sys.exit(f'{path}: region {r[k]!r} occurs more than once')
        out[r[k]] = val(r, c)
    return out

def main(argv=None):
    p = argparse.ArgumentParser(prog='encelux', description='Plot brain atlas values, vertex data and NIfTI maps'); s = p.add_subparsers(dest='cmd', required=True)
    s.add_parser('atlases', help='list atlases')
    o = s.add_parser('order', help='print the region order of an atlas'); o.add_argument('atlas')
    u = s.add_parser('import-unc', help='import the UNC infant surface atlas (VTK, V1.11)'); u.add_argument('folder'); u.add_argument('--ages', nargs='*', help='months, default all')
    for c in ('plot', 'subcortex'):
        q = s.add_parser(c); q.add_argument('values', help='CSV/TSV/NPY/NIfTI'); q.add_argument('output', nargs='+', help='.png .svg .pdf .tif .html'); q.add_argument('--column'); q.add_argument('--name-column')
        q.add_argument('--atlas', default='dk' if c == 'plot' else 'aseg'); q.add_argument('--style', default='studio'); q.add_argument('--layout', default='grid' if c == 'plot' else 'row'); q.add_argument('--hemi', choices=['L', 'R'])
        q.add_argument('--cmap'); q.add_argument('--vmin', type=float); q.add_argument('--vmax', type=float); q.add_argument('--symmetric', action='store_true'); q.add_argument('--threshold', type=float)
        q.add_argument('--label', dest='cbar_label'); q.add_argument('--title'); q.add_argument('--width', dest='width_mm', type=float, default=89.); q.add_argument('--dpi', type=int, default=600); q.add_argument('--no-boundaries', dest='boundaries', action='store_false')
        if c == 'plot': q.add_argument('--mesh', default='fsaverage'); q.add_argument('--surface'); q.add_argument('--inflate', type=float, default=0.); q.add_argument('--hemi-order', default='LR')
        else: q.add_argument('--cortex', action='store_true')
    a = vars(p.parse_args(argv)); c = a.pop('cmd'); import encelux as ex
    if c == 'atlases':
        for n, k, d, r in ex.list_atlases(): print(f'{n:20s}{k:5d}  {d}  [{r}]')
    elif c == 'order':
        A = ex.load_atlas(a['atlas'])
        for i, n in enumerate(A.names, 1): print(i, n, sep='\t')
    elif c == 'import-unc': ex.import_unc(a['folder'], a['ages'])
    else:
        v = read_values(a.pop('values'), a.pop('column'), a.pop('name_column')); out = a.pop('output'); f = (ex.plot_brain if c == 'plot' else ex.plot_subcortex)(v, a.pop('atlas'), **a)
        for x in out: print(f.save(x))


if __name__ == '__main__':
    main()
