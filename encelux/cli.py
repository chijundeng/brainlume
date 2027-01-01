"""Command line: encelux plot | subcortex | atlases | order | import-unc"""
import argparse
import csv
import sys


def read_values(path, column=None, name=None):
    """CSV/TSV/TXT: a plain column of numbers, or name + value columns."""
    import numpy as np
    if str(path).lower().endswith(('.nii', '.nii.gz', '.mgz', '.mgh')): return path
    if str(path).endswith('.npy'): return np.load(path)
    txt = open(path, encoding='utf-8-sig').read().strip().splitlines(); rows = [r for r in csv.reader(txt, delimiter='\t' if '\t' in txt[0] else ',') if r]

    def num(s):
        try: return float(s) if s.strip() else float('nan')
        except ValueError: return None
    head = rows[0] if any(num(c) is None for c in rows[0]) and (len(rows[0]) > 1 or num(rows[0][0]) is None) else None; body = rows[1:] if head else rows
    if len(rows[0]) == 1: return np.array([num(r[0]) for r in body], float)
    if head and (column or 'value' in head):
        c = head.index(column or 'value'); k = head.index(name) if name else next((i for i, h in enumerate(head) if h.lower() in ('region', 'name', 'label', 'structure', 'roi')), 0)
        return {r[k]: num(r[c]) for r in body}
    if len(rows[0]) == 2 and num(body[0][0]) is None: return {r[0]: num(r[1]) for r in body}
    sys.exit(f'{path}: choose the value column with --column (columns: {", ".join(rows[0])})')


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
    a = vars(p.parse_args(argv)); c = a.pop('cmd'); import encelux as bl
    if c == 'atlases':
        for n, k, d, r in bl.list_atlases(): print(f'{n:20s}{k:5d}  {d}  [{r}]')
    elif c == 'order':
        A = bl.load_atlas(a['atlas'])
        for i, n in enumerate(A.names, 1): print(i, n, sep='\t')
    elif c == 'import-unc': bl.import_unc(a['folder'], a['ages'])
    else:
        v = read_values(a.pop('values'), a.pop('column'), a.pop('name_column')); out = a.pop('output'); f = (bl.plot_brain if c == 'plot' else bl.plot_subcortex)(v, a.pop('atlas'), **a)
        for x in out: print(f.save(x))


if __name__ == '__main__':
    main()
