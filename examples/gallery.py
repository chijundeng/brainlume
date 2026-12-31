"""Rebuild the gallery from real published data.

    python examples/gallery.py ENIGMA_SUMMARY_STATISTICS_DIR OUTPUT_DIR
"""
import csv
import sys
from pathlib import Path

import encelux as bl

E, O = Path(sys.argv[1]), Path(sys.argv[2])
rows = lambda f: list(csv.DictReader(open(E / f)))
asd = rows('asd_meta-analysis_case-controls_CortThick.csv'); d = {r['Structure']: float(r['d_icv']) for r in asd}; q = {r['Structure']: float(r['fdr_p']) for r in asd}
nm = dict(accumb='accumbens', amyg='amygdala', caud='caudate', hippo='hippocampus', pal='pallidum', put='putamen', thal='thalamus')
sub = {f"{r['Structure'][0]}_{nm[r['Structure'][1:]]}": float(r['d_icv']) for r in rows('asd_meta-analysis_case-controls_SubVol.csv') if r['Structure'][1:] in nm}
src = 'Data: ENIGMA autism meta-analysis (van Rooij et al. 2018), distributed with the ENIGMA Toolbox.'
kw = dict(symmetric=True, cbar_label="Cohen's d")
for s in bl.STYLES: bl.plot_brain(d, 'dk', style=s, **kw).save(O / f'style_{s}.png', caption=f'Case-control differences in cortical thickness in autism, style "{s}". {src}')
f = bl.plot_brain(d, 'dk', style='flat', pvalues=q, sig_style='outline+star', layout='full', width_mm=120, **kw)
for e in ('svg', 'pdf', 'png'): f.save(O / f'autism_flat.{e}', caption=f'Case-control differences in cortical thickness in autism. Black outline and star: FDR-corrected P < 0.05. {src}')
bl.plot_subcortex(sub, 'aseg', cortex=True, layout='full', width_mm=120, **kw).save(O / 'autism_subcortex.png', caption=f'Case-control differences in subcortical volume in autism. {src}')
bl.plot_interactive(d, 'dk', title='Autism, cortical thickness (ENIGMA)', **kw).save(O / 'autism_interactive.html')
