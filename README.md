<h1 align="center">encelux</h1>

<p align="center">Plot brain data on the cortical surface and in subcortical structures</p>

<p align="center">
<a href="https://pypi.org/project/encelux/"><img src="https://img.shields.io/pypi/v/encelux?color=2F6694&label=PyPI" alt="PyPI version"></a>
<img src="https://img.shields.io/badge/Python-3.9%2B-2F6694" alt="Python 3.9 or later">
<a href="https://github.com/chijundeng/encelux/blob/main/LICENSE"><img src="https://img.shields.io/badge/code-MIT-2F6694" alt="Code licence: MIT"></a>
<a href="https://doi.org/10.5281/zenodo.25864941"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25864941-2F6694" alt="DOI 10.5281/zenodo.25864941"></a>
</p>

<p align="center"><img src="https://raw.githubusercontent.com/chijundeng/encelux/main/docs/banner.png" width="100%" alt="Region values, an atlas, subcortical structures inside the cortex, and a functional MRI map"></p>

<p align="center">
<a href="https://github.com/chijundeng/encelux#install">Install</a> &nbsp;·&nbsp;
<a href="https://github.com/chijundeng/encelux#quick-start">Quick start</a> &nbsp;·&nbsp;
<a href="https://github.com/chijundeng/encelux#gallery">Gallery</a> &nbsp;·&nbsp;
<a href="https://github.com/chijundeng/encelux#atlases">Atlases</a> &nbsp;·&nbsp;
<a href="https://github.com/chijundeng/encelux#options">Options</a> &nbsp;·&nbsp;
<a href="https://github.com/chijundeng/encelux#accuracy">Accuracy</a> &nbsp;·&nbsp;
<a href="https://github.com/chijundeng/encelux#citation">Citation</a>
</p>

encelux maps region values, vertex values or NIfTI volumes onto the adult fsaverage and fs_LR surfaces or the UNC infant surfaces (1 to 72 months), and draws them as static or interactive figures.

| | What it handles |
|---|---|
| **Input** | one value per atlas region (vector, dict or pandas Series), vertex data, or an MNI152 volume |
| **Atlases** | 44 cortical, subcortical, thalamic and cerebellar atlases, 6 more for infants, or your own |
| **Styles** | six 3D-rendered and three vector styles, with any matplotlib or seaborn colour map |
| **Output** | PNG, TIFF, SVG and PDF at a set printed size, or an interactive HTML page; the plotted values are saved as CSV |

## Install

```bash
pip install encelux
```

It needs Python 3.9+, numpy, scipy, matplotlib and nibabel. There is no OpenGL, so it also runs on a cluster.

<details>
<summary>Infant surfaces and development version</summary>

For infant surfaces, download the [UNC 4D Infant Cortical Surface Atlas](https://www.nitrc.org/projects/infantsurfatlas/) (V1.11, VTK format) and import it once:

```bash
encelux import-unc /path/to/UNC-Infant-Cortical-Surface-Atlas_V1.11
```

For the latest development version: `pip install git+https://github.com/chijundeng/encelux.git`.

</details>

## Quick start

```python
import encelux as ex

f = ex.plot_brain(d, 'dk', symmetric=True, cbar_label="Cohen's d")   # 68 values or a dict of names
f.save('fig.png')                                                    # also writes fig_data.csv
f.save('fig.svg')
f.save('fig.html')
```

More examples:

```python
ex.plot_brain(x, 'schaefer400', style='blender', layout='full', width_mm=179)
ex.plot_brain('zmap.nii.gz', 'dk', surface='inflated', threshold=3)       # MNI152 volume
ex.plot_brain(x, 'hcpmmp', style='flat', width_mm=89).save('fig.svg')     # every region is one named path
ex.plot_brain(x, 'dk', mesh='unc-12')                                     # 12-month infant surface
ex.plot_subcortex(v, 'tian_s2', cortex=True, layout='full')
ex.plot_many([dict(values=x, mesh=f'unc-{a}', title=f'{a} mo') for a in (1, 12, 72)], atlas='dk')
```

From the shell, with a CSV of `region,value`:

```bash
encelux plot values.csv fig.png fig.svg fig.html --atlas dk --style blender --symmetric
```

## Gallery

<table>
<tr>
<td width="50%" align="center"><img src="https://raw.githubusercontent.com/chijundeng/encelux/main/docs/vector.png" width="100%" alt="Vector figure with significant regions marked"><br><sub><b>Vector paths</b>, FDR-significant regions marked</sub></td>
<td width="50%" align="center"><img src="https://raw.githubusercontent.com/chijundeng/encelux/main/docs/subcortex.png" width="100%" alt="Subcortical structures inside a translucent cortex"><br><sub><b>Subcortex</b> inside the cortex</sub></td>
</tr>
<tr>
<td width="50%" align="center"><img src="https://raw.githubusercontent.com/chijundeng/encelux/main/docs/volume.png" width="100%" alt="NIfTI map on the inflated surface"><br><sub><b>NIfTI map</b> on the inflated surface</sub></td>
<td width="50%" align="center"><img src="https://raw.githubusercontent.com/chijundeng/encelux/main/docs/viewer.png" width="100%" alt="Interactive HTML page"><br><sub><b>Interactive page</b>, one HTML file that works offline</sub></td>
</tr>
</table>

The interactive page rotates, zooms, inflates, splits the hemispheres, switches between colour maps, rescales the range, dims the lighting down to exact colours, and names the region under the cursor.

### Styles

<p align="center"><img src="https://raw.githubusercontent.com/chijundeng/encelux/main/docs/styles.png" width="100%" alt="The nine drawing styles"></p>

`holo`, `midnight` and `blueprint` have a dark background by default and are shown here with `background='white'`, dark text and a light medial wall.

### Infant surfaces

<p align="center"><img src="https://raw.githubusercontent.com/chijundeng/encelux/main/docs/infant.png" width="85%" alt="Infant surfaces at 1, 12 and 72 months"></p>

Surfaces at 1, 12 and 72 months, at their true relative size. The values are the adult ENIGMA values used in the other examples, placed here only to show the display; they are not infant results.

## Atlases

The number is the count of regions in both hemispheres. Colours only tell regions apart. `encelux atlases` lists them all, and `ex.load_atlas('dk').to_frame()` shows the regions of one.

### Cortex

<p align="center"><img src="https://raw.githubusercontent.com/chijundeng/encelux/main/docs/atlas_cortex.png" width="100%" alt="Twelve cortical atlases"></p>

| Atlas | Name in encelux |
|---|---|
| Desikan-Killiany | `dk`; with 15 subcortical structures `dk83`; subdivided `dk308` |
| Destrieux | `destrieux` |
| HCP-MMP1 | `hcpmmp` |
| Brainnetome | `brainnetome` (210 cortical and 36 subcortical regions) |
| Yeo networks | `yeo7`, `yeo17` |
| Brodmann (PALS-B12) | `brodmann` |
| Lausanne | `lausanne114`, `lausanne216`, `lausanne446`, `lausanne1002` |

### Schaefer

<p align="center"><img src="https://raw.githubusercontent.com/chijundeng/encelux/main/docs/atlas_schaefer.png" width="100%" alt="Schaefer atlases with 100 to 1,000 regions"></p>

`schaefer100` to `schaefer1000` use the 7-network order. Add `_17n` for the 17-network order, for example `schaefer200_17n`. The regions are the same; their order and names differ.

### Subcortex, thalamus and cerebellum

<p align="center"><img src="https://raw.githubusercontent.com/chijundeng/encelux/main/docs/atlas_subcortex.png" width="100%" alt="Eleven subcortical, thalamic and cerebellar atlases"></p>

| Atlas | Name in encelux |
|---|---|
| FreeSurfer aseg | `aseg`; with ventral diencephalon, ventricles, cerebellum and brainstem `aseg_full` |
| Melbourne Subcortex Atlas | `tian_s1`, `tian_s2`, `tian_s3`, `tian_s4` |
| CIT168 | `cit168` |
| Brainnetome | `brainnetome_sub` |
| Thalamus | `thalamus_hcp`, `thalamus_thomas` |
| Cerebellum | `suit` |

### Infant

<p align="center"><img src="https://raw.githubusercontent.com/chijundeng/encelux/main/docs/atlas_infant.png" width="85%" alt="Six infant atlases on the 12-month surface"></p>

Available after the import, shown on the 12-month surface. In reading order: `unc_wang6`, `unc_wang17`, `unc_wang2021`, `unc_ying18`, `unc_gene_area`, `unc_gene_thickness`.

### Your own atlas

```python
ex.Atlas.from_annot(lh, rh)                          # FreeSurfer .annot or GIFTI labels
ex.Atlas.from_volume('AAL3v1_1mm.nii.gz', names)     # label volume, projected to the cortex
ex.Atlas.from_arrays(lh, rh)                         # one label per vertex
```

## Region order

A vector is read in the atlas's own published order, left hemisphere then right (Brainnetome: ids 1-246). `ex.load_atlas('dk').to_frame()` or `encelux order dk` prints it.

**Passing names is safer.** `lh_insula`, `L_insula`, `ctx-lh-insula` and `insula_L` are all understood. A wrong length or an unknown name raises an error instead of drawing a wrong map.

| Atlas | Watch out |
|---|---|
| HCP-MMP | here LH 1-180, RH 181-360. The original HCP CIFTI file is right first: use `hemi_order='RL'` |
| Lausanne | order of the 2018 colour table, starting with `lateralorbitofrontal`; not a refinement of the `dk` order |
| DK + subcortex | `dk83` is L cortex, L subcortex, R cortex, R subcortex, brainstem |

## Options

| Option | Values |
|---|---|
| `mesh` | `fsaverage`, `fsaverage6`, `fsaverage5`, `fslr32k`, `unc-1`...`unc-72`, or `(lh_file, rh_file)` |
| `surface`, `inflate` | `white`, `mid`, `pial`, `semi`, `inflated`, `very_inflated`, `sphere`, `flat`; 0-1 blend |
| `style`, `style_kw` | `studio`, `matte`, `blender`, `glass`, `holo`, `midnight` (rendered); `flat`, `ink`, `blueprint` (vector). `style_kw=dict(ao=.8, rim=.4, key_dir=(-.5, .6, .6), soft_shadow=.6, ground=0)` changes the lighting. In `glass`, regions without a value are see-through and the medial wall is solid; `style_kw=dict(wall_solid=False)` makes the wall see-through too, which shows the lateral cortex through it, not the subcortex |
| `layout` | `grid`, `row`, `column`, `lateral`, `medial`, `dorsal`, `ventral`, `full`, `all`, or `[['L-lateral', 'both-dorsal'], [('R', (60, 20))]]` with (azimuth, elevation) |
| colour | `cmap`: any matplotlib or seaborn name (`vlag`, `rocket_r`, `RdBu_r`), a list of colours, or a seaborn code such as `'ch:s=.25'`; `vmin`, `vmax`, `center`, `symmetric`, `robust`, `norm`, `threshold`, `colors`, `shading` (0 = exact colours, 1 = full light), `nan_color`, `wall_color` |
| borders | `boundaries`, `boundary_width` (pt), `boundary_color`, `boundary_alpha`; `opacity` for transparency |
| significance | `pvalues` or `significant`, `alpha_level`, `sig_style='outline'`, `'star'`, `'fade'` or `'outline+star'` |
| text | `title`, `region_labels`, `hemi_labels`, `view_labels`, `font_size`, `cbar_*` |
| size | `width_mm`, `height_mm`, `dpi`, `supersample`, `zoom`, gaps and margins |

The left hemisphere is on the left in the dorsal and posterior views, and on the right in the ventral and anterior views, as seen by someone facing that side. All views share one millimetre scale. `width_mm` is the printed width and each view is rendered at exactly `dpi`, so a small figure stays sharp.

## Accuracy

`pip install -e '.[test]' && pytest` checks that:

- each pixel's 3D position is computed and its region looked up independently; the same view is also rendered with VTK and compared
- region borders are smoothed between vertices, but no vertex ever changes region
- fsaverage carried to fs_LR 32k reproduces the published fs_LR surface to 0.06 mm. The registration sphere in CBIG's `20170508` folder is 1.6 mm off these surfaces and is not used
- the HCP-MMP labels shipped inside the UNC infant files equal the fsaverage labels on every vertex, so any fsaverage atlas transfers directly
- values decoded from the pixels of a saved PNG equal the input value of the region at that place
- the HTML viewer gives each value the same colour as matplotlib, and names the same region as Python at the same screen position

The UNC check needs the imported atlas; the VTK and viewer checks need VTK and Chrome. They are skipped otherwise.

MNI152 volumes go through Registration Fusion (RF-ANTs) instead of a plain overlay. For the Schaefer-400 volume, 83% of vertices match the surface atlas, against 75% for the overlay.

<details>
<summary><b>Limits to know about</b></summary>

- Volume-to-surface projection of a group map is approximate at sulcal scale (the 83% above). For exact work, sample each subject's own surface and pass vertex data.
- MNI152NLin2009cAsym volumes are treated as MNI152NLin6Asym; the two differ by a few millimetres in places.
- Rendered styles add light and shadow, which shifts colours slightly, most in deep regions such as the insula on the pial surface. Exact values are in `_data.csv`. For exact colour-map colours use `shading=0` (or any value up to 1) in a rendered style, or `style_kw=dict(relief=0)` in `flat`.
- Some cortex is hidden from any one side. The insula is buried on the pial surface (use `surface='inflated'`). In medial views, the entorhinal and parahippocampal cortex cover the middle of the fusiform gyrus, so it looks split although it is one region; `layout='full'` adds the ventral view, which shows it whole.
- fsaverage is not left-right symmetric, and neither are its atlases: in `dk`, for example, the right entorhinal region is 14% smaller than the left and the right transverse temporal region 29% smaller. Figures keep these differences.
- `unc_wang6`, `unc_wang17`: the files store colour codes, not region numbers. Regions are numbered by ascending code (`native_id` in the table), which is not the numbering in the manual's figure.
- `par_Wang300` in the V1.11 VTK files holds about 18,500 distinct values, not 300 parcels, and is left out.

</details>

<details>
<summary><b>Changes that can alter a figure</b></summary>

**0.1.3**

- `brodmann`: FreeSurfer's right-hemisphere file (`rh.PALS_B12_Brodmann.annot`) names the medial wall "Brodmann.33" and area 33 "GUSTATORY". encelux now corrects both: `R_BA33` is the cingulate region that mirrors `L_BA33`, and the right medial wall is empty. The atlas has 82 regions instead of 83. Figures that used `R_BA33` should be redrawn.

**0.1.2**

- Signed data drawn without a `cmap` now get a colour range centred on zero, so the middle colour means zero. Before, it was the middle of the range. `center` is also kept when all values lie on one side of it.
- HTML pages saved from a figure keep `center` and `norm`. Before, they used a plain linear scale, so their colours could differ from the figure.
- `hemi='lh'`, `'left'` or `'both'` work like `'L'`, `'R'` and `None`. Before, they gave a wrong colour range.
- A pandas Series or dict with integer keys, and a one-column DataFrame, are matched by index instead of by position. Before, a sorted table was drawn on the wrong regions.
- `encelux plot` no longer drops the first region of a CSV without a header, and stops at cells that are not numbers and at repeated regions.
- Surface files are treated as fsaverage or fs_LR only if their triangles match, not just their vertex count (fs_LR 164k and fsaverage both have 163,842 vertices).
- A user atlas with the name of a bundled one keeps its own labels on fs_LR.
- `plot_many` computes the shared range from the values that are drawn, and uses `norm` if given.
- Colour-bar ticks outside the range are left out instead of being placed at the end, and labels are within 1% of the tick. A warning names significant regions whose star does not fit.
- Flat maps on fsaverage5 and fsaverage6 no longer have triangles across the cuts.

**0.1.1**

- In 0.1.0, `schaefer100_17n` to `schaefer1000_17n` loaded the 7-network atlas of the same size. Values given as a plain vector in the 17-network order were drawn on the wrong regions. If you used a `_17n` atlas with 0.1.0, please update and redraw those figures. All other atlases, including the 7-network Schaefer atlases, were not affected.

</details>

## Citation

If you use encelux in your work, please cite the package and the version you used:

> Deng, C. (2027). *Brain visualization with encelux* (Version 0.2.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25864941

```bibtex
@software{deng_encelux_2027,
  author  = {Deng, Chijun},
  title   = {Brain visualization with encelux},
  year    = {2027},
  version = {0.2.1},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.25864941},
  url     = {https://github.com/chijundeng/encelux}
}
```

This DOI stands for all versions and always leads to the newest one; each version also has its own DOI on that page.

Please also cite the atlases, surfaces and mapping methods behind your figure. They are listed below, and `ex.list_atlases()` prints the reference for each atlas.

## Acknowledgements

encelux was inspired by these visualization packages, and we thank their authors. None of their code or drawings is included.

- [netneurotools](https://github.com/netneurolab/netneurotools): Liu et al. 2026, *Nature Protocols*, [doi:10.1038/s41596-026-01446-7](https://doi.org/10.1038/s41596-026-01446-7)
- [ENIGMA Toolbox](https://github.com/MICA-MNI/ENIGMA): Larivière et al. 2021, *Nature Methods* 18:698-700, [doi:10.1038/s41592-021-01186-4](https://doi.org/10.1038/s41592-021-01186-4)
- [subcortex_visualization](https://github.com/anniegbryant/subcortex_visualization): Bryant 2026, *Aperture Neuro* 6, [doi:10.52294/001c.165884](https://doi.org/10.52294/001c.165884)
- [Simple Brain Plot](https://github.com/dutchconnectomelab/Simple-Brain-Plot): Scholtens, de Lange & van den Heuvel 2021, Zenodo, [doi:10.5281/zenodo.5346593](https://doi.org/10.5281/zenodo.5346593)
- [ggseg](https://github.com/ggsegverse/ggseg): Mowinckel & Vidal-Piñeiro 2020, *Advances in Methods and Practices in Psychological Science*, [doi:10.1177/2515245920928009](https://doi.org/10.1177/2515245920928009)

We also thank everyone who made the surfaces, atlases and data openly available. Please cite the ones you use.

<details>
<summary><b>References for the surfaces, atlases and data</b></summary>

| Resource | Reference |
|---|---|
| fsaverage and FreeSurfer | Fischl et al. 1999, *Human Brain Mapping* 8:272-284 |
| fs_LR surfaces | Van Essen et al. 2012, *Cerebral Cortex* 22:2241-2262, [doi](https://doi.org/10.1093/cercor/bhr291) |
| UNC 4D infant surfaces | Li et al. 2015, *Medical Image Analysis* 25:22-36, [doi](https://doi.org/10.1016/j.media.2015.04.005); Wu et al. 2019, *Human Brain Mapping* 40:3860-3880, [doi](https://doi.org/10.1002/hbm.24636) |
| UNC infant, cortical thickness (`unc_wang6`, `unc_wang17`) | Wang et al. 2019, *PNAS* 116:15855-15860, [doi](https://doi.org/10.1073/pnas.1821523116) |
| UNC infant, functional (`unc_wang2021`) | Wang et al. 2023, *eLife* 12:e75401, [doi](https://doi.org/10.7554/eLife.75401) |
| UNC infant, surface area (`unc_ying18`) | Huang et al. 2022, *PNAS* 119:e2121748119, [doi](https://doi.org/10.1073/pnas.2121748119) |
| UNC infant, genetic (`unc_gene_area`, `unc_gene_thickness`) | Huang et al. 2023, *Journal of Neuroscience* 43:6010-6020, [doi](https://doi.org/10.1523/JNEUROSCI.1841-22.2023) |
| MNI152 to fsaverage mapping | Wu et al. 2018, *Human Brain Mapping* 39:3793-3808 |
| Desikan-Killiany | Desikan et al. 2006, *NeuroImage* 31:968-980, [doi](https://doi.org/10.1016/j.neuroimage.2006.01.021) |
| DK-308 | Romero-Garcia et al. 2012, *NeuroImage* 59:3522-3532, [doi](https://doi.org/10.1016/j.neuroimage.2011.10.086) |
| Lausanne | Cammoun et al. 2012, *Journal of Neuroscience Methods* 203:386-397, [doi](https://doi.org/10.1016/j.jneumeth.2011.09.031) |
| Destrieux | Destrieux et al. 2010, *NeuroImage* 53:1-15, [doi](https://doi.org/10.1016/j.neuroimage.2010.06.010) |
| Yeo networks | Yeo et al. 2011, *Journal of Neurophysiology* 106:1125-1165, [doi](https://doi.org/10.1152/jn.00338.2011) |
| Schaefer | Schaefer et al. 2018, *Cerebral Cortex* 28:3095-3114 |
| HCP-MMP1 | Glasser et al. 2016, *Nature* 536:171-178 |
| Brainnetome | Fan et al. 2016, *Cerebral Cortex* 26:3508-3526, [doi](https://doi.org/10.1093/cercor/bhw157) |
| Brodmann (PALS-B12) | Van Essen 2005, *NeuroImage* 28:635-662, [doi](https://doi.org/10.1016/j.neuroimage.2005.06.058) |
| aseg | Fischl et al. 2002, *Neuron* 33:341-355 |
| Melbourne Subcortex Atlas (`tian_s1` to `tian_s4`) | Tian et al. 2020, *Nature Neuroscience* 23:1421-1432, [doi](https://doi.org/10.1038/s41593-020-00711-6) |
| CIT168 | Pauli et al. 2018, *Scientific Data* 5:180063, [link](https://www.nature.com/articles/sdata201863) |
| HCP thalamus | Najdenovska et al. 2018, *Scientific Data* 5:180270, [link](https://www.nature.com/articles/sdata2018270) |
| THOMAS thalamus | Saranathan et al. 2021, *Scientific Data* 8:275, [doi](https://doi.org/10.1038/s41597-021-01062-y); method: Su et al. 2019, *NeuroImage* 194:272-282, [doi](https://doi.org/10.1016/j.neuroimage.2019.03.021) |
| SUIT cerebellum | Diedrichsen et al. 2009, *NeuroImage* 46:39-46, [doi](https://doi.org/10.1016/j.neuroimage.2009.01.045) |
| Autism effect sizes in the figures | van Rooij et al. 2018, *American Journal of Psychiatry* 175:359-369, [doi](https://doi.org/10.1176/appi.ajp.2017.17010100) |
| Task-fMRI example | [NeuroVault](https://neurovault.org) image 10426, distributed with [nilearn](https://nilearn.github.io) |

</details>

The files came from FreeSurfer, [CBIG](https://github.com/ThomasYeoLab/CBIG), [Connectome Mapper 3](https://github.com/connectomicslab/connectomemapper3), [ggsegGlasser](https://github.com/ggsegverse/ggsegGlasser), [hcp_utils](https://pypi.org/project/hcp-utils/), [subParcellation](https://github.com/RafaelRomeroGarcia/subParcellation) and the Brainnetome Center; [DATA_SOURCES.md](https://github.com/chijundeng/encelux/blob/main/DATA_SOURCES.md) lists which file each atlas uses. The seaborn colour maps are by Michael Waskom (BSD-3-Clause). encelux is built on numpy, scipy, matplotlib and nibabel.

## Data and license

The MIT licence covers the code only. The bundled atlases and surfaces keep their authors' terms and must be cited; some are non-commercial or share-alike. [DATA_SOURCES.md](https://github.com/chijundeng/encelux/blob/main/DATA_SOURCES.md) lists the terms of each and [LICENSE](https://github.com/chijundeng/encelux/blob/main/LICENSE) has the texts. `ex.list_atlases()` gives the reference for each atlas. The figures here show case-control effect sizes for autism, distributed with the ENIGMA Toolbox, and NeuroVault image 10426.

encelux is an independent, open-source research project and is not affiliated with any company.
