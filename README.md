# encelux

Brain surface and subcortex figures that are accurate first, then beautiful. One call takes region values, vertex values or a NIfTI map and gives print-size PNG/TIFF, editable SVG/PDF or an interactive HTML page.

![styles](docs/styles.png)

`holo`, `midnight` and `blueprint` have a dark background by default and are shown here with `background='white'`, dark text and a light medial wall.

## Install

```bash
pip install git+https://github.com/chijundeng/encelux.git
```

It needs Python 3.9+, numpy, scipy, matplotlib and nibabel. There is no OpenGL, so it also runs on a cluster. For infant surfaces, download the [UNC 4D Infant Cortical Surface Atlas](https://www.nitrc.org/projects/infantsurfatlas/) (V1.11, VTK format) and import it once:

```bash
encelux import-unc /path/to/UNC-Infant-Cortical-Surface-Atlas_V1.11
```

## Quick start

```python
import encelux as bl

f = bl.plot_brain(d, 'dk', symmetric=True, cbar_label="Cohen's d")        # 68 values or a dict of names
f.save('fig.png'); f.save('fig.svg'); f.save('fig.html')                  # also writes fig_data.csv

bl.plot_brain(x, 'schaefer400', style='blender', layout='full', width_mm=179)
bl.plot_brain('zmap.nii.gz', 'dk', surface='inflated', threshold=3)       # MNI152 volume
bl.plot_brain(x, 'hcpmmp', style='flat', width_mm=89).save('fig.svg')     # every region is one named path
bl.plot_brain(x, 'dk', mesh='unc-12')                                     # 12-month infant surface
bl.plot_subcortex(v, 'tian_s2', cortex=True, layout='full')
bl.plot_many([dict(values=x, mesh=f'unc-{a}', title=f'{a} mo') for a in (1, 12, 72)], atlas='dk')
```

From the shell, with a CSV of `region,value`:

```bash
encelux plot values.csv fig.png fig.svg fig.html --atlas dk --style blender --symmetric
```

| Vector, with FDR-significant regions marked | Subcortex inside the cortex |
|---|---|
| ![vector](docs/vector.png) | ![subcortex](docs/subcortex.png) |
| **NIfTI map on the inflated surface** | **Infant surfaces at 1, 12 and 72 months, true relative size** |
| ![volume](docs/volume.png) | ![infant](docs/infant.png) |

The interactive HTML page rotates, zooms, inflates, splits the hemispheres, switches between all matplotlib and seaborn colour maps (with a flip button), rescales the range, dims the lighting down to exact colours, and names the region under the cursor. It is one file and works offline.

![viewer](docs/viewer.png)

## Region order

A vector is read in the atlas's own published order, left hemisphere then right (Brainnetome: ids 1-246). `bl.load_atlas('dk').to_frame()` or `encelux order dk` prints it.

**Passing names is safer.** `lh_insula`, `L_insula`, `ctx-lh-insula` and `insula_L` are all understood. A wrong length or an unknown name raises an error instead of drawing a wrong map.

| Watch out | |
|---|---|
| HCP-MMP | here LH 1-180, RH 181-360. The original HCP CIFTI file is right first: use `hemi_order='RL'` |
| Lausanne | order of the 2018 colour table, starting with `lateralorbitofrontal`; not a refinement of the `dk` order |
| DK + subcortex | `dk83` is L cortex, L subcortex, R cortex, R subcortex, brainstem |

## Atlases

`dk` 68, `dk83`, `dk308`, `lausanne114/216/446/1002`, `destrieux` 148, `schaefer100`...`schaefer1000` (add `_17n` for the 17-network order), `yeo7`, `yeo17`, `hcpmmp` 360, `brainnetome` 246, `brodmann`; subcortex `aseg`, `aseg_full`, `tian_s1`...`tian_s4`, `brainnetome_sub`, `cit168`, `thalamus_hcp`, `thalamus_thomas`, `suit`; after the import `unc_wang6`, `unc_wang17`, `unc_wang2021`, `unc_ying18`, `unc_gene_area`, `unc_gene_thickness`.

Your own: `Atlas.from_annot(lh, rh)`, `Atlas.from_volume('AAL3v1_1mm.nii.gz', names)`, `Atlas.from_arrays(lh, rh)`.

## Options

| | |
|---|---|
| `mesh` | `fsaverage`, `fsaverage6`, `fsaverage5`, `fslr32k`, `unc-1`...`unc-72`, or `(lh_file, rh_file)` |
| `surface`, `inflate` | `white`, `mid`, `pial`, `semi`, `inflated`, `very_inflated`, `sphere`, `flat`; 0-1 blend |
| `style`, `style_kw` | `studio`, `matte`, `blender`, `glass`, `holo`, `midnight` (rendered); `flat`, `ink`, `blueprint` (vector). `style_kw=dict(ao=.8, rim=.4, key_dir=(-.5, .6, .6), soft_shadow=.6, ground=0)` changes the lighting |
| `layout` | `grid`, `row`, `column`, `lateral`, `medial`, `dorsal`, `ventral`, `full`, `all`, or `[['L-lateral', 'both-dorsal'], [('R', (60, 20))]]` with (azimuth, elevation) |
| colour | `cmap`: any matplotlib or seaborn name (`vlag`, `rocket_r`, `RdBu_r`), a list of colours, or a seaborn code such as `'ch:s=.25'`; `vmin`, `vmax`, `center`, `symmetric`, `robust`, `norm`, `threshold`, `colors`, `shading` (0 = exact colours, 1 = full light), `nan_color`, `wall_color` |
| borders | `boundaries`, `boundary_width` (pt), `boundary_color`, `boundary_alpha`; `opacity` for transparency |
| significance | `pvalues` or `significant`, `alpha_level`, `sig_style='outline'`, `'star'`, `'fade'` or `'outline+star'` |
| text | `title`, `region_labels`, `hemi_labels`, `view_labels`, `font_size`, `cbar_*` |
| size | `width_mm`, `height_mm`, `dpi`, `supersample`, `zoom`, gaps and margins |

All views share one millimetre scale. `width_mm` is the printed width and each view is rendered at exactly `dpi`, so a small figure stays sharp.

## How the mapping is checked

`pip install -e '.[test]' && pytest` checks that:

- each pixel's 3D position is computed and its region looked up independently; the same view is also rendered with VTK and compared
- region borders are smoothed between vertices, but no vertex ever changes region
- fsaverage carried to fs_LR 32k reproduces the published fs_LR surface to 0.06 mm. The registration sphere in CBIG's `20170508` folder is 1.6 mm off these surfaces and is not used
- the HCP-MMP labels shipped inside the UNC infant files equal the fsaverage labels on every vertex, so any fsaverage atlas transfers directly
- values decoded from the pixels of a saved PNG equal the input value of the region at that place
- the HTML viewer gives each value the same colour as matplotlib, and names the same region as Python at the same screen position

The UNC check needs the imported atlas; the VTK and viewer checks need VTK and Chrome. They are skipped otherwise.

MNI152 volumes go through Registration Fusion (RF-ANTs) instead of a plain overlay. For the Schaefer-400 volume, 83% of vertices match the surface atlas, against 75% for the overlay

## Limits

- Volume-to-surface projection of a group map is approximate at sulcal scale (the 83% above). For exact work, sample each subject's own surface and pass vertex data.
- MNI152NLin2009cAsym volumes are treated as MNI152NLin6Asym; the two differ by a few millimetres in places.
- Rendered styles add light and shadow, which shifts colours slightly, most in deep regions such as the insula on the pial surface. Exact values are in `_data.csv`. For exact colour-map colours use `shading=0` (or any value up to 1) in a rendered style, or `style_kw=dict(relief=0)` in `flat`.
- The insula and other buried cortex are mostly hidden on the pial surface. Use `surface='inflated'` to see them whole.
- `unc_wang6`, `unc_wang17`: the files store colour codes, not region numbers. Regions are numbered by ascending code (`native_id` in the table), which is not the numbering in the manual's figure.
- `par_Wang300` in the V1.11 VTK files holds about 18,500 distinct values, not 300 parcels, and is left out.

## Data and license

The code is MIT licensed. The bundled atlases and surfaces keep their authors' terms and must be cited: see [DATA_SOURCES.md](DATA_SOURCES.md). `bl.list_atlases()` gives the reference for each atlas. The figures here show published ENIGMA case-control effect sizes for autism and NeuroVault image 10426. The infant panel puts the same ENIGMA values on infant surfaces only to show the display; they are not infant results.
