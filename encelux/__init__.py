"""encelux: visualizing regional, vertex-wise and volumetric (NIfTI) brain data on the cortical surface and in subcortical structures."""
from .atlases import Atlas, list_atlases, load_atlas
from .figure import LAYOUTS, BrainFigure, plot_brain, plot_subcortex
from .mapping import parcellate, surface_to_surface, volume_labels_to_surface, volume_to_surface
from .styles import STYLES
from .surfaces import load_surface
from .unc import import_unc

__version__ = '0.1.2'
__all__ = ['plot_brain', 'plot_subcortex', 'plot_interactive', 'plot_interactive_subcortex', 'plot_many', 'BrainFigure', 'Atlas', 'load_atlas', 'list_atlases', 'load_surface', 'import_unc',
           'parcellate', 'volume_to_surface', 'volume_labels_to_surface', 'surface_to_surface', 'STYLES', 'LAYOUTS']


def __getattr__(k):
    if k in ('plot_interactive', 'plot_interactive_subcortex'):
        from . import interactive
        return getattr(interactive, k)
    if k == 'plot_many':
        from .panels import plot_many
        return plot_many
    raise AttributeError(k)
