"""Shared scientific figure export, optional rendering and font fallback."""

from contextlib import contextmanager


PRIMARY_MATPLOTLIB_FONT = 'DejaVu Sans'
CJK_FAMILIES = ('Noto Sans CJK SC', 'Noto Sans SC', 'Noto Sans CJK TC',
                'Noto Sans CJK JP', 'Noto Sans CJK KR')


def matplotlib_fallback():
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((family for family in CJK_FAMILIES if family in installed), None)


@contextmanager
def optional_plot(root=None):
    """Keep completed tables and upstream results if a renderer fails."""
    from agent.schemas.verification_authority import AuthorityError
    from agent.tools._cancellation import ToolWorkCancelled
    import logging

    before = set(root.iterdir()) if root else set()
    try:
        yield
    except (AuthorityError, ToolWorkCancelled):
        raise
    except Exception as exc:
        if root:
            for path in set(root.iterdir()) - before:
                if path.suffix in ('.png', '.svg', '.h5ad'):
                    path.unlink()
        logging.getLogger(__name__).warning('Optional visualization unavailable (%s)', type(exc).__name__)


@contextmanager
def matplotlib_fonts():
    """Set fallback before a native plot performs its own layout or save."""
    from matplotlib import rc_context, rcParams

    family = matplotlib_fallback()
    with rc_context({'font.family': [*rcParams['font.family'], family]} if family else {}):
        yield


def _prepare_fonts(figure):
    """Keep each artist's primary font and add fallback before export layout."""
    from matplotlib.text import Text

    family = matplotlib_fallback()
    if family:
        for artist in figure.findobj(match=Text):
            families = artist.get_fontfamily()
            if family not in families and artist.get_fontproperties().get_file() is None:
                artist.set_fontfamily([*families, family])


def save_figure(figure, *args, **kwargs):
    _prepare_fonts(figure)
    return figure.savefig(*args, **kwargs)


def save_pair(figure, destination, *, dpi, pdf_dpi=None, **style):
    _prepare_fonts(figure)
    figure.savefig(destination.with_suffix('.png'), dpi=dpi, bbox_inches='tight', **style)
    figure.savefig(destination.with_suffix('.pdf'), dpi=pdf_dpi, bbox_inches='tight', **style)


# Keep the original browser families first, including its generic fallback.
SANKEY_FONT_FAMILY = ', '.join(('Arial', 'sans-serif', *CJK_FAMILIES))
