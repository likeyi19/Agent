"""Font fallback shared by scientific figure exporters and native workers."""

from contextlib import contextmanager


PRIMARY_MATPLOTLIB_FONT = 'DejaVu Sans'
CJK_FAMILIES = ('Noto Sans CJK SC', 'Noto Sans SC', 'Noto Sans CJK TC',
                'Noto Sans CJK JP', 'Noto Sans CJK KR')


def matplotlib_fallback():
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((family for family in CJK_FAMILIES if family in installed), None)


@contextmanager
def matplotlib_fonts():
    """Set fallback before a native plot performs its own layout or save."""
    from matplotlib import rc_context, rcParams

    family = matplotlib_fallback()
    with rc_context({'font.family': [*rcParams['font.family'], family]} if family else {}):
        yield


def save_figure(figure, *args, **kwargs):
    """Keep each artist's primary font and add fallback before export layout."""
    from matplotlib.text import Text

    family = matplotlib_fallback()
    if family:
        for artist in figure.findobj(match=Text):
            families = artist.get_fontfamily()
            if family not in families and artist.get_fontproperties().get_file() is None:
                artist.set_fontfamily([*families, family])
    return figure.savefig(*args, **kwargs)


# Keep the original browser families first, including its generic fallback.
SANKEY_FONT_FAMILY = ', '.join(('Arial', 'sans-serif', *CJK_FAMILIES))
