"""Star-formation histories of supernova hosts and Type Ia delay distributions.

The names below need only NumPy and SciPy. The SED fitter in
``hostsfh.inference`` and ``hostsfh.backends`` is optional and is imported only on use.
"""

__version__ = "0.2.0"

from .dtds import PowerLawDTD, TabulatedDTD, dtd_from_dict, preset, presets
from .events import EventKernels, convolve, marginalize_dtd
from .sfh import SFHPosterior, universe_age_gyr

__all__ = ["SFHPosterior", "universe_age_gyr", "PowerLawDTD", "TabulatedDTD", "preset", "presets",
           "dtd_from_dict", "EventKernels", "convolve", "marginalize_dtd", "__version__"]
