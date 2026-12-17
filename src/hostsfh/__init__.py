"""Portable host SFH and SN Ia event products; optional inference imports lazily."""

__version__ = "0.1.0a0"

from .events import EventKernels, PowerLawDTD, convolve
from .sfh import SFHPosterior

__all__ = ["SFHPosterior", "PowerLawDTD", "EventKernels", "convolve", "__version__"]
