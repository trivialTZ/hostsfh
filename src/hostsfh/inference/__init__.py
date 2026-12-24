"""Optional SED fitter: sampling with Nautilus, and what follows from a finished fit.

``hostsfh.inference.load_fit_sfh(fit)``
    star-formation histories of a finished fit as :class:`hostsfh.SFHPosterior`;
``hostsfh.inference.export_fit(fit, out, ...)``
    the same as ``hostsfh export``;
``hostsfh.inference.sampling.run_sampling``
    the sampler behind ``hostsfh fit``.

Importing this package loads neither JAX nor Nautilus.
"""

__all__ = ["load_fit_sfh", "export_fit"]


def __getattr__(name):
    # Loaded on first use: the worker processes of the sampler import this package too.
    if name == "load_fit_sfh":
        from .load import load_fit_sfh
        return load_fit_sfh
    if name == "export_fit":
        from .export import export_fit
        return export_fit
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
