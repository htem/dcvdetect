"""Loud warnings: every fallback or departure from the published setup says so, every time."""

import warnings


class DCVDetectWarning(UserWarning):
    """Raised (as a warning) whenever dcvdetect departs from how the models were trained or
    evaluated: resampling, an unusual section thickness, a missing optional package, etc."""


# show every occurrence, not just the first one per code location: a user processing
# many volumes must see the warning for each volume it applies to
warnings.simplefilter("always", DCVDetectWarning)


def warn(message):
    """Issue a DCVDetectWarning with a recognisable prefix."""
    warnings.warn(f"dcvdetect WARNING: {message}", DCVDetectWarning, stacklevel=3)
