"""Optional third-party models, vendored for comparison with the dcvdetect detectors.

Each submodule is self-contained (torch, numpy, scipy and scikit-image only) and carries
the licence notice of the code it vendors; the full licence texts are in ``LICENSES/``.

- :mod:`dcvdetect.models.vesiclepy` -- VesiclePy's large-vesicle segmenter and its
  clear / dense-core classifier (MIT, Pytorch Connectomics).
"""

from .vesiclepy import VesiclePy, load_vesiclepy

__all__ = ["VesiclePy", "load_vesiclepy"]
