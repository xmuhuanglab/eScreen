"""Minimal vendored entry point for logomaker 0.8.7 (BSD-3-Clause).

Only the plotting API used by the reproduction is imported. The upstream
package metadata and license are kept alongside this file; examples/tutorials
and the package self-test/demo helpers are omitted from the vendor copy.
"""
__version__ = "0.8.7"
from .src.Logo import Logo
from .src.Glyph import Glyph, list_font_names
from .src.matrix import (
    transform_matrix, sequence_to_matrix, alignment_to_matrix,
    saliency_to_matrix, validate_matrix,
)
from .src.colors import list_color_schemes
from .src.error_handling import check, handle_errors, LogomakerError
