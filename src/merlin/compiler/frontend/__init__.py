"""Merlin's frontend: admit and prepare model2MLIR capture bundles.

    bundle = open_bundle(path)        # manifest, hashes, argument/result binding
    programs = prepare(bundle)        # parse, check, lower quant_ext, check again
"""

from merlin.compiler.frontend.bundle import Bundle, BundleError, open_bundle
from merlin.compiler.frontend.prepare import Finding, FrontendProgram, FrontendRefusal, prepare

__all__ = ["Bundle", "BundleError", "Finding", "FrontendProgram", "FrontendRefusal", "open_bundle", "prepare"]
