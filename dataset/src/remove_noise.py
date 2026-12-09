"""
remove_noise.py

Transient (click) removal of the respiratory sound fragments, used as the first pre-processing step of pre_process_fragments.py.

The filter is developed, evaluated and optimized in denoising/ (see denoising/README.md). This module only imports
its optimized version, denoising/src/algorithm/remove_noise.py (configuration C4 of
denoising/PARAMETER_OPTIMIZATION.md), so that the pipeline always uses the same code as the one evaluated there.

    - remove_noise(signal, fs, return_details=False): the filter (see its docstring)
    - rn: the module of the filter. Its parameters are module constants: to change one, set it on rn (e.g. rn.K = 6)
"""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]  # Repository root (this file: dataset/src/remove_noise.py)
# Appended, not prepended: the 'src' package of the running script (e.g. dataset/src) must not be shadowed
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from denoising.src.algorithm import remove_noise as rn 
from denoising.src.algorithm.remove_noise import remove_noise


__all__ = ["rn", "remove_noise"]
