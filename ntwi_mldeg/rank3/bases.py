"""The base cases of the recursion of Section 7.3 and the computation of their Euler characteristics.

A base case is a simple rank-3 matroid with a frame in which no element outside a frame lies on at most two lines.
On at most nine elements there are twelve (SMALL, Table 5 of the paper); on ten elements there are 151
(data/base_cases_10.json); on eleven elements, needed for W_{3,8}, there are 16234 (data/base_cases_11.json, each
with its source: exact or msolve; see the README).

chi(X(M)) of a base case is computed from the parametrization of param.py: by param.chi when it leads to at most two
parameters and at most one equation (projection to the first parameter, special fibres over number fields), and
otherwise by general.chi_base (projection with branching on the vanishing of leading coefficients).  choice > 0
selects a different frame and order, giving an independent parametrization.
"""
import json
from pathlib import Path

from . import general, param

DATA = Path(__file__).resolve().parents[2] / "data"

# name, number of elements, lines (elements 0..n-1), chi as stated in Table 5
SMALL = [
    ("Fano", 7, [[0, 1, 2], [0, 3, 6], [0, 4, 5], [1, 3, 4], [1, 5, 6], [2, 3, 5], [2, 4, 6]], 0),
    ("Moebius-Kantor", 8, [[0, 1, 4], [0, 2, 5], [0, 3, 6], [1, 2, 7], [1, 5, 6], [2, 3, 4], [3, 5, 7], [4, 6, 7]], 2),
    ("B9_0", 9, [[0, 1, 6], [0, 2, 5], [0, 4, 7, 8], [1, 2, 7], [1, 3, 8], [1, 4, 5], [2, 3, 4], [2, 6, 8], [3, 5, 6, 7]], 0),
    ("B9_1", 9, [[0, 1, 8], [0, 3, 6], [0, 5, 7], [1, 2, 4], [1, 3, 7], [2, 3, 8], [2, 5, 6], [3, 4, 5], [4, 6, 7, 8]], 2),
    ("B9_2", 9, [[0, 1, 8], [0, 2, 7], [0, 3, 6], [1, 2, 3], [1, 5, 7], [2, 4, 8], [2, 5, 6], [3, 4, 5], [3, 7, 8],
                 [4, 6, 7]], 2),
    ("B9_3", 9, [[0, 1, 2], [0, 5, 7], [0, 6, 8], [1, 3, 4], [1, 7, 8], [2, 3, 5], [2, 4, 8], [3, 6, 7], [4, 5, 6]], -3),
    ("B9_4", 9, [[0, 1, 2], [0, 4, 8], [0, 5, 7], [1, 3, 4], [1, 7, 8], [2, 3, 5], [2, 6, 8], [3, 6, 7], [4, 5, 6]], -2),
    ("B9_5", 9, [[0, 1, 2], [0, 4, 8], [0, 5, 7], [1, 3, 4], [1, 7, 8], [2, 3, 5], [2, 4, 7], [2, 6, 8], [3, 6, 7],
                 [4, 5, 6]], 0),
    ("Hesse minus a line", 9, [[0, 1, 5], [0, 2, 8], [0, 3, 6], [0, 4, 7], [1, 2, 6], [1, 3, 7], [1, 4, 8], [2, 3, 4],
                               [2, 5, 7], [3, 5, 8], [4, 5, 6]], 0),
    ("Hesse", 9, [[0, 1, 5], [0, 2, 8], [0, 3, 6], [0, 4, 7], [1, 2, 6], [1, 3, 7], [1, 4, 8], [2, 3, 4], [2, 5, 7],
                  [3, 5, 8], [4, 5, 6], [6, 7, 8]], 2),
    ("B9_8", 9, [[0, 1, 5], [0, 2, 6], [0, 3, 7], [0, 4, 8], [1, 2, 7], [1, 3, 8], [2, 3, 4], [3, 5, 6], [4, 5, 7],
                 [6, 7, 8]], -3),
    ("Pappus", 9, [[0, 1, 6], [0, 2, 7], [0, 4, 5], [1, 2, 8], [1, 3, 4], [2, 3, 5], [3, 6, 7], [4, 7, 8], [5, 6, 8]], 8),
]


def ten():
    """The 151 base cases on ten elements: dicts with n, lines, params, chi, method (and chi_alt for 'general')."""
    return json.load(open(DATA / "base_cases_10.json"))


def eleven():
    """The 16234 base cases on eleven elements: dicts with n, lines, chi, source."""
    return json.load(open(DATA / "base_cases_11.json"))


def solve(n, lines, choice=0, method=None):
    """chi(X(M)) of a base case, in exact arithmetic."""
    if method is None:
        try:
            return int(param.chi(n, lines, verbose=False))
        except NotImplementedError:
            method = "general"
    if method == "param":
        return int(param.chi(n, lines, verbose=False))
    return int(general.chi_base(n, lines, choice))
