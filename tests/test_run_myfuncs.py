#! /usr/bin/env python
"""tests of the check on the model names in run_myfuncs"""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, '..'+os.sep+'src'+os.sep)
from eureka.S5_lightcurve_fitting import s5_fit  # noqa: E402


def test_known_names_pass():
    """every known model passes, as an ECF string or as a list"""
    names = s5_fit.KNOWN_MYFUNCS
    s5_fit.check_run_myfuncs(SimpleNamespace(run_myfuncs=list(names)))
    s5_fit.check_run_myfuncs(SimpleNamespace(
        run_myfuncs='[' + ', '.join(names) + ']'))
    s5_fit.check_run_myfuncs(SimpleNamespace(
        run_myfuncs='[batman_tr,polynomial]'))


def test_unknown_names_fail():
    """an unknown or misspelled model raises, also the old name le"""
    for funcs in ['[batman_ecl, polynomial, le]', ['batman_tr', 'polynomail'],
                  '[fleck, polynomial]']:
        with pytest.raises(ValueError, match='Unknown model'):
            s5_fit.check_run_myfuncs(SimpleNamespace(run_myfuncs=funcs))
