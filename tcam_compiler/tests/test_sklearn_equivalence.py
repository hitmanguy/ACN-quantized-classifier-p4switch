"""Done-when criterion: the emulator matches scikit-learn 100% on every test set."""
import numpy as np
import pytest

from tcam_compiler.src.compile import compile_model
from tcam_compiler.src.emulator import Emulator
from tcam_compiler.src.toy import train
from tcam_compiler.src.verify import prove


@pytest.mark.parametrize("dataset", ["iris", "synthetic"])
@pytest.mark.parametrize("b", [16, 8, 6, 4])
@pytest.mark.parametrize("depth", [2, 3, 4, 5, 6, 7, 8])
def test_emulator_equals_sklearn(dataset, b, depth):
    clf, model, Xtr, Xte, ytr, yte, names = train(dataset, b, depth)
    for optimize in (True, False):
        emu = Emulator(compile_model(model, optimize=optimize))
        for X in (Xte, Xtr):
            cols = {f: X[:, i] for i, f in enumerate(names)}
            got = emu.classify_np(cols, len(X))
            assert np.array_equal(got, clf.predict(X).astype(object)), (optimize, dataset, b, depth)


@pytest.mark.parametrize("b", [16, 4])
def test_sklearn_trees_full_proof(b):
    for depth in (3, 6, 8):
        _, model, *_ = train("synthetic", b, depth)
        assert prove(model, compile_model(model))["passed"]
