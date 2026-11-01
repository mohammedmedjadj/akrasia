import numpy as np

from akrasia.effort import discretize


def test_discretize_levels():
    clicks = np.array([-1, 0, 1, 3, 4, 10, 11, 100])
    lvl = discretize(clicks, q1=3, q2=10)
    assert lvl.tolist() == [-1, 0, 1, 1, 2, 2, 3, 3]


def test_discretize_dtype_and_shape():
    clicks = np.zeros((5, 35), dtype=np.int32)
    lvl = discretize(clicks, 2, 5)
    assert lvl.shape == (5, 35) and lvl.dtype == np.int8 and (lvl == 0).all()
