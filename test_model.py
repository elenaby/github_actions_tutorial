from model import predict


def test_positive_input():
    assert predict(2) == 4


def test_zero_input():
    assert predict(0) == 0


def test_negative_input():
    assert predict(-1) == -2
