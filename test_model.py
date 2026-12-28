from model import predict


def test_positive_input():
    assert predict(2) == 5


def test_zero_input():
    assert predict(0) == 1


def test_negative_input():
    assert predict(-1) == -1
