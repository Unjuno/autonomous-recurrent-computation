"""Hand-constructed sparse examples. They are not learned networks."""
import numpy as np


def square6():
    """Six nonzero edges: sqrt(2)*output at time t is a**(2**(t-1))."""
    w = np.zeros((14, 14))
    w[12, 0], w[13, 0] = 0.5, -0.5
    w[12, 12:14] = 2.0
    w[13, 12:14] = -2.0
    return w


def sum_product8(c=0.125):
    """Eight edges: differences at t=1,2 are 2*c*(a+b), -2*c**3*a*b."""
    if not 0 < c <= 0.125:
        raise ValueError("construction assumes 0 < c <= 1/8")
    w = np.zeros((14, 14))
    w[0, 0] = w[1, 1] = c
    w[12, [0, 1, 12]] = (c, c, -c)
    w[13, [0, 1, 12]] = (-c, -c, c)
    return w


def multiplex10():
    """Ten edges: differences alternate a,b,a^2,b^2,a^4,b^4,... ."""
    w = np.zeros((14, 14))
    w[0, [12, 13, 1]] = (2.0, 2.0, 0.5)
    w[2, [12, 13, 1]] = (-2.0, -2.0, -0.5)
    w[12, [0, 2]] = (0.5, -0.5)
    w[13, [0, 2]] = (-0.5, 0.5)
    return w
