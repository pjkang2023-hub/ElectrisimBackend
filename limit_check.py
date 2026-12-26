"""
Comparing results with limits.

A bus held exactly at a limit - a generator's 1.05 pu set point under a 1.05 pu
limit - comes out of the load flow a rounding error either side of it, by the
order of the elements: the same 118-bus contingency study counted 654
violations or 677. What lies within TOL of a limit is at it, not past it.
"""
TOL = 1e-6              # pu, or per cent of a rating; NaN is past no limit


def above(value, limit):
    return value > limit + TOL


def below(value, limit):
    return value < limit - TOL
