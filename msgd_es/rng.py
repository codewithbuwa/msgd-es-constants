"""Deterministic generator shared by the illustrations (identical to the JavaScript pages):
mulberry32 uniform generator and Box-Muller Gaussians."""
import math


def mulberry32(seed):
    a = seed & 0xFFFFFFFF

    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = ((t ^ (t >> 15)) * (1 | t)) & 0xFFFFFFFF
        t = (t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return rand


def gauss_from(rand):
    def g():
        u = 0.0
        while u == 0.0:
            u = rand()
        v = rand()
        return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * v)

    return g
