"""deep_marker's generator of numbers: the same numbers from the same seed on every Python, with no clock and
no randomness at run time. The family's logs are made from it."""

from __future__ import annotations


class Lcg:
    """A linear congruential generator: the same numbers from the same seed on every Python."""

    def __init__(self, seed: int) -> None:
        z = (seed + 0x9E3779B97F4A7C15) % 2**64  # mixed first, so that neighbouring seeds give unlike streams
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 % 2**64
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB % 2**64
        self.x = z ^ (z >> 31)

    def below(self, n: int) -> int:
        self.x = (self.x * 6364136223846793005 + 1442695040888963407) % 2**64
        return (self.x >> 33) % n

    def pick(self, seq):
        return seq[self.below(len(seq))]

    def take(self, seq, n: int) -> list:
        left, out = list(seq), []
        for _ in range(n):
            out.append(left.pop(self.below(len(left))))
        return out
