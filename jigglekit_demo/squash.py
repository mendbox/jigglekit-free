# SPDX-License-Identifier: GPL-3.0-or-later
"""Squash and stretch: one strain per chain, the same for all its bones. The mass of the chain lags behind when
the body accelerates its root: a damped spring, pushed against that acceleration along the chain, gives e. It
squashes on a landing, stretches on the way up and rings out. A bone gets the length 1 + e and both sides
1 / sqrt(1 + e), so it keeps its volume. Pure numpy."""
import numpy as np

OMEGA = 18.0       # rad/s of the strain spring
DAMPING = 0.2      # damping ratio
LIMIT = 0.35       # soft limit of the strain that is applied
GAIN = 1.5         # strength of the slider at 1


class Strain:
    def __init__(self, n):
        self.e = np.zeros(n)
        self.v = np.zeros(n)
        self.tail = np.zeros((n, 3))
        self.vel = np.zeros((n, 3))
        self.seen = 0

    def reset(self):
        self.__init__(len(self.e))

    def save(self):
        return (self.e.astype(np.float32), self.v.astype(np.float32), self.tail.astype(np.float32),
                self.vel.astype(np.float32), self.seen)

    def load(self, data):
        e, v, tail, vel, self.seen = data
        self.e, self.v, self.tail, self.vel = (x.astype(np.float64) for x in (e, v, tail, vel))

    def step(self, tail, axis, length, dt, amount=1.0):
        """tail (n,3): world point whose acceleration drives the spring (the chain root); axis (n,3): unit, along
        the animated chain; length (n,): a bone length. Returns the applied strain (n,)."""
        dt = max(dt, 1e-6)
        vel = (tail - self.tail) / dt if self.seen else np.zeros_like(tail)
        acc = (vel - self.vel) / dt if self.seen > 1 else np.zeros_like(tail)
        self.tail, self.vel, self.seen = tail.copy(), vel, self.seen + 1
        # minus: a tail yanked towards the head stretches, one stopped from below (upright bone) squashes
        force = -np.einsum('nj,nj->n', acc, axis) / np.maximum(length, 1e-9)
        # implicit Euler: stable at any frame rate
        self.v = (self.v + dt * (GAIN * amount * force - OMEGA * OMEGA * self.e)) / (
            1.0 + 2.0 * DAMPING * OMEGA * dt + (OMEGA * dt) ** 2)
        self.e = self.e + dt * self.v
        return self.applied()

    def applied(self):
        return LIMIT * np.tanh(self.e / LIMIT)


def scale_of(e):
    side = 1.0 / np.sqrt(1.0 + e)
    return np.stack([side, 1.0 + e, side], axis=1)


def local_scale(want, parent, rel_R, q):
    """The factors to write so that every bone gets the factors `want` (n,3) although it inherits its parent's.
    parent: index of the simulated parent or -1; rel_R (n,3,3): rest rotation in the parent; q (n,4): the bone's
    rotation. Each axis of the child is divided by how much the parent's scale stretches that direction, so the
    lengths are right at any angle (a bent chain keeps a small shear)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1), 1e-12)[:, None]
    w, x, y, z = q.T
    Rq = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                   2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                   2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)
    R = rel_R @ Rq
    ps = np.where((parent >= 0)[:, None], want[parent], 1.0)
    inherited = np.sqrt(np.einsum('nk,nki->ni', ps ** 2, R ** 2))
    return want / inherited
