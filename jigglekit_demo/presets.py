# SPDX-License-Identifier: GPL-3.0-or-later
"""Region presets (spec 4.5). Hair, tail and ears tuned on the showcase rigs (docs/PRESETS.md). No bpy."""
import math

KINDS = ('COMPACT', 'CHAIN')

# Stiffness and Damping of the CHAIN presets are the values of a chain of four equal bones (sim.py, chain factor):
# with the preset's own bone count (bones / 4: EARS and ACCESSORY x 0.5, CLOTH_FLAP x 0.75, TAIL x 1.5) every bone
# gets the spring and damping the preset had before the chain factor (2026-11-24).
# TAIL 1.0.2: gravity 0.30 -> 0 (a level tail drooped by half its length at rest: the preset is to keep the
# animated curve) and damping 0.11 -> 0.25 (after a hard shake it rang into the next move: a 33 cm tail of four
# bones was still 85 mm off its pose 0.3 s later, 33 mm with 0.25; the sideways swing in the shake 295 -> 256 mm).
# name: (kind, bones, mirror, stiffness, damping, inertia, gravity, angle_limit_deg, tip_ratio, tip_damping, buckle,
#        radius_ratio)
_TABLE = {
    'CHEST':       ('COMPACT', 1, True,  0.30, 0.14, 0.90, 0.15, 30.0, 1.0, 1.0, 0.0, 0.35),
    'BELLY':       ('COMPACT', 1, False, 0.22, 0.20, 0.92, 0.10, 22.0, 1.0, 1.0, 0.0, 0.35),
    'HIPS':        ('COMPACT', 1, True,  0.32, 0.16, 0.90, 0.10, 22.0, 1.0, 1.0, 0.0, 0.35),
    'EARS':        ('CHAIN',   2, True,  0.50, 0.33, 0.85, 0.20, 50.0, 0.85, 2.0, 0.5, 0.20),
    'HAIR_STRAND': ('CHAIN',   4, False, 0.06, 0.20, 0.85, 0.50, 110.0, 0.85, 4.0, 0.5, 0.05),
    'TAIL':        ('CHAIN',   6, False, 0.08, 0.25, 0.90, 0.00, 80.0, 0.8, 5.0, 0.3, 0.25),
    'CLOTH_FLAP':  ('CHAIN',   3, False, 0.20, 0.16, 1.00, 1.00, 80.0, 0.5, 2.0, 0.0, 0.15),
    'ACCESSORY':   ('CHAIN',   2, False, 0.40, 0.19, 1.00, 0.80, 90.0, 0.7, 1.0, 0.0, 0.20),
    'GENERIC':     ('COMPACT', 1, False, 0.30, 0.15, 0.90, 0.00, 30.0, 1.0, 1.0, 0.0, 0.25),
}

LABELS = {
    'CHEST': "Chest", 'BELLY': "Belly", 'HIPS': "Hips", 'EARS': "Ear", 'HAIR_STRAND': "Hair",
    'TAIL': "Tail", 'CLOTH_FLAP': "Flap", 'ACCESSORY': "Accessory", 'GENERIC': "Jiggle",
}

UI_LABELS = {
    'CHEST': "Chest", 'BELLY': "Belly", 'HIPS': "Hips", 'EARS': "Ears", 'HAIR_STRAND': "Hair Strand",
    'TAIL': "Tail", 'CLOTH_FLAP': "Cloth Flap", 'ACCESSORY': "Accessory", 'GENERIC': "Generic",
}

NAMES = tuple(_TABLE)


# Pavel 2026-12-11: the chest drops fast and comes back slowly, and the rib cage under it must not move. A narrow
# weight band mostly inside the selection (falloff = outwards, core = inwards, shares of the region radius).
SOFT_RETURN = {'CHEST': 0.7}      # Chest Gravity is 0.15: at 0.5 the bone rests low and swings much less
BANDS = {'CHEST': (0.15, 0.85)}
SHIFT = {'CHEST': 1.0}           # Pavel 2026-12-12: the chest mass moves, it does not only turn
DEFAULT_BAND = (0.6, 0.4)
SPREAD = {'CHEST': 1.0}          # bones of a mirrored pair point apart; 1 = 40 x (region radius / distance from the middle) degrees, max 40


SIZE = {'CHEST'}                 # regions that get a Size slider (a shape key that grows the part)
SIZE_WEIGHT = 0.3                # Size 1 makes the part this much heavier (added to Weight, at most 1)


def spread(name):
    return SPREAD.get(name, 0.0)


def band(name):
    """(falloff, core) of a region."""
    return BANDS.get(name, DEFAULT_BAND)


def get(name):
    k, bones, mirror, st, dm, ine, gr, lim, tip, tdm, bk, rr = _TABLE[name]
    return dict(kind=k, bones=bones, mirror=mirror, radius_ratio=rr,
                physics=dict(shift=SHIFT.get(name, 0.0), stiffness=st, damping=dm, inertia=ine, gravity=gr,
                             angle_limit=math.radians(lim), tip_ratio=tip, tip_damping=tdm, return_damping=SOFT_RETURN.get(name, 0.0), buckle=bk))


PHYSICS_KEYS = ('shift', 'stiffness', 'damping', 'inertia', 'gravity', 'angle_limit', 'tip_ratio', 'tip_damping', 'return_damping',
                'buckle')


HEAVY = dict(stiffness=0.33, damping=0.7)     # Weight 1: these shares of the preset's spring and damping
HEAVY_SOFT_RETURN = 0.3                       # ... a soft return eats the swing, so it goes down to this
HEAVY_INERTIA = 1.0
HEAVY_ANGLE = math.radians(28.0)              # 29 degrees and more creases the skin under a heavy chest bone


def weighted(name, weight):
    """The physics values a preset takes at Weight 0..1 (0 = the preset as it is). Heavier is a softer spring that
    lags behind, swings further and sags more (the spring is softer under the same gravity)."""
    base = get(name)['physics']
    w = min(max(float(weight), 0.0), 1.0)

    def to(key, target):
        return base[key] + (target - base[key]) * w
    soft = HEAVY['stiffness'] ** w
    return dict(stiffness=base['stiffness'] * soft, damping=to('damping', base['damping'] * HEAVY['damping']),
                gravity=base['gravity'],
                return_damping=to('return_damping', min(base['return_damping'], HEAVY_SOFT_RETURN)),
                inertia=to('inertia', max(base['inertia'], HEAVY_INERTIA)),
                angle_limit=to('angle_limit', min(base['angle_limit'], HEAVY_ANGLE)))


def apply_to_chain(chain, name, applying=None, mean_bone_length=None):
    """Write a preset's physics values (and the collision radius from radius_ratio when the mean bone length is
    given) to a JigglekitChain (or any object with these attributes). applying: context manager that keeps the
    chain's preset from switching to CUSTOM while the values are written (props.applying)."""
    p = get(name)
    ctx = applying() if applying is not None else None
    if ctx is not None:
        ctx.__enter__()
    try:
        for k in PHYSICS_KEYS:
            setattr(chain, k, p['physics'][k])
        if hasattr(chain, 'weight'):
            chain.weight = 0.0
        if hasattr(chain, 'weight_base'):
            chain.weight_base = name
        if mean_bone_length is not None:
            chain.radius = p['radius_ratio'] * float(mean_bone_length)
        chain.preset = name
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
