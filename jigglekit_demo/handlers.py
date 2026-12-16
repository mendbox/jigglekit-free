# SPDX-License-Identifier: GPL-3.0-or-later
"""Frame handlers (spec 5.5). Prototype: frame_change_pre writes rest_q, frame_change_post runs the step,
load_post / undo_post / redo_post reset the runtime, depsgraph_update_post clears the caches when an Action
changed."""
import bpy
from bpy.app.handlers import persistent

from . import runtime


@persistent
def on_frame_pre(scene, depsgraph=None):
    runtime.frame_pre(scene, depsgraph)


@persistent
def on_frame_post(scene, depsgraph=None):
    if depsgraph is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
    runtime.frame_post(scene, depsgraph)


@persistent
def on_depsgraph(_scene, depsgraph=None):
    """Only: an Action changed -> anim_version + 1 (clears the caches). The add-on's own pose writes do not
    change Actions, so this does not fire on every played frame (check scrub_cache_anim_quiet)."""
    if depsgraph is None:
        return
    if depsgraph.id_type_updated('ACTION'):
        runtime.anim_changed()
    if depsgraph.id_type_updated('COLLECTION') or depsgraph.id_type_updated('SCENE'):
        runtime.invalidate()                   # objects added, removed or moved between collections
    # not for the render depsgraph: that one runs on the render thread, which must not write main data
    if depsgraph.mode == 'VIEWPORT' and not bpy.app.is_job_running('RENDER'):
        follow_active_bone()


_LAST_BONE = [None]


def follow_active_bone():
    """Clicking a simulated bone makes its chain the one the Chains panel edits."""
    ob = bpy.context.object
    if ob is None or ob.type != 'ARMATURE' or ob.mode != 'POSE':
        return
    jk = getattr(ob, "jigglekit", None)
    b = ob.data.bones.active
    if jk is None or b is None:
        return
    key = (ob.name, b.name)
    if _LAST_BONE[0] == key:
        return
    _LAST_BONE[0] = key
    pb = ob.pose.bones.get(b.name)
    cid = pb.jigglekit.chain_id if pb is not None else ""
    if not cid:
        return
    for i, c in enumerate(jk.chains):
        if c.id == cid:
            if jk.chain_index != i:
                jk.chain_index = i
            return


@persistent
def on_reset(*_args):
    runtime.rebuild_all()
    from . import size           # a Size key of a linked mesh is not saved: put it back from the slider
    for arm in bpy.data.objects:
        jk = getattr(arm, "jigglekit", None)
        if arm.type == 'ARMATURE' and jk is not None:
            for c in jk.chains:
                if c.size_key and c.size_obj is not None:
                    size.set_value(c.size_obj, c.size_key, c.size)


@persistent
def on_save_pre(*_args):
    """A file is never saved with a scale the simulation wrote: without the add-on it would stay deformed."""
    runtime.scales_for_save(True)


@persistent
def on_save_post(*_args):
    runtime.scales_for_save(False)


_PAIRS = (
    ("save_pre", on_save_pre),
    ("save_post", on_save_post),
    ("frame_change_pre", on_frame_pre),
    ("frame_change_post", on_frame_post),
    ("depsgraph_update_post", on_depsgraph),
    ("load_post", on_reset),
    ("undo_post", on_reset),
    ("redo_post", on_reset),
)


def register():
    for name, fn in _PAIRS:
        lst = getattr(bpy.app.handlers, name)
        if fn not in lst:
            lst.append(fn)


def unregister():
    for name, fn in _PAIRS:
        lst = getattr(bpy.app.handlers, name)
        while fn in lst:
            lst.remove(fn)
