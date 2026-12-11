"""Warm dynamic Warp kernel variants before capture, restoring persistent state."""
import dataclasses
import hashlib


def array_leaves(value,prefix='data'):
    import warp as wp
    if isinstance(value,wp.array):yield prefix,value
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            yield from array_leaves(getattr(value,field.name),prefix+'.'+field.name)
    elif isinstance(value,(list,tuple)):
        for i,item in enumerate(value):yield from array_leaves(item,prefix+'.'+str(i))


def fingerprint(values):
    h=hashlib.sha256()
    for name,value in values:
        h.update(name.encode());h.update(value.numpy().tobytes())
    return h.hexdigest()


def warm_for_capture(sim):
    import warp as wp
    import mujoco_warp as mjwarp
    values=list(array_leaves(sim.wp_data))
    saved=[(name,wp.clone(value)) for name,value in values]
    wp.synchronize()
    before=fingerprint(values)
    assert before==fingerprint(saved)
    try:
        with wp.ScopedDevice(sim.wp_device):
            # No environment events, controller updates, RNG or replay calls.
            # Preloads model-specific lazy broadphase/solver/reset kernels.
            mjwarp.step(sim.wp_model,sim.wp_data)
            mjwarp.forward(sim.wp_model,sim.wp_data)
            mjwarp.reset_data(sim.wp_model,sim.wp_data,reset=sim._reset_mask_wp)
            if sim._sensor_context is not None:sim._sense_kernel()
    finally:
        for (_,dest),(_,source) in zip(values,saved,strict=True):wp.copy(dest,source)
        wp.synchronize()
        assert fingerprint(values)==before,'Graph warmup changed persistent simulator state'
    sim._plain_graph_warmups=getattr(sim,'_plain_graph_warmups',0)+1
    sim._plain_graph_warmup_last=dict(persistent_arrays=len(values),before_after_sha256=before,
        restored_bit_exact=True,discarded_batch_physics_steps=1)
