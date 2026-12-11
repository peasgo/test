"""Local plain CUDA Graph backend for the admitted yaw task only."""
from contextlib import contextmanager
import warp as wp
from mjlab.sim.sim import Simulation
from graph_support import warm_for_capture


class PlainGraphSimulation(Simulation):
    def _should_use_cuda_graph(self):
        if not self.wp_device.is_cuda:
            return False
        version=wp.get_cuda_driver_version()
        assert version is not None and tuple(version)>=(12,2),version
        assert wp.is_mempool_enabled(self.wp_device)
        assert not self.wp_model.opt.graph_conditional
        return True

    def create_graph(self):
        if self.use_cuda_graph:
            warm_for_capture(self)
        super().create_graph()


@contextmanager
def factory(enabled):
    import mjlab.envs.manager_based_rl_env as module
    original=module.Simulation
    if enabled:
        assert original is Simulation
        module.Simulation=PlainGraphSimulation
    try:
        yield
    finally:
        module.Simulation=original
