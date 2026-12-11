"""Opening calibration for the fixed wrist camera using early optical estimates."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch

KIND = 'fixed24_opening_camera_anchor_v1'


class OpeningCameraAnchor:
    def __init__(self, shape_index, frames):
        if not 0 <= shape_index < 24 or frames < 1:
            raise ValueError('Invalid camera anchor class or opening history length')
        self.shape_index, self.frames = shape_index, frames
        self.goal_camera = None
        self.selected = None
        self.opening = []

    @classmethod
    def load(cls, config):
        if config['kind'] != KIND:
            raise ValueError('Unsupported opening camera calibration')
        return cls(config['shape_index'], config['frames'])

    def checkpoint(self):
        return dict(kind=KIND, shape_index=self.shape_index, frames=self.frames)

    def set_goal(self, core, image, mesh, env_ids):
        selected = mesh == self.shape_index
        matrices = core.kernels.pose_correction(image).cpu().numpy()
        finite = np.isfinite(matrices).all(axis=(-1, -2))
        goal = np.zeros((len(image), 3))
        if finite.any():
            goal[finite] = Rotation.from_matrix(matrices[finite]).as_rotvec()
        selected &= torch.from_numpy(finite).to(selected.device)
        if env_ids is None:
            self.goal_camera, self.selected = goal, selected
            self.opening = [[] for _ in goal]
        else:
            if self.selected is None:
                raise ValueError('Encode target images before replacing an individual camera anchor')
            self.selected[env_ids] = selected
            ids = env_ids.detach().cpu().numpy() if isinstance(env_ids, torch.Tensor) else env_ids
            self.goal_camera[ids] = goal
            for index in np.arange(len(self.opening))[ids].reshape(-1):
                self.opening[index].clear()

    def correct(self, core, image, orientation, observed, reset):
        if self.selected is None:
            raise ValueError('Encode the goal image before updating the opening camera anchor')
        if len(self.selected) == 1 and len(image) > 1:
            self.selected = self.selected.expand(len(image)).clone()
            self.goal_camera = np.repeat(self.goal_camera, len(image), axis=0)
            self.opening = [[] for _ in range(len(image))]
        if len(self.selected) != len(image):
            raise ValueError('Use one target camera anchor per optical stream')
        if not self.selected.any():
            return orientation
        instant = core.kernels.pose_correction(image)
        finite = torch.isfinite(instant).all((-1, -2)) & self.selected
        usable = observed & finite
        estimate = np.zeros((len(image), 3))
        if usable.any():
            estimate[usable.cpu().numpy()] = Rotation.from_matrix(instant[usable].cpu().numpy()).as_rotvec()
        anchored = []
        for w, (fresh, new_episode) in enumerate(zip(usable.tolist(), reset.reshape(-1).tolist(), strict=True)):
            history = self.opening[w]
            if new_episode:
                history.clear()
            if fresh and len(history) < self.frames:
                history.append(estimate[w])
            anchored.append(np.median([self.goal_camera[w], *history], axis=0))
        camera = torch.from_numpy(Rotation.from_rotvec(np.array(anchored)).as_matrix()).to(orientation)
        return torch.where(finite[:, None, None], camera @ instant.mT @ orientation, orientation)
