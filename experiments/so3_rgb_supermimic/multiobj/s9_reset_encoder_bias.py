"""Estimate a fixed per-episode encoder offset from the known neutral reset command."""

import torch


RESET_ENCODER_BIAS_KIND = 's9_fixed_neutral_reset_encoder_bias_v1'


class ResetEncoderBias:
    def __init__(self, neutral):
        if neutral is None or neutral.numel() != 21:
            raise ValueError('Reset calibration requires the checkpoint neutral pose')
        self.neutral = neutral.reshape(21)
        self.clear()

    def clear(self):
        self.offset = None

    def correct(self, proprioception, reset):
        frames = proprioception.reshape(len(proprioception), 20, 21)
        if self.offset is None:
            self.offset = proprioception.new_zeros((len(proprioception), 21))
        reset = reset.reshape(-1).bool()
        candidate = frames[reset, -1] - self.neutral
        finite = torch.isfinite(candidate).all(-1, keepdim=True)
        self.offset[reset] = torch.where(finite, candidate, 0.)
        return (frames - self.offset[:, None]).reshape_as(proprioception)
