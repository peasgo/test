"""Upstream sampler with opt-in CPU backing, retaining all uniform episode rules."""
# Default to upstream GPU replay for smoke; CPU backing is implemented as tensors with
# device-aware indexing below, so optimizer batches still live on the training GPU.
import os
import torch
from in_hand_rotation_mjlab.world_model.replay import Replay as UpstreamReplay

class Backing:
    def __init__(self, tensor, device):
        self.tensor, self.device = tensor, device
    def __getitem__(self, key):
        if isinstance(key,tuple):
            key = tuple(k.cpu() if torch.is_tensor(k) else k for k in key)
        elif torch.is_tensor(key): key = key.cpu()
        return self.tensor[key].to(self.device)
    def __setitem__(self,key,value):
        self.tensor[key] = value.detach().cpu()
    def __eq__(self,other): return self.tensor == other

class Replay(UpstreamReplay):
    def __init__(self,*args,**kwargs):
        # Avoid allocating a full 4096-env replay on GPU before moving it to host.
        dev = args[8] if len(args)>8 else kwargs['device']
        host = os.environ.get('V10_REPLAY_DEVICE','cpu')=='cpu' and str(dev).startswith('cuda')
        if host:
            a=list(args);a[8]='cpu';super().__init__(*a,**kwargs)
            self.device=dev
            for name,value in list(vars(self).items()):
                if torch.is_tensor(value):setattr(self,name,Backing(value,dev))
        else:super().__init__(*args,**kwargs)
    def termination_pool(self):
        value = self.done.tensor if isinstance(self.done,Backing) else self.done
        return (value==1).nonzero().to(self.device)
