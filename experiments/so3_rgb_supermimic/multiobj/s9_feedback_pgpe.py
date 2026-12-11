"""Image-conditioned, whole-episode parameter exploration for signed finger feedback."""
import math

import torch
from torch import nn

from multiobj.s9_synergy import finger_basis
from so3_rgb_task import matrix_to_quat, rot6d_to_matrix

KIND = 'fixed24_s9_so3_feedback_pgpe_v1'


class FeedbackGains(nn.Module):
    def __init__(self, joint_names, strength=.6):
        super().__init__()
        if not 0 < strength <= 2:
            raise ValueError('Invalid finger feedback strength')
        self.strength = strength
        self.register_buffer('common', torch.zeros(7, 4))
        self.register_buffer('per_shape', torch.zeros(24, 7, 4))
        self.register_buffer('basis', finger_basis(joint_names), persistent=False)

    def mean(self, shape):
        return self.common + self.per_shape[shape]

    def checkpoint(self):
        return dict(kind=KIND, strength=self.strength,
                    weights={k:v.detach().cpu() for k,v in self.state_dict().items()})

    @classmethod
    def from_checkpoint(cls, names, data, device):
        if data['kind'] != KIND:
            raise ValueError('Unsupported optical feedback gains')
        head=cls(names,data['strength'])
        head.load_state_dict(data['weights'])
        return head.to(device).eval()


class FeedbackStream:
    def __init__(self):
        self.previous = None

    def reset(self, env_ids=None):
        if env_ids is None:
            self.previous = None
        elif self.previous is not None:
            self.previous[env_ids] = 0.

    def step(self, controller, obs, reset, *, gains=None, active=None):
        head=controller.feedback_head
        detected=(obs[:,451]>.5) & ((obs[:,452]-controller.delay/controller.expiry_ticks).abs()<1e-5)
        if active is not None:
            detected &= active
        if self.previous is None:
            self.previous=obs.new_zeros((len(obs),3))
        if len(self.previous)!=len(obs):
            raise ValueError('Restart optical feedback before changing batch size')
        self.previous[reset.reshape(-1).bool() | ~detected]=0.
        # Substitute identity before converting any expired or missing 6D rotation packets.
        identity=obs.new_tensor([1.,0.,0.,0.,1.,0.])
        r=rot6d_to_matrix(torch.where(detected[:,None],obs[:,459:465],identity))
        q=matrix_to_quat(r)
        w,v=q.split((1,3),dim=-1)
        tie=v.gather(1,v.abs().argmax(1,keepdim=True)).sign()
        direction=v*torch.where(w.abs()>1e-7,w.sign(),tie)
        length=direction.norm(dim=1,keepdim=True)
        angle=2*torch.atan2(length,w.abs())
        axis=direction/length.clamp_min(1e-7)
        # In the 2 degree cut-locus band keep the equivalent lift closest to the preceding usable frame.
        opposite=(angle>math.radians(178.)) & ((axis*self.previous).sum(1,keepdim=True)<0.)
        turn=torch.where(length>1e-7,axis*(angle-2*math.pi*opposite),2*direction)
        self.previous=turn
        x=torch.cat((turn/math.pi,torch.ones_like(angle)),dim=1)
        if gains is None:
            gains=head.mean(obs[:,465:].argmax(dim=1))
        code=(gains@x.unsqueeze(-1)).squeeze(-1).tanh()
        offset=torch.where(detected[:,None],(head.strength*code)@head.basis,0.)
        base=controller.action_logits(obs)
        action=torch.where(offset==0.,base,base+offset).tanh()
        return action,base,offset,detected


class EpisodeGains:
    """Sample each world's 28 parameters once, before collecting its own physical return."""
    def __init__(self,sigma):
        self.sigma=sigma
        self.gains=None
        self.fresh_frames=0
        self.offset_sq=0.
        self.delta_sq=0.

    def act(self,controller,obs,reset,active,remaining,tick):
        head=controller.feedback_head
        if self.gains is None:
            if tick!=0:
                raise ValueError('Sample feedback gains at episode start')
            self.shape=obs[:,465:].argmax(dim=1)
            mean=head.mean(self.shape)
            self.noise=torch.randn_like(mean)
            self.gains=mean+self.sigma*self.noise
            self.total=obs.new_zeros(len(obs))
        action,base,offset,valid=controller.feedback_stream.step(controller,obs,reset,gains=self.gains,active=active)
        self.fresh_frames+=valid.sum()
        self.offset_sq+=offset.square().sum()
        self.delta_sq+=(action-base.tanh()).square().sum()
        return action

    def record(self,reward,active):
        self.total+=torch.where(active,reward,0.)

    def batch(self):
        return self.shape,self.noise,self.total

    def measurements(self,frames):
        return dict(feedback_fresh_frames=int(self.fresh_frames),
                    feedback_logit_offset_rms=math.sqrt(float(self.offset_sq)/max(1,21*frames)),
                    feedback_action_delta_rms=math.sqrt(float(self.delta_sq)/max(1,21*frames)))


def improve_feedback(head,batch,*,sigma,step_size,target_kl,return_scale):
    """A natural mean-step with a leave-one-out baseline and shape-specific shrinkage."""
    shape,noise,reward=batch
    n=torch.bincount(shape,minlength=24)
    total=reward.new_zeros(24).index_add_(0,shape,reward)
    baseline=(total[shape]-reward)/(n[shape]-1).clamp_min(1)
    use=n[shape]>1
    advantage=torch.where(use,(reward-baseline)/return_scale,0.)
    gradient=reward.new_zeros(24,7,4).index_add_(0,shape,advantage[:,None,None]*noise)
    common=gradient.sum(0)/use.sum().clamp_min(1)
    per_shape=gradient/n[:,None,None].clamp_min(1)
    # Shrink each shape's estimated correction toward the shared slope by 32 episode-equivalents.
    local=(per_shape-common)*torch.where(n>1,n/(n+32.),0.)[:,None,None]
    step=step_size*sigma
    max_kl=.5*((step/sigma)*(common+local)).square().sum((1,2)).max()
    if not torch.isfinite(max_kl):
        raise FloatingPointError('Nonfinite feedback step')
    step*=min(1.,math.sqrt(target_kl/max(float(max_kl),1e-15)))
    head.common.add_(common,alpha=step)
    head.per_shape.add_(local,alpha=step)
    kl=.5*((step/sigma)*(common+local)).square().sum((1,2))
    effective=head.common+head.per_shape
    return dict(usable_pgpe_episodes=int(use.sum()),optical_class_counts=n.cpu().tolist(),
                pgpe_max_shape_kl=float(kl.max()),pgpe_mean_shape_kl=float(kl.mean()),
                mean_normalized_adv_abs=float(advantage.abs().mean()),
                feedback_axis_columns_rms=float(effective[:,:,:3].square().mean().sqrt()),
                feedback_bias_column_rms=float(effective[:,:,3].square().mean().sqrt()),
                feedback_shared_rms=float(head.common.square().mean().sqrt()),
                feedback_class_correction_rms=float(head.per_shape.square().mean().sqrt()))
