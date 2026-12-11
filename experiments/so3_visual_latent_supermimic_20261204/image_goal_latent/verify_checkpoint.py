"""Check the exported actuator and the final-step physical gradient on recorded camera inputs."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from deploy import ImageGoalPolicy
from learning import LatentWorld, frozen, unpack_image
from task_adapter import geodesic_error, matrix_to_quat, rot6d_to_matrix


def isolated_deployment(policy_file,image,goal,prop):
    # Only the exported policy and public observations are copied into the test process.
    code="""
import sys
import torch
torch.set_num_threads(2)
policy=torch.jit.load("actor.ts",map_location="cpu").eval()
image,goal,prop=torch.load("public.pt",weights_only=True)
with torch.no_grad():
    memory=torch.zeros(len(prop),policy.encoder.memory.weight_hh.size(1))
    action,memory=policy.step(image,prop,policy.encode_goal(goal),memory)
assert set(dict(policy.named_children()))=={"actor","encoder"}
assert not any(key.split(".")[0] in ("mujoco","warp","mjlab","learning","task_adapter","train") for key in sys.modules)
torch.save((action,memory),"result.pt")
"""
    with tempfile.TemporaryDirectory() as folder:
        folder=Path(folder)
        shutil.copyfile(policy_file,folder/"actor.ts")
        torch.save((image,goal,prop),folder/"public.pt")
        subprocess.run([sys.executable,"-I","-c",code],cwd=folder,check=True)
        return torch.load(folder/"result.pt",weights_only=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("models","policy","sensors","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    saved=torch.load(args.models,map_location="cpu",weights_only=True)
    latent_dim=saved["encoder"]["memory.weight_hh"].size(1)
    goal_head = None
    if saved.get("vision_source"):
        from transfer_policy import configure_direct_actor, initialize
        from relative_motor import restore_motor
        policy=initialize(Path(saved["vision_source"]), latent_dim=latent_dim)
        if saved.get("direct_latent_actor"):
            goal_head = configure_direct_actor(policy, saved)
        else:
            restore_motor(policy,saved)
            goal_head = policy.actor.comparator
    else:
        policy=ImageGoalPolicy()
        policy.actor.load_state_dict(saved["actor"])
    policy.encoder.load_state_dict(saved["encoder"])
    world=LatentWorld.from_weights(saved["world"])
    exported=torch.jit.load(str(args.policy),map_location="cpu").eval()
    if set(dict(exported.named_children()))!={"encoder","actor"}:
        raise AssertionError("The exported control path must contain only encoder and actor")
    if saved.get("direct_latent_actor"):
        if any("comparator" in name for name,_ in exported.named_modules()):
            raise AssertionError("The direct deployment unexpectedly contains a pose readout")
        expected = policy.state_dict()
        actual = exported.state_dict()
        if expected.keys() != actual.keys() or any(not torch.equal(expected[key], value) for key,value in actual.items()):
            raise AssertionError("The deployment must contain exactly the trained encoder and actor weights")
    data=torch.load(args.sensors,weights_only=True,map_location="cpu",mmap=True)
    take=slice(0,48)
    image,goal=(unpack_image(data[key][take]) for key in ("current","goal"))
    prop=data["prop"][take]
    settings=args.models.parent/"settings.json"
    config=json.loads(settings.read_text()) if settings.is_file() else {}
    public_goal=config.get("public_reward_anchors",False)
    task_reference=config.get("actor_command_reference",False)
    visual_goal_at_reset=config.get("visual_goal_at_reset",False)
    memory=torch.zeros(len(prop),latent_dim)
    isolated_action,isolated_memory=isolated_deployment(args.policy,image,goal,prop)
    policy.eval()
    optics = [goal_head] if goal_head is not None else []
    with frozen(policy.encoder,world,*optics):
        with torch.no_grad():
            feature=policy.encode_goal(goal)
            initial=policy.encoder(image,prop,memory)
            jit_action,jit_memory=exported.step(image,prop,exported.encode_goal(goal),memory)
            if public_goal and not task_reference:
                # The standard deployment fixture contains first-frame camera observations.
                reference=initial
                if visual_goal_at_reset and {"reset_image","reset_prop"}<=set(data):
                    reference=policy.encoder(unpack_image(data["reset_image"][take]),data["reset_prop"][take],memory)
                current=rot6d_to_matrix(world.decode(reference)[0][:,-6:])
                correction=rot6d_to_matrix(goal_head(reference,feature))
                target=matrix_to_quat(correction @ current)
            else:
                target=data["target"][take]
        action,_=policy.actor(initial,feature)
        torch.testing.assert_close(jit_action,action)
        torch.testing.assert_close(jit_memory,initial)
        torch.testing.assert_close(jit_action,isolated_action)
        torch.testing.assert_close(jit_memory,isolated_memory)
        z=world.step(initial,action)
        for _ in range(19):
            before=z
            # Isolate the contribution of the first application of these shared actor weights.
            z=world.step(z,policy.actor(z,feature)[0].detach())
        def angular_error(latent):
            state,_=world.decode(latent)
            return geodesic_error(matrix_to_quat(rot6d_to_matrix(state[:,-6:])),target)
        progress=(angular_error(before)-angular_error(z)).mean()
        action.retain_grad()
        progress.backward()
        grad0=float(action.grad.norm())
        actor_grad=sum(float(p.grad.square().sum()) for p in policy.actor.parameters() if p.grad is not None)**.5
        unexpected=sum(p.grad is not None for module in (world,policy.encoder,*optics) for p in module.parameters())
        if not (torch.isfinite(torch.tensor([grad0,actor_grad])).all() and grad0>0 and actor_grad>0 and unexpected==0):
            raise AssertionError("Physical reward failed the first-step gradient check")
    result=dict(model=str(args.models.resolve()),policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
                observations=len(prop),horizon=20,action_max_difference=float((jit_action-action.detach()).abs().max()),
                memory_max_difference=float((jit_memory-initial).abs().max()),first_action_gradient=grad0,
                first_step_actor_gradient=actor_grad,frozen_gradient_writes=unexpected,isolated_public_input_check=True,
                gradient_test_goal_from_images=bool(public_goal and not task_reference),gradient_test_uses_task_reference=task_reference,
                gradient_test_visual_goal_at_reset=visual_goal_at_reset)
    if saved.get("direct_latent_actor"):
        result.update(direct_latent_actor=True, motor_input_dim=policy.actor.layers[0].in_features,
                      goal_dim=feature.size(-1), state_dim=initial.size(-1), deployed_pose_readout=False)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)


if __name__=="__main__":
    main()
