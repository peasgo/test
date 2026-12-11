"""Run extra Stage 3 updates on measured sensor histories with a single frozen model."""
import argparse
import json
from pathlib import Path

import torch

from learning import actor_update, critic_network, hidden_widths, LatentWorld, unpack_image
from relative_motor import restore_motor
from task_adapter import build_arg_parser, TaskReward
from transfer_policy import configure_direct_actor, initialize


@torch.inference_mode()
def public_starts(policy, directory, reward_reference=False):
    parts=[]
    device = next(policy.encoder.parameters()).device
    for path in sorted(directory.glob("forks_*.pt")):
        batch=torch.load(path,weights_only=True,mmap=True,map_location="cpu")["batch"]
        for ix in torch.arange(len(batch["image"])).split(24):
            images,props=batch["image"][ix],batch["prop"][ix]
            visual=torch.cat([policy.encoder.encode_image(unpack_image(x.to(device)))
                              for x in images.flatten(0,1).split(64)]).reshape(*images.shape[:2],-1)
            h=visual.new_zeros(len(ix),policy.encoder.memory.hidden_size)
            for t,(feat,prop) in enumerate(zip(visual.unbind(1),props.to(device).unbind(1))):
                previous=h
                h=policy.encoder.fuse(feat,prop,previous)
                if t == 0:
                    reset=h
            parts.append(dict(image=images[:,-1:],prop=props[:,-1:],goal_image=batch["goal_image"][ix],
                              public_reset_latent=reset.cpu(),collected_memory=previous.cpu()))
            if reward_reference:
                parts[-1]["reward_reference"]=batch["physical_goal"][ix]
    if not parts:
        raise ValueError("No measured image sequences with goal views")
    return {key:torch.cat([part[key] for part in parts]) for key in parts[0]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("models","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    sources=parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--forks",type=Path)
    sources.add_argument("--starts",type=Path,help="Recorded public starts and causal GRU memories from an online checkpoint.")
    parser.add_argument("--updates",type=int,default=160)
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--seed",type=int,default=149501)
    parser.add_argument("--lr",type=float,default=3.e-5)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--actor-command-reference",action="store_true",
                        help="Use the originally commanded orientation of the recorded goal image when evaluating decoded rewards.")
    parser.add_argument("--actor-goal-interaction",action="store_true")
    parser.add_argument("--calibration-settings",type=Path,
                        help="Fixed robot and reward calibration from the same training configuration.")
    args=parser.parse_args()
    if min(args.updates,args.batch,args.lr)<=0:
        parser.error("Positive update count, batch size and learning rate required")
    if args.actor_command_reference and not args.forks:
        parser.error("Commanded references require measured branches that recorded each orientation command")
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    config=json.loads((args.models.parent/"settings.json").read_text())
    if not config.get("public_reward_anchors"):
        raise ValueError("Expected a checkpoint trained with public reset anchors")
    if args.calibration_settings:
        reference=json.loads(args.calibration_settings.read_text())
        if any(config[key]!=reference[key] for key in ("dt","pre_tanh","task_reward","boot_grad_ratio")):
            raise ValueError("Robot calibration and checkpoint use different task settings")
        for key in ("reward_geometry","gamma","time_cost"):
            if key in config and config[key]!=reference[key]:
                raise ValueError(f"Conflicting settings for {key}")
            config[key]=reference[key]
    saved=torch.load(args.models,weights_only=True,map_location="cpu")
    if saved.get("relative_motor_mix") is not None:
        raise ValueError("Expected the independent BPTT actor")
    if (args.actor_command_reference or args.actor_goal_interaction) and not saved.get("direct_latent_actor"):
        raise ValueError("Use a direct Actor for this comparison")
    latent_dim=saved["encoder"]["memory.weight_hh"].size(1)
    policy=initialize(Path(saved["vision_source"]), latent_dim=latent_dim).eval()
    if saved.get("direct_latent_actor"):
        goal_head=configure_direct_actor(policy,saved,args.actor_goal_interaction)
    else:
        restore_motor(policy,saved)
        goal_head=policy.actor.comparator
    policy.encoder.load_state_dict(saved["encoder"])
    goal_head.requires_grad_(False)
    world=LatentWorld.from_weights(saved["world"]).to(args.device).eval()
    critic=critic_network(policy.encoder.memory.input_size-63, latent_dim=latent_dim,
                          hidden=hidden_widths(saved["target_critic"])).eval()
    critic.load_state_dict(saved["target_critic"])
    critic.to(args.device)
    cfg=build_arg_parser().parse_args([])
    for name,value in config["task_reward"].items():
        setattr(cfg,name,value)
    cfg.w_pre_tanh=config["pre_tanh"]
    cfg.w_time_pen=config["time_cost"]
    geo=config["reward_geometry"]
    reward=TaskReward(*(torch.tensor(geo[key], device=args.device) for key in ("q_default","base_p","base_q")),
                      config["dt"],cfg)
    if args.starts:
        packet=torch.load(args.starts,weights_only=True,map_location="cpu",mmap=True)
        source=torch.jit.load(str(args.starts.parent/packet["policy"]),map_location="cpu")
        left,right=policy.encoder.state_dict(),source.encoder.state_dict()
        if left.keys()!=right.keys() or any(not torch.equal(left[k],v) for k,v in right.items()):
            raise ValueError("Recorded GRU memories belong to another encoder")
        replay=packet["batch"]
    policy.to(args.device)
    goal_head.to(args.device)
    if not args.starts:
        replay=public_starts(policy,args.forks,args.actor_command_reference)
    goal_reference=replay.pop("reward_reference",None)
    count=len(replay["prop"])
    optimizer=torch.optim.AdamW([p for p in policy.actor.parameters() if p.requires_grad],lr=args.lr)
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/"metrics.jsonl").open("w") as stream:
        for update in range(1,args.updates+1):
            ix=torch.randint(count,(args.batch,))
            batch={key:value[ix].to(args.device) for key,value in replay.items()}
            grad,clipped=actor_update(policy,world,critic,optimizer,batch,reward,config["horizon"],
                                      config["gamma"],config["boot_grad_ratio"],visual_reward_goal=True,
                                      public_reward_anchors=True,reward_goal_head=goal_head,
                                      reward_reference=goal_reference[ix].to(args.device) if goal_reference is not None else None)
            print(json.dumps(dict(update=update,actor_grad_norm=float(grad),bootstrap_clip_fraction=float(clipped))),
                  file=stream,flush=True)
    if any(p.grad is not None for module in (world,policy.encoder,critic,goal_head) for p in module.parameters()):
        raise AssertionError("Unexpected frozen-parameter gradient")
    policy.cpu()
    saved["actor"]=policy.actor.state_dict()
    saved["direct_goal_interaction"]=getattr(policy.actor,"goal_interaction",None) is not None
    torch.save(saved,args.out/"models.pt")
    torch.jit.script(policy.eval()).save(str(args.out/"policy.ts"))
    config.update(out=str(args.out.resolve()),init_model=str(args.models.resolve()),offline_actor_updates=args.updates,
                  offline_public_starts=count,offline_forks=str(args.forks.resolve()) if args.forks else None,
                  offline_starts_file=str(args.starts.resolve()) if args.starts else None,offline_lr=args.lr,
                  offline_seed=args.seed,offline_device=args.device,
                  actor_command_reference=args.actor_command_reference,actor_goal_interaction=saved["direct_goal_interaction"])
    (args.out/"settings.json").write_text(json.dumps(config,indent=2,allow_nan=False)+"\n")
    print(args.out,count,args.updates,flush=True)


if __name__=="__main__":
    main()
