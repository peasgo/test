"""Matched first-goal simulation for the fixed24 optical S9, opposite goals and zero joint increments."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
import warp as wp

from s9_rgbd_actor import DEFAULT_ACTOR, S9RGBDActor
from eval_multiobj_supermimic import (
    OpenPalmGoalEnv, _matrix_error_deg, build_multiobj_rgb_env, eval_env_args, read_d405_rgbd_4ch,
)
from in_hand_rotation_mjlab.world_model import record
from multiobj.fixed24_readout import FIXED24_KIND
from so3_rgb_task import matrix_to_rot6d, quat_to_matrix, rot6d_to_matrix
from so3_task import axis_angle_quat, geodesic_error, quat_mul
from upstream_env import context_full, read_plant
from s9_balanced_goals import shape_balanced_quantiles


ARM_ORDER = ('correct', 'opposite', 'zero', 'routed')


def summarize_rotation_motion(rotations, goal, step_dt, episode_ticks):
    """Measure actual rotation and goal progress on the same simulator trace."""
    quats = torch.nn.functional.normalize(torch.stack(rotations, dim=1).cpu().double(), dim=-1)
    goal = torch.nn.functional.normalize(goal.cpu().double(), dim=-1)

    def angle(dot):
        return (2. * torch.acos(dot.abs().clamp_max(1.))).rad2deg()

    error = angle((quats * goal[:, None]).sum(-1))
    last_tick = quats.shape[1] - 1
    stride = max(1, round(.25 / step_dt))
    result = {}
    for name, start, end in (('whole', 0, episode_ticks),
                             ('late', episode_ticks // 2, episode_ticks),
                             ('late_first_half', episode_ticks // 2, 3 * episode_ticks // 4),
                             ('late_second_half', 3 * episode_ticks // 4, episode_ticks)):
        start, end = min(start, last_tick), min(end, last_tick)
        window = quats[:, start:end + 1]
        # The geodesic diameter is determined by the smallest absolute dot product.
        diameter = angle((window @ window.mT).abs().amin(dim=(-2, -1)))
        sampled = [*range(start, end, stride), end]
        arc = angle((quats[:, sampled[:-1]] * quats[:, sampled[1:]]).sum(-1)).sum(1)
        error_change = -torch.diff(error[:, sampled], dim=1)
        result[name] = dict(diameter_deg=diameter.tolist(), path_250ms_deg=arc.tolist(),
                            goal_progress_deg=(error[:, start] - error[:, end]).tolist(),
                            toward_deg=error_change.clamp_min(0.).sum(1).tolist(),
                            away_deg=(-error_change).clamp_min(0.).sum(1).tolist())
    return [{name: {key: values[i] for key, values in window.items()} for name, window in result.items()}
            for i in range(len(quats))]


@torch.inference_mode()
def evaluate(args, controller, seed, mode, folder, on_start=None, on_frame=None, *, replay=None, on_finish=None):
    device = args.device
    exact_wrist = getattr(args, 'diagnostic_exact_wrist', False)
    if replay is not None and (mode != 'correct' or exact_wrist):
        raise ValueError('World model replay needs the rendered correct-goal controller')
    if exact_wrist and any(getattr(controller, member, None) is not None
                           for member in ('camera_anchor', 'position_calibration', 'feedback_head', 'synergy_head')):
        raise ValueError('Exact wrist orientation requires the standard direct optical policy')
    cfg = eval_env_args(dict(img_hw=(96, 128), vis_readout_kind=FIXED24_KIND), args.worlds, args.seconds, seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    controller.history = None
    with ExitStack() as stack:
        if device.startswith('cuda'):
            stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))))
        env, vec, layout, rec, _, _, _, objects, cam = build_multiobj_rgb_env(cfg, folder, stack, device=device)
        if hasattr(args, 'shape_offset'):
            # Grouped resets take active_t[local_world]. Shift that lookup within the same
            # verified fixed24 asset bank and perform a full physics reset before sampling.
            objects.active_t = torch.roll(objects.active_t, shifts=-args.shape_offset)
            vec.reset()
            actual = objects.obj_idx.tolist()
            expected = [(args.shape_offset + i) % 24 for i in range(args.worlds)]
            if actual != expected:
                raise RuntimeError(f'Expected shard objects {expected}, got {actual}')
        env.episode_length_buf.zero_()
        if controller.dt != float(env.step_dt):
            raise RuntimeError('Control rate differs from the source S9 actor')
        term_ids = list(layout.term.target_ids)
        model_joint_order = tuple(env.scene['robot'].joint_names[j] for j in term_ids)
        if model_joint_order != controller.joint_names:
            raise RuntimeError('Commanded joint order differs from the source S9 actor')
        target = OpenPalmGoalEnv(cfg, folder, stack, batch_worlds=min(64, args.worlds), device=device, split='train')
        sim_state = record.read_state(env, layout)
        quat = slice(3 * layout.nj + 3, 3 * layout.nj + 7)
        starting = sim_state[:, quat]
        rng = torch.Generator(device=device).manual_seed(seed + 937)
        axes = torch.nn.functional.normalize(torch.randn(args.worlds, 3, device=device, generator=rng), dim=1)
        lo, hi = args.min_goal_deg, args.max_goal_deg
        quantiles = torch.rand(args.worlds, device=device, generator=rng)
        if getattr(args, 'stratify_training_goals', False):
            quantiles = shape_balanced_quantiles(objects.obj_idx, quantiles, rng)
        angle = (lo + quantiles * (hi - lo)).deg2rad()
        goals = [quat_mul(axis_angle_quat(axes, sign * angle), starting) for sign in (1, -1)]
        goal_images = [target.render_goal_rgbd(objects.obj_idx, objects.mat_idx, goal, env.sim.model.cam_pos[:, cam],
                                               env.sim.model.cam_quat[:, cam], training=False, out_hw=(96, 128)).clone()
                       for goal in goals]
        shown = int(mode == 'opposite')
        target_code = controller.encode_goal(goal_images[shown])
        if on_finish is not None:
            target_inputs = (objects.obj_idx.clone(), objects.mat_idx.clone(), env.sim.model.cam_pos[:, cam].clone(),
                             env.sim.model.cam_quat[:, cam].clone())
        visual_goal_rotation = quat_to_matrix(target_code)
        physical_goal_rotation = quat_to_matrix(goals[shown])
        target_readout_degrees = _matrix_error_deg(visual_goal_rotation, physical_goal_rotation)
        optical_samples = []
        wrist = read_d405_rgbd_4ch(env, layout, cam, out_hw=(96, 128))
        obs = vec.get_observations()['actor']
        initial = sim_state.clone()
        if replay is not None:
            replay.begin(controller, env, layout, objects, initial, obs, goals[0], target_code)
        setups = {}
        if on_start is None and replay is None:
            model = env.sim.model
            captures = dict(state=initial, wrist=wrist, proprio=obs, physical_goal=goals[0],
                            opposite_goal=goals[1], correct_goal_image=goal_images[0], opposite_goal_image=goal_images[1],
                            material=objects.mat_idx, mesh=objects.obj_idx, object_context=objects.obj_xi,
                            mass=model.body_mass[:, objects.body_id], inertia=model.body_inertia[:, objects.body_id],
                            friction=model.geom_friction[:, objects.coll_gid], camera_pos=model.cam_pos[:, cam],
                            camera_quat=model.cam_quat[:, cam], plant=read_plant(env), context=context_full(env)[0],
                            hand_base_pos=layout.base_p, hand_base_quat=layout.base_q, episode_age=env.episode_length_buf)
            arrays = {name: tensor.cpu().contiguous().numpy() for name, tensor in captures.items()}
            if any(values.shape[0] != args.worlds for values in arrays.values()):
                raise ValueError('Each physical and optical capture must contain one entry per world')
            setups['per_world'] = [{name: hashlib.sha256(values[i].tobytes()).hexdigest()
                                    for name, values in arrays.items()} for i in range(args.worlds)]
            setups['world_state_sha256'] = [row['state'] for row in setups['per_world']]
            setups['world_physical_goal_sha256'] = [row['physical_goal'] for row in setups['per_world']]
            interim = folder / 'initial_inputs.partial'
            with interim.open('wb') as handle:
                np.savez_compressed(handle, **arrays)
            interim.replace(folder / 'initial_inputs.npz')
        mesh_ids = objects.obj_idx.tolist()
        init_error = geodesic_error(starting, goals[0])
        error = init_error.clone()
        best_error = init_error.clone()
        n = args.worlds
        active = torch.ones(n, device=device, dtype=torch.bool)
        memory_actor = getattr(controller.actor, 'episode_memory', None) is not None
        grip = None
        if memory_actor or getattr(args, 'measure_grasp_acquisition', False):
            from s9_grasp_acquisition import GraspAcquisition
            grip = GraspAcquisition(env, objects.coll_gid, dt=controller.dt)
            first_thumb_support = torch.full((n,), -1, dtype=torch.long, device=device)
        route = getattr(controller, 'axis_route', None)
        route_tried = torch.zeros_like(active)
        route_handoff = torch.zeros_like(active)
        hit = torch.zeros_like(active)
        drop = torch.zeros_like(active)
        hold = torch.zeros(n, device=device, dtype=torch.long)
        steps = torch.zeros_like(hold)
        reset = active.clone()
        phys_drop = torch.zeros_like(active)
        first_action = None
        previous_action = obs.new_zeros((n, 21))
        state = sim_state
        motion = [starting.clone()] if on_start is None and replay is None else None
        episode_ticks = round(args.seconds / controller.dt)
        for t in range(episode_ticks):
            rec.clear()
            if t > 0 and t % 20 == 0:
                print(f'{seed} {mode} step={t}/{round(args.seconds / controller.dt)} active={int(active.sum())}', flush=True)
            if t:
                wrist = read_d405_rgbd_4ch(env, layout, cam, out_hw=(96, 128))
            if mode == 'zero':
                action = obs.new_zeros((n, 21))
            else:
                if exact_wrist:
                    position, measured_rotation, detected_now = controller.optics(wrist)
                    actual_rotation = quat_to_matrix(state[:, quat])
                    capture = torch.cat((position / .05, matrix_to_rot6d(actual_rotation)), dim=1)
                    optical_obs = controller.observe_capture(capture, detected_now, obs, target_code, reset)
                    action = (controller.action_from_observation(optical_obs, reset) if memory_actor
                              else controller.actor(optical_obs))
                else:
                    action = controller.step(wrist, obs, target_code, reset)
                if replay is not None:
                    action = replay.explore(t, action)
                if route is not None:
                    route_tried |= active & route.enabled
                    route_handoff |= active & route.handed_off
                if on_frame is not None:
                    on_frame(t, wrist, state, controller.queue[:, -1], controller.available[:, -1], active, action)
                if on_start is None and replay is None:
                    # Score the current capture before camera lag and before stepping physics.
                    packet = controller.queue[:, -1]
                    camera_rotation = measured_rotation if exact_wrist else rot6d_to_matrix(packet[:, 3:9])
                    current_rotation = quat_to_matrix(state[:, quat])
                    orientation_error = _matrix_error_deg(camera_rotation, current_rotation)
                    relative_error = _matrix_error_deg(visual_goal_rotation @ camera_rotation.mT,
                                                       physical_goal_rotation @ current_rotation.mT)
                    pos_error = 1000. * (.05 * packet[:, :3] - state[:, quat.start-3:quat.start]).norm(dim=-1)
                    detected = active & controller.available[:, -1]
                    optical_samples.append(torch.stack((active, detected, orientation_error,
                                                        relative_error, pos_error), dim=-1))
            if on_start is not None:
                on_start(controller, env, layout, objects, initial, state, target_code, obs,
                         previous_action, hold, active, physical_goal=goals[0], tick=t)
            if t == 0:
                first_action = action.clone()
            next_obs, _, done, _ = vec.step(torch.where(active[:, None], action, 0.))
            done = done.reshape(-1).bool()
            if grip is not None and t < grip.window:
                grip.step(t, active & ~done)
                first_thumb_support.masked_fill_(grip.thumb_pair & (first_thumb_support < 0), t + 1)
            reset = done
            previous_action = action
            previous_obs = obs
            obs = next_obs['actor']
            state = record.read_state(env, layout)
            post = state
            if done.any():
                if rec.ids is None or not torch.isin(done.nonzero().flatten(), rec.ids).all():
                    raise RuntimeError('Missing pre-reset terminal state')
                terminal_quat = state[:, quat].clone()
                terminal_quat[rec.ids] = rec.rows[:, quat]
                if replay is not None:
                    post = state.clone()
                    post[rec.ids] = rec.rows
            else:
                terminal_quat = state[:, quat]
            if motion is not None:
                motion.append(torch.where(active[:, None], terminal_quat, motion[-1]))
            new_error = geodesic_error(terminal_quat, goals[0])
            error = torch.where(active, new_error, error)
            terminated = done & ~env.reset_time_outs.reshape(-1).bool()
            phys_drop |= active & env.termination_manager.get_term('cube_fell').reshape(-1).bool()
            drop |= active & terminated
            best_error = torch.where(active & ~terminated, torch.minimum(best_error, new_error), best_error)
            hold = torch.where(active & ~done & (new_error <= .25), hold + 1, 0)
            reached = active & (hold >= 2)
            hit |= reached
            if replay is not None:
                replay.transition(controller, previous_obs, action, post, active, done, reached,
                                  env.reset_time_outs.reshape(-1).bool())
            steps += active.long()
            active = active & ~done & ~hit
            if not active.any():
                break
        if on_finish is not None:
            on_finish(target, controller, target_inputs)
        rows = [dict(seed=seed, world=getattr(args, 'shape_offset', 0) + i, object=mesh_ids[i], hit=bool(hit[i]), ended_early=bool(drop[i]),
                     cube_fell=bool(phys_drop[i]), steps=int(steps[i]), initial_deg=float(init_error[i].rad2deg()),
                     min_deg=float(best_error[i].rad2deg()), final_deg=float(error[i].rad2deg())) for i in range(n)]
        if motion is not None:
            measured = summarize_rotation_motion(motion, goals[0], controller.dt, episode_ticks)
            for row, summary in zip(rows, measured, strict=True):
                row['rotation_motion'] = summary
        if grip is not None:
            for row, tick in zip(rows, first_thumb_support.tolist(), strict=True):
                row['first_stable_thumb_support_tick'] = tick if tick >= 0 else None
        if optical_samples:
            samples = torch.stack(optical_samples, dim=1).float().cpu().numpy()
            goal_degrees = target_readout_degrees.cpu().tolist()
            for i, row in enumerate(rows):
                frame = samples[i]
                active_frames = frame[frame[:, 0] > 0.5]
                valid = active_frames[active_frames[:, 1] > 0.5, 2:]
                row['optical'] = dict(active_frames=len(active_frames), goal_deg=goal_degrees[i],
                                      wrist_deg=valid[:, 0].tolist(), relative_deg=valid[:, 1].tolist(),
                                      position_mm=valid[:, 2].tolist())
        if route is not None:
            for row, tried, handoff in zip(rows, route_tried.tolist(), route_handoff.tolist(), strict=True):
                row.update(route_used=tried, route_handed_off=handoff)
        if mode == 'routed':
            selected = controller.actor.selects_specialist(controller._target_image_shape.expand(n, -1))
            for row, used in zip(rows, selected.tolist(), strict=True):
                row['routed_from_specialist'] = used
        if replay is not None:
            replay.write()
        return initial.cpu(), setups, first_action.cpu(), rows


def use_specialist(args, controller):
    from s9_class_route import ClassRoutedActor

    primary, alternate = [torch.load(path, map_location='cpu', weights_only=True)
                          for path in (args.actor, args.specialist_actor)]
    compatible = ('fixed24_readout_sha256', 'joint_names', 'cube_pose_camera', 'optical_delay_steps',
                  'cube_pose_history_frames', 'delta_max_rad', 'physics_dt_s', 'physics_substeps', 'action')
    if not primary.get('fixed24_readout_sha256') or any(primary.get(k) != alternate.get(k) for k in compatible):
        raise ValueError('The specialist must share the optical calibration, command and control interval')
    specialized = S9RGBDActor(args.specialist_actor, device=args.device, workers=1,
                               delay_steps=args.optical_delay_steps)
    try:
        heads = ('camera_anchor', 'position_calibration', 'reset_encoder_bias', 'feedback_head', 'synergy_head',
                 'goal_motion_history', 'contact_geometry', 'template_refit', 'axis_route')
        if (not all(p.shape_residual for p in (controller, specialized))
                or any(getattr(p, head, None) is not None for p in (controller, specialized) for head in heads)
                or not torch.equal(controller.q_default, specialized.q_default)):
            raise ValueError('Class routing requires the two standard optical policies and the same neutral angles')
        controller.actor = ClassRoutedActor(controller.actor, specialized.actor).eval().to(args.device)
    finally:
        specialized.close()


def build_controller(args, mode='correct'):
    controller = S9RGBDActor(args.actor, device=args.device, workers=args.workers, delay_steps=args.optical_delay_steps)
    if getattr(args, 'reset_encoder_bias', False):
        from multiobj.s9_reset_encoder_bias import ResetEncoderBias
        controller.reset_encoder_bias = ResetEncoderBias(controller.q_default)
    if getattr(args, 'template_refit', None) is not None:
        if not controller.shape_residual:
            controller.close()
            raise ValueError('Template refitting requires a shape-aware fixed24 checkpoint')
        controller.template_refit = args.template_refit
    if getattr(args, 'axis_route', None) is not None:
        from multiobj.s9_axis_route import AxisRoute
        controller.axis_route = AxisRoute(args.axis_route)
    if mode == 'routed':
        try:
            use_specialist(args, controller)
        except (ValueError, RuntimeError, OSError):
            controller.close()
            raise
    return controller


def arm_worker(job):
    args, seed, mode, output_dir = job
    wp.set_device(args.device)
    controller = build_controller(args, mode)
    try:
        start, hashes, action, rows = evaluate(args, controller, seed, mode, output_dir)
        return start.numpy(), hashes, action.numpy(), rows
    finally:
        controller.close()


def score_rows(rows):
    if not rows:
        return dict(trials=0, hits=0, cube_fell=0, ended_early=0, mean_final_deg=None,
                    mean_min_deg=None, mean_progress_deg=None)
    scores = dict(trials=len(rows), hits=sum(r['hit'] for r in rows), cube_fell=sum(r['cube_fell'] for r in rows),
                  ended_early=sum(r['ended_early'] for r in rows), mean_final_deg=float(np.mean([r['final_deg'] for r in rows])),
                  mean_min_deg=float(np.mean([r['min_deg'] for r in rows])),
                  mean_progress_deg=float(np.mean([r['initial_deg'] - r['final_deg'] for r in rows])))
    optical = [r['optical'] for r in rows if 'optical' in r]
    if optical:
        frames = sum(view['active_frames'] for view in optical)
        valid = sum(len(view['wrist_deg']) for view in optical)
        report = dict(worlds=len(optical), active_frames=frames, valid_frames=valid,
                      detection_fraction=valid / frames)
        measurements = dict(goal_deg=[view['goal_deg'] for view in optical])
        for key in ('wrist_deg', 'relative_deg', 'position_mm'):
            measurements[key] = [value for view in optical for value in view[key]]
        for key, values in measurements.items():
            if not values:
                continue
            array = np.asarray(values)
            stats = dict(n=len(values), mean=float(array.mean()), p90=float(np.quantile(array, .90)),
                         p99=float(np.quantile(array, .99)), maximum=float(array.max()))
            if key.endswith('_deg'):
                denominator = len(optical) if key == 'goal_deg' else frames
                stats['within_2_of_available'] = float(np.mean(array <= 2.))
                stats['detected_and_within_2_fraction'] = float((array <= 2.).sum() / denominator)
            report[key] = stats
        scores['optical'] = report
    return scores


def strict_pairs(result):
    """Use exact per-field digests. Keep every raw arm and every mismatch for later inspection."""
    accepted = set()
    differences = []
    requested = result['requested_modes']
    matches = {}
    for key, arms in result['arm_fingerprints'].items():
        modes = [m for m in ARM_ORDER if m in arms]
        world_ids = result['world_ids'][key]
        ref = arms[modes[0]]['per_world']
        if len(ref) != len(world_ids) or any(len(arms[m]['per_world']) != len(ref) for m in modes):
            raise ValueError(f'Fingerprint count differs between physical arms for draw {key}')
        included = []
        excluded = {}
        for i, world in enumerate(world_ids):
            reasons = {}
            for m in modes[1:]:
                actual = arms[m]['per_world'][i]
                changed = sorted(k for k in ref[i].keys() | actual.keys() if ref[i].get(k) != actual.get(k))
                if changed:
                    reasons[m] = changed
            if reasons:
                excluded[str(world)] = reasons
            else:
                included.append(world)
                if len(modes) == len(requested):
                    accepted.add((int(key), world))
                    actions = result['first_actions'][key]
                    if 'correct' in actions and 'opposite' in actions:
                        differences.append(np.abs(np.asarray(actions['correct'][i]) - np.asarray(actions['opposite'][i])).mean())
        matches[key] = dict(reference_mode=modes[0], observed_modes=modes, complete=len(modes) == len(requested),
                            matched_worlds=included, excluded_worlds=excluded)
    result['matching'] = matches
    result['raw_summary'] = {m: score_rows(rows) for m, rows in result['trials'].items()}
    result['summary'] = {m: score_rows([r for r in rows if (r['seed'], r['world']) in accepted])
                         for m, rows in result['trials'].items()}
    result['matched_trial_starts'] = len(accepted)
    result['first_action_mean_abs_correct_opposite'] = float(np.mean(differences)) if differences else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--actor', type=Path, default=DEFAULT_ACTOR)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--keep-unmatched-controls', action='store_true',
                    help='Return complete raw arms and their exact intersection even if no worlds match.')
    ap.add_argument('--measure-grasp-acquisition', action='store_true',
                    help='Record the first stable thumb support in the first 1.5 seconds.')
    ap.add_argument('--modes', nargs='+', choices=ARM_ORDER,
                    default=('correct', 'opposite', 'zero'), help='Arms to run, extending a matching report in place.')
    ap.add_argument('--specialist-actor', type=Path,
                    help='Checkpoint used for the five difficult optical classes in the routed arm.')
    ap.add_argument('--device', choices=['cpu', 'cuda:0'], default='cpu')
    ap.add_argument('--worlds', type=int, default=24)
    ap.add_argument('--cpu-shards', type=int, default=1,
                    help='Split 24 fixed objects into independent camera/physics environments, with paired seeds.')
    ap.add_argument('--cpu-jobs', type=int, default=6, help='Maximum simultaneous CPU simulation processes.')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--optical-delay-steps', type=int, choices=(0, 1, 2),
                    help='Control ticks from capture to the actor. Defaults to the checkpoint profile.')
    ap.add_argument('--axis-route', choices=('short', 'long', 'long_prefix'),
                    help='Use optical waypoints for wide goals along the short or complementary SO(3) arc.')
    ap.add_argument('--template-refit', choices=('strict', 'constrained'),
                    help='Use the target image class to resolve the cube/prism wrist-template conflict.')
    ap.add_argument('--diagnostic-exact-wrist', action='store_true',
                    help='Use same-capture simulated wrist orientation for a readout-only ablation.')
    ap.add_argument('--reset-encoder-bias', action='store_true',
                    help='Calibrate the joint histories from the known neutral reset command.')
    ap.add_argument('--seconds', type=float, default=6.)
    ap.add_argument('--seeds', nargs='+', type=int, default=[62873])
    ap.add_argument('--min-goal-deg', type=float, default=25.)
    ap.add_argument('--max-goal-deg', type=float, default=55.)
    args = ap.parse_args()
    if args.cpu_shards < 1 or args.cpu_jobs < 1 or (args.cpu_shards > 1 and (
            args.device != 'cpu' or args.worlds != 24 or args.worlds % args.cpu_shards)):
        ap.error('CPU shards must evenly divide a 24-world CPU evaluation')
    if ('routed' in args.modes) != (args.specialist_actor is not None):
        ap.error('The routed arm requires --specialist-actor')
    if args.axis_route and args.modes != ['correct']:
        ap.error('The axis route diagnostic uses the correct original goal only')
    if args.diagnostic_exact_wrist and (args.template_refit or args.axis_route or args.reset_encoder_bias
                                        or args.modes != ['correct']):
        ap.error('Use the exact-orientation diagnostic alone with the original correct goal')
    if args.device.startswith('cuda') and torch.cuda.device_count() != 1:
        ap.error('Expose one physical GPU')
    if min(args.worlds, args.workers) < 1 or args.seconds < .10 or not (.25 * 180 / np.pi < args.min_goal_deg < args.max_goal_deg <= 180):
        ap.error('Check world count, camera workers, time horizon and goal-angle bounds')
    wp.set_device(args.device)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    name = args.report.stem + '_env'
    modes = tuple(dict.fromkeys(args.modes))
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing

    protocol = dict(device=args.device, worlds=args.worlds, seeds=args.seeds, duration_s=args.seconds,
                    min_goal_deg=args.min_goal_deg, max_goal_deg=args.max_goal_deg, hold_steps=2,
                    cpu_shards=args.cpu_shards, shard_seed_stride=1009 if args.cpu_shards > 1 else 0,
                    tol_rad=.25, goal='same positive physical goal scored for all arms',
                    paired='initial pose, physical setup, live & goal images, and joint history checked')
    actor_digest = hashlib.sha256(args.actor.read_bytes()).hexdigest()
    if len(set(args.seeds)) != len(args.seeds):
        ap.error('Seed list contains duplicates')
    stored_delay = torch.load(args.actor, map_location='cpu', weights_only=True).get('optical_delay_steps', 1)
    if args.optical_delay_steps is not None or stored_delay != 1:
        protocol['optical_delay_steps'] = stored_delay if args.optical_delay_steps is None else args.optical_delay_steps
    if args.axis_route:
        protocol['axis_route'] = args.axis_route
    if args.template_refit:
        protocol['template_refit'] = args.template_refit
    if args.measure_grasp_acquisition:
        protocol['measure_grasp_acquisition'] = True
    if args.diagnostic_exact_wrist:
        protocol['diagnostic_exact_wrist'] = True
    if args.reset_encoder_bias:
        protocol['reset_encoder_bias'] = True
    if args.specialist_actor is not None:
        protocol['specialist_actor_sha256'] = hashlib.sha256(args.specialist_actor.read_bytes()).hexdigest()
    with ExitStack() as stack:
        lock = stack.enter_context(args.report.with_suffix(args.report.suffix + '.lock').open('a'))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error(f'Another evaluation is writing {args.report}')
        if args.report.exists():
            result = json.loads(args.report.read_text())
            if (result.get('schema_version') != 3 or result.get('protocol') != protocol
                    or result.get('actor_sha256') != actor_digest):
                ap.error('Existing report belongs to a different protocol, actor, or schema. Choose a new report path.')
        else:
            result = dict(schema_version=3, protocol=protocol, actor_sha256=actor_digest, requested_modes=[],
                          completed_arms={}, initial_fingerprints={}, arm_fingerprints={}, world_ids={}, initial_inputs={},
                          first_actions={}, matching={}, raw_summary={}, matched_trial_starts=0,
                          trials={}, summary={}, first_action_mean_abs_correct_opposite=None)
        result['requested_modes'] = list(dict.fromkeys([*result['requested_modes'], *modes]))
        jobs = []
        draw_seeds = []
        for seed in args.seeds:
            for shard in range(args.cpu_shards):
                cfg = argparse.Namespace(**vars(args))
                draw_seed = seed
                if args.cpu_shards > 1:
                    cfg.worlds = args.worlds // args.cpu_shards
                    cfg.shape_offset = shard * cfg.worlds
                    draw_seed = seed + 1009 * shard
                if draw_seed in draw_seeds:
                    ap.error('Seed/shard combinations collide')
                draw_seeds.append(draw_seed)
                for mode in modes:
                    if mode not in result['completed_arms'].get(str(draw_seed), []):
                        jobs.append((cfg, draw_seed, mode, args.report.parent/name/f'{draw_seed}_{mode}'))

        def save():
            result['complete'] = all(set(result['requested_modes']).issubset(result['completed_arms'].get(str(seed), ()))
                                     for seed in draw_seeds)
            strict_pairs(result)
            temporary = args.report.with_suffix(args.report.suffix+'.partial')
            temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            temporary.replace(args.report)

        if not jobs:
            if result['complete'] and len(modes) > 1 and not result['matched_trial_starts'] and not args.keep_unmatched_controls:
                raise RuntimeError('No strictly matched worlds across the requested arms; raw outcomes are saved')
            print(f'All requested arms already present in {args.report}')
            return
        save()
        if args.device == 'cpu' and len(jobs) > 1 and args.cpu_jobs > 1:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=args.cpu_jobs,
                                                           mp_context=multiprocessing.get_context('spawn')))
            futures = {pool.submit(arm_worker, job): job for job in jobs}
            outcomes = ((futures[f], f.result()) for f in as_completed(futures))
        elif args.specialist_actor is not None:
            outcomes = ((job, arm_worker(job)) for job in jobs)
        else:
            controller = build_controller(args)
            stack.callback(controller.close)
            outcomes = ((job, evaluate(job[0], controller, *job[1:])) for job in jobs)
        for (_, seed, mode, folder), (start, hashes, action, rows) in outcomes:
            action = torch.as_tensor(action)
            key = str(seed)
            if key not in result['world_ids']:
                result['world_ids'][key] = [r['world'] for r in rows]
            elif result['world_ids'][key] != [r['world'] for r in rows]:
                raise ValueError('Evaluation arm changed physical world numbering')
            result['arm_fingerprints'].setdefault(key, {})[mode] = hashes
            fingerprints = result['arm_fingerprints'][key]
            first_mode = next(m for m in ARM_ORDER if m in fingerprints)
            result['initial_fingerprints'][key] = fingerprints[first_mode]
            result['initial_inputs'].setdefault(key, {})[mode] = str((folder / 'initial_inputs.npz').relative_to(args.report.parent))
            result['completed_arms'].setdefault(key, []).append(mode)
            result['first_actions'].setdefault(key, {})[mode] = action.tolist()
            trials = result['trials'].setdefault(mode, [])
            trials.extend(rows)
            trials.sort(key=lambda row: (row['seed'], row['world']))
            save()
            print(f'{seed} {mode} hits={sum(r["hit"] for r in rows)}/{len(rows)}, saved {args.report}', flush=True)
        if len(modes) > 1 and not result['matched_trial_starts'] and not args.keep_unmatched_controls:
            raise RuntimeError('No strictly matched worlds across the requested arms; raw outcomes are saved')
        print(json.dumps(result['summary']))


if __name__ == '__main__':
    main()
