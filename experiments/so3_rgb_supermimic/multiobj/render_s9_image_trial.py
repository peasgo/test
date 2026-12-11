"""Replay one measured CPU evaluation trial and render its wrist and target images."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from eval_s9_rgbd_actor import evaluate
from s9_rgbd_actor import S9RGBDActor
from so3_task import geodesic_error


class CameraRecorder(S9RGBDActor):
    def encode_goal(self, goal_image):
        self.goal_pixels = goal_image
        return super().encode_goal(goal_image)

    def step(self, image, base_proprio, encoded_goal, reset):
        self.wrist_pixels = image
        return super().step(image, base_proprio, encoded_goal, reset)


def rgb(pixels):
    array = pixels[:3].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy()
    return Image.fromarray(array).resize((384, 288), Image.Resampling.NEAREST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--world', type=int, required=True)
    parser.add_argument('--draw-seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    cli = parser.parse_args()
    report = json.loads(cli.report.read_text())
    protocol = report['protocol']
    if protocol['device'] != 'cpu' or hashlib.sha256(cli.actor.read_bytes()).hexdigest() != report['actor_sha256']:
        raise ValueError('Replay the exact weights and CPU protocol in the evaluation report.')
    selected = next(r for r in report['trials']['correct'] if r['world'] == cli.world and r['seed'] == cli.draw_seed)
    worlds = protocol['worlds'] // protocol.get('cpu_shards', 1)
    offset = (cli.world // worlds) * worlds
    local = cli.world - offset
    args = argparse.Namespace(device='cpu', worlds=worlds, seconds=protocol['duration_s'],
                              min_goal_deg=protocol['min_goal_deg'], max_goal_deg=protocol['max_goal_deg'])
    if protocol.get('cpu_shards', 1) > 1:
        args.shape_offset = offset
    frames, errors = [], []
    controller = CameraRecorder(cli.actor, device='cpu', workers=1, delay_steps=protocol.get('optical_delay_steps'))
    try:
        def capture(controller, env, layout, objects, initial, state, target_code, base_obs,
                    last_action, hold, active, *, physical_goal, tick):
            if not bool(active[local]):
                return
            q = state[local:local+1, 3*layout.nj+3:3*layout.nj+7]
            errors.append(float(geodesic_error(q, physical_goal[local:local+1]).rad2deg().item()))
            frames.append(rgb(controller.wrist_pixels[local]))
        with TemporaryDirectory() as temp:
            _, _, _, result = evaluate(args, controller, cli.draw_seed, 'correct', Path(temp), on_start=capture)
        actual = result[local]
        for key in ('steps', 'hit', 'cube_fell', 'initial_deg', 'min_deg', 'final_deg'):
            if not np.isclose(actual[key], selected[key], rtol=0, atol=1.e-4):
                raise RuntimeError(f'Physical replay differs on {key}: {actual[key]} vs {selected[key]}')
        target = rgb(controller.goal_pixels[local])
    finally:
        controller.close()
    font = ImageFont.truetype('DejaVuSans.ttf', size=18)
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(cli.out, fps=20, macro_block_size=16, codec='libx264', quality=8) as video:
        for i, frame in enumerate(frames):
            canvas = Image.new('RGB', (768, 368), (22, 27, 35))
            canvas.paste(frame, (0, 34))
            canvas.paste(target, (384, 34))
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 6), 'Wrist image', font=font)
            draw.text((396, 6), 'Given target image', font=font)
            draw.text((12, 330), f'Simulation   {i / 20:.2f} s     SO(3) error {errors[i]:.1f} deg', font=font)
            video.append_data(np.asarray(canvas))
        draw.rectangle((0, 323, 768, 367), fill=(22, 27, 35))
        status = 'Goal reached' if actual['hit'] else 'Trial ended'
        draw.text((12, 330), f'{status} at {actual["steps"] / 20:.2f} s    final SO(3) error {actual["final_deg"]:.1f} deg', font=font)
        for _ in range(20):
            video.append_data(np.asarray(canvas))
    print(cli.out, actual, flush=True)


if __name__ == '__main__':
    main()
