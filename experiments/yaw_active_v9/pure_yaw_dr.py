"""Optional deployment-oriented randomization shared by training and evaluation."""

import math


PURE_YAW_DR_DEFAULTS = {
    "dr_pad_friction": (.4, 1.2),
    "dr_cube_friction": (.15, .8),
    "dr_cube_mass_fraction": .10,
    "dr_cube_size_mm": 1.,
    "dr_delay_steps": (0, 10),
    "dr_kp_scale": (.55, 1.30),
    "dr_kd_scale": (.40, 1.65),
    "dr_joint_friction_scale": (.35, 2.30),
    "dr_joint_damping_scale": (.50, 1.65),
    "dr_torque_scale": (.70, 1.0),
    "dr_reset_xy_mm": 4.,
    "dr_reset_z_mm": 3.,
    "dr_reset_yaw_deg": 180.,
}


_DESCRIPTIONS = {
    "dr_pad_friction": "absolute sliding friction on fingertip pads",
    "dr_cube_friction": "absolute sliding friction shared by the cube, palm and non-pad links",
    "dr_cube_mass_fraction": "uniform relative mass variation around --cube-mass-g",
    "dr_cube_size_mm": "uniform cube edge variation in mm around --cube-side-mm",
    "dr_delay_steps": "inclusive command delay range in 5 ms physics steps",
    "dr_kp_scale": "multipliers on the nominal motor position gain",
    "dr_kd_scale": "multipliers on the nominal motor velocity gain",
    "dr_joint_friction_scale": "per-joint multipliers on dry joint friction",
    "dr_joint_damping_scale": "per-joint multipliers on passive joint damping",
    "dr_torque_scale": "per-episode multipliers on all nominal actuator force caps",
    "dr_reset_xy_mm": "symmetric initial cube x and y perturbation in mm",
    "dr_reset_z_mm": "symmetric initial cube height perturbation in mm",
    "dr_reset_yaw_deg": "symmetric initial cube yaw perturbation in degrees",
}


def add_pure_yaw_dr_args(parser):
    for name, value in PURE_YAW_DR_DEFAULTS.items():
        options = {"help": _DESCRIPTIONS[name]}
        if isinstance(value, tuple):
            options.update(nargs=2, metavar=("MIN", "MAX"))
        parser.add_argument("--" + name.replace("_", "-"),
                            type=int if name == "dr_delay_steps" else float, **options)


def pure_yaw_dr_options(args):
    """Collect explicitly selected overrides, leaving legacy defaults untouched."""
    options = {}
    for name, default in PURE_YAW_DR_DEFAULTS.items():
        value = getattr(args, name, None)
        if value is None:
            continue
        label = "--" + name.replace("_", "-")
        if isinstance(default, tuple):
            low, high = value
            if not (math.isfinite(low) and math.isfinite(high) and 0 <= low <= high):
                raise ValueError(f"{label} requires a nonnegative, ordered range")
            if name == "dr_torque_scale" and not (0 < low <= high <= 1):
                raise ValueError(f"{label} must stay in (0, 1]")
            options[name] = (low, high)
        else:
            if not (0 <= value < math.inf):
                raise ValueError(f"{label} requires a nonnegative, finite bound")
            if name == "dr_cube_mass_fraction" and value >= 1:
                raise ValueError(f"{label} must be less than 1")
            options[name] = value
    return options
