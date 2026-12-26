# Contact physics

Skis touch the snow only through SkiLab's contact force; the robot has no ground collider. The force is computed by
a Warp kernel (`skilab/physics/kernels.py`) that Newton calls before every solver step through a state-force
callback (`skilab/sim/snow_force.py`). A readable PyTorch implementation (`skilab/physics/contact.py`) is the
reference the kernel is tested against.

The force must be evaluated on every physics step. Holding it constant across a control step (four 5 ms physics
steps at 50 Hz control) destabilises small robots, which is why it is not an Isaac Lab action term.

## Force model

Each ski is sampled at `stations` points along each of its two edges. At every point below the snow surface:

- **Support** is a spring-damper along the local snow normal, `k d - c v_n`, clamped so that it never pulls.
- **Glide** is Coulomb friction along the point's running direction, `-mu_glide F_n tanh(v_t / v_slip)`.
- **Grip** is Coulomb friction across it, `-mu_grip F_n tanh(v_l / v_slip)`. The coefficient rises smoothly from
  `grip_flat` to `grip_edge` as the edge angle goes from `edge_on` to `edge_full`.

The running direction of each point is turned by its position along the ski divided by the sidecut radius, scaled
by how far the ski is edged. An edged ski therefore carves an arc of radius `sidecut_radius * cos(edge)` from its
geometry alone. Both friction terms oppose the point's velocity, so friction can only remove energy.

The `tanh` smoothing makes friction fade below `slip_speed`: a ski standing on a slope creeps slowly rather than
sticking.

## Parameters

`SkiContactCfg` (`skilab/physics/contact.py`):

| Field | Default | Meaning |
|---|---|---|
| `length`, `width` | 0.20 m, 0.020 m | Running length and waist width. Scale these to the robot. |
| `sidecut_radius` | 1.8 m | Arc radius of a carved turn. |
| `glide_friction` | 0.04 | Friction along the ski. |
| `grip_flat`, `grip_edge` | 0.25, 1.2 | Friction across a flat and a fully edged ski. |
| `edge_on`, `edge_full` | 3°, 15° | Edge angles where grip starts rising and where it is full. |
| `stations` | 9 | Sample stations per edge. |
| `stiffness` | 4000 N/m | Snow stiffness per ski. |
| `damping` | 0.7 critical | Snow damping per ski, by default derived from `damping_mass`. |
| `slip_speed` | 0.05 m/s | Width of the friction smoothing. |

A robot module sets the geometry through its `ski` field. Friction and hardness are drawn per episode from a snow
surface preset.

## Snow surfaces

`skilab/physics/surface.py` defines per-episode ranges for glide friction, flat and edged grip, and a hardness factor
that scales the stiffness:

| Preset | Glide | Flat grip | Edged grip | Hardness |
|---|---|---|---|---|
| `groomed` | 0.02-0.07 | 0.20-0.32 | 0.9-1.4 | 0.5-2.0 |
| `ice` | 0.01-0.03 | 0.08-0.16 | 0.4-0.8 | 1.5-3.0 |
| `powder` | 0.06-0.12 | 0.30-0.45 | 1.0-1.5 | 0.3-0.8 |

These ranges are plausible starting points chosen by hand. They have not been fitted to measurements of real snow.
To model a different condition, define a new `SurfaceCfg` and add it to `SURFACES`.

## Terrain

Every environment has its own snow: a plane falling towards `+x`, three crossing sine waves of bumps
(`skilab/physics/terrain.py`), and an optional steepness profile that changes the slope twice along the run with a
smooth 2 m transition. Depth below the surface is exact to first order in the surface gradient, so keep the bump
steepness `2 pi height / wavelength` and the profile tangents below about 0.2.

## Verification

`tests/test_contact.py` checks the reference implementation against:

- an independent unbatched NumPy implementation;
- analytic glide speed on a slope, skid-stop time and carve radius;
- energy that never grows, with the snow spring included, in free, carving, skidding and bumpy motion;
- convergence as the time step shrinks;
- surface normals that equal the depth gradient.

`tests/test_kernels.py` checks that the Warp kernel matches the reference on slopes, bumps and steepness profiles.
These tests verify the code against its own equations. They say nothing about how closely the model matches real
snow.
