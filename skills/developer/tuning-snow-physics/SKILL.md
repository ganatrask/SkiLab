---
name: skilab-tuning-snow-physics
description: Changes SkiLab's ski-snow contact model, its parameters or the snow surface presets while keeping the Warp kernel, the PyTorch reference and the physical checks consistent. Use when adjusting friction, stiffness, carving or snow conditions, or adding a new surface.
audience: developer
status: experimental
---

# Tuning snow physics

## When To Use

Use this skill to change how skis interact with snow. Read `docs/physics.md` first. Task-level changes (slopes,
bumps, commands) belong in presets and overrides, not here.

## Workflow

1. Locate the change:
   - Per-ski parameters: `SkiContactCfg` in `skilab/physics/contact.py`; per-robot values in the robot module's `ski`.
   - Snow conditions: `SurfaceCfg` ranges in `skilab/physics/surface.py`, exposed as the `ice` and `powder` presets
     in `skilab/tasks/config.py`. A new surface needs a preset entry there.
   - The force law: both `skilab/physics/contact.py` (reference) and `skilab/physics/kernels.py` (Warp kernel).
     They must stay equivalent.
   - Terrain shape: `skilab/physics/terrain.py`, used by the reference, the kernel, the snow force and the camera.
2. Make the change in the reference first, then mirror it in the kernel.
3. Run the physics tests: `python -m pytest tests/test_contact.py tests/test_kernels.py`. They check the kernel
   against the reference, friction never adding energy, glide speed, skid stops, carve radius
   `sidecut_radius * cos(edge)`, timestep convergence and surface ordering.
4. Add a test for any new behaviour with a known answer (an analytic speed, distance or radius) in
   `tests/test_contact.py`.
5. Run `scripts/check_robot.py --robot microduck` and a short training run to confirm the robot still stands on its
   skis and learns.

## Validation

1. All physics tests pass, including the kernel-versus-reference test.
2. `check_robot.py` passes.
3. Policies trained before the change are re-evaluated with `skilab-evaluating-policies` before claiming the change
   keeps or improves performance; they are not assumed to transfer.

The snow force is applied on every 5 ms physics step through Newton's state-force callback. Do not move it into an
action term or hold it across a control step.
