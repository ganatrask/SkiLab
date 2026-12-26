# SkiLab agent skills

Instructions for coding agents working in this repository. Each skill says when to use it, the steps, and how to
validate the result. Canonical copies live here; `.agents/skills/` holds one alias per skill, and `.claude/skills`
points at it.

| Skill | Audience | Use when |
|---|---|---|
| [`skilab-setting-up`](user/setting-up/SKILL.md) | user | Installing SkiLab into an Isaac Lab environment and verifying the install. |
| [`skilab-adding-a-robot`](user/adding-a-robot/SKILL.md) | user | Putting a new robot on skis: robot module, checks, task registration. |
| [`skilab-training-skills`](user/training-skills/SKILL.md) | user | Training a skiing policy with `isaaclab train`, choosing tasks and presets, resuming. |
| [`skilab-evaluating-policies`](user/evaluating-policies/SKILL.md) | user | Scoring a checkpoint with the fixed tests, comparing policies, deciding whether training worked. |
| [`skilab-tuning-snow-physics`](developer/tuning-snow-physics/SKILL.md) | developer | Changing the contact model, its parameters or the snow surfaces without breaking it. |

Every command runs with Isaac Lab's environment: `<isaaclab>/.venv/bin/python` and `<isaaclab>/.venv/bin/isaaclab`.
