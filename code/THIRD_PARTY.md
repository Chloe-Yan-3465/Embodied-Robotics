# Third-party components

## MuJoCo Menagerie: Franka Emika Panda

- Source: https://github.com/google-deepmind/mujoco_menagerie
- Vendored commit: `8161bba264d7fa7c99ca301e91e7fb44737676ad`
- Directory: `third_party/mujoco_menagerie/franka_emika_panda`
- License: Apache-2.0; the upstream `LICENSE` file is retained.
- Local addition: `stack_scene.xml` adds the table, cameras, target and cubes;
  the upstream `panda.xml` and mesh assets are unmodified.

## Analytical IK reference by Yanhao He

- Source: https://github.com/ffall007/franka_analytical_ik
- Vendored commit: `ab45e21e02aef71a3055d96ade7f96f00f7ec2dc`
- Directory: `third_party/franka_analytical_ik`
- License: Apache-2.0; the upstream `LICENSE` file is retained.
- `franka_stack/kinematics.py` is a documented NumPy adaptation of the
  geometrical solver, extended with redundant-q7 sampling and branch scoring.
