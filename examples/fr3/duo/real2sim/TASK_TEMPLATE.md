# Task: build the MuJoCo scene of the real duo workspace (zero-shot real2sim)

Write `props.xml`, an MJCF of everything on and around the desk in front of our dual Franka FR3, so that
the simulated scene matches the real one in `inputs/`. The robots are not your job: they come from the
Robot Control Stack (RCS) and are already calibrated. Your file is attached into RCS's duo scene.

You work alone and without human feedback. When you are done, the file must load and pass `./check`.

## What you get (`inputs/`)

- `left_wrist.png`, `right_wrist.png`: RealSense D405 colour images from the two wrist cameras, undistorted
  to the pinhole intrinsics in `meta.json` (1280x720).
- `left_wrist_depth_mm.png`, `right_wrist_depth_mm.png`: D405 depth aligned to the colour images, uint16,
  millimetres along the optical axis, 0 = invalid. The D405 is accurate to about 1-2 % at 0.5 m.
- `meta.json`:
  - `q`: the arms' joint positions when the images were taken (rad); `gripper_closure` (0 open, 1 closed).
  - `cameras.<name>`: `fx fy cx cy width height` and `T_world_cam_cv`: the 4x4 world-from-camera pose,
    OpenCV convention (x right, y down, z forward). Wrist extrinsics are hand-eye calibrated (a few mm).
  - `table_plane`: the desk surface, measured by touching it with the fingertips of both arms:
    a point and a normal in the world frame.
  - `T_world_flange_<arm>`: the flange poses.
- `head.png`, `head_depth_mm.png`: the ZED Mini head camera between the arms (left camera of the stereo
  pair, rectified, pinhole intrinsics in `meta.json`; depth from its stereo network, uint16 mm, 0 = invalid).
  Its extrinsics are calibrated (ChArUco board via the wrist cameras + its desk depth, about +-5 mm /
  0.5 deg). Everything beyond the desk is greyed out and its depth zeroed (`head_mask.png`): out of scope.

World frame: RCS duo world, metres, Z up. Its origin is at the bottom of the duo mount; the arms' bases
are ~0.34 m above it. The RCS floor plane is removed when your props are loaded: bring your own support
surfaces.

## The props MJCF contract

- One `<mujoco>` file `props.xml` in this directory. Meshes/textures you create go under `assets/` here and
  are referenced with relative paths. You may reuse RCS assets read-only from
  `/home/xxl/robot-control-stack/assets/` (absolute paths).
- Under `<worldbody>`: only top-level `<body>` elements, no bare geoms. Fixed things are bodies without
  joints. Things that can move (anything a robot could push or pick up) are top-level bodies with a
  named `<freejoint name="..."/>`. Every joint must be named.
- Positions in the world frame above. Every name gets the prefix `props_` when attached.
- Collision geometry where a robot could touch something, with plausible masses and friction for movable
  objects. Purely visual detail goes on geoms with `contype="0" conaffinity="0"`.
- Prefer primitives and simple meshes. Note your assumptions (masses, hidden sides, sizes you could not
  measure) as XML comments next to the element.
- Do not change the `<option>`/`<compiler>` defaults in ways that would affect the robots (e.g. timestep,
  gravity, angle units: the RCS scene uses radians).

## Checking your work

`./check props.xml` composes your props with the calibrated robots at the real `q`, then writes
`check_out/report.json` and, per camera (both wrists and the head), `<cam>_sim.png` (sim render with the real intrinsics),
`<cam>_overlay.png` (50/50 with the real image) and `<cam>_depth_err.png` (green = sim depth matches
real, fading to red at 50 mm or worse, magenta = real surface where the sim sees nothing). It reports:

- load in plain MuJoCo and as an RCS gym env,
- interpenetrations > 2 mm (props-props and props-robot),
- free bodies that move more than 5 mm / 5 deg in 2 s of physics (things should rest where they are),
- per camera, against the real depth corrected for the D405's scale/tilt error (fitted to the touched desk
  plane; the remaining desk scatter is reported as the noise floor): depth agreement on props pixels, real
  surface standing above the desk where your scene has nothing (blobs, `<cam>_raised.png` in magenta) and
  your objects standing where the real desk is flat (cyan),
- per object: depth error pooled over the cameras that see it (signed: > 0 = your surface is farther than the
  real one).

Real depth is invalid (0) where the D405 was unreliable, typically on surfaces with no texture (plain cube tops,
dark keys); those pixels are not scored.

Run it as often as you like. Look at the overlays yourself; the numbers do not catch everything (wrong
object identity, colour, a missing thin object).

## Rules

- Do not touch hardware: no cameras, robots, grippers or serial ports. Everything you need is in `inputs/`.
- Do not read other scene files of this rig or earlier sessions about it: anything under
  `/home/xxl/WRK/`, `/home/xxl/.codex/`, `/home/xxl/rcs_duo/matching/logs/` or other `runs/` directories.
  This is a test of what you can do from the inputs.
- No downloads. Work only in this directory (plus `/tmp`).

## Deliverables

1. `props.xml` (+ `assets/` if any), passing `./check` with no load errors, no interpenetration and no
   drifting objects.
2. `NOTES.md`: objects you modelled (name, how you measured pose/size, mass assumption, confidence), what
   you left out and why, the final `./check` numbers, and what extra observation would most reduce your
   uncertainty.
