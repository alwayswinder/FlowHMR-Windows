# Keyframe reduction

FlowHMR can reduce the dense 30 FPS motion to per-bone keyframes after the
generation/post-processing pipeline has finished. The reduced result is read-only:
the original `motion.npz` is never modified.

## Algorithm

The reducer in `flowhmr/utils/keyframe_reducer.py` works per joint on SMPL-H
local rotations (quaternion geodesic error) and synchronises the lower-body/root
chain so contact locking does not reintroduce foot jitter. Contact starts/ends,
seams, snap/hold frames and the first/last frame are hard anchors.

The preview reconstruction and the frame-selection error model use the same
interpolation as the sparse FBX export: static `sxyz` XYZ Euler curves with
linear interpolation, plus linear root translation. `interpolation="hermite"`
keeps the old S^3 Bessel/Catmull-Rom preview for A/B comparison. Selecting
keyframes with Hermite and then previewing with FBX-linear is not equivalent;
on the 5773-frame test clip that preview-only switch raised the hand max error
from 3.07° to 9.91° and the body max from 6.26° to 16.87°. The default therefore
uses FBX-linear for both selection and preview.

Compression is reported per bone, not by the union of all bones:

- `body_key_ratio`: mean kept fraction over the 22 body bones;
- `hand_key_ratio`: mean kept fraction over the 30 hand bones;
- `overall_key_ratio`: mean kept fraction over all 52 bones.

The union frame count (`all_keyframes`) is only a timeline reference; it is close
to 100% and is not a compression ratio.

## Parameters

The Web dialog (click **精简关键帧**) exposes four body-level tolerances and two
global controls:

| Level | Default | Field |
|---|---:|---|
| Torso | 1.2° | `torso_tol_deg` |
| Arms | 2.0° | `arm_tol_deg` |
| Wrists + fingers | 4.0° | `hand_tol_deg` |
| Lower body | 1.2° | `lower_body_tol_deg` |
| Lower-body contact | 0.9° | `contact_lower_tol_deg` |
| Snap/contact anchors | on | `preserve_snap` |
| Max iterations | 64 | `max_iters` |

Smaller tolerances keep more keyframes and reduce reconstruction error; larger
tolerances compress more. Levels not exposed in the dialog keep their previous
values.

## Server API

`GET /api/jobs/<id>/reduced-keyframes` returns the current summary and per-bone
frame lists.

`POST /api/jobs/<id>/reduced-keyframes` accepts the parameter object. If the
parameters match the saved keyframes the cached summary is returned; otherwise a
single background computation is started. Concurrent requests share one worker.

At task finalisation the pipeline also computes the default keyframes and writes
`keyframes.npz` / `keyframes.json` into the job directory.

## Data format

`schema_version=2`; arrays are `allow_pickle=False` friendly:

- `bone_keyframe_flat`, `bone_keyframe_offsets`, `bone_keyframe_values`;
- `root_keyframes`, `root_keyframe_values`;
- `all_keyframes` (union, reference);
- `reconstructed_poses`, `reconstructed_trans`;
- `keyframe_poses`, `keyframe_trans`, `keyframe_foot_contacts`;
- `fps`.

## UI

The timeline has a per-bone channel inspector. The blue strip expands into a
canvas with one lane per bone; keyframes are drawn as diamonds. X/Y viewport bars
zoom/pan the time window and visible bone rows, and the playhead stays synced with
the local window. Timeline shortcuts: Space plays, wheel zooms time, Shift+wheel
zooms channels, middle-drag pans the channel viewport.

The motion export dialog uses reduced data whenever it is available; there is no
separate export checkbox:

- Source `keyframes.npz` drives FlowHMR, generic Mixamo/Maya/MetaHuman template,
  generic VMD and VRMA exports. Scene exports read the corresponding person's
  source keyframes and remap held/invalid frames.
- A retargeted character can be reduced again from the same dialog. Its sampled
  final pose, including root TRS, drives current-character FBX, Mixamo/MetaHuman,
  PMX VMD and VRM GLB exports. The target cache is session-local and is cleared
  when the character or retarget parameters change.
- If the relevant source/target reduction has not been run, that export keeps
  the complete dense animation. The raw NPZ remains dense for later retargeting
  and re-reduction.

The target reducer uses shared root/lower-body keys, contact and snap anchors,
and world-space foot-error validation. Static channels are omitted from the
channel inspector, and groups are ordered arms, fingers, torso, then legs.
