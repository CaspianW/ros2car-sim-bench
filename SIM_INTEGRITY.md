# Simulator checks

## Native camera

Use the native 640 × 480 frame and its sequence number for projection checks. A hot change of pitch, yaw or roll updates both the primary camera and the wide camera used for distortion. Run `python -B tests/test_camera_hot_switch.py -v`. Set `CAMERA_AUDIT` to an output directory to save synthetic frames and projection errors.

## Scene configuration and ground truth

For scene updates and imports, use `car.nut_to_cup_mm` and `car.c55_reference_cup_visual`. The random-pick endpoint and its two replay presets take both fields at the top level. The C55 preset starts at 14 mm. First enabling the reference visual on an acrylic wrist selects 17 mm when the gap still comes from the preset. Full exports include `car.nut_to_cup_default_mm` only for an inherited value. To set a dimension explicitly, send a patch with just the dimension, or remove that metadata when editing an export. An unmarked dimension in an older file counts as explicit, even at 14 mm. Changing the visual can still rebuild the scene.

In pick truth, `spawn_meta.seed` identifies the original generator run. It survives an episode reset of the same random layout. Imports have no verified generator metadata. Use `episode_seed` for the current episode, also available as `seed` in state and export. A seeded reset of a loaded factory preset retains its existing seeded preset behavior. Imported layouts retain their block coordinates. Use `block_center_world_m[2]` for the body center and `block_top_z_m` for the top. Run `python -B tests/test_scene_integrity.py -v`.

## Arm receipts

Use `ok` for HTTP request handling. Check `firmware_decided` before interpreting the existing boolean `accepted_by_firmware`. A nonblocking request returns `receipt_status=queued`, with both booleans false and no drop reason. No decision is available in that receipt. Queued receipts stay pending in the shadow report. They are snapshots, so the report never credits a later move to a pending request. A caller that needs the firmware decision and endpoint should use a synchronous request from the start.

| receipt_status | Meaning | Shadow frame_phase |
| --- | --- | --- |
| queued | Submitted with no wait | before_enqueue |
| rejected | Firmware dropped the command silently. HTTP still succeeds and the arm keeps its previous target. | after_drop |
| superseded | An accepted target was replaced before completion, or its scene was rebuilt | before_replacement |
| arrived / stalled | The original simulated completion checks ran | settled |
| timeout / interrupted | No completion receipt. A timeout does not cancel a command. | before_enqueue |

`arrived` requires acceptance and completion under the existing observation policy. It does not prove a grasp or a measured physical position. A rejected move has `arrived=false` and `stalled=false`. A synchronous timeout can occur on either side of the firmware decision. Clients that used a false acceptance flag alone to count drops should also check the decision flag and drop reason. No path retries a command.

Each shadow arm step carries its request `seq`, original payload, publication `frame_seq` and `frame_phase`. The command and pose fields describe the published state in that frame. An image from before enqueue or replacement supplies context only. Synchronous shadow steps retain the extra post-settle publication before later commands can change the scene. The ordinary arm endpoint keeps the existing tactile mask. Run `python -B tests/test_shadow_receipts.py -v` on loopback.

## Episode boundaries and reporting

Actions submitted behind a scene reset wait for its publication before taking the new episode's sequence and action budget. Motion waits do not hold the submission lock. An older move can still be superseded by a reset. Its reply stays out of the next report.

Writing the inherited cup dimension back explicitly updates its provenance in place. A change to the physical dimension or the visual still follows the rebuild path.

Video reports count pending receipts separately. The acceptance percentage uses only accepted and dropped commands. With no decisions it is null in JSON and n/a in Markdown. The overlay uses a recent trace receipt, time-stamped engine steps when no trace exists, or the sampled state. It displays the decision available in that record. An accepted command may still time out before arrival. Legacy records retain the meaning of their original acceptance flag. Run `python -B tests/test_firmware_reporting.py -v` for synthetic video and report checks.
