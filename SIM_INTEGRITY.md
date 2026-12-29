# Simulator checks

## Native camera

Use the native 640 × 480 frame and its sequence number for projection checks. A hot change of pitch, yaw or roll updates both the primary camera and the wide camera used for distortion. Run `python -B tests/test_camera_hot_switch.py -v`. Set `CAMERA_AUDIT` to an output directory to save synthetic frames and projection errors.

## Scene configuration and ground truth

For scene updates and imports, use `car.nut_to_cup_mm` and `car.c55_reference_cup_visual`. The random-pick endpoint and its two replay presets take both fields at the top level. The C55 preset starts at 14 mm. First enabling the reference visual on an acrylic wrist selects 17 mm when the gap still comes from the preset. Full exports include `car.nut_to_cup_default_mm` only for an inherited value. To set a dimension explicitly, send a patch with just the dimension, or remove that metadata when editing an export. An unmarked dimension in an older file counts as explicit, even at 14 mm. Changing the visual can still rebuild the scene.

In pick truth, `spawn_meta.seed` identifies the original generator run. It survives an episode reset of the same random layout. Imports have no verified generator metadata. Use `episode_seed` for the current episode, also available as `seed` in state and export. A seeded reset of a loaded factory preset retains its existing seeded preset behavior. Imported layouts retain their block coordinates. Use `block_center_world_m[2]` for the body center and `block_top_z_m` for the top. Run `python -B tests/test_scene_integrity.py -v`.
