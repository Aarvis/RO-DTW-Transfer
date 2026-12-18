# Configuration reference

Current local values, read without modifying the files. Copy a config for each experiment. Replace machine-specific dataset, checkpoint, model-cache and output paths. Remove smoke-test limits only after validating a small sample. The current defaults are not necessarily those of the blog or scored policy.

Inputs are selected through paths, selection, data/dataset and modality fields. Outputs are selected through output_dir/output_root, manifest_root, shard_root and filename fields. Preserve split and normalization provenance. Horizon, stride, image size, label vocabulary and feature dimensions must match across producers and consumers.

## configs/multidtw_vith_stride10.yaml

[Configuration](../configs/multidtw_vith_stride10.yaml)

| Key | Current value |
| --- | --- |
| paths.reference_root | "E:/Robot-Origami-Challenge/DTW_Labelling/sample_reference_annotations" |
| paths.target_root | "E:/Robot-Origami-Challenge/DTW_Labelling/target_episode" |
| paths.output_checkpoint_dir | "E:/Robot-Origami-Challenge/DTW_Labelling/target_episode/checkpoints_tactile_balanced" |
| paths.feature_cache_dir | "E:/Robot-Origami-Challenge/DTW_Labelling/feature_cache" |
| paths.debug_dir | "E:/Robot-Origami-Challenge/DTW_Labelling/debug" |
| paths.dino_model_dir | "E:/Robot-Origami-Challenge/Dinov3_VitH/models/dinov3-vith16plus-pretrain-lvd1689m" |
| data.stride | 10 |
| data.frame_offset | 0 |
| data.modalities.ooi_zoom.folder | "OOI_zoom" |
| data.modalities.ooi_zoom.kind | "video_dino" |
| data.modalities.ooi_zoom.weight | 0.4 |
| data.modalities.wrist_left.folder | "wrist_left" |
| data.modalities.wrist_left.kind | "video_dino" |
| data.modalities.wrist_left.weight | 0.15 |
| data.modalities.wrist_right.folder | "wrist_right" |
| data.modalities.wrist_right.kind | "video_dino" |
| data.modalities.wrist_right.weight | 0.15 |
| data.modalities.tactile_60d.folder | "tactile_60D" |
| data.modalities.tactile_60d.kind | "tactile_json" |
| data.modalities.tactile_60d.weight | 0.2 |
| data.required_reference_folders | ["checkpoints", "OOI_zoom", "wrist_left", "wrist_right", "tactile_60D"] |
| data.required_target_folders | ["OOI_zoom", "wrist_left", "wrist_right", "tactile_60D"] |
| dino.resize_size | 480 |
| dino.batch_size | 1 |
| dino.dtype | "float16" |
| dino.embedding | "cls" |
| dino.trust_remote_code | false |
| dino.local_files_only | true |
| dtw.top_k | 10 |
| dtw.temperature | 0.08 |
| dtw.boundary_source_window | 3 |
| dtw.save_debug_for_top_k | 0 |
| dtw.max_matrix_image_pixels | 1600 |
| fusion.l2_normalize_each_modality | true |
| fusion.l2_normalize_fused_feature | true |
| fusion.tactile_normalization | "global_zscore" |
| boundary_refinement.enabled | true |
| boundary_refinement.radius_original_frames | 20 |
| boundary_refinement.prototype_window_original_frames | 40 |
| boundary_refinement.feature_sources | ["ooi_zoom", "tactile_60d"] |
| boundary_refinement.source_weights.ooi_zoom | 0.4 |
| boundary_refinement.source_weights.tactile_60d | 0.4 |
| boundary_refinement.min_segment_original_frames | 1 |
| output.write_alignment_jsonl | true |
| output.write_reference_scores_csv | true |
| output.include_per_reference_boundary_votes | true |
