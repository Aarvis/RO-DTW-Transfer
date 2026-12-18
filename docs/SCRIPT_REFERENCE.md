# Script and module reference

Read statically from the current local source. This catalog does not execute commands or load weights. Source defaults are not recovered historical run configurations. Internal modules are not commands to run one after another.

## multi_reference_dtw_label_transfer.py

[Source](../multi_reference_dtw_label_transfer.py)

Transfer checkpoint labels to target episodes using multi-reference DTW over stride-sampled DINOv3 OOI/wrist features plus tactile 60D.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** EpisodePaths, EpisodeFeatures, parse_args, load_config, as_path, l2_normalize_rows, torch_dtype, video_metadata, discover_episodes, validate_checkpoint_json, preprocess_frames, extract_dino_stride_features, run_dino_batch, load_tactile_json, tactile_stride_features, cache_file, compute_tactile_stats, build_episode_features, trim_reference_to_labeled_lattice, cosine_distance_matrix, dtw_cost_and_back, backtrack, path_to_mapping, map_boundary, transfer_boundaries_for_reference, enforce_monotonic_boundaries, refinement_sources, refinement_needed_indices, extract_dino_selected_frame_features, reference_weight, weighted_median, fuse_boundaries, refine_original_boundaries_multimodal, boundary_confidence, segments_from_boundaries, write_alignment_jsonl, maybe_render_matrix, labels_from_canonical_reference, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| cv2.VideoCapture(str(path)) |
| cv2.VideoCapture(str(video_path)) |
| load_config(args.config) |
| path.read_text(encoding='utf-8') |
| np.load(cache_path) |
| meta_path.read_text(encoding='utf-8') |
| AutoModel.from_pretrained(str(model_dir), local_files_only=bool(config['dino'].get('local_files_only', True)), trust_remote_code=bool(config['dino'].get('trust_remote_code', False)), torch_dtype=dtype) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| np.save(cache_path, features) |
| meta_path.write_text(json.dumps({'video_path': str(video_path), 'frame_count_full': frame_count, 'stride': stride, 'frame_offset': frame_offset, 'sampled_count': int(features.shape[0]), 'feature_shape': list(features.shape)}, indent=2), encoding='utf-8') |
| np.savez_compressed(cache_path, stride_features=stride_features.astype(np.float32), full_features=full.astype(np.float32), lattice_indices=lattice_indices) |
| meta_path.write_text(json.dumps({'tactile_path': str(tactile_path), 'frame_count_full': int(full.shape[0]), 'stride': stride, 'frame_offset': frame_offset, 'sampled_count': int(stride_features.shape[0])}, indent=2), encoding='utf-8') |
| np.savez_compressed(cache_path, frame_indices=indices, features=features) |
| meta_path.write_text(json.dumps({'video_path': str(video_path), 'frame_count_full': max_frame, 'num_selected_frames': int(indices.size), 'feature_shape': list(features.shape), 'selection': 'boundary_refinement_windows'}, indent=2), encoding='utf-8') |
| plt.savefig(path) |
| out_path.write_text(json.dumps(payload, indent=2), encoding='utf-8') |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; default=DEFAULT_CONFIG |
| --force-features | action='store_true'; help='Recompute cached features.' |
| --validate-only | action='store_true'; help='Validate inputs/config and exit.' |
