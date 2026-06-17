python scripts/analysis/measure_cfg_action_stats.py \
  --policy_path outputs/train/2026-02-23_0231_pi05_libero_cfg/checkpoints/020000/pretrained_model \
  --env_task libero_10 \
  --no_use_cfg \
  --eval_batch_size 2 \
  --n_action_steps 10 \
  --repeat_tol 0.02 \
  --entropy_bins 256 \
  --device cuda \
  --output_dir outputs/eval/wo_cfg_action_stats_libero10