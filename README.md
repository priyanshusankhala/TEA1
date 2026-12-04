# Tactile Sensor Data Processing on Pixel Processor Arrays (SCAMP-5)
Pipeline, C++ SCAMP-5 kernel, 40-clip CSV results, and force-estimation models for TU Dresden.
- Phase 1: `scripts/01_prepare_feats_clips.py` (320x240 -> 256x256 padded grayscale clips)
- Phase 2: `scamp5_onchip/` + `scripts/02_run_s5sim_batch.py` + `scripts/03_validate_extraction.py`
- Phase 3: `scripts/04_train_eval_force.py` (64-node K-Means grid, RF & MLP force regression)
Run `pip install -r requirements.txt && bash scripts/run_all.sh` to reproduce offline.
