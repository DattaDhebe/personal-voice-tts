# File Management Guide

This document outlines the file organization and management strategy for the TTS Humanize project.

## Directory Structure

```
tts_humanize/
├── Code & Configuration
│   ├── main.py                          # Pre-trained TTS inference
│   ├── train_vits.py                   # VITS model training
│   ├── infer_trained.py                # Inference from trained models
│   ├── analyze_dataset.py              # Dataset analysis
│   ├── clean_dataset.py                # Dataset cleaning
│   ├── prepare_dataset.py              # Train/val splitting
│   ├── generate_checkpoint_samples.py  # Checkpoint preview samples
│   ├── requirements.txt                # Python dependencies
│   └── .gitignore                      # Git ignore rules
│
├── Documentation
│   ├── README.md                       # Main project documentation
│   ├── FILE_MANAGEMENT.md             # This file
│
├── Training Management (PowerShell)
│   ├── start_training.ps1             # Start training script
│   ├── stop_training.ps1              # Stop training script
│   ├── watch_training_refine.ps1      # Monitor training logs
│
├── processed_dataset/                 # Dataset directory (TRACKED)
│   ├── wavs/                          # Audio files [IGNORED via .gitignore]
│   ├── metadata_clean_v3.csv          # Latest cleaned metadata (TRACKED)
│   ├── metadata_clean_train.csv       # Training split (TRACKED)
│   ├── metadata_clean_val.csv         # Validation split (TRACKED)
│   ├── dataset_analysis_v3.json       # Quality analysis report (TRACKED)
│   └── cleaning_report_v3.json        # Cleaning statistics (TRACKED)
│
├── training_runs/                     # Training artifacts [IGNORED via .gitignore]
│   └── vits_personal/
│       └── male_refine_cleaned_v3*/   # Training run directories
│           ├── config.json            # Training configuration
│           ├── checkpoint_*.pth       # Model checkpoints [NOT TRACKED]
│           ├── best_model_*.pth       # Best checkpoints [NOT TRACKED]
│           └── trainer_0_log.txt      # Training logs
│
└── outputs/                           # Generated inference samples
    ├── sample.wav                     # Sample output
    ├── sample_*.wav                   # Previous samples
    ├── output.wav                     # Default output
    └── [inference results]
```

## File Tracking Strategy

### TRACKED in Git (Source Control)
These files are essential and should be version controlled:

- **Python Scripts**: All `.py` training and inference scripts
- **Documentation**: README.md, FILE_MANAGEMENT.md
- **Configuration**: requirements.txt, .gitignore
- **Dataset Metadata**: 
  - `metadata_clean_v3.csv` (latest cleaned version)
  - `metadata_clean_train.csv` (current training split)
  - `metadata_clean_val.csv` (current validation split)
  - `dataset_analysis_v3.json` (quality metrics)
  - `cleaning_report_v3.json` (cleaning statistics)
- **Scripts**: PowerShell management scripts

### NOT TRACKED (via .gitignore)
These files are excluded from version control:

#### Large Files (Model Checkpoints)
- `training_runs/` - Entire directory (too large for git)
- `*.pth` files - PyTorch model checkpoints (100MB+ each)
- `checkpoint_*.pth` - Regular checkpoints during training
- `best_model_*.pth` - Best model versions
- `events.out.tfevents*` - TensorBoard logs

#### Audio Files
- `processed_dataset/wavs/` - Raw audio files (too large)
- `outputs/*.wav` - Generated inference samples

#### Temporary/Generated Files
- `__pycache__/` - Python cache
- `.venv/` - Virtual environment
- `*.log` - Log files
- `*.tmp` - Temporary files

## File Sizes & Management

| Item | Size | Location | Tracked | Notes |
|------|------|----------|---------|-------|
| Single checkpoint | 5-10 MB | training_runs/ | ❌ | Model weight |
| Dataset audio (1432 files) | 1-2 GB | processed_dataset/wavs/ | ❌ | Raw data |
| Metadata CSV | 10-50 KB | processed_dataset/ | ✅ | Plain text |
| Analysis JSON | 5-10 KB | processed_dataset/ | ✅ | Plain text |
| Sample .wav output | 100-400 KB | outputs/ | ❌ | Inference result |
| TensorBoard logs | 1-5 MB | training_runs/ | ❌ | Training telemetry |

## Workflow: Dataset & Training

### 1. Dataset Preprocessing
```powershell
# Create processed_dataset/
# Add raw wavs/ directory
# Create metadata.csv manually

# Analyze
python analyze_dataset.py

# Clean (creates v3 versions)
python clean_dataset.py --min-duration 2.0 --max-duration 9.0 --min-rms 0.1

# Prepare splits (updates train/val)
python prepare_dataset.py --metadata processed_dataset/metadata_clean_v3.csv

# Git commit (only metadata files)
git add processed_dataset/metadata_clean_*.csv processed_dataset/*_v3.json
git commit -m "Update dataset to v3 with stricter cleaning"
```

### 2. Training
```powershell
# Start training (creates training_runs/)
python train_vits.py --run-name male_refine_cleaned_v3 [options]

# Note: training_runs/ is ignored by git automatically
# Training artifacts are saved locally only

# Monitor training (no git needed)
Get-Content training_runs\vits_personal\male_refine_cleaned_v3*\trainer_0_log.txt -Wait -Tail 20
```

### 3. Inference & Samples
```powershell
# Generate sample
python infer_trained.py --output outputs/sample_latest.wav

# Samples are ignored - keep locally for testing
# Only commit README if major improvements made
```

## Cleanup & Maintenance

### Periodic Cleanup Tasks

```powershell
# 1. Remove old inference samples (keep latest 2-3)
Remove-Item outputs/sample_improved01.wav, outputs/sample_improved02.wav

# 2. Clean old training runs (keep only current best)
Remove-Item training_runs/vits_personal/old_run_name -Recurse

# 3. Remove training logs if space needed
Remove-Item training_runs\vits_personal\*\trainer_*.log

# 4. Verify nothing important is untracked
git status
```

### Space Management

For a typical project:
- **Git repo size**: ~5-10 MB (code + metadata only)
- **Local disk**: 10-50 GB (models + audio files)

If space is critical:
1. Keep only the latest checkpoint (`best_model.pth`)
2. Delete older training runs after archiving
3. Delete sample outputs after testing
4. Consider external storage for long-term backups

## Git Workflow

### Committing Changes

```powershell
# Check status (only tracked files should show)
git status

# Stage changes
git add README.md processed_dataset/metadata_clean_v3.csv

# Commit with descriptive message
git commit -m "Update dataset with new cleaning version"

# View history
git log --oneline
```

### Best Practices

✅ **DO**:
- Track dataset metadata changes with commits
- Commit README updates when adding features
- Use descriptive commit messages
- Push commits regularly to remote

❌ **DON'T**:
- Commit model checkpoint files
- Commit audio files to git
- Commit inference samples to git
- Store training_runs/ in version control

## Remote Storage Strategy

### For Backup & Sharing

```powershell
# Push only git repo (excludes large files)
git push origin main

# For model checkpoints, use external storage:
# - Cloud storage (Google Drive, Dropbox, AWS S3)
# - External hard drive
# - NAS storage

# Document the latest best model location:
# Latest checkpoint: "training_runs\vits_personal\male_refine_cleaned_v3*\best_model_94516.pth"
```

## File Organization Rules

1. **Keep metadata files tracked** - They're small and essential for reproducibility
2. **Never commit model checkpoints** - They're too large and can be regenerated
3. **Organize outputs** - Use `outputs/` directory for all generated files
4. **Use versioning** - Append `_v3` to dataset names when updating
5. **Document changes** - Commit messages should describe dataset/model updates
6. **Clean regularly** - Remove old samples and unused runs to save space

## Troubleshooting

### "Git is too large"
- Check if .pth files were accidentally committed: `git log --all -- '*.pth'`
- Use `git filter-branch` to remove (advanced)
- Start fresh if critical

### "Can't find my checkpoint"
- Check `training_runs/vits_personal/` - files should be there
- They're not in git, but saved locally during training
- Keep a backup of important checkpoints

### "What should I backup?"
1. Git repository itself (very small)
2. `training_runs/` best checkpoints (1-5 GB)
3. `processed_dataset/` entire directory (optional, can regenerate)
