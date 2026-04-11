# Coqui TTS GPU Project

This project converts text to speech with [Coqui TTS](https://github.com/coqui-ai/TTS), uses CUDA when available, and saves the result as `output.wav`.

## Setup

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install PyTorch with CUDA support for your system.

Pick the correct command from the official PyTorch install page if your CUDA version differs. Example for CUDA 12.1:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

3. Install Coqui TTS:

```powershell
pip install -r requirements.txt
```

4. For the clean project environment used here:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

Generate `output.wav` with the default text:

```powershell
python main.py
```

Generate speech from custom text:

```powershell
python main.py --text "Hello from Coqui TTS running on the GPU."
```

Write to a different file:

```powershell
python main.py --text "Custom output file example." --output demo.wav
```

## Notes

- The script prints whether it is using `cuda` or `cpu`.
- If CUDA is available, the model is moved to the GPU automatically.
- The default model is `tts_models/en/ljspeech/tacotron2-DDC`.

## Personal Training

Your dataset lives in `processed_dataset/` and is already validated for training:

- `processed_dataset/wavs/`
- `processed_dataset/metadata.csv`

Analyze the dataset and write a JSON report:

```powershell
.\.venv\Scripts\python analyze_dataset.py
```

Create a cleaned metadata file that removes obvious chapter-title, OCR, and UI/system-message rows:

```powershell
.\.venv\Scripts\python clean_dataset.py
```

Prepare deterministic train and validation splits:

```powershell
.\.venv\Scripts\python prepare_dataset.py
```

For the cleaned dataset used by training:

```powershell
.\.venv\Scripts\python prepare_dataset.py --metadata processed_dataset\metadata_clean.csv --train-out processed_dataset\metadata_clean_train.csv --val-out processed_dataset\metadata_clean_val.csv
```

This creates:

- `processed_dataset/metadata_train.csv`
- `processed_dataset/metadata_val.csv`

Generate and validate the VITS training config without starting training:

```powershell
.\.venv\Scripts\python train_vits.py --prepare-only
```

Start single-speaker VITS training on GPU:

```powershell
.\.venv\Scripts\python train_vits.py
```

The training script automatically prefers `metadata_clean_train.csv` and `metadata_clean_val.csv` when they exist.

Useful options for your RTX 3050 6GB:

```powershell
.\.venv\Scripts\python train_vits.py --batch-size 2 --grad-accum 1 --workers 0 --epochs 500
```

Training artifacts are written under `training_runs/vits_personal/`.

### Training Management Commands

**Start training:**

```powershell
python train_vits.py --restore-path training_runs/vits_personal/male_refine_cleaned_lr5e5-April-05-2026_10+12PM-17d46f6/best_model_94516.pth --run-name male_refine_cleaned_v3 --device-index 0 --save-step 500 --save-n-checkpoints 5 --batch-size 2 --grad-accum 1 --workers 0 --grad-clip 1.0 --lr-gen 0.00005 --lr-disc 0.00005 --epochs 1000
```

**Watch training progress:**

```powershell
Get-Content training_runs\vits_personal\male_refine_cleaned_v3*\trainer_0_log.txt -Wait -Tail 20
```

**Stop training:**

```powershell
.\stop_training.ps1
```

Generate checkpoint preview samples every 2000 steps from a run:

```powershell
.\.venv\Scripts\python generate_checkpoint_samples.py --run-dir training_runs\vits_personal\stable_finetune_best-April-04-2026_09+44PM-17d46f6 --every-steps 2000
```

Keep watching a run and auto-generate new preview samples as training continues:

```powershell
.\.venv\Scripts\python generate_checkpoint_samples.py --run-dir training_runs\vits_personal\stable_finetune_best-April-04-2026_09+44PM-17d46f6 --every-steps 2000 --watch
```

## Inference From Your Trained Voice

Generate speech with the newest trained run:

```powershell
.\.venv\Scripts\python infer_trained.py --text "This is my trained voice model speaking."
```

Write to a custom file:

```powershell
.\.venv\Scripts\python infer_trained.py --text "Custom output example." --output my_voice.wav
```

Use a specific run directory:

```powershell
.\.venv\Scripts\python infer_trained.py --run-dir training_runs\vits_personal\clean_vits_20260404_200651-April-04-2026_08+06PM-17d46f6 --text "Inference from a chosen checkpoint."
```
