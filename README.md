# TTS Humanize Project

This project uses Coqui TTS to convert text to speech, utilizing GPU acceleration if available.

## Installation

1. Install Python dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Ensure you have CUDA installed if you want to use GPU acceleration. Coqui TTS will automatically use CUDA if available.

## Usage

Run the script:
```
python main.py
```

This will generate `output.wav` with the synthesized speech.

## Model

The script uses the `tts_models/en/ljspeech/tacotron2-DDC_ph` model for English text-to-speech.

You can modify the `model_name` in `main.py` to use different models. List available models with:
```python
from TTS.api import TTS
print(TTS().list_models())
```