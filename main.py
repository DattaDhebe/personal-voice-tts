import torch
from TTS.api import TTS

def main():
    text = "Hello, this is a test of text to speech using Coqui TTS with GPU acceleration."
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Choose an English single-speaker model
    model_name = "tts_models/en/ljspeech/tacotron2-DDC_ph"
    
    tts = TTS(model_name).to(device)
    
    tts.tts_to_file(text=text, file_path="output.wav")
    
    print("Speech saved to output.wav")

if __name__ == "__main__":
    main()