"""Download optional correction weights into the ignored project cache."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from text_correction import PROFILES, model_directory

if __name__ == '__main__':
    from huggingface_hub import snapshot_download
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=PROFILES, default='windows')
    args = parser.parse_args()
    print(snapshot_download(PROFILES[args.profile][0], local_dir=model_directory(args.profile),
                            allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', '*.model']))
