"""Manual real-model smoke check; prints suggestions without assuming they are correct."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from text_correction import correct_text

if __name__ == '__main__':
    text = 'machind earnng'
    events = []
    for char in text:
        key = 'space' if char == ' ' else char
        candidates = [{'key': key, 'prob': .8}]
        if char == 'd':
            candidates = [{'key': 'd', 'prob': .52}, {'key': 'e', 'prob': .43}, {'key': 'r', 'prob': .03}]
        events.append({'key': key, 'top': candidates})
    result = correct_text(text, events, sys.argv[1] if len(sys.argv) > 1 else 'windows')
    assert isinstance(result['corrected_text'], str)
    assert result['original_text'] == text
    print(json.dumps(result, ensure_ascii=False))
