"""Print the XTTS tokenizer's constructor signature and available methods.

A tiny debugging utility -- useful when adapting the engine to a coqui-tts
version where `VoiceBpeTokenizer`'s API has changed.

Usage:
    python scripts/inspect_tokenizer.py
"""
import inspect

from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer


def main() -> None:
    print()
    print("=" * 80)
    print("VoiceBpeTokenizer INSPECTION")
    print("=" * 80)
    print()
    print("Class:", VoiceBpeTokenizer)
    print()
    print("Constructor signature:", inspect.signature(VoiceBpeTokenizer))
    print()
    print("Available methods:")
    print()
    for name in dir(VoiceBpeTokenizer):
        if not name.startswith("_"):
            print(name)
    print()
    print("=" * 80)


if __name__ == "__main__":
    main()
