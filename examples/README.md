# Examples

`quickstart.py` is a minimal end-to-end script: load a checkpoint, condition
on a reference voice, synthesize one sentence.

This directory intentionally does **not** ship a sample reference `.wav`.
Bundling even a "generic" voice sample as a repo asset would mean
distributing a real recording of someone's voice, which this project treats
as private by policy (see the top-level README's "Reference Audio" and
"Responsible Use" sections).

To run the example, point `--reference` at your own recording:

```bash
python examples/quickstart.py \
  --config path/to/config.json \
  --vocab path/to/vocab.json \
  --checkpoint path/to/model.pth \
  --reference path/to/your/reference.wav \
  --output output/quickstart.wav
```

Only use a reference recording of yourself, or of someone else who has
given explicit, informed consent to having their voice cloned.
