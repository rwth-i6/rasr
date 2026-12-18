# librispeech_single_segment

Test data for the LibRASR corpus, Flow and feature extraction tests (`src/Test/LibRASR_*.py`).

- `8288-274162-0066.wav`: utterance 8288-274162-0066 of the `dev-other` subset of
  [LibriSpeech](https://www.openslr.org/12/) (V. Panayotov, G. Chen, D. Povey and S. Khudanpur, "LibriSpeech: an ASR
  corpus based on public domain audio books", ICASSP 2015), converted from FLAC to 16-bit PCM WAV, 16 kHz, mono.
  LibriSpeech is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- `corpus.xml.gz`: a Bliss corpus with this one segment and its LibriSpeech transcription.
- `feature.flow`: reads the audio and scales the samples to [-1, 1).
- `multistream.flow`: like `feature.flow`, with a two-stream aggregate port `features` and a second port `doubled`.
