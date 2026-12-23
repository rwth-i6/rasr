qwen3-asr-0.6b_greedy-en_offline_v1
===================================

Greedy search for `Qwen3-ASR 0.6B <https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf>`_ with English as the language, and for
other models with exactly the same language model, prompt and labels, such as fine-tuned versions. Qwen3-ASR 1.7B has a larger
language model and is not supported.

Coded settings
--------------

.. list-table::
   :header-rows: 1

   * - Setting
     - Value
   * - Search
     - greedy (best label in each step)
   * - Labels
     - 151,936 rows of the embedding, of which the tokenizer uses the first 151,705
   * - Prompt before the frames
     - ``<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>`` (ids 151644, 8948, 198, 151645, 198, 151644, 872,
       198, 151669): no context
   * - Prompt after the frames
     - ``<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage English<asr_text>`` (ids 151670, 151645, 198, 151644, 77091,
       198, 11528, 6364, 151704)
   * - End of a segment
     - ``<|endoftext|>`` or ``<|im_end|>`` (ids 151643 and 151645), which are not part of the result, or after 250 labels
   * - Encoder states
     - 1,024 values per frame, after the projector
   * - Language model
     - 28 layers with 1,024 values, attention with 16 heads for the queries and 8 for keys and values, normalized queries and
       keys, rotary position embeddings (base 1,000,000), gated feed-forward layers with 3,072 units, output layer tied to the
       embedding
   * - External language model, length normalization, suppressed labels
     - none
   * - Time of a label
     - its position in the result, since the model has no alignment
   * - Precision
     - weights and matrix products in half precision, with float sums over blocks of 64 products; state of the model and
       attention weights in float
   * - Keys and values
     - half precision within the prompt. The steps for the labels read them in 8 bits, with one float scale per layer, head
       and position. The keys are divided by a constant factor per dimension, which is derived from the weights.
   * - Skipped positions
     - in the steps for the labels, the values of positions whose attention weight is below 1/4096 are left out, and the other
       weights are normalized again
   * - Scores
     - not computed, always 0
   * - Limits
     - 600 frames per segment and 4,194,304 frames per batch (``max-segments`` times ``max-segment-frames``)

The lexicon has to contain all 151,936 labels, including the special and the unused ones. Labels other than the end are
returned like any other label if the model finds them.

Weights
-------

The tensors have the names of the model in ``transformers`` without the first part ``model.language_model.`` and type float32:

.. code-block:: python

   from safetensors.torch import save_file
   from transformers import Qwen3ASRForConditionalGeneration

   model = Qwen3ASRForConditionalGeneration.from_pretrained("Qwen/Qwen3-ASR-0.6B-hf")
   prefix = "model.language_model."
   weights = {k.removeprefix(prefix): v.float().contiguous().clone() for k, v in model.state_dict().items() if k.startswith(prefix)}
   save_file(weights, "search.safetensors")

Speed and accuracy
------------------

Measured on an RTX 4090 with stored encoder states of LibriSpeech test-clean and test-other (5,559 segments, 38,682 s of
audio) in batches of segments with similar length, from ``decode_step`` to the labels, without the encoder. RTFx is the
length of the audio divided by the time. The last column is the number of segments with other labels than ``transformers``
in float.

.. list-table::
   :header-rows: 1

   * - Search
     - Segments per batch
     - Time
     - RTFx
     - WER
     - Other labels
   * - This kernel
     - 1,024
     - 8.46 s
     - 4,600
     - 3.27%
     - 183
   * - This kernel
     - 512
     - 8.84 s
     - 4,400
     - 3.27%
     - 183
   * - This kernel
     - 128
     - 10.9 s
     - 3,600
     - 3.27%
     - 183
   * - This kernel
     - 32
     - 23.0 s
     - 1,700
     - 3.27%
     - 183
   * - ``transformers``, half
     - 128
     - 36.9 s
     - 1,050
     - 3.28%
     - 34
   * - ``transformers``, bfloat16
     - 128
     - 37.1 s
     - 1,040
     - 3.27%
     - 258
   * - ``transformers``, float
     - 64
     - 77.3 s
     - 500
     - 3.28%
     - 0
   * - Exported graph, half
     - 32
     - 103 s
     - 370
     - 3.28%
     - 40

Most of the other labels are caused by the keys and values in 8 bits. Batches of 1,024 segments in random order take 9.0 s.

The exported graph runs the same model with ``exported-graph``. Its tensors have a fixed size, so that every step processes
the longest possible segments.

Supported GPUs
--------------

The kernel needs compute capability 8.0 or higher and was only tested on an RTX 4090 (8.9). These choices are made for
that GPU and should be measured again on others:

* half precision sums
* the size of the tiles, limited by the 98 KB of shared memory per block
* the costs in ``makePlan``, which selects how the matrix products are split
* 256 segments at once (``MAX_ACTIVE``) and rounds of 4,096 positions for the prompt (``ROUND_ROWS``)

The GPU memory is allocated at the start. Most of it are the keys and values of the segments that are processed at once, i.e.
of at most 256 segments. Each of them needs 59 KB for each of ``max-segment-frames`` + 267 positions.

This is about 13 GB with the default limits, including 1.3 GB for the weights and buffers.

While it runs, it occupies the whole GPU.

Implementation
--------------

The whole batch is decoded in one launch, in which the blocks of the kernel stay active and synchronize with each other. Up to
256 segments are active at a time, and new ones take the place of finished ones. The kernel alternates between the prompt of
new segments and steps that find one label for each active segment.
``Kernels/Qwen3Asr06BGreedyEnOfflineV1/Decoder.cu`` describes the details.
