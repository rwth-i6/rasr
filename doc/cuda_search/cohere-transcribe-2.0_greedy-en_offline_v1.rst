cohere-transcribe-2.0_greedy-en_offline_v1
==========================================

Greedy search for `Cohere Transcribe 2 <https://huggingface.co/CohereLabs/cohere-transcribe-2.0>`_ with English as the
language, and for other models with exactly the same decoder and labels, such as fine-tuned versions. Cohere Transcribe 2
Nano has a smaller decoder and is not supported.

Coded settings
--------------

.. list-table::
   :header-rows: 1

   * - Setting
     - Value
   * - Search
     - greedy (best label in each step)
   * - Labels
     - 16,384
   * - Prompt
     - ``▁<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|en|>`` (ids 13764, 7, 4, 5, 221, 62): English, with
       punctuation and capitalization, fillers and repetitions are kept
   * - End of a segment
     - ``<|endoftext|>`` (id 3), which is not part of the result, or after 250 labels
   * - Encoder states
     - 1,280 values per frame, before ``multi_modal_projector``
   * - Decoder
     - 8 layers with 1,024 values, self attention with 8 heads for the queries and 4 for keys and values, cross attention
       with 8 heads, normalized queries and keys, rotary position embeddings (base 10,000), gated feed-forward layers with
       3,072 units, output layer tied to the embedding
   * - Language model, length normalization, suppressed labels
     - none
   * - Time of a label
     - its position in the result, since the decoder has no alignment
   * - Precision
     - weights and matrix products in half precision, with float sums over blocks of 64 products; state of the decoder and
       attention weights in float; self attention cache in half precision
   * - Keys and values of the cross attention
     - 8 bits, with one float scale per layer, head and frame
   * - Skipped frames
     - the values of frames whose cross attention weight is below 1/4096 are left out, and the other weights are
       normalized again
   * - Scores
     - not computed, always 0
   * - Limits
     - 2,000 frames per segment and 4,194,304 frames per batch (``max-segments`` times ``max-segment-frames``). The model
       is made for up to 35 s of audio, which are 438 frames.

The lexicon has to contain all labels, including the special ones, which are returned like any other label if the model
finds them.

Weights
-------

The tensors have the names of the model in ``transformers`` without the first part ``model.`` and type float32:

.. code-block:: python

   from safetensors.torch import save_file
   from transformers import CohereAsrV2ForConditionalGeneration

   model = CohereAsrV2ForConditionalGeneration.from_pretrained("CohereLabs/cohere-transcribe-2.0")
   parts = ("model.decoder.", "model.multi_modal_projector.")
   weights = {k.removeprefix("model."): v.float().contiguous().clone() for k, v in model.state_dict().items() if k.startswith(parts)}
   save_file(weights, "search.safetensors")

The encoder states are the ``last_hidden_state`` of ``model.model.encoder``.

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
     - 1.29 s
     - 30,000
     - 1.96%
     - 11
   * - This kernel
     - 512
     - 1.49 s
     - 26,000
     - 1.96%
     - 11
   * - This kernel
     - 128
     - 2.58 s
     - 15,000
     - 1.96%
     - 11
   * - This kernel
     - 32
     - 7.19 s
     - 5,400
     - 1.96%
     - 11
   * - ``transformers``, bfloat16
     - 512
     - 6.53 s
     - 5,900
     - 1.97%
     - 88
   * - ``transformers``, half
     - 128
     - 11.1 s
     - 3,500
     - 1.96%
     - 12
   * - ``transformers``, float
     - 128
     - 16.1 s
     - 2,400
     - 1.96%
     - 0
   * - Exported graph, half
     - 128
     - 22.5 s
     - 1,700
     - 1.96%
     - 15

The exported graph runs the same decoder with ``exported-graph``. Its tensors have a fixed size, so that every step
processes the longest possible segments.

Supported GPUs
--------------

The kernel needs compute capability 8.0 or higher and was only tested on an RTX 4090 (8.9). These choices are made for
that GPU and should be measured again on others:

* half precision sums
* the size of the tiles, limited by the 98 KB of shared memory per block
* the costs in ``makePlan``, which selects how the matrix products are split

The GPU memory is allocated at the start for the largest possible batch:

* 16.9 KB per encoder frame, i.e. for ``max-segments`` times ``max-segment-frames``
* 4.3 MB per segment
* about 0.5 GB for the weights and buffers

This is 6.4 GB for 512 segments with up to 440 frames. The default limits need about 13.5 GB.

While it runs, it occupies the whole GPU.

Implementation
--------------

The whole batch is decoded in one launch, in which the blocks of the kernel stay active and synchronize with each other.
It computes the keys and values of the cross attention for all frames, then one step for the whole prompt and one step per
label for the segments that aren't finished. ``Kernels/CohereTranscribe2GreedyEnOfflineV1/Decoder.cu`` describes the
details.
