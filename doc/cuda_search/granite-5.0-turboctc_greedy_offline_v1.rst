granite-5.0-turboctc_greedy_offline_v1
======================================

Greedy CTC search for `IBM Granite Speech 5.0 470M TurboCTC
<https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc>`_ and other models with an output layer of the same
size and the same blank label, such as fine-tuned versions.

Coded settings
--------------

.. list-table::
   :header-rows: 1

   * - Setting
     - Value
   * - Search
     - greedy (best label of each frame), repeated labels are merged, blanks are removed
   * - Labels
     - 16,384 including blank (id 0)
   * - Encoder states
     - 1,024 values per frame, before the output layer (``ctc_head``)
   * - Time of a label
     - first frame in which it is the best one
   * - Language model, label or blank penalties
     - none
   * - Precision
     - weights and matrix product in half precision, with float sums over blocks of 64 products; bias in float
   * - Scores
     - not computed, always 0
   * - Limits
     - 4,194,304 frames per batch (``max-segments`` times ``max-segment-frames``)

Label 0 is ``<unk>`` in the vocabulary of the model. The lexicon has to contain it, so that the other labels have the right
ids, but the search never returns it.

Weights
-------

The tensors have the names of the model in ``transformers`` and type float32:

.. code-block:: python

   from safetensors.torch import save_file
   from transformers import AutoModelForCTC

   model = AutoModelForCTC.from_pretrained("ibm-granite/granite-speech-5.0-470m-turboctc")
   weights = {f"ctc_head.{k}": v.float().contiguous().clone() for k, v in model.ctc_head.state_dict().items()}
   save_file(weights, "search.safetensors")

The encoder states are the ``last_hidden_state`` of ``model.encoder``.

Speed and accuracy
------------------

Measured on an RTX 4090 with stored encoder states of LibriSpeech test-clean and test-other (5,559 segments, 38,682 s of
audio), from ``decode_step`` to the labels, without the encoder. RTFx is the length of the audio divided by the time.

.. list-table::
   :header-rows: 1

   * - Search
     - Segments per batch
     - Time
     - RTFx
     - WER
   * - This kernel
     - 1,024
     - 93 ms
     - 416,000
     - 1.96%
   * - This kernel
     - 32
     - 97 ms
     - 401,000
     - 1.96%
   * - PyTorch, float
     - 32
     - 413 ms
     - 94,000
     - 1.96%
   * - PyTorch, half
     - 128
     - 124 ms
     - 311,000
     - 1.97%

PyTorch computes the output layer and the best label of each frame, without merging the labels. The batch sizes are the
fastest ones that were measured for it. Because of rounding, 4 segments have other labels than with PyTorch in float. With
PyTorch in half precision it is 12 segments.

Supported GPUs
--------------

The kernel needs compute capability 8.0 or higher and was only tested on an RTX 4090 (8.9). These choices are made for
that GPU and should be measured again on others:

* half precision sums
* tiles of 128 frames and up to 160 labels, limited by the 98 KB of shared memory per block
* rounds of 128 frames per block, whose 32 MB of encoder states and the 32 MB of weights fit into the L2 cache together

While it runs, it occupies the whole GPU.

Implementation
--------------

The output layer is computed as one matrix product for all frames of the batch, without the padding of the segments. The
kernel only returns the best label of each frame, the CPU merges them.
``Kernels/Granite5TurboCtcGreedyOfflineV1/Decoder.cu`` describes the details.
