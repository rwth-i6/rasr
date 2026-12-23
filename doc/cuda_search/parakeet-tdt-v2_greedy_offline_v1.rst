parakeet-tdt-v2_greedy_offline_v1
=================================

Greedy search for `NVIDIA Parakeet TDT 0.6B v2 <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2>`_ and other models with
exactly the same prediction and joint network, such as fine-tuned versions.

Coded settings
--------------

.. list-table::
   :header-rows: 1

   * - Setting
     - Value
   * - Search
     - greedy (best label and best duration in each step)
   * - Labels
     - 1,024, followed by blank (id 1,024)
   * - Durations
     - 0, 1, 2, 3 and 4 frames
   * - Maximum number of labels per frame
     - 10, then the search moves on to the next frame
   * - Blank with duration 0
     - moves on by 1 frame
   * - Start of a segment
     - prediction network with the blank embedding and empty states
   * - Encoder states
     - 1,024 values per frame, before the projection of the joint network
   * - Prediction network
     - embedding with 640 values, LSTM with 2 layers of 640 units
   * - Joint network
     - projections of encoder states and prediction network to 640 values, sum, ReLU, output layer with 1,030 values
   * - Language model, length normalization, label or blank penalties
     - none
   * - Precision
     - weights and matrix products in half precision, with float sums over blocks of 64 products; LSTM cell states in
       float
   * - Scores
     - not computed, always 0
   * - Limits
     - 65,536 frames per segment and 4,194,304 frames per batch (``max-segments`` times ``max-segment-frames``)

Weights
-------

The tensors have the names of the NeMo model and type float32:

.. code-block:: python

   from nemo.collections.asr.models import ASRModel
   from safetensors.torch import save_file

   model = ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2", map_location="cpu")
   weights = {k: v.float().contiguous() for k, v in model.state_dict().items() if k.startswith(("decoder.", "joint."))}
   save_file(weights, "search.safetensors")

Names and shapes are checked, but the durations and the maximum number of labels per frame are not part of the file. They
have to match the table above.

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
     - 55 to 58 ms
     - 670,000 to 710,000
     - 2.41%
   * - This kernel
     - 32
     - 314 ms
     - 123,000
     - 2.41%
   * - NeMo, float
     - 1,024
     - 414 ms
     - 93,000
     - 2.40%
   * - NeMo, half
     - 1,024
     - 235 ms
     - 164,000
     - 2.40%

The search is the same as in NeMo. Because of rounding, 49 segments have other labels than with NeMo in float. With NeMo
in half precision it is 110 segments.

Supported GPUs
--------------

The kernel needs compute capability 8.0 or higher and was only tested on an RTX 4090 (8.9). These choices are made for
that GPU and should be measured again on others:

* half precision sums, which are 2.5 times faster than float sums on GeForce GPUs
* the size of the tiles, limited by the 100 KB of shared memory per block
* the costs in ``makePlan``, which selects how the matrix products are split

With the default limits, it uses about 0.8 GB of GPU memory. While it runs, it occupies the whole GPU.

Implementation
--------------

The whole batch is decoded in one launch, in which the blocks of the kernel stay active and synchronize with each other.
The first LSTM layer is a table lookup for each label, and the prediction network only runs for segments with a new
label. ``Kernels/ParakeetTdtV2GreedyOfflineV1/Decoder.cu`` describes the phases.
