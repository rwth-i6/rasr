CUDA Search
===========

``Search::CudaSearch`` recognizes batches of segments with a search that runs entirely on the GPU, from the encoder
states to the labels. It trades flexibility for speed: a *search kernel* contains one model structure and one search
setup.

Use the :ref:`SearchV2 <SearchV2 Framework>` algorithms to develop and tune a recognizer, since they combine label
scorers and search parameters freely. Use a search kernel to deploy a setup that doesn't change any more.

There are two kinds of kernels:

* **Handwritten kernels** are CUDA code in RASR for one model and one search setup. They are the fastest option. Their
  settings are part of the code and can't be configured.
* **Exported graphs** (``exported-graph``) run a model and search logic that were written in PyTorch and exported by the
  user as a CUDA graph. They work for other models without changes in RASR.

.. contents::
   :local:
   :depth: 1

Handwritten kernels
-------------------

The detail page of each kernel lists all settings that are coded into it.

.. list-table::
   :header-rows: 1

   * - Kernel
     - Model
     - Search
     - Mode
   * - :doc:`cohere-transcribe-2.0_greedy-en_offline_v1`
     - Cohere Transcribe 2 (English)
     - greedy, no language model
     - offline
   * - :doc:`granite-5.0-turboctc_greedy_offline_v1`
     - IBM Granite Speech 5.0 470M TurboCTC (multilingual)
     - greedy, no language model
     - offline
   * - :doc:`parakeet-tdt-v2_greedy_offline_v1`
     - NVIDIA Parakeet TDT 0.6B v2 (English)
     - greedy, no language model
     - offline
   * - :doc:`qwen3-asr-0.6b_greedy-en_offline_v1`
     - Qwen3-ASR 0.6B (English)
     - greedy, no external language model
     - offline

.. toctree::
   :hidden:

   cohere-transcribe-2.0_greedy-en_offline_v1
   granite-5.0-turboctc_greedy_offline_v1
   parakeet-tdt-v2_greedy_offline_v1
   qwen3-asr-0.6b_greedy-en_offline_v1

Deprecated kernels
^^^^^^^^^^^^^^^^^^

None.

CUDA Search configuration
-------------------------

.. list-table::
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``kernel``
     -
     - Name of a handwritten kernel including its version, or ``exported-graph``
   * - ``model-file``
     -
     - Handwritten kernels: weights of the search part of the model as ``safetensors`` file. Exported graphs: directory
       with the exported package.
   * - ``max-segments``
     - 1024
     - Handwritten kernels: maximum number of segments in a batch. Exported graphs have a fixed batch size.
   * - ``max-segment-frames``
     - 500
     - Handwritten kernels: maximum number of encoder frames of a segment. The GPU memory for the largest possible batch
       is allocated at the start.
   * - ``use-graph``
     - true
     - Exported graphs: ``false`` launches each step from the CPU, which is only useful for profiling

The labels of the kernel are the lemma ids of the lexicon, so the lexicon has to list the labels in the order of the
model. A lemma for blank is only needed if other labels follow it, as in Granite.

Handwritten kernels need a build with ``MODULE_CUDA`` for GPUs with compute capability 8.0 (Ampere) or higher, exported
graphs need ``MODULE_TORCH``. Kernels run on CUDA device 0.

CUDA Search from Python
-----------------------

.. code-block:: python

   import librasr

   config = librasr.Configuration()
   config.set("*.lexicon.file", "vocab-text:vocab.txt")
   config.set("*.search-algorithm.kernel", "parakeet-tdt-v2_greedy_offline_v1")
   config.set("*.search-algorithm.model-file", "search.safetensors")
   search = librasr.BatchedSearchAlgorithm(config)

   # float32 tensor of shape [B, T, F], in which the first lengths[i] frames belong to segment i
   segments = search.add_segments(encoder_states, lengths)
   search.decode_step()  # Decodes all complete segments as one batch
   for segment in segments:
       print(search.get_current_best_traceback(segment))
       search.remove_segment(segment)

Encoder states in memory of CUDA device 0 are used in place. All others are copied to the GPU.

Segments can also be added one by one with ``add_segment``, ``put_features`` and ``signal_no_more_features``, for example if
their encoder states come from different batches. ``add_segments`` is faster for many segments.

Segments must be complete before they are decoded, and only the single best result is available. The end time of a word is
the frame after the one in which its label was found. For encoder-decoder models and speech language models, it is the
position of the label instead, starting with 1. The acoustic score of each word is the score of the whole segment, or 0 if
the kernel doesn't compute scores.

Versions of handwritten kernels
-------------------------------

Kernels are named ``<model>_<search>_<mode>_v<version>``. A released version stays as it is:

* Every change that can alter labels, times, scores or the format of the weights gets a new version. The old one stays
  available and moves to the deprecated kernels if it shouldn't be used any more.
* A version can become faster if its results stay identical.
* The kernels share ``Kernels/BuildingBlocks.cuh``, ``Kernels/TransformerBlocks.cuh`` and ``Kernels/Resources.cuh``. After a
  change there, the results of all kernels have to be compared with the previous ones on real data, in addition to the unit
  tests, which allow for rounding errors.

Adding a handwritten kernel
---------------------------

#. Implement ``Search::CudaSearchKernel`` in its own directory below ``src/Search/CudaSearch/Kernels``. CUDA files must
   not include headers of RASR, since ``nvcc`` doesn't support C++23.
#. Add its name to ``createCudaSearchKernel``.
#. Add a unit test that compares it with an independent implementation of the search or with labels that are known
   by construction.
#. Add a detail page here with the coded settings, the supported GPUs, the format of the weights, the measured speed and
   accuracy, and the differences to the original implementation.
