SearchV2 Framework
===================

``SearchV2`` is RASR's newer decoding framework for neural, end-to-end style recognizers (CTC, neural transducer,
Attention encoder-decoder, Speech LLM, ...). It replaces the acoustic feature scoring of the classic
:ref:`Decoder` (``Search::SearchAlgorithm`` + ``Mm::FeatureScorer``) with a self-contained
:ref:`label scorer <SearchV2 Label Scorers>` abstraction, so the search algorithm itself no longer needs to know
from which model topology the scores come from.

This page describes ``SearchV2`` from a user's perspective: which search algorithms and label scorers are available, how to
configure them, and how to wire them into an Flf network or a ``librasr`` Python session.

.. contents::
   :local:
   :depth: 2

Overview
--------

``SearchV2`` and the classic ``Search`` framework can both be present in the same RASR build. They are selected
per use case, not globally.

* **Classic search** (``Search::SearchAlgorithm``, mostly ``AdvancedTreeSearch``) drives the search with
  acoustic scores from a ``Mm::FeatureScorer`` (GMMs, hybrid NN/HMM). It is used by the :ref:`recognizer` Flf node
  and by the ``speech-recognizer`` binary. A ``Mm::FeatureScorer`` scores purely from the acoustic feature vector
  of the current frame, independent of hypothesis history. The same feature always yields the same score for a
  given HMM state, regardless of which hypothesis reaches it.
* **SearchV2** (``Search::SearchAlgorithmV2``) drives the search by pulling scores directly from one or more
  :ref:`label scorers <SearchV2 Label Scorers>` (typically wrapping an ONNX model). It is used by the
  :ref:`recognizer-v2` Flf node and by the ``librasr`` Python bindings. Unlike a ``Mm::FeatureScorer``, an
  ``Nn::LabelScorer`` is context-aware. Each hypothesis carries its own scoring context (e.g. label history or a
  hidden state), which is extended as the hypothesis grows and forwarded during the search, so the same (acoustic)
  input can score differently depending on the hypothesis it is scored for.

Use ``SearchV2`` if your acoustic/language model is a neural end-to-end model (CTC, transducer, attention
encoder-decoder).
Use the classic search for GMM or hybrid NN/HMM systems, or when you need one of the more specialized classic
searches (WFST-based search, linear search, ...).

Both frameworks produce the same kind of output (a single-best traceback and/or an Flf word lattice), so
downstream lattice processing (rescoring, CTM writing, ...) works the same way regardless of which search
produced the lattice.

The ``SearchV2`` framework is intentionally kept simple. Instead of one large monolithic search implementation with
many different configuration options, it contains smaller, more specialized search algorithms for different use-cases
and various label scorers for different models.

Core workflow
-------------

Every ``SearchV2`` algorithm implements the ``Search::SearchAlgorithmV2`` interface and is driven the same way,
whether it is invoked by the :ref:`recognizer-v2` node or by Python:

#. Determine which parts of a :ref:`Model Combination <Common component configuration>` the algorithm needs
   (lexicon, state tying and transition model from the acoustic model, language model, label scorer(s)) and
   construct them accordingly.
#. Signal the start of a new segment/utterance.
#. Feed feature vectors one at a time, or in chunks, as they become available.
#. Optionally trigger explicit decoding steps and query intermediate ("streaming") results.
#. Signal the end of the segment, which finalizes the search for all fed features.
#. Retrieve the final result, either as a single-best traceback or as a word lattice.

Since features are pushed in and results are pulled out independently, the same algorithm implementation can
be used both for offline/batch decoding and for online/streaming decoding, without any change to
configuration.

Search algorithms
-----------------

Five search algorithms are currently implemented on top of ``SearchV2``. Which one to pick depends on the type of
model and vocabulary you use:

* ``lexiconfree-timesync-beam-search``: time-synchronous decoding, no pronunciation lexicon required. Typical
  use case: CTC / neural monotonic transducer models, and greedy decoding of standard (non-monotonic) transducer models.
* ``lexiconfree-labelsync-beam-search``: label-synchronous decoding, no pronunciation lexicon required. Typical
  use case: attention encoder-decoder (AED) models and Speech LLMs.
* ``lexiconfree-rnnt-timesync-beam-search``: time-synchronous decoding, no pronunciation lexicon required, for
  standard (non-monotonic) RNN-T/Transducer models where more than one non-blank label may be emitted per input
  timestep.
* ``tree-timesync-beam-search``: time-synchronous decoding over a pronunciation lexicon search tree, with a
  word-level language model. The topology of the tree itself (HMM, CTC, RNA, ...) is a separate choice,
  see :ref:`Search tree types` below.
* ``tree-labelsync-beam-search``: label-synchronous counterpart to ``tree-timesync-beam-search``, decoding over
  a pronunciation lexicon search tree built with the ``aed`` tree builder, with a word-level language model.

The "lexiconfree" searches technically still require a lexicon containing the output vocabulary. However, they do
not build a pronunciation search tree or apply a word-level transition model. For details on the lexicon,
see :ref:`Lexicon requirements`.
The "tree" searches (also called lexicon-constrained) build a prefix tree from the pronunciation lexicon
and additionally scores a language model at word ends.

Lexicon requirements
^^^^^^^^^^^^^^^^^^^^^

Even though the "lexiconfree" searches do not build a lexical prefix tree, a lexicon is still required.
Each lemma in the lexicon is treated as one output label and the lemma's index in the lexicon must match the
corresponding output index of the label scorer (e.g. the softmax index of a CTC/transducer/AED model).
``blank-label-index``, ``silence-label-index`` and ``sentence-end-label-index`` (see below) are likewise resolved
from the lexicon: ``blank-label-index`` from the lemma marked ``special="blank"``, ``silence-label-index`` from
``special="silence"``, and ``sentence-end-label-index`` from ``special="sentence-end"``/``"sentence-boundary"``.

There are two ways to provide such a lexicon:

* A full Bliss XML lexicon. Here it is the responsibility of whoever writes the lexicon to declare the phoneme
  inventory and the lemma list in the same order, so that the Nth lemma corresponds to the Nth phoneme/output label
  -- this correspondence is *not* verified at runtime, so a mismatch will silently produce wrong labels rather than
  an error. For example, a minimal 3-label lexicon (labels ``A``, ``B``, ``C``, at output indices 0, 1, 2 respectively)
  looks like this:

  .. code-block:: xml

      <?xml version="1.0" ?>
      <lexicon>
        <phoneme-inventory>
          <phoneme>
            <symbol>A</symbol>
            <variation>none</variation>
          </phoneme>
          <phoneme>
            <symbol>B</symbol>
            <variation>none</variation>
          </phoneme>
          <phoneme>
            <symbol>C</symbol>
            <variation>none</variation>
          </phoneme>
        </phoneme-inventory>
        <lemma>
          <orth>A</orth>
          <phon>A</phon>
        </lemma>
        <lemma>
          <orth>B</orth>
          <phon>B</phon>
        </lemma>
        <lemma>
          <orth>C</orth>
          <phon>C</phon>
        </lemma>
      </lexicon>

* A plain vocabulary text file, one label per line, selected via a format qualifier on the lexicon ``file``
  parameter:

  .. code-block:: ini

      [*.lexicon]
      file = vocab-text:/path/to/labels.txt

  (``vocab-txt:`` is accepted as an equivalent qualifier.) This format was built specifically for lexicon-free
  searches: the phoneme inventory and the lemma list are both constructed from the same line-ordered list, so the
  Nth line always becomes both the Nth phoneme and the Nth lemma. The label-index/lemma-index correspondence is
  therefore guaranteed automatically, with no risk of the two getting out of sync. ``labels.txt`` for the same
  3-label vocabulary as above would simply be:

  .. code-block:: text

      A
      B
      C

  Every line becomes a lemma that is its own evaluation and syntactic token, i.e. a word, like a lemma of an XML
  lexicon without ``<eval>`` or ``<synt>``. Special lemmata and non-words are set with parameters of the lexicon:

  .. code-block:: ini

      [*.lexicon]
      file                         = vocab-text:/path/to/labels.txt
      special-lemma-blank          = <blank>
      special-lemma-sentence-end   = </s>
      empty-eval-tokens            = <blank> </s>

  ``special-lemma-blank``, ``special-lemma-silence``, ``special-lemma-unknown``, ``special-lemma-sentence-begin``,
  ``special-lemma-sentence-end`` and ``special-lemma-sentence-boundary`` each name the label of that special lemma, so
  ``blank-label-index``, ``silence-label-index`` and ``sentence-end-label-index`` can be inferred from the lexicon.
  ``special-lemma-nonword`` lists the labels that are special lemma ``nonword`` (e.g. noise), see
  :ref:`Transition types and presets`.
  ``empty-eval-tokens`` and ``empty-synt-tokens`` list labels that get an empty evaluation or syntactic token
  sequence, like ``<eval/>`` and ``<synt/>`` in an XML lexicon. A special lemma is still a word, so list the blank and
  the sentence end in ``empty-eval-tokens`` too; otherwise they count as words, e.g. in n-best lists and CTM output. A
  label that is not in the file is an error.

The "tree" searches, in contrast, always need a full pronunciation lexicon (the ``xml`` format). They build the
prefix search tree directly from its pronunciations, so the ``vocab-text``/``vocab-txt`` format is not suitable
for them.

Selecting an algorithm
^^^^^^^^^^^^^^^^^^^^^^^

The search algorithm is selected with the ``type`` parameter under the ``search-algorithm`` configuration selector:

.. code-block:: ini

    [*.search-algorithm]
    type = lexiconfree-timesync-beam-search
    ; other options: lexiconfree-labelsync-beam-search, lexiconfree-rnnt-timesync-beam-search,
    ; tree-timesync-beam-search, tree-labelsync-beam-search

If unset, ``type`` defaults to ``lexiconfree-timesync-beam-search``.

All parameters shown in the sections below are relative to that same ``search-algorithm`` selector, e.g. the
full path of ``max-beam-size`` is ``*.search-algorithm.max-beam-size``.

lexiconfree-timesync-beam-search
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A simple time-synchronous beam search without a pronunciation lexicon, word-level language model or transition model.
Intended for open-vocabulary decoding with CTC and neural transducer style or similar models. Supports
an optional blank label (for CTC/transducer) and optional silence and sentence-end labels.

Standard (non-monotonic) transducers, whose label scorer has ``vertical-label-transition = true``, can only be decoded
greedily, i.e. with ``max-beam-size = 1``. Each search step extends every hypothesis by one label, but only a blank
moves it to the next frame, so the hypotheses in the beam are at different frames. Pruning then compares hypotheses
that have scored different numbers of frames, and a hypothesis that has reached the last available frame is dropped
as long as any other one can still be extended. There is also no limit on the number of labels per frame. For beam
search over standard transducers use :ref:`lexiconfree-rnnt-timesync-beam-search`.

* ``max-beam-size`` (int list): maximum number of hypotheses kept in the beam. Pruning is applied after every
  label scorer in the pipeline (see :ref:`Multiple label scorers and per-stage parameters`). No default -- required,
  with exactly one value per configured label scorer, fewer values than label scorers is an error.
* ``score-threshold`` (float list): prune hypotheses whose score is worse than the current best by more than
  this amount. Also applied once per label scorer. Default: unset, i.e. no score-based pruning is applied.
* ``max-extensions-per-hyp`` (int): maximum number of extensions created per hypothesis. Only the labels with the best
  scores of the first label scorer are extended. This saves time for large vocabularies if only ``max-beam-size``
  pruning and no ``score-threshold`` is used. Has no effect if the first label scorer does not provide dense scores.
  Default: the first ``max-beam-size`` if the first ``score-threshold`` is unset, otherwise no limit. With
  ``enable-histogram-pruning = false``, the default does not change the best hypotheses and their scores. With
  histogram pruning, the kept set can shift slightly, because the histogram range depends on all extensions. With a
  single label scorer, lattices can become sparser, because extensions that would only have been recombined into
  surviving hypotheses are not created.
* ``num-histogram-bins`` (int): number of bins used for histogram pruning (minor effect on results/speed). Default ``100``.
* ``enable-histogram-pruning`` (bool): if true, ``max-beam-size``-pruning is approximated via histogram pruning, which
  may keep slightly fewer hypotheses. If false, exactly the ``max-beam-size`` best hypotheses are kept. Default ``true``.
* ``blank-label-index`` (int): lexicon index of the blank label. Inferred automatically from a lemma with
  ``special="blank"`` if present; if neither is set, blank handling is disabled. Default: disabled.
* ``silence-label-index`` (int): lexicon index of the silence label, inferred from ``special="silence"`` if unset.
  Default: disabled.
* ``sentence-end-label-index`` (int): lexicon index of the sentence-end label, inferred from
  ``special="sentence-end"``/``special="sentence-boundary"`` if unset. Default: disabled.
* ``collapse-repeated-labels`` (bool): collapse repeated emission of the same label into a single output.
  If enabled, a run of *immediately consecutive* frames repeating the same label is scored as a single ``label-loop``
  transition and collapses into one output symbol. If disabled, each frame is instead scored as its own
  ``label-to-label`` transition and produces a separate output symbol. A blank/silence frame in between always keeps
  two occurrences separate either way. Since this changes which transition type gets scored, it matters for any label
  scorer that scores ``label-loop``/``label-to-label`` differently (e.g. a :ref:`transition` label scorer's
  ``label-loop-score`` only applies to repeats when this is enabled, see :ref:`Transition types and presets`).
  Default ``false``.

  Example: per-frame labels ``A A A B B B A`` (blank omitted) become ``A B A`` when enabled, or stay
  ``A A A B B B A`` when disabled.
* ``recombination-mode`` (``on``/``off``): recombine hypotheses that share the same label scorer state
  (keeping only the best), like word-history recombination in the classic search. Turning this off lets
  redundant hypotheses survive in the beam instead of being merged (possibly wasting beam capacity that could otherwise
  go to more diverse hypotheses), in exchange for saving the cost of the recombination check itself. Only worth
  disabling if recombination would rarely/never trigger anyway (e.g. with a full alignment-level scoring
  context) or if the check itself is the bottleneck (e.g. large vocabulary with score-pruning disabled, so many
  extension candidates need to be compared). Default ``on``.
* ``cache-cleanup-interval`` (int): interval (in search steps) after which cached buffered inputs that are no
  longer needed get freed. Default ``10``.
* ``maximum-stable-delay`` (int): if set, prune hypotheses so that the output older than this many frames can't
  change any more, see :ref:`Maximum-stable-delay pruning`. Useful for low-latency streaming output.
  Default: disabled (unbounded).
* ``maximum-stable-delay-pruning-interval`` (int): how often (in search steps) the above pruning is applied. Default ``10``.

In the traceback, a label item ends one frame after the frame its label scorers report for it. If the previous item
was scored at the same frame (e.g. vertical label transitions of a transducer), both end at the same time, i.e. the
later one has zero length.

Order of operations for one time-synchronous decoding step, assuming two label scorers ``L_1`` and ``L_2`` with
``max-beam-size = b_1 b_2`` and ``score-threshold = s_1 s_2``:

#. From the current beam, create one extension candidate for each hypothesis and vocab token (excluding sentence-end),
   limited to the best ``max-extensions-per-hyp`` tokens per hypothesis according to ``L_1``.
#. Add the ``L_1`` score contribution for each extension.
#. Prune extensions with score-threshold ``s_1`` and max-beam-size ``b_1``.
#. Add the ``L_2`` score contribution to the surviving extensions.
#. Prune extensions with score-threshold ``s_2``.
#. Recombine equivalent hypotheses (if ``recombination-mode = on``).
#. Prune hypotheses with max-beam-size ``b_2``.


Example config:

.. code-block:: ini

    [*.search-algorithm]
    type                     = lexiconfree-timesync-beam-search
    max-beam-size            = 5000
    score-threshold          = 14.0
    blank-label-index        = 0
    collapse-repeated-labels = true
    recombination-mode       = on

lexiconfree-labelsync-beam-search
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A label-synchronous beam search, again without a pronunciation lexicon, word-level language model or
transition model. Hypotheses are terminated by an explicit sentence-end symbol rather than by running out of
input frames. Its main purpose is open-vocabulary search with attention encoder-decoder (AED) or similar
models.

* ``max-beam-size`` (int list), ``num-histogram-bins`` (int), ``enable-histogram-pruning`` (bool), ``recombination-mode``,
  ``cache-cleanup-interval``: same meaning as for ``lexiconfree-timesync-beam-search`` above.
* ``score-threshold`` (float list): same meaning as for ``lexiconfree-timesync-beam-search`` above. Always
  expressed in un-normalized score units, regardless of ``length-norm-scale``. When comparing hypotheses of
  different lengths (e.g. active vs. already-terminated ones), the threshold is converted into the equivalent
  length-normalized-score gap using the current best hypothesis's length.
* ``max-extensions-per-hyp`` (int): same meaning and default as for ``lexiconfree-timesync-beam-search`` above, but
  for the extensions of each active hypothesis. With ``pruning-strategy-type = separate``, the sentence-end extension is
  always created in addition, because terminated extensions are pruned in their own pool.
* ``sentence-end-label-index`` (int): lexicon index of the sentence-end label that terminates a hypothesis.
  Inferred from ``special="sentence-end"``/``special="sentence-boundary"`` if unset.
* ``length-norm-scale`` (float): exponent for length normalization; scaled scores are computed as
  ``score / length^length-norm-scale``. Default ``0.0`` (no normalization). If set, ``score-threshold`` is
  applied to the un-normalized score before normalization.
* ``max-labels-per-timestep`` (float): maximum number of emitted labels per input timestep (as consumed via
  ``putFeature``/``putFeatures``), used to bound hypothesis length relative to the input length. Default ``1.0``.
* ``pruning-strategy-type`` (enum): controls pruning of active and terminated extension candidates/hypotheses.
  ``joint`` keeps active and terminated items in one pruning pool. ``separate`` uses separate pools: active items
  are pruned against the overall best item, terminated items against the best terminated item, and max-beam-size
  limits are applied per pool. ``separate`` requires a finite final ``score-threshold``. Default ``joint``.
  Two consequences of ``separate`` worth planning for:

  * Because every max-beam-size limit is applied per pool, the beam (and each intermediate extension list) can
    hold up to twice ``max-beam-size`` items, so decoding is correspondingly slower at an unchanged setting.
  * Because terminated hypotheses can no longer displace active ones, the search no longer ends by the beam
    filling up with terminated hypotheses; it ends once ``score-threshold`` retires the last active hypothesis
    (or at the ``max-labels-per-timestep`` cap). A loose ``score-threshold`` therefore runs considerably longer
    than in ``joint`` mode, and an unset one is rejected for this reason.

  With ``length-norm-scale = 0`` (the default), ``separate`` compares the two pools by raw accumulated score,
  which favors early terminated hypotheses; the algorithm warns about this combination at startup.

Order of operations for one label-synchronous decoding step, assuming two label scorers ``L_1`` and ``L_2`` with
``max-beam-size = b_1 b_2`` and ``score-threshold = s_1 s_2``:

#. From the current beam, create one extension candidate for each active hypothesis and vocab token, limited to the
   best ``max-extensions-per-hyp`` tokens per hypothesis according to ``L_1``.
#. Add the ``L_1`` score contribution for each extension.
#. Prune extensions with score-threshold ``s_1`` and max-beam-size ``b_1`` according to ``pruning-strategy-type``.
#. Add the ``L_2`` score contribution to the surviving extensions.
#. Prune extensions with score-threshold ``s_2`` according to ``pruning-strategy-type``.
#. Add surviving extensions to the next beam, together with hypotheses that were already terminated.
#. Prune active and terminated hypotheses with score-threshold ``s_2`` according to ``pruning-strategy-type``.
#. Recombine equivalent hypotheses (if ``recombination-mode = on``).
#. Prune hypotheses with max-beam-size ``b_2`` according to ``pruning-strategy-type``.

Example config:

.. code-block:: ini

    [*.search-algorithm]
    type                    = lexiconfree-labelsync-beam-search
    max-beam-size           = 50
    score-threshold         = 5.0
    length-norm-scale       = 1.0
    pruning-strategy-type   = separate
    max-labels-per-timestep = 1.2

lexiconfree-rnnt-timesync-beam-search
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A time-synchronous beam search without a pronunciation lexicon, word-level language model or transition model,
for standard (non-monotonic) RNN-T/Transducer models. Unlike ``lexiconfree-timesync-beam-search``, a hypothesis
can emit more than one non-blank label within the same input timestep, so the search has an inner loop within
each timestep: a hypothesis keeps being extended with further non-blank labels until it emits blank (finishing
it for that timestep) or the per-timestep label limit is reached.

* ``max-beam-size`` (int list), ``score-threshold`` (float list), ``num-histogram-bins``,
  ``enable-histogram-pruning``: same meaning as for ``lexiconfree-timesync-beam-search`` above.
* ``length-norm-scale`` (float): same meaning as for ``lexiconfree-labelsync-beam-search`` above.
  Only the beam pruning done at the end of each timestep (across that timestep's finished hypotheses)
  uses the length-normalized score, together with the last label scorer's ``score-threshold``;
  pruning within a timestep's inner loop always uses the raw, un-normalized score.
* ``max-labels-per-timeframe`` (int): maximum number of non-blank labels a hypothesis may emit within a single
  input timestep, before it is forced to finish that timestep with blank. Default ``10``.
* ``blank-label-index`` (int): same meaning and inference as for ``lexiconfree-timesync-beam-search`` above,
  except blank is not optional here -- this algorithm cannot function without a blank label.
* ``sentence-end-label-index`` (int): same meaning and inference as for ``lexiconfree-timesync-beam-search``
  above. Unlike ``lexiconfree-labelsync-beam-search``, sentence-end here is scored inline like any other
  vocabulary token and does not stop a hypothesis from being extended further -- reaching it only sets a
  per-hypothesis flag, consulted by ``sentence-end-fall-back`` at the very end of the segment.
* ``sentence-end-fall-back`` (bool): only relevant if ``sentence-end-label-index`` is set. If no hypothesis has
  emitted sentence-end by the end of the segment, controls what happens instead of failing: keep the beam as-is
  if enabled, or produce an empty hypothesis if disabled. Default ``true``.
* ``recombination-mode`` (``off``/``sum``/``viterbi``): whether hypotheses that reach the same label scorer
  state get recombined into one instead of surviving the beam separately, and how their scores are combined if
  so. ``sum`` also requires the same output token history and merges scores via log-sum-exp. ``viterbi`` ignores
  history and just keeps the better-scoring path. ``off`` disables recombination entirely. Default ``sum``.
* ``cache-cleanup-interval``, ``maximum-stable-delay``, ``maximum-stable-delay-pruning-interval``: same meaning
  and defaults as for
  ``lexiconfree-timesync-beam-search`` above.

In the ``stepwise-statistics`` channel (see :ref:`Logging channels`), each ``search-step-stats`` record contains
one ``symbol-step-stats`` record per iteration of the inner loop.

Like the other ``SearchV2`` algorithms, this one supports more than one label scorer at once (see
:ref:`Multiple label scorers and per-stage parameters`), applied one after another within each symbol step with
intermediate ``score-threshold``/``max-beam-size`` pruning in between. The blank extensions (one per active
hypothesis) are the exception: they are not pruned after the first label scorer, only from the second onward.

Every configured label scorer should have ``vertical-label-transition = true`` set (where that parameter is
available, e.g. :ref:`fixed-context-onnx`), so that its internal notion of time only advances on blank.
The search itself has no way to enforce or check this, it just takes each label scorer's reported time as-is
for a hypothesis's traceback timestamp. A label item ends at the frame it was emitted in, a blank item ends one
frame later since blank consumes that frame. Blank is treated as pause in maximum-stable-delay pruning, which
requires a lemma for it in the lexicon.

Order of operations for one time-synchronous decoding step, assuming two label scorers ``L_1`` and ``L_2`` with
``max-beam-size = b_1 b_2`` and ``score-threshold = s_1 s_2``:

#. Start the timestep with the beam from the previous timestep as the active hypotheses.
#. Repeat, until either no active hypotheses remain or ``max-labels-per-timeframe`` non-blank labels have been
   emitted within this timestep:

   #. Score all active hypotheses with ``L_1``.
   #. Extend each active hypothesis with blank. Add the ``L_2`` score contribution to these blank extensions,
      add the results to this timestep's pool of finished hypotheses, and recombine equivalent ones (unless
      ``recombination-mode = off``).
   #. Extend each active hypothesis with every non-blank vocabulary token and prune the results with
      score-threshold ``s_1`` and max-beam-size ``b_1``.
   #. Add the ``L_2`` score contribution to the surviving non-blank extensions and prune them with
      score-threshold ``s_2``.
   #. Prune the surviving extensions with max-beam-size ``b_2`` (also dropping any that could no longer beat the
      ``b_2``-th best finished hypothesis collected so far) to become the active hypotheses for the next
      iteration of this loop.
#. Prune this timestep's finished hypotheses with score-threshold ``s_2`` and max-beam-size ``b_2``, both applied
   to the length-normalized score.
#. The result becomes the beam for the next timestep.

Example config:

.. code-block:: ini

    [*.search-algorithm]
    type                     = lexiconfree-rnnt-timesync-beam-search
    max-beam-size            = 32
    score-threshold          = 14.0
    blank-label-index        = 0
    max-labels-per-timeframe = 10

tree-timesync-beam-search
^^^^^^^^^^^^^^^^^^^^^^^^^^

A time-synchronous beam search that decodes over a prefix tree built from the pronunciation lexicon. Similar
in structure to the classic tree search, but scored via label scorer(s) instead of a feature scorer. A
language model score is added at word ends, to disable it, don't set a file or type for the LM and set its scale
to ``0.0``. Note that leaving ``type`` unset does not mean no language model is used, RASR then still defaults
to a zerogram LM (uniform probability over the vocabulary), so ``scale = 0.0`` is what actually silences its
contribution to the score. Within-word and word-end hypotheses are pruned separately.

This algorithm requires a lexicon, an acoustic model (used only to build the search tree, i.e. for allophones
and state tying, not for scoring) and a language model, in addition to the label scorer(s).

* ``max-beam-size`` (int list): maximum number of *within-word* hypotheses in the beam, one value per label
  scorer. No default -- required, same as for ``lexiconfree-timesync-beam-search`` above.
* ``max-word-end-beam-size`` (int): maximum number of *word-end* hypotheses kept. If unset, word-end
  hypotheses are pruned together with within-word hypotheses using the same global beam. Default: unset.
* ``score-threshold`` (float list): score-based pruning of *within-word* hypotheses, one value per label scorer.
  Default: unset, i.e. no score-based pruning is applied.
* ``word-end-score-threshold`` (float): score-based pruning of *word-end* hypotheses, relative to
  ``score-threshold``. If unset, word-end hypotheses use global score pruning. Default: unset.
* ``num-histogram-bins`` (int): see above. Default ``100``.
* ``enable-histogram-pruning`` (bool): see above. Also applies to ``max-word-end-beam-size``. Default ``true``.
* ``collapse-repeated-labels`` (bool): same meaning as above, but keep the search tree topology in mind: a
  label can only "loop" where the tree actually has a matching self-loop edge for it (controlled by
  ``tree-builder-type`` and the ``allow-label-loop`` parameter, see :ref:`Search tree types`), without one there is
  nothing to collapse. When enabled, it also blocks a hypothesis from starting a new word with the same
  (non-blank/silence) label the previous word just ended on, since a tree cannot represent that as a within-word
  loop. Default ``false``.
* ``sentence-end-fall-back`` (bool): if no active word-end hypothesis exists at the end of a segment (i.e. every
  surviving hypothesis is still mid-word), controls what happens instead of failing. If enabled, each
  within-word hypothesis falls back to its last completed word, discarding the incomplete final word. If
  disabled, an empty hypothesis is produced instead. Default ``true``.
* ``lm-lookahead`` (bool): turn LM lookahead on/off, see :ref:`LM lookahead` below for details. Default ``false``.
* ``separate-lookahead-lm`` (bool): use a separate LM for the lookahead instead of reusing ``language-model``.
  Default ``false``.
* ``sparse-lm-lookahead`` (bool): use sparse instead of dense lookahead tables. Default ``true``.
* ``recombination-mode``, ``cache-cleanup-interval``,
  ``maximum-stable-delay``, ``maximum-stable-delay-pruning-interval``: same meaning as for
  ``lexiconfree-timesync-beam-search`` above.
* ``tree-builder-type`` (enum): which tree builder is used to construct the search tree from the lexicon and
  acoustic model: ``ctc``, ``rna``, ``aed`` or ``hmm`` (``classic-hmm`` and ``minimized-hmm`` only work for
  ``Search`` and are not compatible with ``SearchV2``). Choose the one matching your model's topology.
  See :ref:`Search tree types` below for a full description of each. **This must always be set explicitly**:
  the code-level default when unset is ``minimized-hmm``, which is not compatible with ``SearchV2`` (see below).

Order of operations for one time-synchronous decoding step, assuming two label scorers ``L_1`` and ``L_2`` with
``max-beam-size = b_1 b_2``, ``score-threshold = s_1 s_2``, ``max-word-end-beam-size = b_w`` and
``word-end-score-threshold = s_w``:

#. From the current beam, create one within-word extension candidate for each hypothesis and search-tree successor.
#. Add the ``L_1`` score contribution for each within-word extension.
#. Prune within-word extensions with score-threshold ``s_1`` and max-beam-size ``b_1``.
#. Add the ``L_2`` score contribution to the surviving within-word extensions.
#. Prune within-word extensions with score-threshold ``s_2``.
#. Recombine equivalent within-word hypotheses (if ``recombination-mode = on``).
#. Prune within-word hypotheses with max-beam-size ``b_2``.
#. Create word-end extension candidates from the surviving within-word hypotheses that reached a tree exit.
#. Add LM scores and word-exit label scorer contributions.
#. Prune word-end extensions with score-threshold ``s_w``.
#. Recombine equivalent word-end hypotheses (if ``recombination-mode = on``).
#. Prune word-end hypotheses with max-beam-size ``b_w``.
#. Add surviving word-end hypotheses to the pruned within-word beam.

If ``lm-lookahead`` is enabled, an approximate LM lookahead score (see :ref:`LM lookahead` below) is added to
each within-word extension's score right after step 2 (the ``L_1`` contribution), so it participates in every
within-word pruning decision (steps 3-5). It is subtracted again from the score before word-end
extensions are built (step 8 onward), so it never becomes part of a hypothesis's actual accumulated score or of
the final output score.

Example config:

.. code-block:: ini

    [*.search-algorithm]
    type                     = tree-timesync-beam-search
    max-beam-size            = 5000
    max-word-end-beam-size   = 200
    score-threshold          = 14.0
    word-end-score-threshold = 0.5
    tree-builder-type        = ctc

    [*.lexicon]
    file                     = /path/to/lexicon.xml.gz

    [*.acoustic-model]
    ; allophones / state-tying configuration, see "Common component configuration"

    [*.language-model]
    type                     = ARPA
    file                     = /path/to/lm.gz
    scale                    = 1.5

The search tree can be cached on disk so that subsequent runs with the same lexicon/acoustic-model configuration
start up faster. This is however not automatic, no cache file is configured by default. To enable it, point the
``search-network.cache-archive`` selector (``global-cache`` by default) at a real file:

.. code-block:: ini

    [*.global-cache]
    file = /path/to/tree-cache.bin

See :ref:`Memory mapped archives` in :doc:`architecture` for this generic RASR caching mechanism.

LM lookahead
"""""""""""""

Optionally prunes within-word hypotheses using an approximate LM score computed per search-tree node (the best
LM score among all words whose pronunciation passes through that node), rather than only reacting to the real
LM score once a hypothesis reaches the next word end. This is the same ``Search::LanguageModelLookahead``
mechanism used by the classic search. The score is added only for within-word pruning, never to the actual/final
hypothesis score.

By default (``separate-lookahead-lm = false``) the lookahead reuses ``language-model``, or that LM's own
dedicated lookahead component if it has one (e.g. a ``combine`` LM's ``lookahead-lm`` sub-selector, see
:doc:`language_model`). Set ``separate-lookahead-lm = true`` to configure a distinct LM under its own
``lookahead-lm`` selector instead:

.. code-block:: ini

    [*.search-algorithm]
    lm-lookahead           = true
    separate-lookahead-lm  = true

    [*.search-algorithm.lookahead-lm]
    type                   = ARPA
    file                   = /path/to/small_lookahead_lm.gz
    scale                  = 1.5

The lookahead LM should be an n-gram backing-off LM: ``sparse-lm-lookahead`` (build sparse hash-based tables
instead of dense arrays, which is cheaper when most continuations of a history back off anyway, e.g. large vocabulary
with a high LM order) requires one and is silently disabled otherwise. More generally, whenever a hypothesis'
tree node has no scored table entry (sparse table miss or a history truncated by ``history-limit``), the
lookahead falls back to the LM's next-shorter history, adding that LM's back-off penalty, until a scored entry
is found.

**Further reading**

* S. Ortmanns and H. Ney. Look-ahead techniques for fast beam search (https://doi.org/10.1006/csla.1999.0131).
  Computer Speech & Language, 14(1):15-32, January 2000.
* D. Nolden, H. Ney, and R. Schlüter. Exploiting sparseness of backing-off language models for efficient look-ahead
  in LVCSR (https://doi.org/10.1109/ICASSP.2011.5947400). In IEEE International Conference on Acoustics, Speech and
  Signal Processing (ICASSP), pages 4684-4687, Prague, Czech Republic, May 2011.

Lookahead table construction is configured under a nested ``lm-lookahead`` selector, e.g.
``*.search-algorithm.lm-lookahead.history-limit``:

* ``history-limit`` (int): lookahead history length; ``-1`` for unlimited. Default ``-1``.
* ``network-cutoff`` (int): maximum search-tree depth covered by the lookahead. Default: unbounded.
* ``minimum-representation`` (int): minimum number of tree states one lookahead table entry must cover. Default ``1``.
* ``cache-size-low`` / ``cache-size-high`` (int): number of lookahead tables kept before inactive ones start
  being reused, respectively deleted. Default ``3500`` / ``4500``.
* ``consider-pronunciation-score`` (bool): factor the pronunciation score into the lookahead. Default ``true``.
* ``sparse-threshold`` (float): build a sparse table if the fraction of nodes with a real (non-back-off) score
  would be below this. Default ``0.5``.
* ``sparse-threshold-expectation-based`` (bool): estimate that fraction from previously built tables for
  similarly-sized histories instead of measuring it exactly. Default ``true``.
* ``sparse-hash-size-factor`` / ``sparse-hash-size-resize-at-fill`` (float): initial size (as a multiple of the
  expected entry count) / resize load factor of a sparse table's hash map. Default ``1.8`` / ``0.75``.
* ``lm-lookahead-scale`` (float): extra log-linear scale applied only to the lookahead score, on top of the
  lookahead LM's own ``scale``. Default ``1.0``.
* ``cache-archive`` (string): selector of the memory-mapped archive (see :ref:`Memory mapped archives` in
  :doc:`architecture`) used to cache lookahead tables across runs. Default ``global-cache``.

.. code-block:: ini

    [*.search-algorithm.lm-lookahead]
    history-limit    = 1
    network-cutoff   = 30
    sparse-threshold = 0.4

tree-labelsync-beam-search
^^^^^^^^^^^^^^^^^^^^^^^^^^

A label-synchronous beam search that decodes over a prefix tree built from the pronunciation lexicon, similar
in structure to ``tree-timesync-beam-search``, but terminating hypotheses via an explicit sentence-end symbol
rather than by running out of input frames -- the label-synchronous counterpart to
``tree-timesync-beam-search``, analogous to how ``lexiconfree-labelsync-beam-search`` relates to
``lexiconfree-timesync-beam-search``. Intended for AED models decoding over a closed/lexicon-constrained
vocabulary. The search tree should be built with the ``aed`` tree builder (see :ref:`Search tree types`), since
attention encoder-decoder models do not produce the frame-synchronous blank/loop structure the other tree
topologies are built for.

The language model is used just as for the timesync version. The sentence-end label index is derived from the
lexicon's ``special="sentence-end"``/``"sentence-boundary"`` lemma (which must have exactly one phoneme in its
pronunciation) rather than being configurable as a separate parameter, so that it stays consistent with the label
index used for the search tree itself.

* ``max-beam-size``, ``max-word-end-beam-size``, ``word-end-score-threshold``, ``num-histogram-bins``,
  ``enable-histogram-pruning``, ``sentence-end-fall-back``, ``recombination-mode``, ``cache-cleanup-interval``:
  same meaning and defaults as for ``tree-timesync-beam-search`` above.
* ``score-threshold``: same meaning as for ``tree-timesync-beam-search`` above. Also interacts with
  ``length-norm-scale`` the same way as for ``lexiconfree-labelsync-beam-search`` above -- always expressed in
  un-normalized score units.
* ``length-norm-scale``, ``max-labels-per-timestep``: same meaning and defaults as for
  ``lexiconfree-labelsync-beam-search`` above.
* ``pruning-strategy-type``: same choices, default and caveats as for ``lexiconfree-labelsync-beam-search``
  above (including the requirement of a finite final ``score-threshold`` for ``separate``), applied to
  word-end pruning and to final score and max-beam pruning of the beam. Within-word extensions are always
  pruned jointly: a within-word extension to the sentence-end label has not received its sentence-end LM score
  yet, so it is directly comparable to the other within-word extensions of the same step.
* ``tree-builder-type`` (enum): the same shared parameter as for ``tree-timesync-beam-search`` (see
  :ref:`Search tree types`). Should always be set to ``aed`` for this algorithm; the other tree topologies are
  built around blank/loop transitions this algorithm does not use.

Order of operations for one label-synchronous decoding step, assuming two label scorers ``L_1`` and ``L_2`` with
``max-beam-size = b_1 b_2``, ``score-threshold = s_1 s_2``, ``max-word-end-beam-size = b_w`` and
``word-end-score-threshold = s_w``:

#. From active hypotheses in the current beam, create one within-word extension candidate for each search-tree successor.
#. Add the ``L_1`` score contribution for each within-word extension.
#. Prune within-word extensions with score-threshold ``s_1`` and max-beam-size ``b_1``.
#. Add the ``L_2`` score contribution to the surviving within-word extensions.
#. Prune within-word extensions with score-threshold ``s_2``.
#. Add surviving within-word extensions to the next beam, together with hypotheses that were already terminated.
#. Create word-end extension candidates from the surviving within-word hypotheses that reached a tree exit.
#. Add LM scores and word-exit label scorer contributions for active hypotheses; add sentence-end LM scores for
   sentence-end hypotheses.
#. Prune word-end extensions with score-threshold ``s_w`` and max-beam-size ``b_w`` according to
   ``pruning-strategy-type``.
#. Add surviving word-end extensions to the next beam.
#. Prune active and terminated hypotheses with score-threshold ``s_2`` according to ``pruning-strategy-type``.
#. Recombine equivalent hypotheses (if ``recombination-mode = on``).
#. Prune hypotheses with max-beam-size ``b_2`` according to ``pruning-strategy-type``.

.. code-block:: ini

    [*.search-algorithm]
    type                     = tree-labelsync-beam-search
    max-beam-size            = 50
    max-word-end-beam-size   = 20
    score-threshold          = 5.0
    word-end-score-threshold = 0.5
    pruning-strategy-type    = separate
    length-norm-scale        = 1.0
    tree-builder-type        = aed

    [*.lexicon]
    file                     = /path/to/lexicon.xml.gz

    [*.acoustic-model]
    ; allophones / state-tying configuration, see "Common component configuration"

    [*.language-model]
    type                     = ARPA
    file                     = /path/to/lm.gz
    scale                    = 0.8

The same tree caching considerations as for ``tree-timesync-beam-search`` above apply here as well.

Search tree types
^^^^^^^^^^^^^^^^^

``tree-builder-type`` controls which internal tree builder assembles the search tree that
``tree-timesync-beam-search`` decodes over. This is independent of the label scorer(s) you use -- it only
determines the *shape* of the tree (whether/how blank and repeated-label loops are modeled, whether
context-dependent triphones are built, etc.), so it must match the alignment topology your model and label
scorer(s) actually produce.

``classic-hmm`` and ``minimized-hmm`` are also valid ``tree-builder-type`` choices, but they are not compatible
with ``SearchV2`` -- they build the full/minimized cross-word triphone HMM tree used by the classic
``Search::SearchAlgorithm``/``AdvancedTreeSearch`` and its ``Mm::FeatureScorer``-based scoring, so they are not
listed below. Note that ``minimized-hmm``/``previousBehavior`` is still the code-level default when
``tree-builder-type`` is left unset, so it must always be set explicitly to one of the options below for
``tree-timesync-beam-search``/``tree-labelsync-beam-search``.

* ``ctc``: builds a tree without any cross-word context, with an explicit blank state after every label and
  self-loops on both label and blank states, matching CTC's frame-wise blank/label-repetition topology. Each
  label state also has a direct transition to the next label state, skipping the blank state in between (except
  between two identical consecutive labels when ``force-blank-between-repeated-labels`` is enabled), so passing
  through blank between two different labels is optional rather than mandatory. Sub-parameters (read from the
  same ``search-algorithm`` configuration):

  * ``allow-label-loop`` (bool): allow a label to repeat via a self-loop. Default ``true``.
  * ``allow-blank-loop`` (bool): allow blank to repeat via a self-loop, both on the blank states inside words
    and on the state of the blank lemma between words. Default ``true``. The search never starts a new blank
    lemma directly after a blank exit, so a sequence of blank frames between words is always one single blank
    lemma in the result. Consequently, disabling this parameter also means that blank can't appear on two
    consecutive frames between words.
  * ``force-blank-between-repeated-labels`` (bool): require a blank between two identical consecutive labels
    (only takes effect if ``allow-label-loop`` is disabled). Default ``true``.
* ``rna``: a variant of the ``ctc`` tree builder tailored to RNA/monotonic-transducer topology, i.e. exactly
  one output per input frame with no free label repetition. Same blank-skip transitions and sub-parameters as
  ``ctc``, but with different defaults: ``allow-label-loop`` and ``force-blank-between-repeated-labels`` both
  default to ``false``.
* ``aed``: builds a plain per-phoneme tree with no blank state and no label/blank self-loops at all, since
  attention encoder-decoder models do not produce a frame-synchronous alignment with blank/loop symbols the way
  CTC/transducer models do. Use this for AED label scorers when decoding over a closed vocabulary with
  ``tree-labelsync-beam-search``.
* ``hmm``: builds a tree supporting optional diphone (not triphone) cross-word context, without minimization and
  without skip-transitions. Cross-word context is applied per phoneme, not tree-wide: only phonemes marked
  context-dependent in the lexicon's phoneme inventory get a coarticulated root state and thus cross-word
  diphone modeling; phonemes marked context-independent use the plain context-independent root and get no
  cross-word context at all. A lighter-weight option for GMM or hybrid NN/HMM acoustic models when full triphone
  modeling isn't needed. Sub-parameter: ``add-ci-transitions`` (bool, default ``false``) -- insert context-independent
  acoustic transitions between words, useful for non-fluid (isolated-word-like) speech even when the acoustic
  model was trained on fluent speech. Warning: this tree builder is currently experimental and has not been fully
  tested; some edge cases or input configurations may not be handled correctly yet.

Maximum-stable-delay pruning
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In streaming, the stable prefix is the longest partial traceback that is shared by all ongoing hypotheses in search.
This means that regardless of how the search process develops in the future, the stable prefix won't change anymore.

``maximum-stable-delay`` pruning bounds how much the stable prefix can lag behind the current search step:
The pruning runs every ``maximum-stable-delay-pruning-interval`` steps. After ``t`` decoded frames, the cutoff is
``c = t + 1 - maximum-stable-delay`` and the goal is to make sure that the stable partial traceback ends at ``c``
or later. It is implemented by ``lexiconfree-timesync-beam-search``, ``lexiconfree-rnnt-timesync-beam-search``,
``tree-timesync-beam-search`` and the classic ``advanced-tree-search``.

1. **Reference:** the best hypothesis which has a lemma ending at ``c`` or later in its traceback or is currently
   in a pause (i.e. blank/silence segment). The earliest such lemma in the traceback is taken as the pruning root.
2. **Pruning:** every hypothesis that does not also have this pruning root in its traceback is pruned. This guarantees
   that the pruning root becomes stable.
3. **Pause splitting:** for every hypothesis that has a pause starting before ``c`` which is ending after ``c`` or still
   ongoing: this pause is split into two parts; before and after ``c``. Thus, if the reference contains such a pause,
   the partial pause up to ``c`` becomes the pruning root and all hypotheses that share the same partial pause are kept.
   The split is only cosmetic; it has no score contributions of its own. The score of the whole pause is attributed
   to the remaining part. Only ``lexiconfree-timesync-beam-search``, ``lexiconfree-rnnt-timesync-beam-search`` and
   ``tree-timesync-beam-search`` split pauses.

Consequences:

* A hypothesis in a word that started before the cutoff and still hasn't ended yet doesn't contain a valid pruning root
  after the cutoff. Thus, it can't be the reference and is pruned, even if it is the best one. So ``maximum-stable-delay``
  effectively limits the length of words and should be larger than the longest expected word.
* Pauses are not limited this way since a stable partial pause can be split off.
* If no hypothesis exist that fulfills the conditions for being the reference, we take the last finished word of the
  current best hypothesis as pruning root and a warning is logged. The delay is exceeded in that case.

The following examples all use ``maximum-stable-delay = 5`` after 14 decoded frames, i.e. ``c = 10``. Hypotheses
are listed from best to worst. Items are written as ``word[start, end)``, ``…`` marks an item that hasn't ended yet,
``?`` a word that isn't finished yet and ``pause`` a blank or silence segment.

**Example 1: regular words.** The pruning root is a word ending after the cutoff:

.. code-block:: text

    hyp  traceback                          decision
    A    hello[0,6) world[6,12) ?[12,…)     reference: best hypothesis with a word ending at c or later
    B    hello[0,6) world[6,12) pause[12,…) kept: shares the pruning root
    C    hello[0,6) word[6,11) ?[11,…)      pruned: different word
    D    hello[0,6) world[6,13) ?[13,…)     pruned: same word with a different end time is a different traceback item
    E    yellow[0,6) world[6,12) ?[12,…)    pruned: different word earlier in the traceback

* Pruning root: ``world[6,12)``
* Common prefix after the pruning: ``hello[0,6) world[6,12)``

**Example 2: pause splitting.** The reference is in a pause that started before the cutoff; the pause is split at ``c``:

.. code-block:: text

    hyp  traceback                                     decision
    A    hello[0,5)  pause[5,10) pause[10, …)          reference: best hypothesis, in a pause
    B    hello[0,5)  pause[5,10) pause[10,14)          kept: same partial pause up to c
    C    hello[0,5)  pause[5,10) pause[10,12) ?[12,…)  kept: same partial pause up to c
    D    hello[0,5)  pause[5,8)  ?[8,…)                pruned: pause ended before c
    E    yellow[0,5) pause[5,…)                        pruned: different word earlier in the traceback
    F    hello[0,5)  ?[5,…)                            pruned: no pause after hello

* Pruning root: ``pause[5,10)``
* Common prefix after the pruning: ``hello[0,5) pause[5,10)``

**Example 3: no reference.** No hypothesis has a lemma ending at ``c`` or later or is in a pause:

.. code-block:: text

    hyp  traceback                          decision
    A    hello[0,5) ?[5,…)                  best hypothesis, in a word since before c
    B    hello[0,5) pause[5,7) ?[7,…)       kept: has the pruning root
    C    yellow[0,4) ?[4,…)                 pruned: doesn't share the pruning root

* Pruning root: ``hello[0,5)``, the last finished word of the best hypothesis, and a warning is logged
* Common prefix after the pruning: ``hello[0,5)``, which ends before ``c``, so the delay is exceeded

Multiple label scorers and per-stage parameters
------------------------------------------------

All new search algorithms can use more than one label scorer at once (e.g. an acoustic model scorer plus a separate
language model scorer), applied one after another with pruning in between. The number of label scorers is set
independently via ``num-label-scorers`` (see below); ``max-beam-size`` and ``score-threshold`` then take one
value **per label scorer**, separated by whitespace, applied in the same order the label scorers are scored:

.. code-block:: ini

    [*.search-algorithm]
    max-beam-size   = 2400 1200
    score-threshold = 20.0 14.0

Here the beam is pruned to 2400 hypotheses (with a score threshold of 20.0) after the first label scorer, and
further pruned to 1200 hypotheses (score threshold 14.0) after the second. The values are *not* repeated across
stages. ``max-beam-size`` must have exactly one value per label scorer -- fewer values than label scorers is an
error, more is just a warning about unused trailing values. ``score-threshold`` is more lenient, any label scorer
stage without a corresponding value gets no score-threshold pruning at all (rather than reusing the last given value).
With a single label scorer, a single value is of course sufficient for both parameters.

.. _SearchV2 Label Scorers:

Label scorers
--------------

Instead of a ``Mm::FeatureScorer``, ``SearchV2`` algorithms obtain scores from one or more ``Nn::LabelScorer``
instances, configured under the ``label-scorer`` selector (or ``label-scorer-1``, ``label-scorer-2``, ... if
``num-label-scorers`` is greater than one):

.. code-block:: ini

    [*.search-algorithm]
    num-label-scorers = 1

    [*.search-algorithm.label-scorer]
    type              = state-managed-onnx
    scale             = 1.0
    ; further label-scorer specific parameters, e.g. ONNX model file, I/O tensor names, ...

Every label scorer constructed this way (whatever its ``type``) is automatically wrapped in an
``Nn::ScaledLabelScorer``, so a log-linear ``scale`` (float, default ``1.0``) is always available as a
parameter on the same selector, e.g. ``*.search-algorithm.label-scorer.scale``.

Scores are negative log-probabilities (i.e. costs), the same convention as the AM/LM scores in the classic
search: lower is better, and a hypothesis's total score is the sum of the (scaled) scores of everything that
contributed to it. A model producing log-probabilities directly (e.g. a ``log_softmax`` output) therefore needs
its sign flipped before being used as a score -- see ``negate-input`` under :ref:`prior / no-op` below for a
built-in way to do this.

**Sparse scores:** a label scorer can state that only a few labels can follow in a step (e.g. a label scorer that only
allows the next label of a given label sequence): its score view then covers only these labels instead of the whole
vocabulary. Transitions that emit a new label are only possible to a covered label; the transitions without a new label
(blank, label loop and silence), the transitions to nonwords and the sentence end are always possible and are scored by
the label scorer as usual if they are not covered. Like dense scores, the covered scores don't depend on the type of the transition. A dense score
view must cover every label the search scores. If the first label scorer (``label-scorer`` / ``label-scorer-1``) is
sparse, ``lexiconfree-labelsync-beam-search`` and ``lexiconfree-timesync-beam-search`` only create the extensions with
the covered labels (limited by ``max-extensions-per-hyp``) plus these transitions, instead of iterating over the whole
vocabulary. Label scorers of later stages may also be sparse. ``combine`` is sparse if at least one of its sub-scorers
is sparse and all others are sparse or dense; ``scaled`` keeps the view of its sub-scorer.

Built-in label scorer types include:

* ``no-context-onnx``, ``fixed-context-onnx``, ``full-context-onnx``, ``stateful-onnx``,
  ``stateful-transducer-onnx``, ``state-managed-onnx``: forward features (and, depending on type, label
  history/hidden state) through an ONNX model.
* ``prefix-speech-lm-onnx``: speech LLM that is prompted with text prompts and the encoder states before
  decoding.
* ``encoder-decoder`` / ``encoder-only``: wrap a separate encoder (see :ref:`Encoders` below) that
  pre-processes features, combined with a decoder label scorer (or no decoder, for encoder-only models).
* ``ctc-prefix``: wraps a time-synchronous CTC scorer and derives label-synchronous prefix scores from it
  (useful with ``lexiconfree-labelsync-beam-search``).
* ``combine``: log-linearly combines multiple sub-label-scorers into one (e.g. AM + LM), configured via nested
  selectors. However, separate ``num-label-scorers`` stages with pruning in between should usually be preferred
  (see :ref:`combine` below for when this one is actually the better choice).
* ``transition``: returns fixed scores per transition type, useful for e.g. modeling label-loop penalties.
* ``prior`` / ``no-op``: pass through externally computed scores as-is, optionally subtracting a prior.
* ``forced-sequence``: only allows a given label sequence, for (re-)scoring that sequence with the other label scorers.

Label scorer configuration is its own (large) topic. The essential thing to know for ``SearchV2`` is only that
``*.search-algorithm.label-scorer.type`` selects the implementation, and that ``num-label-scorers`` /
``max-beam-size`` / ``score-threshold`` must agree in how many scorers/stages are configured.

The rest of this section describes each built-in label scorer type in more detail.

Transition types and presets
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Every label scorer -- not just :ref:`transition` -- decides, per transition, whether it contributes a score for
it at all. If a transition type is not enabled for a given label scorer, that scorer is simply skipped for
extensions of that type, as if it contributed a score of ``0.0``. This is what lets e.g. a label scorer for an
acoustic model stay silent at word-end transitions while a label scorer for a language model stays silent at
within-word transitions, without either needing to know about the other.

Recognized transition types, grouped by the state the transition originates from:

* from a regular label:

  * ``label-to-label``, ``label-loop``, ``label-to-blank``, ``label-to-silence``, ``label-to-nonword``

* from blank:

  * ``blank-to-label``, ``blank-loop``, ``blank-to-nonword``

* from silence:

  * ``silence-to-label``, ``silence-loop``, ``silence-to-nonword``

* from a nonword:

  * ``nonword-to-label``, ``nonword-loop``, ``nonword-to-blank``, ``nonword-to-silence``, ``nonword-to-nonword``

* at the start of a segment, when there is no previous label yet:

  * ``initial-label``, ``initial-blank``, ``initial-silence``, ``initial-nonword``

* at a word/segment boundary:

  * ``word-exit``, ``nonword-exit``, ``silence-exit``, ``blank-exit``, ``sentence-end``

Nonwords are the labels of the lemmas marked as special lemma ``nonword``, e.g. noise or hesitations. Several lemmas
can be nonwords (``<lemma special="nonword">`` in an XML lexicon, ``special-lemma-nonword`` for a ``vocab-text``
lexicon). In the lexicon-free searches, the label of a nonword lemma is its lemma index. In the tree searches, like for
silence, it is the first state of the first phoneme of its first pronunciation. The nonword transition types behave
like the corresponding label transitions: the label scorers treat them like a label (history, time), a repeated nonword
is a ``nonword-loop`` only where a repeated label would be a ``label-loop``, a nonword counts towards the hypothesis
length, and every preset below that enables a label transition also enables the corresponding nonword transition. So
without separate settings for them, the results are the same as if the nonwords were regular labels (the
:ref:`transition` label scorer also scores them like the corresponding label transitions by default). They only allow
scoring them separately, e.g. with a ``transition`` label scorer.

Which of these are enabled for a given label scorer is controlled by two parameters available on every label
scorer:

* ``transition-preset`` (``none``/``all``/``ctc``/``transducer``/``aed``/``lm``/``hmm``): selects a predefined
  set of enabled transition types, see below. Default depends on the label scorer type.
* ``extra-transition-types`` (comma-separated list of transition type names): additional transition types
  enabled on top of the preset. Default: unset, i.e. no additional types.

There is no way to *remove* individual types from a preset -- to enable an arbitrary custom set, set
``transition-preset = none`` and list the exact set of types via ``extra-transition-types`` instead.

Available presets and the transition types each of them enables:

* ``ctc``: ``label-to-label``, ``label-loop``, ``label-to-blank``, ``blank-to-label``, ``blank-loop``,
  ``initial-label``, ``initial-blank``, ``label-to-nonword``, ``blank-to-nonword``, ``nonword-to-label``,
  ``nonword-to-blank``, ``nonword-to-nonword``, ``nonword-loop``, ``initial-nonword``.
* ``transducer``: ``label-to-label``, ``label-to-blank``, ``blank-to-label``, ``blank-loop``, ``initial-label``,
  ``initial-blank``, ``label-to-nonword``, ``blank-to-nonword``, ``nonword-to-label``, ``nonword-to-blank``,
  ``nonword-to-nonword``, ``initial-nonword``.
* ``lm`` / ``aed``: ``label-to-label``, ``blank-to-label``, ``initial-label``, ``sentence-end``, ``label-to-nonword``,
  ``blank-to-nonword``, ``nonword-to-label``, ``nonword-to-nonword``, ``initial-nonword``.
* ``hmm``: ``label-to-label``, ``label-loop``, ``label-to-silence``, ``silence-to-label``, ``silence-loop``,
  ``initial-label``, ``initial-silence``, ``label-to-nonword``, ``silence-to-nonword``, ``nonword-to-label``,
  ``nonword-to-silence``, ``nonword-to-nonword``, ``nonword-loop``, ``initial-nonword``.
* ``all``: every transition type.
* ``none``: no transition types enabled.

Each built-in label scorer type ships with its own default preset, chosen to match how that type is typically
used -- noted in that type's own section below. ``encoder-decoder``/``encoder-only`` are the one exception: they
have no ``transition-preset`` of their own and always report whichever transition types their wrapped
``decoder`` label scorer enables.

ONNX model configuration
^^^^^^^^^^^^^^^^^^^^^^^^^

The ``*-onnx`` label scorers below (and the ``onnx``/``chunked-onnx`` :ref:`encoders <Encoders>` used by
:ref:`encoder-decoder / encoder-only`) all wrap one or more ONNX Runtime sessions and share the same
sub-configuration pattern for each wrapped model, under a model-specific selector (e.g. ``onnx-model`` for the
single-model scorers):

* ``<model>.session.file`` (string): path to the exported ``.onnx`` file. No default -- required.
* ``<model>.session.intra-op-num-threads`` / ``inter-op-num-threads`` (int): ONNX Runtime threading options. Default ``1`` each.
* ``<model>.session.execution-provider-type`` (``cpu``/``cuda``): which execution provider runs the model. Default ``cpu``.
* ``<model>.io-map.<logical-name>`` (string): maps a logical input/output role used internally by the label
  scorer (e.g. ``input-feature``, ``scores``, ``history``, see each scorer below) to the actual tensor name in
  the exported ONNX graph, since exporters rarely produce the same names RASR expects. No default -- required
  for every non-optional input/output of the model.
* ``<model>.session.state-prefix`` (string) / ``<model>.session.remove-prefix-from-key`` (bool): how state
  variables are found in the model's metadata, see :ref:`State variables in the ONNX metadata`. Default
  ``STATE_`` / ``true``.

.. code-block:: ini

    [*.search-algorithm.label-scorer.onnx-model]
    session.file                    = /path/to/model.onnx
    session.intra-op-num-threads    = 4
    session.execution-provider-type = cpu
    io-map.input-feature            = source
    io-map.scores                   = log_softmax

State variables in the ONNX metadata
""""""""""""""""""""""""""""""""""""

Label scorers that carry hidden states from step to step learn from the ONNX model's custom metadata which of its
inputs and outputs hold those states. There are two conventions:

* **State variables**, used by ``state-managed-onnx`` and ``prefix-speech-lm-onnx`` (and by the ``onnx`` and
  ``chunked-onnx`` encoders): each state variable is one metadata entry ``<prefix><input name>`` =
  ``<output name>``, e.g. ``STATE_past_key_0`` = ``present_key_0``, pairing the input that receives the previous
  state with the output that produces the new one. The prefix is ``<model>.session.state-prefix`` (default
  ``STATE_``); metadata keys without it are ignored, so other metadata can coexist. With
  ``<model>.session.remove-prefix-from-key = false`` the whole key is the input name, e.g. ``state-prefix = past_``
  and ``past_key_0`` = ``present_key_0``. The shapes of the states are taken from the model's inputs; which
  dimensions may be dynamic depends on the ``state-manager``: for the ``transformer*`` variants the batch is at
  dimension 0 and exactly one other dimension, the time axis, is dynamic (e.g. ``[B, heads, T, head_dim]``).
* **State names**, used by ``stateful-onnx`` and ``stateful-transducer-onnx``: every input or output tensor that
  holds a state has a metadata entry ``<tensor name>`` = ``<state name>`` in its model. Tensors with the same state
  name are matched up across the state initializer, state updater and scorer, whose local tensor names may differ.
  ``state-prefix`` does not apply here.

no-context-onnx
^^^^^^^^^^^^^^^^

Forwards only the input feature of the current timestep through an ONNX model, without any label history. This
is suitable e.g. for a CTC output layer (linear + log-softmax) that is scored separately from its encoder. If
the CTC output is the *only* output of the model, prefer wrapping encoder and output layer together as a
single ``encoder-only`` label scorer instead.

* ``onnx-model.io-map.input-feature`` : ONNX tensor name that receives the input feature. No default -- required.
* ``onnx-model.io-map.scores`` : ONNX tensor name of the resulting score vector. No default -- required.
* Default :ref:`transition-preset <Transition types and presets>`: ``ctc``.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type                            = no-context-onnx
    onnx-model.session.file         = /path/to/ctc_head.onnx
    onnx-model.io-map.input-feature = source
    onnx-model.io-map.scores        = log_probs

fixed-context-onnx
^^^^^^^^^^^^^^^^^^^^

Forwards some form of acoustic input together with a fixed-size window of previous label-history
tokens through an ONNX model. A typical use case is a neural transducer prediction network with a fixed-size
history instead of a recurrent state. The acoustic input can be given to the model in one of two
ways, depending on which inputs are mapped in the model's ONNX I/O spec (both can also be mapped at once, in
which case the model receives both), or not at all:

* ``input-feature``: only the input feature at the hypothesis' current timestep is fed in, re-selected on every
  scoring call. This works incrementally as features arrive.
* ``encoder-states`` / ``encoder-states-size``: the complete input sequence collected so far is fed in as one
  tensor, optionally together with its length (``encoder-states-size`` can only be mapped together with
  ``encoder-states``). Since this requires the whole sequence, scoring only starts once all
  features of the segment have been passed (i.e. after ``signalNoMoreFeatures``/``finishSegment``), and the
  input buffer is never trimmed. Hypotheses can still only be scored for timesteps that exist in the input sequence.
* neither: the model is history-only, e.g. a feed-forward language model. The features are then neither buffered
  nor waited for, and hypotheses are scored at any timestep. Such a model should use ``transition-preset = lm``.

The acoustic inputs are passed once per batch, with batch dimension 1 (``input-feature`` [1, F],
``encoder-states`` [1, T, E], ``encoder-states-size`` [1]), and are shared by all B histories of the ``history``
input ([B, ``history-length``]).

* ``onnx-model.io-map.input-feature`` / ``encoder-states`` / ``encoder-states-size`` / ``history`` /
  ``scores`` : ONNX tensor names for the respective inputs/outputs. ``history`` and ``scores`` are always
  required, the acoustic inputs are optional.
* ``start-label-index`` (int): label index used to pad the history before any label has been emitted. Default ``0``.
* ``history-length`` (int): number of previous labels kept and passed as history. Default ``1``.
* ``blank-updates-history`` / ``silence-updates-history`` / ``loop-updates-history`` (bool): whether a
  previously emitted blank/silence/repeated (looped) label is pushed into the history, or skipped over. All
  default to ``false`` (i.e. those labels do not update the history).
* ``vertical-label-transition`` (bool): whether non-blank label transitions are "vertical", i.e. do not advance
  the time step (relevant for certain transducer topologies). Should be set to ``true`` when used with
  :ref:`lexiconfree-rnnt-timesync-beam-search`, or for greedy decoding of a standard transducer with
  :ref:`lexiconfree-timesync-beam-search`. Default ``false``.
* ``max-batch-size`` (int): maximum number of histories forwarded through the ONNX model in one call, hypotheses
  beyond this are split into further calls. Default unbounded.
* Default :ref:`transition-preset <Transition types and presets>`: ``transducer``.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type                    = fixed-context-onnx
    history-length          = 1
    loop-updates-history    = true
    onnx-model.session.file = /path/to/transducer_predictor.onnx

full-context-onnx
^^^^^^^^^^^^^^^^^^

Like ``fixed-context-onnx``, but forwards the *entire* label history through the ONNX model instead of a
fixed-size window -- the history is never truncated. The acoustic input can be given to the model in one of two
ways, depending on which inputs are mapped in the model's ONNX I/O spec (both can also be mapped at once, in
which case the model receives both), or not at all:

* ``input-feature``: only the input feature at the hypothesis' current timestep is fed in, re-selected on every
  scoring call. This works incrementally as features arrive.
* ``encoder-states`` / ``encoder-states-size``: the complete input sequence collected so far is fed in as one
  tensor, optionally together with its length (``encoder-states-size`` can only be mapped together with
  ``encoder-states``). Since this requires the whole sequence, scoring only starts once all
  features of the segment have been passed (i.e. after ``signalNoMoreFeatures``/``finishSegment``), and the
  input buffer is never trimmed. Hypotheses can still only be scored for timesteps that exist in the input sequence.
* neither: the model is history-only, e.g. a feed-forward language model. The features are then neither buffered
  nor waited for, and hypotheses are scored at any timestep. Such a model should use ``transition-preset = lm``.

Since histories in a batch generally differ in length, the ``history`` input ([B, L]) is right-padded with label
index ``0`` up to the longest history in the batch, and the mandatory ``history-size`` input ([B]) holds the true
length of each entry, including the initial ``start-label-index``. The model must mask the padding itself, since
``0`` is usually a real label. The acoustic inputs are passed once per batch, with batch dimension 1
(``input-feature`` [1, F], ``encoder-states`` [1, T, E], ``encoder-states-size`` [1]), and are shared by all B
histories of the ``history`` input ([B, L]).

The two input modes belong with different searches. ``encoder-states`` is the usual attention encoder-decoder
setup (cross-attention over all encoder states) and is used with ``lexiconfree-labelsync-beam-search``.
``input-feature`` feeds the encoder state of the hypothesis' current timestep, which is only meaningful when
the timestep advances per frame, i.e. with a time-synchronous search such as ``lexiconfree-timesync-beam-search``.

* ``onnx-model.io-map.input-feature`` / ``encoder-states`` / ``encoder-states-size`` / ``history`` /
  ``history-size`` / ``scores``: ONNX tensor names for the respective inputs/outputs. ``history``,
  ``history-size`` and ``scores`` are always required, the acoustic inputs are optional.
* ``start-label-index`` (int): label index used to seed the very first scoring context, whose history then
  consists of this single label. Default ``0``.
* ``blank-updates-history`` / ``silence-updates-history`` / ``loop-updates-history`` / ``vertical-label-transition``
  / ``max-batch-size``: same meaning and defaults as for ``fixed-context-onnx`` above.
* Default :ref:`transition-preset <Transition types and presets>`: ``aed``.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type                                   = full-context-onnx
    start-label-index                      = 0
    onnx-model.session.file                = /path/to/model.onnx
    onnx-model.io-map.encoder-states       = encoder_states
    onnx-model.io-map.encoder-states-size  = encoder_states_size
    onnx-model.io-map.history              = history
    onnx-model.io-map.history-size         = history_size
    onnx-model.io-map.scores               = scores

stateful-onnx
^^^^^^^^^^^^^^

Scores by forwarding an arbitrary set of *hidden state* tensors (rather than an explicit label-history window)
through ONNX models, and is built from **three** separate ONNX models instead of one:

* a **state initializer** (``state-initializer-model``) that produces the initial hidden state(s) for the first
  step, optionally based on the encoder input sequence;
* a **state updater** (``state-updater-model``) that produces updated hidden state(s) from the previous
  state(s) and the next token;
* a **scorer** (``scorer-model``) that computes scores from the (updated) hidden state(s).

Every hidden state tensor is identified by a *state name* that must appear consistently in the ONNX metadata of
all three models (mapping each model's own input/output tensor name to that shared state name), so the label
scorer can match up state tensors across the three sessions even though their local input/output names differ
(see :ref:`State variables in the ONNX metadata`).
A common use case is an attention encoder-decoder (AED) model with cross-attention over encoder states, or a
stateful (recurrent) language model.

* ``state-initializer-model.*`` / ``state-updater-model.*`` / ``scorer-model.*`` : each following the same
  :ref:`ONNX model configuration` pattern (``session.file``, ``io-map``, ...).
* ``blank-updates-history`` / ``silence-updates-history`` / ``loop-updates-history`` (bool): as above, whether
  the respective label types trigger a state update. Default ``false``.
* ``max-batch-size`` (int): maximum number of hidden states forwarded through the scorer model at once. Default unbounded.
* ``max-cached-score-vectors`` (int): size of an LRU cache mapping scoring contexts to already-computed score
  vectors, to avoid recomputation and bound memory use on very long segments. The same size is used for a second
  cache that maps scoring contexts to their updated hidden states. Default ``10000``.
* Default :ref:`transition-preset <Transition types and presets>`: ``lm``.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type                                 = stateful-onnx
    state-initializer-model.session.file = /path/to/state_init.onnx
    state-updater-model.session.file     = /path/to/state_update.onnx
    scorer-model.session.file            = /path/to/scorer.onnx

stateful-transducer-onnx
^^^^^^^^^^^^^^^^^^^^^^^^^

Transducer counterpart of ``stateful-onnx``: uses the same three ONNX models (state initializer, state updater,
scorer) and the same hidden-state metadata convention (see :ref:`State variables in the ONNX metadata`), but each
scoring context additionally tracks the current time step, and the scorer receives the input feature of that step
alongside the hidden state(s). A typical use case is a neural transducer whose prediction network has unlimited
(recurrent) context, i.e. the counterpart of ``fixed-context-onnx`` without a fixed history window.

Differences to ``stateful-onnx``:

* the **state initializer** takes no inputs (in particular no encoder states), it is run once and its output is
  reused across segments.
* the **state updater** takes only the next ``token`` (plus the hidden state(s)), no encoder states.
* the **scorer** takes the hidden state(s) and the ``input-feature`` of the context's current time step, with
  shape ``[1, F]``. Since all contexts in a scorer batch share the same time step, this single feature row is
  passed for the whole batch, so the model has to broadcast it against the ``[B, *]`` hidden states.

The hidden state is updated lazily. Extending a context with a token only records the token and the state
updater runs (batched) the next time that context is scored.

* ``state-initializer-model.*`` / ``state-updater-model.*`` / ``scorer-model.*`` : as for ``stateful-onnx``.
  Logical I/O names: ``token`` (state updater, required) and ``input-feature`` / ``scores`` (scorer, required).
* ``blank-updates-history`` / ``silence-updates-history`` / ``loop-updates-history`` (bool): whether the
  respective label types are fed to the state updater. Default ``false``.
* ``vertical-label-transition`` (bool): as for ``fixed-context-onnx``, whether non-blank label transitions keep
  the time step instead of advancing it. Default ``false``.
* ``max-batch-size`` (int): maximum number of scoring contexts forwarded through the state updater and scorer
  at once. Default unbounded.
* ``max-cached-score-vectors`` (int): size of the score cache and of the hidden-state cache, as for
  ``stateful-onnx``. Default ``10000``.
* Default :ref:`transition-preset <Transition types and presets>`: ``transducer``.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type                                 = stateful-transducer-onnx
    state-initializer-model.session.file = /path/to/state_init.onnx
    state-updater-model.session.file     = /path/to/state_update.onnx
    state-updater-model.io-map.token     = token
    scorer-model.session.file            = /path/to/scorer.onnx
    scorer-model.io-map.input-feature    = encoder_frame
    scorer-model.io-map.scores           = log_probs

state-managed-onnx
^^^^^^^^^^^^^^^^^^^^

Similar in spirit to ``stateful-onnx`` (ONNX-based, hidden-state driven), but hidden-state bookkeeping across
hypotheses is delegated to a pluggable ``StateManager`` instead of being handled ad hoc. Each scoring context
only stores the state *slice* produced for its most recent token plus a parent pointer, so states form a tree
rather than duplicating the full prefix state per hypothesis -- this is what allows efficient transformer KV
caches (splitting/merging/rebasing state across beam search steps) without quadratic memory growth.

* ``onnx-model.*`` : the single wrapped ONNX model, following the same :ref:`ONNX model configuration` pattern.
  Relevant logical I/O names include ``token``, ``token-length``, ``prefix-length``, ``scores``,
  ``encoder-states`` and ``encoder-states-size`` (the latter two only if the model attends over encoder output
  directly). The hidden states are the state variables declared in the model's metadata, see
  :ref:`State variables in the ONNX metadata`.
* ``state-manager.type`` (``lstm``/``transformer``/``transformer-16bit``/``transformer-8bit``): which state
  representation/caching strategy is used. Use ``lstm`` for simple recurrent states; the ``transformer*``
  variants implement KV-cache tree management, with the ``-16bit``/``-8bit`` variants storing the cache in
  reduced precision to save memory. Default ``lstm``.
* ``state-manager.num-merge-threads`` (int, ``transformer*`` state managers only): number of threads that copy
  the cached states into the batched input tensors before each step, split by state variable. Values above 1
  keep ``num-merge-threads - 1`` threads alive per label scorer. They only run between model calls, so a
  process uses at most ``max(intra-op-num-threads, num-merge-threads)`` cores at a time. Default ``1`` (no
  extra threads).
* ``start-labels`` (int list): initial context/history tokens fed for the very first step. Default: unset,
  i.e. no initial context tokens.
* ``blank-updates-history`` / ``silence-updates-history`` / ``loop-updates-history`` (bool): as above. Default ``false``.
* ``max-batch-size`` (int): maximum number of scoring contexts forwarded through the ONNX model at once. Default unbounded.
* ``max-cached-score-vectors`` (int): size of the score-vector cache, as for ``stateful-onnx``.
* Default :ref:`transition-preset <Transition types and presets>`: ``lm``.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type                    = state-managed-onnx
    onnx-model.session.file = /path/to/aed_decoder.onnx
    state-manager.type      = transformer

prefix-speech-lm-onnx
^^^^^^^^^^^^^^^^^^^^^

Label scorer for speech LLMs (decoder-only LMs conditioned on speech). The LM is first prefilled with the sequence
``[initial prompt tokens, encoder states in LM embedding space, suffix prompt tokens]``, after which the hypothesis
tokens are scored one by one. The encoder states are usually provided by an ``encoder-decoder`` label scorer that
wraps this one as its ``decoder``. Like ``state-managed-onnx``, the KV cache is handled by a ``StateManager``.

Two ONNX models are required:

* ``initializer-model.*`` : prefills the prompt. Logical I/O names: ``initial-prompt``, ``initial-prompt-length``,
  ``encoder-states``, ``encoder-states-size``, ``suffix-prompt``, ``suffix-prompt-length`` (inputs) and
  ``scores`` (output). Everything except ``encoder-states`` and ``scores`` is optional. The state outputs
  are the ones declared as state variables in the step model.
* ``step-model.*`` : extends the cached states by one token. Logical I/O names: ``token``, ``token-length``,
  ``prefix-length`` and ``scores``, plus the state variables declared in its metadata (see
  :ref:`State variables in the ONNX metadata`).

The models have to follow these conventions:

* The state variables are declared in the step model's metadata (see
  :ref:`State variables in the ONNX metadata`); the initializer's metadata is not read.
* In a batch, the past states are left-padded to the longest prefix. ``prefix-length`` (``[B]``) gives the actual
  length of each entry, so the model has to mask the padded positions and use ``prefix-length`` as the position of
  the new token.
* The state outputs of the step model are the past states with the new position appended along the time axis; only
  the last position is kept.
* The initializer outputs the states of the whole prefilled sequence under the step model's state *output* names,
  in the same layout. The length of the prefix is taken from their time axis.
* ``scores`` are negative log-probabilities over the full vocabulary: ``[1, V]`` from the initializer and
  ``[B, 1, V]`` from the step model. Label index and token id are the same.
* ``token`` is ``[B, 1]``, ``token-length`` is ``[B]``, the prompts are ``[1, N]`` with lengths ``[1]``, all
  ``int32``; ``encoder-states`` is ``float`` ``[1, T, D]`` with ``D`` the LM's embedding dimension.
* There is no separate start label: a start token the model expects before the first hypothesis token goes at the
  end of the suffix prompt.

The prompts are given either as text or directly as token ids:

* ``initial-prompt`` / ``suffix-prompt`` (string): text of the prompt fed before/after the encoder states.
  It is tokenized with the tokenizer configured in ``tokenizer.*`` (see :doc:`tokenizer`); the resulting tokens are
  logged. Since RASR configuration values cannot contain newlines, lose leading and trailing whitespace and end at
  ``#`` or ``"``, the escape sequences ``\n``, ``\t``, ``\r``, ``\\`` and ``\xHH`` (a byte in hex, e.g. ``\x20``
  for a blank) are replaced before tokenization. Special tokens written in the text (e.g. ``<|endoftext|>``) are
  only encoded as such with ``tokenizer.encode-special-tokens-as-text = false``.
* ``initial-prompt-labels`` / ``suffix-prompt-labels`` (space-separated token ids, e.g. ``6448 25 220``): token
  ids of the prompt fed before/after the encoder states. Can't be combined with the respective text parameter.
* ``tokenizer.*`` : configuration of the tokenizer, only needed if a text prompt is set. Note that special tokens
  added by the tokenizer itself (e.g. ``add-special-tokens-on-encode`` of the ``huggingface`` tokenizer) are
  inserted into each prompt separately.
* ``state-manager.type`` : as for ``state-managed-onnx``, typically one of the ``transformer*`` variants. ``lstm``
  works for recurrent decoders whose states have no time axis; the step model then can't take ``prefix-length``.
* ``blank-updates-history`` / ``silence-updates-history`` / ``loop-updates-history`` (bool): as above. Default ``false``.
* ``max-batch-size`` (int): maximum number of scoring contexts forwarded through the step model at once. Default unbounded.
* ``max-cached-score-vectors`` (int): size of the score-vector cache, as for ``stateful-onnx``.
* Default :ref:`transition-preset <Transition types and presets>`: ``lm``.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type = encoder-decoder

    [*.search-algorithm.label-scorer.encoder]
    type                    = onnx
    onnx-model.session.file = /path/to/speech_encoder.onnx

    [*.search-algorithm.label-scorer.decoder]
    type                           = prefix-speech-lm-onnx
    initializer-model.session.file = /path/to/llm_prefill.onnx
    step-model.session.file        = /path/to/llm_step.onnx
    state-manager.type             = transformer
    initial-prompt                 = <|im_start|>user\n
    suffix-prompt                  = Transcribe the audio.<|im_end|>\n<|im_start|>assistant\n

    [*.search-algorithm.label-scorer.decoder.tokenizer]
    type                          = huggingface
    tokenizer-file                = /path/to/tokenizer.json
    encode-special-tokens-as-text = false

encoder-decoder / encoder-only
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``encoder-decoder`` is a glue label scorer combining a separate **encoder** (which pre-processes raw input
features into encoded representations, without needing any scoring context) with a **decoder**, which is any
other label scorer from this list (typically ``state-managed-onnx`` or ``stateful-onnx``) that consumes the
encoder output. It automatically handles passing encoder output into the decoder as it becomes available.
``encoder-only`` is the same idea without a "real" decoder: the encoder output *is* the score (wrapped in a
trivial pass-through decoder), used when encoder and output/CTC layer are exported as a single ONNX graph.

* ``encoder.*`` : configuration of the wrapped encoder, see :ref:`Encoders` below.
* ``decoder.*`` : configuration of the wrapped decoder label scorer (``encoder-decoder`` only), same
  parameters as the chosen ``decoder.type`` label scorer.
* No :ref:`transition-preset <Transition types and presets>` of their own -- always report whichever transition
  types the wrapped ``decoder`` label scorer enables.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type                            = encoder-decoder
    encoder.type                    = onnx
    encoder.onnx-model.session.file = /path/to/encoder.onnx
    decoder.type                    = state-managed-onnx
    decoder.onnx-model.session.file = /path/to/decoder.onnx

ctc-prefix
^^^^^^^^^^^

Wraps a time-synchronous CTC scorer (any other label scorer producing per-frame CTC-style scores, e.g.
``no-context-onnx`` or ``encoder-only``) and derives label-*synchronous* prefix scores from it, by summing over
all the time-synchronous CTC alignments consistent with a given label prefix. This lets a CTC model's scores be
used together with a label-synchronous search such as ``lexiconfree-labelsync-beam-search``, e.g. to combine an
AED and a CTC model at the label level. Prefix scores are computed as in algorithm 2 of "Hybrid CTC/Attention
Architecture for End-to-End Speech Recognition" (Watanabe et al., 2017).

* ``blank-label-index`` (int): index of the blank label in the wrapped CTC scorer's vocabulary. Default ``0``,
  but should always be set explicitly to match your vocabulary.
* ``vocab-size`` (int): number of labels in the wrapped CTC scorer's vocabulary. Default ``0``, but must be set
  explicitly -- a default of ``0`` produces a degenerate, empty score matrix.
* ``label-scorer.*`` : configuration of the wrapped time-synchronous CTC label scorer (nested selector), most likely
  :ref:`no-context-onnx`, configured the same way as under a top-level ``label-scorer`` selector.
* Default :ref:`transition-preset <Transition types and presets>`: ``lm``.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type                                 = ctc-prefix
    blank-label-index                    = 0
    vocab-size                           = 5000
    label-scorer.type                    = no-context-onnx
    label-scorer.onnx-model.session.file = /path/to/ctc_head.onnx

combine
^^^^^^^^

Log-linearly combines multiple sub-label-scorers into a single one, assuming all sub-scorers share the same
label alphabet: ``combined_score = sum_i(score_i * scale_i)``. The combined timeframe is the maximum over the
sub-scorers' timeframes. In this way, one can log-linearly combine e.g. an acoustic model scorer and a
neural language model scorer inside one label-scorer "stage" (as opposed to using two separate
``num-label-scorers`` stages with pruning in between).

Every sub-scorer here is evaluated for every hypothesis before any pruning happens, whereas separate stages
(see :ref:`Multiple label scorers and per-stage parameters`) let cheaper/more-informative scorers prune the beam
before the remaining, potentially more expensive, scorers run at all. ``combine`` is worth it mainly when pruning
after a single sub-scorer would discard hypotheses that only look bad in isolation but are fine once the other
sub-scorer's score is factored in.

* ``num-scorers`` (int): number of sub-scorers to combine. Default ``1``.
* ``scorer-<i>.*`` (for ``i`` from ``1`` to ``num-scorers``): configuration of the ``i``-th sub-scorer,
  including its own ``type``.
* ``scorer-<i>.scale`` (float): log-linear weight of the ``i``-th sub-scorer's score. This is just the same
  implicit ``scale`` parameter every label scorer has (see :ref:`SearchV2 Label Scorers` above), applied here
  once per sub-scorer since each ``scorer-<i>`` is itself a full label scorer. Default ``1.0``.
* Default :ref:`transition-preset <Transition types and presets>`: ``all``.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type                             = combine
    num-scorers                      = 2
    scorer-1.type                    = state-managed-onnx
    scorer-1.scale                   = 1.0
    scorer-1.onnx-model.session.file = /path/to/am.onnx
    scorer-2.type                    = state-managed-onnx
    scorer-2.scale                   = 0.3
    scorer-2.onnx-model.session.file = /path/to/lm.onnx

transition
^^^^^^^^^^^

Returns a fixed, configured score for each transition type, independent of any input features or label
history. Useful to model e.g. label-loop penalties or blank/word/sentence-end exit penalties analogous to HMM
transition penalties, without needing a model to produce them. See :ref:`Transition types and presets` above for
the full list of recognized types.

* ``<transition-type>-score`` (float): fixed score for the given transition type, e.g. ``label-loop-score``.
  Any transition type not explicitly set defaults to a score of ``0.0``, except the nonword transition types, which
  default to the score of the corresponding label transition (``label-to-nonword``, ``nonword-to-label`` and
  ``nonword-to-nonword`` to ``label-to-label``, ``blank-to-nonword`` to ``blank-to-label``, ``silence-to-nonword`` to
  ``silence-to-label``, ``nonword-to-blank`` to ``label-to-blank``, ``nonword-to-silence`` to ``label-to-silence``,
  ``nonword-loop`` to ``label-loop`` and ``initial-nonword`` to ``initial-label``).
* Default :ref:`transition-preset <Transition types and presets>`: ``all``.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type             = transition
    label-loop-score = 3.0
    blank-loop-score = 3.0
    word-exit-score  = 5.0

prior / no-op
^^^^^^^^^^^^^^

Both assume the input features passed to the label scorer are *already finished* score vectors (e.g. output of
a log-softmax layer computed elsewhere, such as in a Flow network or transmitted externally via the Python
bindings) and simply return the score at the current step rather than running any model.

``no-op`` passes these scores through completely unchanged.

``prior`` additionally supports negating the input
and/or subtracting a prior from it, which is useful e.g. to convert posteriors into (pseudo-)likelihoods:

* ``negate-input`` (bool): negate the incoming scores before further processing. Default ``false``.
* ``prior-file`` (string): path to a prior file (same format/mechanism as the acoustic model prior, see
  :doc:`common_config`). Default: unset (empty path). Since ``priori-scale`` defaults to a nonzero value, leaving
  this unset does *not* by itself disable the prior -- set ``priori-scale = 0.0`` explicitly to disable it without
  providing a file.
* ``priori-scale`` (float): log-linear scale applied to the prior before subtracting it from the score. Default ``1.0``.
* Default :ref:`transition-preset <Transition types and presets>` (both ``no-op`` and ``prior``): ``ctc``.

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type         = prior
    negate-input = true
    prior-file   = /path/to/prior.xml
    priori-scale = 0.3

forced-sequence
^^^^^^^^^^^^^^^

Only allows one given label sequence, the label scorer counterpart of the ``cheating-segment`` word LM: transitions
that emit a label (``label-to-label``, ``blank-to-label``, ``silence-to-label``, ``nonword-to-label``,
``initial-label``) get score 0 if the label is the next label of the target sequence and ``infinity-score`` otherwise.
The ``sentence-end`` transition gets score 0 only after the whole target sequence. All other transitions (blank, loops,
silence, :ref:`nonwords <Transition types and presets>`, word exits) don't emit a label of the target sequence and get
score 0, so e.g. noise is allowed anywhere between the target labels. Except for the target sequence, no inputs are
needed.

Together with other label scorers, the search can then only follow the target sequence, and the score of the
resulting hypothesis is the score that the other label scorers assign to this sequence. This allows scoring given
label sequences with exactly the models and computations of the search, e.g. for rescoring or for comparing
candidate outputs.

The target sequence (label indices, without sentence end and nonwords) is set per segment from Python via
``ForcedSequenceLabelScorer.set_target_sequence`` before the features of the segment are passed (e.g. before
``recognize_segment``). It is kept until it is replaced. Alternatively, ``ForcedSequenceLabelScorer.set_target_text``
sets it from a text, tokenized with the :doc:`tokenizer <tokenizer>` configured in the ``tokenizer`` sub-component of
the label scorer, whose token ids must be the label indices.

The output length limits of the search must allow the whole target sequence. In the time-synchronous searches:

* The forced score is the score of the best alignment of the target sequence that the search finds within its beam
  (e.g. for CTC, a Viterbi-like score, not the sum over all alignments).
* Only the ``sentence-end`` transition enforces that the whole target sequence is emitted, so a sentence end must be
  configured (``sentence-end-label-index`` or a sentence-end lemma in the lexicon). Otherwise a hypothesis that
  emitted only a prefix of the target sequence can be the result.
* If no hypothesis can emit the whole target sequence (e.g. not enough frames), there is no error and the result is an
  incomplete sequence, whose score is not necessarily infinite. Compare the labels of the result with the target sequence
  to detect this.

Parameters:

* ``infinity-score`` (float): score of labels that deviate from the target sequence. Default: the maximal score value,
  which counts as infinite, independent of the ``scale`` of the label scorer. With a finite value, deviating labels are
  possible at this cost, but not if the label scorer is the first stage of ``lexiconfree-timesync-beam-search`` or
  ``lexiconfree-labelsync-beam-search``, as these only consider the next label of the target sequence because of its
  sparse scores.
* ``tokenizer`` (sub-component, optional): tokenizer for ``set_target_text``, see :doc:`tokenizer`. Only created if
  ``tokenizer.type`` is set.
* Default :ref:`transition-preset <Transition types and presets>`: ``all``.

It provides :ref:`sparse scores <Label scorers>` (only the next label of the target sequence), so
``lexiconfree-timesync-beam-search`` and ``lexiconfree-labelsync-beam-search`` only create the extensions with this
label instead of iterating over the whole vocabulary. It is most efficient as the first of several label scorer stages
as the following label scorers then only read out the scores of these extensions. The other searches
(``lexiconfree-rnnt-timesync-beam-search`` and the tree searches) don't restrict their candidates to the sparse view
and keep the extensions with infinite score unless a ``score-threshold`` is set. There, a large but finite
``score-threshold`` on the first stage prunes the other labels right away. It must be larger than the score
differences between the hypotheses, because the time-synchronous searches keep several alignments of the target
sequence in the beam (a threshold of 0 would only keep the currently best one).

As the first stage, the ``max-beam-size`` of that stage must be large enough not to prune at all. All allowed
extensions get score 0 there, so its pruning only depends on the scores of the base hypotheses and can drop the best
alignment before the following stages score it. The number of allowed extensions is at most the beam size times the
extensions per hypothesis (e.g. for CTC the next target label, blank and the label loop, plus the nonwords):

.. code-block:: ini

    [*.search-algorithm]
    num-label-scorers = 2
    max-beam-size     = 1000 16

    [*.search-algorithm.label-scorer-1]
    type = forced-sequence

    [*.search-algorithm.label-scorer-2]
    type = state-managed-onnx
    ; ...

.. code-block:: python

    search = librasr.SearchAlgorithm(config)
    forced_scorer = search.model_combination().label_scorer(0).label_scorer()
    forced_scorer.set_target_sequence([17, 4, 230])
    traceback = search.recognize_segment(features)

Encoders
--------

The encoder is its own class (``Nn::Encoder``), separate from ``Nn::LabelScorer``. The
:ref:`encoder-decoder / encoder-only` label scorer types each construct their own ``Nn::Encoder`` instance,
configured under the ``encoder`` sub-selector. Common to every encoder type:

* ``encoder.type`` (enum): which encoder implementation to use, see the subsections below. Default ``onnx``.
* ``encoder.inputs-per-output`` (int): number of input features consumed per encoder output frame (e.g. for a
  subsampling encoder). ``0`` infers this at runtime. Default ``0``.
* ``encoder.input-step-size`` (int): shift in input features between consecutive encoder outputs; ``0`` copies
  the value from ``inputs-per-output``. Default ``0``.

onnx encoder
^^^^^^^^^^^^

Forwards the full input sequence through a single ONNX model in one call.

* ``encoder.onnx-model.*`` : the encoder's ONNX model, following the same :ref:`ONNX model configuration`
  pattern as the ``*-onnx`` label scorers.

.. code-block:: ini

    [*.search-algorithm.label-scorer.encoder]
    type                    = onnx
    onnx-model.session.file = /path/to/encoder.onnx

chunked-onnx encoder
^^^^^^^^^^^^^^^^^^^^

Like ``onnx``, but splits the input into overlapping chunks forwarded through the encoder separately, useful
to bound memory/latency for long or streaming inputs.

* ``encoder.onnx-model.*`` : as for ``onnx``.
* ``encoder.chunk-size`` / ``step-size`` (int, in input features): size of and shift between consecutive
  chunks. Default ``1`` each.
* ``encoder.left-padding`` / ``right-padding`` (int): additional context padded onto each chunk on either side.
  Default ``0`` each.
* ``encoder.zero-padding`` (bool): whether to pad the first/last chunk with zeros to a uniform size. Default
  ``false``.
* ``encoder.first-chunk-size`` (int, in input features): size of the first chunk's center; the following chunks
  are shifted accordingly, so that the center of chunk i ends at ``first-chunk-size + i * step-size``. For a
  stateful encoder, set it so that each chunk ends where the encoder's outputs become final, e.g. ``8 * k + 1``
  with ``chunk-size`` a multiple of ``8 * (k + 1)`` for an encoder with subsampling 8 and k frames of attention
  lookahead such as Nemotron. ``0`` uses ``chunk-size``. Default ``0``.
* ``encoder.window-type`` (``none``/``triangular``/``hamming``): weighting window used to blend overlapping
  chunk outputs back together. Default ``triangular``.
* ``encoder.interpolation-mode`` (``no-interpolation``/``linear``/``log-linear``/``neglog-linear``): how
  overlapping chunk outputs are interpolated. Default ``no-interpolation``.

The last chunk of a segment also returns the outputs past the segment end, which an encoder computes from its
internal padding, unless ``zero-padding`` appended zeros. This needs the segment end to be signaled before the last
chunk runs, so these outputs are lost if the segment ends exactly at the end of a chunk center with
``right-padding`` 0 and ``step-size >= chunk-size``. A stateful encoder whose chunks overlap (``left-padding``,
``right-padding`` or ``step-size < chunk-size``) needs a state manager that drops the overlap from the state, e.g.
``discard-suffix-length`` of the ``conformer`` state manager.

.. code-block:: ini

    [*.search-algorithm.label-scorer.encoder]
    type                    = chunked-onnx
    chunk-size              = 50
    step-size               = 25
    left-padding            = 10
    right-padding           = 5
    onnx-model.session.file = /path/to/encoder.onnx

torch encoder
^^^^^^^^^^^^^

``encoder.type = torch``. TODO.

Running SearchV2 in an Flf network
------------------------------------

The :ref:`recognizer-v2` Flf node runs a ``SearchAlgorithmV2`` over incoming speech segments and outputs Flf
lattices, analogous to the classic ``recognizer`` node but working with ``SearchV2`` instead of
``Search::SearchAlgorithm``. See :ref:`Flf Nodes` for the general Flf network mechanism.

.. code-block:: ini

    [*.network.recognizer-v2]
    type            = recognizer-v2

    [*.network.recognizer-v2.feature-extraction]
    ; Flow network for feature extraction, same as for other recognizer nodes

    [*.network.recognizer-v2.search-algorithm]
    type            = lexiconfree-timesync-beam-search
    max-beam-size   = 2000
    score-threshold = 14.0

    [*.network.recognizer-v2.search-algorithm.label-scorer]
    type            = state-managed-onnx
    ; ...

**Port assignment**

.. code-block:: ini

    input:
      0:bliss-speech-segment
    output:
      0:lattice

Compared to ``recognizer``, ``recognizer-v2`` is intentionally minimal: it does not do posterior pruning,
confidence scoring or non-word-closure filtering itself. Chain the usual Flf nodes (e.g. ``posterior-pruning``,
a confidence node, ...) after ``recognizer-v2`` if you need that post-processing. The output lattice's language
model scale is taken from ``*.language-model.scale`` (via the model combination), and the acoustic score axis
is left unscaled.

Using SearchV2 from Python
----------------------------

This is likely the most important section for users who want to run recognition without writing an Flf
network or a C++ tool: the ``librasr`` Python module wraps a ``SearchAlgorithmV2`` for direct use from Python,
e.g. from a RETURNN training/decoding loop or a standalone script.

Installing and importing ``librasr``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``librasr`` is a compiled Python extension (built with pybind11) that is also set up as a proper, pip-installable
package (see ``setup.py``), which builds it via CMake behind the scenes:

.. code-block:: bash

    pip install .
    # or, for an editable/development install:
    pip install -e .

    # pass extra CMake options (e.g. to enable modules) via CMAKE_ARGS, for example:
    CMAKE_ARGS="-DMODULE_ONNX=1 -DMODULE_TENSORFLOW=0" pip install .

Building requires the same toolchain/dependencies as the C++ build (see :doc:`architecture`) plus ``pybind11``
and ``numpy``. Note that ``LibRASR`` (the CMake tool that builds ``librasr``) is enabled by default but also
needs ``MODULE_PYTHON`` and ``MODULE_NN`` enabled to get the ``SearchAlgorithm``/``LabelScorer`` bindings used
below (both are on by default); without them you only get the base ``librasr`` module (config handling,
allophone FSA building, lexicon access).

Once installed, everything lives under a single import:

.. code-block:: python

    import librasr

If you built the extension manually via plain CMake instead of ``pip install .``, the compiled module ends up
at ``arch/<system>-<architecture>-<build-type>/librasr*.so`` -- add that directory to ``PYTHONPATH`` (or
``sys.path``) before importing it.

Configuration object
^^^^^^^^^^^^^^^^^^^^^^

Everything constructed from Python (search algorithm, label scorers, ...) is configured with a
``librasr.Configuration`` object, which mirrors the ``.ini``-style RASR configuration used everywhere else in
this document -- you can build it programmatically, load it from a file, or both:

.. code-block:: python

    import librasr

    config = librasr.Configuration()
    # load a standard RASR config file (same format as used by all other tools/examples in this document)
    config.set_from_file("recognition.config")
    # and/or set individual parameters directly, overriding anything loaded from file
    config.set("search-algorithm.type", "lexiconfree-timesync-beam-search")
    config.set("search-algorithm.max-beam-size", 12)
    config.set("lexicon.file", "/path/to/lexicon.xml.gz")

* ``Configuration()`` : create an empty configuration with the selection ``lib-rasr``.
* ``Configuration(other_config)`` / ``Configuration(other_config, selection)`` : create a configuration that shares
  its values with ``other_config``, optionally with a selection relative to the one of ``other_config``, e.g.
  ``Configuration(config, "search-algorithm")`` to build a sub-config for a nested component. Values set on it are
  visible in ``other_config`` as well.
* Python components created by RASR, e.g. label scorers, receive their config as a ``librasr.Configuration`` with
  their own selection, e.g. ``lib-rasr.label-scorer``.

Names passed to ``set``, the getters and ``config[name]`` are relative to the selection of the configuration, e.g.
``search-algorithm.type`` refers to ``lib-rasr.search-algorithm.type`` for the selection ``lib-rasr``. When setting a
value, ``*`` matches any number of names, e.g. ``*.log.channel`` sets the log channel of all components. When reading,
the value of exactly one parameter is returned, so ``*`` is not allowed. Malformed names raise a ``ValueError``.

Values set from python are stored under the selection, e.g. ``*.log.channel`` as ``lib-rasr.*.log.channel``. As for
all RASR configs, the most specific name wins, regardless of the order of ``set`` and ``set_from_file``: a value set
from python overrides ``*`` patterns from files but not names that are at least as specific, e.g.
``*.search-algorithm.max-beam-size`` in a file and ``*.max-beam-size`` from python are equally specific. Set the full
relative name, e.g. ``search-algorithm.max-beam-size``, to override a file.

* ``config.set(name, value="true", delimiter=" ")`` : set a value, e.g.
  ``config.set("search-algorithm.max-beam-size", 12)``. ``value`` may be a ``str``, ``bool``, ``int``, ``float`` or
  path and is stored as string in RASR's format, e.g. ``True`` as ``"true"``. Lists and tuples of these are joined with
  ``delimiter``, e.g. ``config.set("max-beam-sizes", [4, 8], delimiter=",")``. Their elements must not contain the
  delimiter.
* ``config.get_str(name, default=None)``, ``get_bool``, ``get_int``, ``get_float`` : read a typed value, or
  ``default`` if it is unset, e.g. ``config.get_int("search-algorithm.max-beam-size", 12)``. Values are parsed like
  the parameters of RASR components (``ParameterBool``, ``ParameterInt``, ...), e.g. ``yes``/``on``/``1`` are ``True``,
  ints have 32 bits and ``infinite``/``-infinite`` are the maximum/minimum value. Invalid values raise a
  ``ValueError``.
* ``config.get_str_list(name, default=None, delimiter=" ")``, ``get_int_list``, ``get_float_list`` : read a list of
  values separated by ``delimiter`` like RASR's vector parameters, e.g.
  ``config.get_int_list("max-beam-sizes", delimiter=",")``. Int and float lists also allow ranges such as ``1:4``.
* ``config[name]`` : alias for ``config.get_str(name)``.
* ``config.set_from_file(path)`` : load a ``.ini``-style RASR config file, same as ``--config=path`` for the
  command-line tools. Names in the file are absolute as in all RASR config files. Returns ``True`` on success.
* ``config.get_selection()`` / ``config.set_selection(selection)`` : get/set the absolute selection of the
  configuration, e.g. ``lib-rasr.search-algorithm``. ``config.get_name()`` returns its last name, e.g.
  ``search-algorithm``.
* ``config.resolve(value)`` : resolve ``$(VAR)`` substitutions in a string the same way the config parser does.
* ``config.enable_logging()`` : print every parameter lookup and the configuration entry it is matched by to stderr,
  e.g. to check which values the components read. This is the ``log-configuration`` option of the command-line tools.
* ``librasr.init_logging(config)`` : initialize process-wide RASR logging from ``config``; call this after preparing
  the logging configuration and before constructing other RASR objects. This passes the configuration to
  ``Channel::Manager`` setup, so Python code can use the same channel options as the command-line tools, e.g.
  redirect ``*.log.channel`` / ``*.warning.channel`` / ``*.error.channel`` to ``stderr``, ``nil`` or a named target,
  set broad target defaults such as ``*.encoding = utf-8`` or ``*.unbuffered = yes``, or configure a named target via
  ``*.channels.<target>.file`` / ``append`` / ``encoding``. If ``init_logging`` is not called explicitly,
  ``librasr`` falls back to its default logging settings when logging is first opened.

Running recognition: ``SearchAlgorithm``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``librasr.SearchAlgorithm`` is the Python-facing wrapper around ``Search::SearchAlgorithmV2``. It is constructed
directly from a ``Configuration`` and internally builds the lexicon/acoustic-model/language-model/label-scorer(s)
it needs (same ``*.search-algorithm.*``, ``*.lexicon.*``, ``*.label-scorer.*``, ... configuration as everywhere
else in this document -- see :ref:`Search algorithms` and :ref:`SearchV2 Label Scorers`):

.. code-block:: python

    import numpy as np
    import librasr

    config = librasr.Configuration()
    config.set_from_file("recognition.config")
    # Optional: configure RASR logging before it is opened.
    config.set("*.log.channel", "stderr")
    config.set("*.encoding", "utf-8")
    config.set("*.unbuffered", "yes")
    librasr.init_logging(config)

    search = librasr.SearchAlgorithm(config)

    # simplest usage: recognize one segment given all its features at once
    features = np.load("segment_features.npy")  # shape [T, F] (or [1, T, F])
    traceback = search.recognize_segment(features)
    for item in traceback:
        print(item.lemma, item.start_time, item.end_time, item.am_score, item.lm_score)

The lower-level, step-by-step API (what ``recognize_segment`` does internally) gives you control over streaming
and intermediate results:

.. code-block:: python

    search.enter_segment()             # start a new segment
    for feature_chunk in feature_stream:
        search.put_feature(feature_chunk)      # single feature, shape [F] or [1, F]
        # or: search.put_features(feature_chunk)  # multiple features, shape [T, F] or [1, T, F]

        # optional: peek at intermediate (possibly unstable) results while streaming
        partial = search.get_current_best_traceback()
        stable  = search.get_common_prefix()   # stable prefix shared by all current hypotheses
    search.finish_segment()            # signal that the segment is complete

    best = search.get_current_best_traceback()      # final single-best result
    n_best = search.get_current_n_best_list(10)       # list of `n` Traceback objects

In long segments, emit the stable prefix as it grows and then cut the search history before it, so that memory
stays bounded. Results returned after a cut only contain the words after the cut point:

.. code-block:: python

    search.enter_segment()
    for feature_chunk in feature_stream:
        search.put_features(feature_chunk)
        emit(search.get_common_prefix())          # new stable words since the last cut
        search.cut_traces_before_common_prefix()  # drop everything before them
    search.finish_segment()
    emit(search.get_current_best_traceback())     # the remaining words after the last cut

**SearchAlgorithm methods:**

* ``SearchAlgorithm(config)`` : construct and initialize everything (lexicon, acoustic/language model, label
  scorer(s), search tree if needed) from a ``Configuration``.
* ``enter_segment()`` : start a new segment; clears hypotheses/buffers left over from a previous segment.
* ``put_feature(feature_vector)`` : feed a single feature vector, numpy array of shape ``[F]`` or ``[1, F]``.
* ``put_features(feature_array)`` : feed multiple feature vectors at once, shape ``[T, F]`` or ``[1, T, F]``.
* ``finish_segment()`` : signal that all features for the segment have been passed; finalizes the search.
* ``get_current_best_traceback()`` : run any pending decode steps and return the current single-best
  ``Traceback`` (list of ``TracebackItem``). Safe to call mid-segment for streaming/partial results.
* ``get_common_prefix()`` : return the ``Traceback`` of the stable common prefix shared by all currently active
  hypotheses (the part of the result that cannot change anymore, even before the segment ends).
* ``cut_traces_before_common_prefix()`` : drop the search history before the result of the last
  ``get_common_prefix()``, so that memory and the cost of tracebacks stay bounded in long segments, e.g. when
  streaming a whole call without a segmenter. Afterwards, ``get_common_prefix()`` and
  ``get_current_best_traceback()`` only return the words after that prefix, and the entries of
  ``get_current_n_best_list()`` only reach back to it, with their times shifted by its time. Does nothing if
  ``get_common_prefix()`` hasn't been called in this segment.
* ``get_current_n_best_list(n)`` : return a list of up to ``n`` ``Traceback`` objects.
* ``recognize_segment(features)`` : convenience method equivalent to ``enter_segment`` + ``put_features`` +
  ``finish_segment`` + ``get_current_best_traceback`` in one call. ``features`` has shape ``[T, F]`` or ``[1, T, F]``.
* ``recognize_segment_n_best(features, n)`` : same, but returns ``get_current_n_best_list(n)``.
* ``model_combination()`` : return the underlying ``ModelCombination`` (see below) for accessing/adjusting
  scales at runtime.

**Error handling:** errors during decoding, e.g. a failing ONNX model run or an exception in a Python label
scorer, raise a ``RuntimeError``. After a failure, the current segment can't be continued: until the next
``enter_segment()``, all other calls raise the same error without running the models again. Start a new segment
with ``enter_segment()``:

.. code-block:: python

    try:
        traceback = search.recognize_segment(features)
    except RuntimeError as error:
        print(f"Recognition failed: {error}")

**Traceback / TracebackItem:** a ``Traceback`` is a plain Python list of ``TracebackItem``, each with
read/write attributes ``lemma`` (str), ``am_score`` (float), ``lm_score`` (float), ``start_time`` (int) and
``end_time`` (int). For the time-synchronous algorithms, ``start_time``/``end_time`` are in feature-frame units.
For the label-synchronous ones, they instead give the item's position in the output token sequence, not a frame
index. ``am_score``/``lm_score`` are already-scaled scores. ``lm_score`` is specifically the classic word-level
language model's contribution (only used by the ``tree-*`` algorithms), every label scorer's contribution,
including a neural LM configured as a label scorer, is part of ``am_score`` instead. ``str(item)`` gives just
the lemma.

**Adjusting scales at runtime** via ``model_combination()``, without touching the config or rebuilding anything:

.. code-block:: python

    mc = search.model_combination()
    mc.language_model().set_scale(1.5)

    label_scorer = mc.label_scorer()           # index defaults to 0; pass an index for multiple label scorers
    label_scorer.set_scale(0.5)

Writing a custom label scorer in Python
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Beyond the built-in :ref:`SearchV2 Label Scorers`, ``librasr`` lets you implement a label scorer entirely in
Python -- e.g. to call a PyTorch model directly, without exporting to ONNX -- and register it under a type name
that can then be used like any built-in type in ``*.search-algorithm.label-scorer.type``. This works by
subclassing ``librasr.LabelScorer`` and registering the class:

.. code-block:: python

    import librasr

    class MyTorchLabelScorer(librasr.LabelScorer):
        def __init__(self, config):
            super().__init__(config)
            self.model = load_my_torch_model(config)
            self.buffered_inputs = []

        def reset(self):
            self.buffered_inputs = []

        def signal_no_more_features(self):
            # mark that no further add_inputs() calls will come for this segment, if relevant
            pass

        def get_initial_scoring_context(self):
            # any hashable python object representing "no history yet", e.g.:
            return ()

        def allowed_transition_types(self):
            return [librasr.TransitionType.LABEL_TO_LABEL, librasr.TransitionType.LABEL_LOOP]

        def extended_scoring_context(self, context, next_token, transition_type):
            return context + (next_token,)  # e.g. extend a label-history tuple

        def add_inputs(self, inputs):
            # inputs: numpy array of shape [T, F]
            self.buffered_inputs.append(inputs)

        def compute_scores_with_times(self, contexts):
            # contexts: list of scoring-context objects (as returned by get_initial_scoring_context /
            # extended_scoring_context) to score in one batch.
            # Return a list with, for each context, either None (not enough input buffered yet
            # to score it) or a tuple (score_list, timestamp).
            return self.model.score_batch(contexts, self.buffered_inputs)

    librasr.register_label_scorer_type("my-torch-scorer", MyTorchLabelScorer)

.. code-block:: ini

    [*.search-algorithm.label-scorer]
    type = my-torch-scorer
    ; any additional keys your __init__ reads from `config`

Register the type *before* constructing the ``SearchAlgorithm``/``Configuration`` that references it. Python
label scorers can be freely combined with native ones, e.g. wrapped in ``combine`` alongside an ONNX-based
scorer, or used as the ``decoder`` of an ``encoder-decoder`` label scorer.

* ``librasr.register_label_scorer_type(name, label_scorer_cls)`` : register ``label_scorer_cls`` (a subclass of
  ``librasr.LabelScorer``) under ``name``, making it selectable via ``label-scorer.type = <name>`` in any config
  from then on, for the lifetime of the process.
* ``librasr.TransitionType`` : enum mirroring the C++ ``Nn::TransitionType`` values, with the same transition
  types as listed under :ref:`Transition types and presets` above, but as ``SCREAMING_SNAKE_CASE`` enum members
  instead of hyphenated strings, e.g. ``label-to-label`` becomes ``librasr.TransitionType.LABEL_TO_LABEL``.
* Required overrides on a ``librasr.LabelScorer`` subclass: ``reset``, ``signal_no_more_features``,
  ``get_initial_scoring_context``, ``allowed_transition_types``, ``extended_scoring_context``, ``add_inputs``,
  ``compute_scores_with_times`` (signatures shown in the example above).
* An exception raised in ``signal_no_more_features``, ``get_initial_scoring_context``, ``extended_scoring_context``,
  ``add_inputs`` or ``compute_scores_with_times``, or a result of the wrong type, makes the search stop the current
  segment and raise a ``RuntimeError`` with the exception's message, see the error handling of ``SearchAlgorithm``
  above. ``KeyboardInterrupt``, ``SystemExit`` and other exceptions that don't derive from ``Exception`` propagate
  unchanged and cancel the current segment: until the next ``enter_segment()``, all other calls raise a
  ``RuntimeError``.
* A native label scorer wrapping a Python one exposes ``get_sub_scorer(index=0)`` on ``ScaledLabelScorer``
  (e.g. to reach into a ``combine`` or ``encoder-decoder`` scorer instance from Python at runtime) and
  ``set_scale``/``scale`` for adjusting its log-linear weight without touching the config.
* ``ScaledLabelScorer.label_scorer()`` returns the label scorer that is scaled, e.g. to access functions of specific
  label scorer types such as ``ForcedSequenceLabelScorer.set_target_sequence`` (see :ref:`forced-sequence`).

Reading results
-----------------

Regardless of how it is invoked, a ``SearchV2`` algorithm exposes results in two forms:

* **Traceback** (``getCurrentBestTraceback``): the single-best sequence of recognized lemmas/pronunciations
  with time and score information, written to the log as an ``<traceback>`` element (and, for
  ``recognizer-v2``, also as a plain ``<orth>`` element with the recognized words).
* **Word lattice** (``getCurrentBestWordLattice`` / ``getCurrentBestLatticeTrace``): the full search lattice
  (or an n-best-ish subset of it, depending on the algorithm's pruning), converted to an Flf lattice by
  ``recognizer-v2`` for further processing (rescoring, CTM export, ...) using the standard :ref:`Flf Nodes`.

Both ``getCurrentBestTraceback`` and ``getCurrentBestWordLattice``/``getCurrentBestLatticeTrace`` can also be
queried mid-segment, before ``finishSegment`` is called, to get an unstable intermediate ("streaming") result.

Logging channels
----------------

Statistics are written to dedicated channels rather than to the component log directly, so each kind of
output can be redirected or switched off independently. All of them are disabled unless a target is
configured, so nothing is logged until you ask for it:

* ``statistics``: per-segment timing and beam statistics.
* ``stepwise-statistics``: beam statistics at every search step, useful for tuning and debugging.
* ``debug``: per-hypothesis dumps for every search step.

The label scorers and encoders each have their own ``statistics`` channel with the same meaning, so the
statistics of an individual model can be enabled or disabled independently of those of the search.

Point them at the same target as the log to get the statistics inside the log file, for example::

    *.statistics.channel            = <log-target>
    *.stepwise-statistics.channel   = <log-target>

Point a channel at ``stdout`` only if the surrounding job does not also redirect ``stdout`` into the
log file. That would be a second writer on the same file with its own file offset, which corrupts
the output.

The timing statistics form a tree: each timer is reported inside the phase that contains it, so the
children of a phase never exceed its ``total``. Language model calls are reported the same way, inside
the phase that makes them: ``lm-time`` for scoring, in the tree searches inside ``word-end-extension-time``
and inside ``finalize-time``, and ``lm-history-extension-time`` for extending the history of a surviving
word-end hypothesis, inside ``word-end-hyp-building-time``. Extending a history is a node lookup for an
n-gram model, but copies and hashes the token sequence for a recurrent one, which is worth seeing
separately; a recurrent LM also reports its own extensions, across all call sites, as
``total-expand-hist-time`` in its ``statistics`` channel.

The two are not directly comparable: a scoring call may extend the history internally for a multi-token
pronunciation, and that time is part of ``lm-time``.

Tuning tips
------------

* Start with a small vocabulary/model and generous pruning (large ``max-beam-size``, large
  ``score-threshold``) to verify correctness, then tighten both together to trade accuracy for speed. If
  results change noticeably when tightening only one of the two, the other is likely already the binding
  constraint. To get the best speech-accuracy trade-off, you should usually have a well-tuned ``score-threshold``
  (as low as possible) with an additional high ``max-beam-size`` that mitigates peaks in the number of hypotheses.
* Set ``stepwise-statistics.channel = log`` temporarily to see beam sizes and score spreads per step in the
  log, which helps decide which pruning parameter is actually limiting the beam.
* For ``tree-timesync-beam-search``, tune ``max-word-end-beam-size``/``word-end-score-threshold``
  independently from the within-word beam if word-end hypotheses are pruned too aggressively (or not enough)
  relative to within-word hypotheses.
* For low-latency streaming use cases, set ``maximum-stable-delay`` (see :ref:`Maximum-stable-delay pruning`) to bound how many frames of output can
  still change, at the cost of small accuracy loss versus fully offline decoding.
* ``recombination-mode = off`` can be used to debug/compare against a search without hypothesis recombination,
  but is normally left at its default (enabled) since recombination is "free" (it never removes the best
  hypothesis for a given state) and reduces the effective beam width needed for a given accuracy.
* When the log shows ``Number of label scorers (...) exceeds/less than number of configured max beam sizes``,
  the number of whitespace-separated values in ``max-beam-size`` does not match ``num-label-scorers`` -- see
  :ref:`Multiple label scorers and per-stage parameters`.
* ``recognizer-v2`` logs ``flf-recognizer-time`` and ``flf-recognizer-rtf`` per segment, which is the quickest
  way to check whether a parameter change affected decoding speed.
* For ``tree-timesync-beam-search``/``tree-labelsync-beam-search``, build with ``-DSEARCHV2_DEBUG=ON`` to have
  each hypothesis additionally track its full token sequence, per-token score deltas and per-token timeframes.
  This carries a per-hypothesis memory/runtime cost, so it is disabled by default and meant for debugging only.

See also
---------

* :doc:`architecture` -- overall build and code architecture, including the classic ``Search::SearchAlgorithm``.
* :doc:`flf_nodes` -- full list of Flf nodes, including :ref:`recognizer-v2`.
* :doc:`language_model` -- language model types and configuration.
* :doc:`common_config` -- shared acoustic model, lexicon and corpus configuration.
* :doc:`file_formats/bliss_lexicon` -- how to declare special lemmata (``blank``, ``silence``,
  ``sentence-end``, ...) referenced by the lexiconfree search algorithms.
