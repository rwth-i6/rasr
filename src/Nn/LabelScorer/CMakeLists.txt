target_sources(
    RasrNn
    PRIVATE BufferedLabelScorer.cc
            CombineLabelScorer.cc
            CtcPrefixLabelScorer.cc
            DataView.cc
            Encoder.cc
            EncoderDecoderLabelScorer.cc
            EncoderFactory.cc
            ForcedSequenceLabelScorer.cc
            LabelScorer.cc
            LabelScorerFactory.cc
            NoOpLabelScorer.cc
            PriorLabelScorer.cc
            ScaledLabelScorer.cc
            ScoreAccessor.cc
            ScoringContext.cc
            TransitionLabelScorer.cc
            TransitionTypes.cc
)

if(${MODULE_ONNX})
    target_sources(
        RasrNn
        PRIVATE FixedContextOnnxLabelScorer.cc
                FullContextOnnxLabelScorer.cc
                NoContextOnnxLabelScorer.cc
                PrefixSpeechLmOnnxLabelScorer.cc
                StatefulOnnxLabelScorer.cc
                StatefulTransducerOnnxLabelScorer.cc
                StateManagedOnnxLabelScorer.cc
    )
endif()

if(${MODULE_PYTHON})
    find_package(pybind11 REQUIRED)
    target_link_libraries(
        RasrNn PUBLIC RasrPythonDependencies pybind11::headers
    )
endif()

# RasrTokenizer is needed by ForcedSequenceLabelScorer and PrefixSpeechLmOnnxLabelScorer
target_link_libraries(RasrNn PUBLIC RasrTokenizer)

if(${MODULE_ONNX})
    target_link_libraries(RasrNn PUBLIC RasrOnnx)
endif()
