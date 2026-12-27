add_library(
    RasrOnnx STATIC
    BLstmStateManager.cc
    ConformerStateManager.cc
    Device.cc
    DeviceCachedValue.cc
    DummyStateManager.cc
    IOSpecification.cc
    Model.cc
    Module.cc
    OnnxEncoder.cc
    OnnxFeatureScorer.cc
    OnnxForwardNode.cc
    OnnxInitUpdateScoreBundle.cc
    OnnxLstmStateManager.cc
    Session.cc
    SharedInitializers.cc
    StateManager.cc
    Value.cc
)

target_link_libraries(
    RasrOnnx PUBLIC ONNXRuntime::ONNXRuntime RasrCore RasrFlow RasrMath RasrMm
                    RasrNn
)

add_rasr_check_executable(check-onnx check.cc)

target_link_rasr_check_libraries(check-onnx PRIVATE RasrOnnx)
