/* Copyright 2025 RWTH Aachen University. All rights reserved.
 *
 *  Licensed under the RWTH ASR License (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.hltpr.rwth-aachen.de/rwth-asr/rwth-asr-license.html
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

#include "Flow.hh"

#include <complex>
#include <memory>
#include <vector>

// Before any Flow header: declares the Core::BinaryStream operators for std::complex that
// Flow::Vector<std::complex<T>> needs.
#include <Math/Complex.hh>

#include <Flow/Data.hh>
#include <Flow/InputNode.hh>
#include <Flow/Link.hh>
#include <Flow/Module.hh>
#include <Flow/Vector.hh>
#include <Speech/Module.hh>

PYBIND11_DECLARE_HOLDER_TYPE(T, Core::Ref<T>, true);
PYBIND11_DECLARE_HOLDER_TYPE(T, Core::TsRef<T>, true);
PYBIND11_DECLARE_HOLDER_TYPE(T, Flow::DataPtr<T>, true);

namespace {

/*
 * Bind Flow::Vector<T>, the data type Flow nodes pass between each other (samples, feature vectors).
 * Read-only from Python: a node's output can be shared by several downstream links, so writing into
 * it would change the data for all of them. Supports the buffer protocol, so numpy.asarray() gives a
 * read-only view without copying.
 */
template<class T>
void bindFlowVector(py::module_& m, const char* name) {
    using V = Flow::Vector<T>;
    py::class_<V, Flow::Timestamp, Flow::DataPtr<V>>(m, name, py::buffer_protocol())
            .def(py::init<>())
            .def(py::init<const std::vector<T>&>(), py::arg("values"))
            .def(py::init<const std::vector<T>&, Flow::Time, Flow::Time>(), py::arg("values"), py::arg("start_time"), py::arg("end_time"))
            .def("__len__", [](const V& self) { return self.size(); })
            .def("__getitem__", [](const V& self, size_t index) {
                if (index >= self.size())
                    throw py::index_error();
                return self[index];
            })
            .def("__iter__", [](const V& self) { return py::make_iterator(self.begin(), self.end()); }, py::keep_alive<0, 1>())
            .def("to_list", [](const V& self) { return std::vector<T>(self.begin(), self.end()); })
            .def_buffer([](V& self) { return py::buffer_info(self.data(), sizeof(T), py::format_descriptor<T>::format(), 1, {self.size()}, {sizeof(T)}, /*readonly=*/true); });
}

}  // namespace

void bindFlow(py::module_& m) {
    py::class_<Flow::Data, Flow::DataPtr<Flow::Data>>(m, "Data")
            .def(py::init<>())
            .def(py::init<const Flow::Data&>())
            .def_static("eos", &Flow::Data::eos, py::return_value_policy::reference)
            .def("is_same_object", [](Flow::Data& self, const Flow::Data* data) { return &self == data; })
            .def("__eq__", &Flow::Data::operator==, py::is_operator())
            .def("datatype", &Flow::Data::datatype, py::return_value_policy::reference_internal);

    py::class_<Flow::Datatype>(m, "Datatype")
            .def("name", &Flow::Datatype::name, py::return_value_policy::reference_internal);

    py::class_<Flow::Link>(m, "Link")
            .def("clear", &Flow::Link::clear)
            .def("is_data_available", &Flow::Link::isDataAvailable)
            .def("get_remaining_data_len", &Flow::Link::getRemainingDataLen);

    py::class_<Flow::Timestamp, Flow::Data, Flow::DataPtr<Flow::Timestamp>>(m, "Timestamp")
            .def(py::init<Flow::Time, Flow::Time>())
            .def("set_start_time", &Flow::Timestamp::setStartTime)
            .def("get_start_time", &Flow::Timestamp::getStartTime)
            .def("start_time", &Flow::Timestamp::startTime)
            .def("set_end_time", &Flow::Timestamp::setEndTime)
            .def("get_end_time", &Flow::Timestamp::getEndTime)
            .def("end_time", &Flow::Timestamp::endTime)
            .def("set_timestamp", &Flow::Timestamp::setTimestamp)
            .def("expand_timestamp", &Flow::Timestamp::expandTimestamp)
            .def("invalidate_timestamp", &Flow::Timestamp::invalidateTimestamp)
            .def("is_valid_timestamp", &Flow::Timestamp::isValidTimestamp)
            .def("equals_to_start_time", &Flow::Timestamp::equalsToStartTime)
            .def("equal_start_time", &Flow::Timestamp::equalStartTime)
            .def("equals_to_end_time", &Flow::Timestamp::equalsToEndTime)
            .def("equal_end_time", &Flow::Timestamp::equalEndTime)
            .def("contains", (bool(Flow::Timestamp::*)(Flow::Time) const) & Flow::Timestamp::contains)
            .def("contains", (bool(Flow::Timestamp::*)(const Flow::Timestamp&) const) & Flow::Timestamp::contains)
            .def("overlap", &Flow::Timestamp::overlap);

    bindFlowVector<u8>(m, "VectorU8");
    bindFlowVector<s8>(m, "VectorS8");
    bindFlowVector<u16>(m, "VectorU16");
    bindFlowVector<s16>(m, "VectorS16");
    bindFlowVector<u32>(m, "VectorU32");
    bindFlowVector<f32>(m, "VectorF32");
    bindFlowVector<f64>(m, "VectorF64");
    bindFlowVector<std::complex<f32>>(m, "VectorComplexF32");
    bindFlowVector<std::complex<f64>>(m, "VectorComplexF64");

    py::class_<Mm::Feature::Vector, Core::TsRef<Mm::Feature::Vector>>(m, "FeatureVector")
            .def(py::init<size_t>())
            .def("__len__", &Mm::Feature::Vector::size)
            .def("__getitem__", [](const Mm::Feature::Vector& self, size_t index) {
                if (index >= self.size())
                    throw py::index_error();
                return self[index];
            })
            .def("__setitem__", [](Mm::Feature::Vector& self, size_t index, Mm::FeatureType value) {
                if (index >= self.size())
                    throw py::index_error();
                self[index] = value;
            })
            .def("__iter__", [](const Mm::Feature::Vector& self) { return py::make_iterator(self.begin(), self.end()); }, py::keep_alive<0, 1>());

    py::class_<Mm::Feature, Core::Ref<Mm::Feature>>(m, "MmFeature")
            .def(py::init<size_t>())
            .def("add", (size_t(Mm::Feature::*)(const Core::TsRef<const Mm::Feature::Vector>&)) & Mm::Feature::add)
            .def("add", (void(Mm::Feature::*)(size_t, const Core::TsRef<const Mm::Feature::Vector>&)) & Mm::Feature::add)
            .def("set", (void(Mm::Feature::*)(size_t, const Core::TsRef<const Mm::Feature::Vector>&)) & Mm::Feature::set)
            .def("set", (void(Mm::Feature::*)(const std::vector<size_t>&, const Core::TsRef<const Mm::Feature::Vector>&)) & Mm::Feature::set)
            .def("clear", &Mm::Feature::clear)
            .def("main_stream", &Mm::Feature::mainStream)
            .def("set_number_of_streams", &Mm::Feature::setNumberOfStreams)
            .def("num_streams", &Mm::Feature::nStreams);

    py::class_<Speech::Feature, Mm::Feature, Core::Ref<Speech::Feature>>(m, "Feature")
            .def(py::init<>())
            .def(py::init<Flow::DataPtr<Speech::Feature::FlowVector>&>())
            .def(py::init<Flow::DataPtr<Speech::Feature::FlowFeature>&>())
            .def("set_timestamp", &Speech::Feature::setTimestamp)
            .def("timestamp", [](const Speech::Feature& self) {
                const Flow::Timestamp& timestamp = self.timestamp();
                return Flow::DataPtr<Flow::Timestamp>(new Flow::Timestamp(timestamp.startTime(), timestamp.endTime()));
            })
            .def("take", (void(Speech::Feature::*)(Flow::DataPtr<Speech::Feature::FlowVector>&)) & Speech::Feature::take)
            .def("take", (void(Speech::Feature::*)(Flow::DataPtr<Speech::Feature::FlowFeature>&)) & Speech::Feature::take)
            .def("take", (bool(Speech::Feature::*)(Flow::DataPtr<Flow::Timestamp>&)) & Speech::Feature::take);

    py::class_<Flow::AbstractNode>(m, "AbstractNode")
            .def_readonly_static("param_threaded", &Flow::AbstractNode::paramThreaded)
            .def_readonly_static("param_ignore_unknown_parameters", &Flow::AbstractNode::paramIgnoreUnknownParameters)
            .def("run", &Flow::AbstractNode::Run)
            .def("set_threaded", (void(Flow::AbstractNode::*)(bool)) & Flow::AbstractNode::setThreaded)
            .def("set_threaded", (void(Flow::AbstractNode::*)(const std::string&)) & Flow::AbstractNode::setThreaded)
            .def("is_threaded", &Flow::AbstractNode::isThreaded)
            .def("add_parameter", &Flow::AbstractNode::addParameter)
            .def("set_parameter", &Flow::AbstractNode::setParameter)
            .def("erase_output_attributes", &Flow::AbstractNode::eraseOutputAttributes)
            .def("configure", &Flow::AbstractNode::configure)
            .def("work", &Flow::AbstractNode::work)
            .def("get_remaining_data_len", &Flow::AbstractNode::getRemainingDataLen)
            .def("add_unresolved_parameter", &Flow::AbstractNode::addUnresolvedParameter)
            .def("unresolved_attributes", &Flow::AbstractNode::unresolvedAttributes, py::return_value_policy::reference_internal)
            .def("__lt__", &Flow::AbstractNode::operator<);

    py::class_<Flow::Node, Flow::AbstractNode>(m, "Node", py::multiple_inheritance())
            .def("get_input", &Flow::Node::getInput)
            .def("get_output", &Flow::Node::getOutput)
            .def("configure", &Flow::Node::configure)
            .def("work", &Flow::Node::work);

    py::class_<Flow::SourceNode, Flow::Node>(m, "SourceNode", py::multiple_inheritance())
            .def("get_output", &Flow::SourceNode::getOutput);

    py::class_<Flow::InputNode, Flow::SourceNode>(m, "InputNode", py::multiple_inheritance())
            .def(py::init<const Core::Configuration&>())
            .def_readonly_static("param_sample_rate", &Flow::InputNode::paramSampleRate)
            .def_readonly_static("choice_sample_type", &Flow::InputNode::choiceSampleType)
            .def_readonly_static("param_sample_type", &Flow::InputNode::paramSampleType)
            .def_readonly_static("param_track_count", &Flow::InputNode::paramTrackCount)
            .def_readonly_static("param_block_size", &Flow::InputNode::paramBlockSize)
            .def_static("filter_name", &Flow::InputNode::filterName)
            .def("set_parameter", &Flow::InputNode::setParameter)
            .def("configure", &Flow::InputNode::configure)
            .def("work", &Flow::InputNode::work)
            .def("set_byte_stream_appender", &Flow::InputNode::setByteStreamAppender)
            .def("get_eos", &Flow::InputNode::getEOS)
            .def("set_eos", &Flow::InputNode::setEOS)
            .def("get_eos_received", &Flow::InputNode::getEOSReceived)
            .def("set_eos_received", &Flow::InputNode::setEOSReceived)
            .def("get_reset_sample_count", &Flow::InputNode::getResetSampleCount)
            .def("set_reset_sample_count", &Flow::InputNode::setResetSampleCount);

    py::class_<Flow::Network, Flow::AbstractNode>(m, "Network", py::multiple_inheritance())
            .def(py::init<const Core::Configuration&, bool>())
            .def("build_from_string", &Flow::Network::buildFromString)
            .def("build_from_file", &Flow::Network::buildFromFile)
            .def("set_type_name", &Flow::Network::setTypeName)
            .def("get_type_name", &Flow::Network::getTypeName, py::return_value_policy::reference_internal)
            .def("add_input_node", [](Flow::Network& self, const Core::Configuration& config) -> Flow::InputNode* {
                auto node = std::make_unique<Flow::InputNode>(config);
                if (!self.addNode(node.get()))
                    return nullptr;
                return node.release(); }, py::arg("config"), py::return_value_policy::reference_internal, "Create an InputNode and transfer its ownership to this network. Returns None if the node could not be added.")
            .def("get_node", &Flow::Network::getNode, py::return_value_policy::reference_internal)
            .def("add_link", &Flow::Network::addLink)
            .def("declare_parameter", &Flow::Network::declareParameter)
            .def("add_parameter_use", &Flow::Network::addParameterUse, py::keep_alive<1, 2>())
            .def("add_input", &Flow::Network::addInput)
            .def("get_input", &Flow::Network::getInput)
            .def("add_output", &Flow::Network::addOutput)
            .def("get_output", &Flow::Network::getOutput)
            .def("output_name", &Flow::Network::outputName, py::return_value_policy::reference_internal)
            .def("outputs", [](const Flow::Network& self) {
                std::vector<std::pair<Flow::PortId, std::string>> outputs;
                self.outputs(outputs);
                return outputs; })
            .def("activate_output", &Flow::Network::activateOutput)
            .def("put_data", [](Flow::Network& self, Flow::PortId port, const Flow::DataPtr<Flow::Data>& data) { return self.putData(port, data.get()); }, py::arg("port"), py::arg("data"), "Put data on an input port. The network retains an intrusive reference while the data is queued.")
            .def("put_eos", &Flow::Network::putEos)
            .def("put_ood", &Flow::Network::putOod)
            .def("get_port_link", &Flow::Network::getPortLink, py::return_value_policy::reference_internal)
            .def("get_data", [](Flow::Network& self, Flow::PortId port) -> py::object {
                Flow::DataPtr<Flow::Data> data;
                if (!self.getData(port, data))
                    return py::none();
                return py::cast(data); }, py::arg("port"))
            .def("put_attributes", &Flow::Network::putAttributes)
            .def("get_attribute", &Flow::Network::getAttribute)
            .def("set_parameter", &Flow::Network::setParameter)
            .def("configure", &Flow::Network::configure)
            .def("work", &Flow::Network::work)
            .def("get_remaining_data_len", &Flow::Network::getRemainingDataLen)
            .def("reset", &Flow::Network::reset)
            .def("go", &Flow::Network::go)
            .def("set_filename", &Flow::Network::setFilename)
            .def("filename", &Flow::Network::filename, py::return_value_policy::reference_internal)
            .def("configure_all", &Flow::Network::configureAll);

    py::class_<Flow::DataSource, Flow::Network>(m, "FlowDataSource", py::multiple_inheritance())
            .def(py::init<const Core::Configuration&, bool>())
            .def("get_data", [](Flow::DataSource& self, Flow::PortId port) -> py::object {
                Flow::DataPtr<Flow::Data> data;
                if (!self.getData(port, data))
                    return py::none();
                return py::cast(data); }, py::arg("port"));

    py::class_<Speech::DataSource, Flow::DataSource>(m, "DataSource")
            .def(py::init<const Core::Configuration&, bool>())
            .def("initialize", &Speech::DataSource::initialize)
            .def("finalize", &Speech::DataSource::finalize)
            .def("get_feature", [](Speech::DataSource& self, Flow::PortId port) -> py::object {
                Core::Ref<Speech::Feature> feature;
                if (!self.getData(port, feature))
                    return py::none();
                return py::cast(feature); }, py::arg("port"))
            .def("get_feature", [](Speech::DataSource& self) -> py::object {
                Core::Ref<Speech::Feature> feature;
                if (!self.getData(feature))
                    return py::none();
                return py::cast(feature); })
            .def("consume_data", static_cast<bool (Speech::DataSource::*)()>(&Speech::DataSource::getData))
            .def("convert", [](Speech::DataSource& self, Flow::DataPtr<Flow::Timestamp> data) -> py::object {
                Core::Ref<Speech::Feature> feature;
                if (!self.convert(data, feature))
                    return py::none();
                return py::cast(feature); }, py::arg("data"))
            .def("main_port_id", &Speech::DataSource::mainPortId)
            .def("num_frames", &Speech::DataSource::nFrames, py::return_value_policy::reference_internal)
            .def("real_time", &Speech::DataSource::realTime)
            .def("set_progress_indication", &Speech::DataSource::setProgressIndication)
            .def("get_data", [](Speech::DataSource& self, Flow::PortId port) -> py::object {
                Flow::DataPtr<Flow::Data> data;
                if (!self.getData(port, data))
                    return py::none();
                return py::cast(data); }, py::arg("port"))
            .def("get_data", [](Speech::DataSource& self) -> py::object {
                Flow::DataPtr<Flow::Data> data;
                if (!self.getData(self.mainPortId(), data))
                    return py::none();
                return py::cast(data); });
}
