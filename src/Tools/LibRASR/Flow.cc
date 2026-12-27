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
#include <deque>
#include <memory>
#include <stdexcept>
#include <typeinfo>
#include <vector>

#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <pybind11/typing.h>

// Before any Flow header: declares the Core::BinaryStream operators for std::complex that
// Flow::Vector<std::complex<T>> needs.
#include <Math/Complex.hh>

#include <Flow/Attributes.hh>
#include <Flow/Data.hh>
#include <Flow/InputNode.hh>
#include <Flow/Link.hh>
#include <Flow/Module.hh>
#include <Flow/Registry.hh>
#include <Flow/TypedAggregate.hh>
#include <Flow/Vector.hh>
#include <Speech/CorpusVisitor.hh>
#include <Speech/Module.hh>

PYBIND11_DECLARE_HOLDER_TYPE(T, Core::Ref<T>, true);
PYBIND11_DECLARE_HOLDER_TYPE(T, Core::TsRef<T>, true);
PYBIND11_DECLARE_HOLDER_TYPE(T, Flow::DataPtr<T>, true);

// Bound as the class ByteQueue instead of being converted to and from a Python list: InputNode's byte stream appender
// must append to the node's own queue, which a converted copy would not reach.
PYBIND11_MAKE_OPAQUE(std::deque<char>);

namespace {

const char* const getDataDoc =
        "Pull the next data object from `port`. When the network has no data, returns the end-of-stream "
        "(Data.eos()) or out-of-data (Data.ood()) sentinel. Both are falsy, so `while data := source.get_data(port):` "
        "stops at either; then `data.is_ood()` tells whether more input may follow. Raises IndexError for an invalid "
        "port.\n\n"
        "A failing node, e.g. one that cannot open its input file, reports through RASR's error handling. With the "
        "defaults *.on-error = *.on-critical-error = immediate-exit, that ends the process, as do other RASR errors such "
        "as a missing corpus or flow file. To get a RuntimeError here instead, set both to ignore in the configuration "
        "the network is created with; the failure is still logged.\n\n"
        "The data is shared with every other consumer of the node that produced it, as in C++: call copy() before "
        "changing it, e.g. with set_start_time().";

// Publicist class that exposes Flow::Network's protected port checks. RASR require()s a valid and linked port
// and data of the port's datatype, and aborts the process otherwise; the bindings check first and raise instead.
struct NetworkPorts : public Flow::Network {
    using Flow::Network::validInputPort;
    using Flow::Network::validOutputPort;
};

void checkInputPort(Flow::Network const& network, Flow::PortId port) {
    if (!(network.*(&NetworkPorts::validInputPort))(port)) {
        throw py::index_error("invalid input port " + std::to_string(port));
    }
    if (!network.isInputLinked(port)) {
        throw py::value_error("input port " + std::to_string(port) + " is not linked to any node of the network");
    }
}

void checkOutputPort(Flow::Network const& network, Flow::PortId port) {
    if (!(network.*(&NetworkPorts::validOutputPort))(port)) {
        throw py::index_error("invalid output port " + std::to_string(port));
    }
}

/*
 * What get_data and get_feature return when the network delivered no data: the EOS or OOD sentinel
 * that `data` holds. Anything else means no output was produced (an invalid port, a node failure that
 * RASR has logged, or data of a type the caller cannot take).
 */
template<class T>
py::object sentinelOrThrow(Flow::DataPtr<T> const& data, Flow::PortId port) {
    if (data == Flow::Data::eos()) {
        return py::cast(Flow::DataPtr<Flow::Data>(Flow::Data::eos()));
    }
    if (data == Flow::Data::ood()) {
        return py::cast(Flow::DataPtr<Flow::Data>(Flow::Data::ood()));
    }
    throw std::runtime_error("Flow network produced no data on port " + std::to_string(port) +
                             ": a node failed (see the RASR log), or the data has an unexpected type");
}

template<class Source>
py::object getData(Source& source, Flow::PortId port) {
    checkOutputPort(source, port);
    Flow::DataPtr<Flow::Data> data;
    if (source.getData(port, data)) {
        return py::cast(data);
    }
    return sentinelOrThrow(data, port);
}

/*
 * Like Speech::DataSource::getData(PortId, Core::Ref<Feature>&), but returns the sentinel at the end
 * instead of dropping it. Data that cannot be converted is skipped, as in RASR, which logs an error.
 */
py::object getFeature(Speech::DataSource& source, Flow::PortId port) {
    checkOutputPort(source, port);
    Flow::DataPtr<Flow::Timestamp> data;
    while (source.getData(port, data)) {
        Core::Ref<Speech::Feature> feature;
        if (source.convert(data, feature)) {
            return py::cast(feature);
        }
    }
    return sentinelOrThrow(data, port);
}

/*
 * Build a Flow::TypedAggregate<Flow::Vector<f32>> from vectors given in Python. pybind11 turns a None element into
 * an empty DataPtr, which points at the generic reference-counting sentinel rather than at a vector.
 */
Flow::DataPtr<Speech::Feature::FlowFeature> makeAggregate(std::vector<Flow::DataPtr<Speech::Feature::FlowVector>> const& vectors) {
    for (auto const& vector : vectors) {
        if (!vector) {
            throw py::value_error("AggregateVectorF32: every element must be a VectorF32, not None");
        }
    }
    auto* aggregate = new Speech::Feature::FlowFeature();
    aggregate->assign(vectors.begin(), vectors.end());
    return Flow::DataPtr<Speech::Feature::FlowFeature>(aggregate);
}

/*
 * Bind Flow::Vector<T>, the data type Flow nodes pass between each other (samples, feature vectors).
 * Read-only from Python: a node's output can be shared by several downstream links, so writing into
 * it would change the data for all of them. Supports the buffer protocol, so numpy.asarray() gives a
 * read-only view without copying.
 */
template<class T>
void bindFlowVector(py::module_& m, const char* name) {
    using V = Flow::Vector<T>;
    py::class_<V, Flow::Timestamp, Flow::DataPtr<V>> cls(m, name, py::buffer_protocol());
    cls.def(py::init<>())
            .def(py::init<const std::vector<T>&>(), py::arg("values"))
            .def(py::init<const std::vector<T>&, Flow::Time, Flow::Time>(), py::arg("values"), py::arg("start_time"), py::arg("end_time"))
            .def("__len__", [](const V& self) { return self.size(); })
            .def("__getitem__", [](const V& self, size_t index) {
                if (index >= self.size())
                    throw py::index_error();
                return self[index]; }, py::arg("index"))
            .def("__iter__", [](const V& self) { return py::make_iterator(self.begin(), self.end()); }, py::keep_alive<0, 1>())
            .def("to_list", [](const V& self) { return std::vector<T>(self.begin(), self.end()); })
            .def_property_readonly_static("datatype_name", [](py::object) { return V::type()->name(); }, "Flow datatype name, e.g. for the \"datatype\" attribute of an input port.")
            .def_buffer([](V& self) { return py::buffer_info(self.data(), sizeof(T), py::format_descriptor<T>::format(), 1, {self.size()}, {sizeof(T)}, /*readonly=*/true); });
}

}  // namespace

void bindFlow(py::module_& m) {
    // Registered before Data, whose datatype() returns it: pybind11 names a type in a signature by its Python class
    // only if that class is registered when .def() runs.
    py::class_<Flow::Datatype>(m, "Datatype")
            .def("name", &Flow::Datatype::name, py::return_value_policy::reference_internal);

    py::class_<Flow::Data, Flow::DataPtr<Flow::Data>>(m, "Data")
            // No copy constructor: Data(VectorF32(...)) would slice to a plain Data that still reports the datatype
            // vector-f32 and so passes the put_data type check. copy() keeps the concrete class.
            .def(py::init<>())
            .def_static("eos", []() { return Flow::DataPtr<Flow::Data>(Flow::Data::eos()); }, "The end-of-stream sentinel. Falsy.")
            .def_static("ood", []() { return Flow::DataPtr<Flow::Data>(Flow::Data::ood()); }, "The out-of-data sentinel: no input for now, more may follow. Falsy.")
            .def("__bool__", [](const Flow::Data& self) { return Flow::Data::isNotSentinel(&self); }, "False for the EOS and OOD sentinels, true for data.")
            .def("is_eos", [](const Flow::Data& self) { return &self == Flow::Data::eos(); })
            .def("is_ood", [](const Flow::Data& self) { return &self == Flow::Data::ood(); })
            .def("is_sentinel", [](const Flow::Data& self) { return Flow::Data::isSentinel(&self); })
            .def("copy", [](Flow::Data const& self) -> Flow::DataPtr<Flow::Data> {
                        // The Python counterpart of DataPtr::makePrivate(): data from get_data is shared, so changes go to
                        // a private copy.
                        if (Flow::Data::isSentinel(&self)) {
                            return Flow::DataPtr<Flow::Data>(const_cast<Flow::Data*>(&self));
                        }
                        // Flow::Timestamp does not override clone(), which would slice it to a Data
                        if (typeid(self) == typeid(Flow::Timestamp)) {
                            auto const& timestamp = static_cast<Flow::Timestamp const&>(self);
                            return Flow::DataPtr<Flow::Data>(new Flow::Timestamp(timestamp.startTime(), timestamp.endTime()));
                        }
                        Flow::DataPtr<Flow::Data> copy(self.clone());
                        if (typeid(*copy) != typeid(self)) {
                            throw py::type_error("Flow data of type " + self.datatype()->name() + " cannot be copied");
                        }
                        return copy; }, "A private copy, e.g. to change the timestamp of data from get_data, which is shared with the network's "
                                                                                      "other consumers. An AggregateVectorF32 copy holds the same vectors. The sentinels are returned as they are.")
            .def("is_same_object", [](Flow::Data& self, const Flow::Data* data) { return &self == data; }, py::arg("data"))
            .def("datatype", &Flow::Data::datatype, py::return_value_policy::reference_internal);

    py::class_<Flow::Link>(m, "Link")
            .def("clear", &Flow::Link::clear)
            .def("is_data_available", &Flow::Link::isDataAvailable)
            .def("get_remaining_data_len", &Flow::Link::getRemainingDataLen);

    py::class_<Flow::Timestamp, Flow::Data, Flow::DataPtr<Flow::Timestamp>>(
            m, "Timestamp",
            "Start and end time of Flow data. The setters change the object in place: for data from get_data, which is "
            "shared with the network's other consumers, call copy() first.")
            .def(py::init<Flow::Time, Flow::Time>(), py::arg("start_time"), py::arg("end_time"))
            .def("set_start_time", &Flow::Timestamp::setStartTime, py::arg("time"))
            .def("get_start_time", &Flow::Timestamp::getStartTime)
            .def("start_time", &Flow::Timestamp::startTime)
            .def("set_end_time", &Flow::Timestamp::setEndTime, py::arg("time"))
            .def("get_end_time", &Flow::Timestamp::getEndTime)
            .def("end_time", &Flow::Timestamp::endTime)
            .def("set_timestamp", &Flow::Timestamp::setTimestamp, py::arg("timestamp"))
            .def("expand_timestamp", &Flow::Timestamp::expandTimestamp, py::arg("timestamp"))
            .def("invalidate_timestamp", &Flow::Timestamp::invalidateTimestamp)
            .def("is_valid_timestamp", &Flow::Timestamp::isValidTimestamp)
            .def("equals_to_start_time", &Flow::Timestamp::equalsToStartTime, py::arg("time"))
            .def("equal_start_time", &Flow::Timestamp::equalStartTime, py::arg("timestamp"))
            .def("equals_to_end_time", &Flow::Timestamp::equalsToEndTime, py::arg("time"))
            .def("equal_end_time", &Flow::Timestamp::equalEndTime, py::arg("timestamp"))
            .def("contains", (bool(Flow::Timestamp::*)(Flow::Time) const) & Flow::Timestamp::contains, py::arg("time"))
            .def("contains", (bool(Flow::Timestamp::*)(const Flow::Timestamp&) const) & Flow::Timestamp::contains, py::arg("timestamp"))
            .def("overlap", &Flow::Timestamp::overlap, py::arg("timestamp"));

    bindFlowVector<u8>(m, "VectorU8");
    bindFlowVector<s8>(m, "VectorS8");
    bindFlowVector<u16>(m, "VectorU16");
    bindFlowVector<s16>(m, "VectorS16");
    bindFlowVector<u32>(m, "VectorU32");
    bindFlowVector<f32>(m, "VectorF32");
    bindFlowVector<f64>(m, "VectorF64");
    bindFlowVector<std::complex<f32>>(m, "VectorComplexF32");
    bindFlowVector<std::complex<f64>>(m, "VectorComplexF64");

    // Flow::TypedAggregate<Flow::Vector<f32>>, what a "generic-aggregation-vector-f32" node outputs: one
    // VectorF32 per input, merged frame by frame. Speech::Feature turns it into one stream per vector.
    // Read-only from Python, like the vectors it holds.
    using FlowFeature = Speech::Feature::FlowFeature;
    py::class_<FlowFeature, Flow::Timestamp, Flow::DataPtr<FlowFeature>> aggregate(m, "AggregateVectorF32");
    aggregate
            .def(py::init(&makeAggregate), py::arg("vectors"))
            .def(py::init([](const std::vector<Flow::DataPtr<Speech::Feature::FlowVector>>& vectors, Flow::Time startTime, Flow::Time endTime) {
                     auto result = makeAggregate(vectors);
                     result->setStartTime(startTime);
                     result->setEndTime(endTime);
                     return result;
                 }),
                 py::arg("vectors"), py::arg("start_time"), py::arg("end_time"))
            .def("__len__", [](const FlowFeature& self) { return self.size(); })
            .def("__getitem__", [](const FlowFeature& self, size_t index) {
                if (index >= self.size())
                    throw py::index_error();
                return self[index]; }, py::arg("index"))
            .def("__iter__", [](const FlowFeature& self) { return py::make_iterator(self.begin(), self.end()); }, py::keep_alive<0, 1>())
            .def_property_readonly_static("datatype_name", [](py::object) { return FlowFeature::type()->name(); }, "Flow datatype name, e.g. for the \"datatype\" attribute of an input port.");

    // Read-only from Python: Mm::Feature holds its streams as TsRef<const Vector> and may share one vector
    // between streams, features and C++ consumers, so writing into a stream would change all of them.
    py::class_<Mm::Feature::Vector, Core::TsRef<Mm::Feature::Vector>>(m, "FeatureVector", py::buffer_protocol())
            .def(py::init([](const Mm::FeatureVector& values) { return Core::TsRef<Mm::Feature::Vector>(new Mm::Feature::Vector(values)); }),
                 py::arg("values"))
            .def("__len__", &Mm::Feature::Vector::size)
            .def("__getitem__", [](const Mm::Feature::Vector& self, size_t index) {
                if (index >= self.size())
                    throw py::index_error();
                return self[index]; }, py::arg("index"))
            .def("__iter__", [](const Mm::Feature::Vector& self) { return py::make_iterator(self.begin(), self.end()); }, py::keep_alive<0, 1>())
            .def("to_list", [](const Mm::Feature::Vector& self) { return Mm::FeatureVector(self.begin(), self.end()); })
            .def_buffer([](Mm::Feature::Vector& self) { return py::buffer_info(self.data(), sizeof(Mm::FeatureType), py::format_descriptor<Mm::FeatureType>::format(), 1,
                                                                               {self.size()}, {sizeof(Mm::FeatureType)}, /*readonly=*/true); });

    py::class_<Mm::Feature, Core::Ref<Mm::Feature>>(m, "MmFeature")
            .def(py::init<size_t>(), py::arg("num_streams"))
            .def("add", (size_t(Mm::Feature::*)(const Core::TsRef<const Mm::Feature::Vector>&)) & Mm::Feature::add, py::arg("vector").none(false))
            .def("add", (void(Mm::Feature::*)(size_t, const Core::TsRef<const Mm::Feature::Vector>&)) & Mm::Feature::add, py::arg("index"), py::arg("vector").none(false))
            .def(
                    "set", [](Mm::Feature& self, size_t index, const Core::TsRef<const Mm::Feature::Vector>& vector) {
                        if (index >= self.nStreams())
                            throw py::index_error();
                        self.set(index, vector);
                    },
                    py::arg("index"), py::arg("vector").none(false))
            .def("set", [](Mm::Feature& self, const std::vector<size_t>& indices, const Core::TsRef<const Mm::Feature::Vector>& vector) {
                        for (size_t index : indices) {
                            if (index >= self.nStreams())
                                throw py::index_error();
                        }
                        self.set(indices, vector); }, py::arg("indices"), py::arg("vector").none(false))
            .def("clear", &Mm::Feature::clear)
            .def("main_stream", [](const Mm::Feature& self) {
                        if (self.nStreams() == 0)
                            throw py::index_error("feature has no streams");
                        return self.mainStream(); })
            .def("set_number_of_streams", &Mm::Feature::setNumberOfStreams, py::arg("num_streams"))
            .def("num_streams", &Mm::Feature::nStreams)
            .def("__len__", &Mm::Feature::nStreams, "Number of streams.")
            .def("__getitem__", [](const Mm::Feature& self, size_t index) {
                        if (index >= self.nStreams())
                            throw py::index_error();
                        return self[index]; }, py::arg("index"), "The stream at `index` (0 is the main stream).")
            .def("__iter__", [](const Mm::Feature& self) { return py::make_iterator(self.begin(), self.end()); }, py::keep_alive<0, 1>());

    py::class_<Speech::Feature, Mm::Feature, Core::Ref<Speech::Feature>>(m, "Feature")
            .def(py::init<>())
            .def(py::init<Flow::DataPtr<Speech::Feature::FlowVector>&>(), py::arg("data").none(false))
            .def(py::init<Flow::DataPtr<Speech::Feature::FlowFeature>&>(), py::arg("data").none(false))
            .def("set_timestamp", &Speech::Feature::setTimestamp, py::arg("timestamp"))
            .def("timestamp", [](const Speech::Feature& self) {
                const Flow::Timestamp& timestamp = self.timestamp();
                return Flow::DataPtr<Flow::Timestamp>(new Flow::Timestamp(timestamp.startTime(), timestamp.endTime()));
            })
            // Only the typed overloads: take(DataPtr<Timestamp>&) dispatches between them in C++ and returns false for other
            // data, which Python would see as a silent no-op. From Python, data always has its concrete class (get_data
            // returns it), so pybind11 picks the overload and raises TypeError for data of any other type.
            .def("take", (void(Speech::Feature::*)(Flow::DataPtr<Speech::Feature::FlowVector>&)) & Speech::Feature::take, py::arg("data").none(false))
            .def("take", (void(Speech::Feature::*)(Flow::DataPtr<Speech::Feature::FlowFeature>&)) & Speech::Feature::take, py::arg("data").none(false));

    py::class_<Flow::AbstractNode>(m, "AbstractNode")
            .def_readonly_static("param_threaded", &Flow::AbstractNode::paramThreaded)
            .def_readonly_static("param_ignore_unknown_parameters", &Flow::AbstractNode::paramIgnoreUnknownParameters)
            .def("run", &Flow::AbstractNode::Run)
            .def("set_threaded", (void(Flow::AbstractNode::*)(bool)) & Flow::AbstractNode::setThreaded, py::arg("threaded"))
            .def("set_threaded", (void(Flow::AbstractNode::*)(const std::string&)) & Flow::AbstractNode::setThreaded, py::arg("threaded"))
            .def("is_threaded", &Flow::AbstractNode::isThreaded)
            .def("add_parameter", &Flow::AbstractNode::addParameter, py::arg("name"), py::arg("value"))
            .def("set_parameter", &Flow::AbstractNode::setParameter, py::arg("name"), py::arg("value"))
            .def("erase_output_attributes", &Flow::AbstractNode::eraseOutputAttributes)
            .def("configure", &Flow::AbstractNode::configure)
            .def("add_unresolved_parameter", &Flow::AbstractNode::addUnresolvedParameter, py::arg("key"), py::arg("value"))
            .def("unresolved_attributes", &Flow::AbstractNode::unresolvedAttributes, py::return_value_policy::reference_internal)
            .def("__lt__", &Flow::AbstractNode::operator<, py::arg("other"));

    py::class_<Flow::Node, Flow::AbstractNode>(m, "Node", py::multiple_inheritance())
            .def("get_input", &Flow::Node::getInput, py::arg("name"))
            .def("get_output", &Flow::Node::getOutput, py::arg("name"))
            .def("configure", &Flow::Node::configure);

    py::class_<Flow::SourceNode, Flow::Node>(m, "SourceNode", py::multiple_inheritance())
            .def("get_output", &Flow::SourceNode::getOutput, py::arg("name"));

    py::class_<std::deque<char>>(
            m, "ByteQueue",
            "The byte queue of an InputNode (filter \"stream-input\"), passed to its byte stream appender. Only valid during "
            "that call.")
            .def(
                    "append", [](std::deque<char>& self, py::buffer data) {
                        py::buffer_info info           = data.request();
                        py::ssize_t     expectedStride = info.itemsize;
                        for (py::ssize_t dim = info.ndim - 1; dim >= 0; --dim) {
                            if (info.shape[dim] > 1 and info.strides[dim] != expectedStride) {
                                throw py::value_error("ByteQueue.append: the data must be C-contiguous");
                            }
                            expectedStride *= info.shape[dim];
                        }
                        char const* bytes = static_cast<char const*>(info.ptr);
                        self.insert(self.end(), bytes, bytes + info.size * info.itemsize);
                    },
                    py::arg("data"), "Append the raw bytes of `data` (bytes, bytearray, or a contiguous array such as numpy int16 samples).")
            .def("__len__", [](std::deque<char> const& self) { return self.size(); });

    py::class_<Flow::InputNode, Flow::SourceNode>(m, "InputNode", py::multiple_inheritance())
            .def(py::init<const Core::Configuration&>(), py::arg("config"))
            .def_readonly_static("param_sample_rate", &Flow::InputNode::paramSampleRate)
            .def_readonly_static("choice_sample_type", &Flow::InputNode::choiceSampleType)
            .def_readonly_static("param_sample_type", &Flow::InputNode::paramSampleType)
            .def_readonly_static("param_track_count", &Flow::InputNode::paramTrackCount)
            .def_readonly_static("param_block_size", &Flow::InputNode::paramBlockSize)
            .def_static("filter_name", &Flow::InputNode::filterName)
            .def("set_parameter", &Flow::InputNode::setParameter, py::arg("name"), py::arg("value"))
            .def("configure", &Flow::InputNode::configure)
            .def(
                    "set_byte_stream_appender",
                    [](Flow::InputNode& self, py::typing::Callable<void(std::deque<char>&)> appender) {
                        // Wrapped by hand: pybind11's std::function caster would pass the queue, an lvalue reference, to
                        // Python as a copy, so the appended bytes would never reach the node. The Python function is
                        // released with the GIL held, as the node may be destroyed outside of Python.
                        std::shared_ptr<py::function> function(new py::function(std::move(appender)), [](py::function* f) {
                            py::gil_scoped_acquire gil;
                            delete f;
                        });
                        self.setByteStreamAppender([function](std::deque<char>& queue) {
                            py::gil_scoped_acquire gil;
                            (*function)(py::cast(&queue, py::return_value_policy::reference));
                        });
                    },
                    py::arg("appender"),
                    "Set the function the node calls with its ByteQueue when it needs more input. It appends raw samples, and calls "
                    "set_eos(True) on the node once the input has ended. The node starts at end of stream: call set_eos(False) first.")
            .def("get_eos", &Flow::InputNode::getEOS)
            .def("set_eos", &Flow::InputNode::setEOS, py::arg("eos"))
            .def("get_eos_received", &Flow::InputNode::getEOSReceived)
            .def("set_eos_received", &Flow::InputNode::setEOSReceived, py::arg("eos_received"))
            .def("get_reset_sample_count", &Flow::InputNode::getResetSampleCount)
            .def("set_reset_sample_count", &Flow::InputNode::setResetSampleCount, py::arg("reset_sample_count"));

    py::class_<Flow::Attributes, std::shared_ptr<Flow::Attributes>>(
            m, "Attributes", "Flow attributes of a port, e.g. its \"datatype\" and \"sample-rate\". Pass to Network.put_attributes.")
            .def(py::init<>())
            .def("set", py::overload_cast<const std::string&, const std::string&>(&Flow::Attributes::set), py::arg("name"), py::arg("value"))
            .def("get", &Flow::Attributes::get, py::arg("name"), "The value of `name`, or an empty string if it is not set.")
            .def("remove", &Flow::Attributes::remove, py::arg("name"))
            .def("merge", &Flow::Attributes::merge, py::arg("other"));

    py::class_<Flow::Network, Flow::AbstractNode>(m, "Network", py::multiple_inheritance())
            .def(py::init<const Core::Configuration&, bool>(), py::arg("config"), py::arg("load_from_file") = true)
            .def("build_from_string", &Flow::Network::buildFromString, py::arg("network"))
            .def("build_from_file", &Flow::Network::buildFromFile, py::arg("filename"))
            .def("set_type_name", &Flow::Network::setTypeName, py::arg("type_name"))
            .def("get_type_name", &Flow::Network::getTypeName, py::return_value_policy::reference_internal)
            .def("add_input_node", [](Flow::Network& self, const Core::Configuration& config) -> Flow::InputNode* {
                auto node = std::make_unique<Flow::InputNode>(config);
                if (!self.addNode(node.get()))
                    return nullptr;
                return node.release(); }, py::arg("config"), py::return_value_policy::reference_internal, "Create an InputNode and transfer its ownership to this network. Returns None if the node could not be added.")
            .def("get_node", &Flow::Network::getNode, py::return_value_policy::reference_internal, py::arg("name"))
            .def("add_link", &Flow::Network::addLink, py::arg("from_node_name"), py::arg("from_port_name"), py::arg("to_node_name"), py::arg("to_port_name"), py::arg("buffer") = 0u)
            .def("declare_parameter", &Flow::Network::declareParameter, py::arg("name"))
            .def("add_parameter_use", &Flow::Network::addParameterUse, py::keep_alive<1, 2>(), py::arg("node"), py::arg("name"), py::arg("value"))
            .def("add_input", &Flow::Network::addInput, py::arg("name"))
            .def("get_input", &Flow::Network::getInput, py::arg("name"))
            .def("add_output", &Flow::Network::addOutput, py::arg("name"))
            .def("get_output", &Flow::Network::getOutput, py::arg("name"))
            .def("output_name", [](Flow::Network const& self, Flow::PortId port) {
                        checkOutputPort(self, port);
                        return self.outputName(port); }, py::arg("port"))
            .def("outputs", [](const Flow::Network& self) {
                std::vector<std::pair<Flow::PortId, std::string>> outputs;
                self.outputs(outputs);
                return outputs; })
            .def("activate_output", [](Flow::Network& self, Flow::PortId port) {
                        checkOutputPort(self, port);
                        self.activateOutput(port); }, py::arg("port"))
            .def("put_data", [](Flow::Network& self, Flow::PortId port, const Flow::DataPtr<Flow::Data>& data) {
                        checkInputPort(self, port);
                        if (!self.acceptsData(port, data.get()))
                            throw py::type_error("input port " + std::to_string(port) + " does not take data of type " + data->datatype()->name() + " (see its \"datatype\" attribute)");
                        return self.putData(port, data.get()); }, py::arg("port"), py::arg("data").none(false), "Put data, or the Data.eos()/Data.ood() sentinel, on input `port`. The network keeps a reference while the data is queued.")
            .def("put_eos", [](Flow::Network& self, Flow::PortId port) {
                        checkInputPort(self, port);
                        return self.putEos(port); }, py::arg("port"), "Signal end of stream on input `port`.")
            .def("put_ood", [](Flow::Network& self, Flow::PortId port) {
                        checkInputPort(self, port);
                        return self.putOod(port); }, py::arg("port"), "Signal on input `port` that no more input is available for now; more may follow.")
            .def("get_port_link", [](Flow::Network& self, Flow::PortId port) {
                        checkOutputPort(self, port);
                        return self.getPortLink(port); }, py::arg("port"), py::return_value_policy::reference_internal)
            .def("get_data", &getData<Flow::Network>, py::arg("port"), getDataDoc)
            .def("put_attributes", [](Flow::Network& self, Flow::PortId port, const Flow::Attributes& attributes) {
                        checkInputPort(self, port);
                        std::string datatype = attributes.get("datatype");
                        if (!datatype.empty() && !Flow::Registry::instance().getDatatype(datatype))
                            throw py::value_error("unknown Flow datatype \"" + datatype + "\"");
                        return self.putAttributes(port, std::make_shared<const Flow::Attributes>(attributes)); }, py::arg("port"), py::arg("attributes"), "Declare the attributes (at least \"datatype\") of input `port`. Call before configure(). The network keeps a copy.")
            .def("get_attribute", [](Flow::Network& self, Flow::PortId port, const std::string& name) {
                        checkOutputPort(self, port);
                        return self.getAttribute(port, name); }, py::arg("port"), py::arg("name"))
            .def("set_parameter", &Flow::Network::setParameter, py::arg("name"), py::arg("value"))
            .def("configure", &Flow::Network::configure)
            .def("reset", &Flow::Network::reset)
            .def("go", &Flow::Network::go)
            .def("set_filename", &Flow::Network::setFilename, py::arg("filename"))
            .def("filename", &Flow::Network::filename, py::return_value_policy::reference_internal)
            .def("configure_all", &Flow::Network::configureAll);

    py::class_<Flow::DataSource, Flow::Network>(m, "FlowDataSource", py::multiple_inheritance())
            .def(py::init<const Core::Configuration&, bool>(), py::arg("config"), py::arg("load_from_file") = true)
            .def("get_data", &getData<Flow::DataSource>, py::arg("port"), getDataDoc);

    // DataSource::convert is not bound: Feature(data) does the same conversion (nothing overrides convert) and raises
    // TypeError for other data, where convert logs an error and fails.
    py::class_<Speech::DataSource, Flow::DataSource>(m, "DataSource")
            // no load_from_file, unlike Network and FlowDataSource: the constructor looks up the main output, so an empty
            // network ends the process
            .def(py::init<const Core::Configuration&>(), py::arg("config"))
            .def("initialize", &Speech::DataSource::initialize, py::arg("segment"))
            .def("finalize", &Speech::DataSource::finalize)
            .def("get_feature", &getFeature, py::arg("port"), "Pull the next data object from `port` and convert it to a Feature. At the end, returns the EOS or OOD sentinel, as get_data does.")
            .def(
                    "get_feature", [](Speech::DataSource& self) { return getFeature(self, self.mainPortId()); },
                    "get_feature on the main port.")
            .def("consume_data", static_cast<bool (Speech::DataSource::*)()>(&Speech::DataSource::getData))
            .def("main_port_id", &Speech::DataSource::mainPortId)
            .def("num_frames", &Speech::DataSource::nFrames, py::return_value_policy::reference_internal)
            .def("real_time", &Speech::DataSource::realTime)
            .def("set_progress_indication", &Speech::DataSource::setProgressIndication, py::arg("progress_indication"))
            .def("get_data", &getData<Speech::DataSource>, py::arg("port"), getDataDoc)
            .def("get_data", [](Speech::DataSource& self) { return getData(self, self.mainPortId()); }, "get_data on the main port.");

    // SpeechCorpusVisitor (Corpus.cc) is bound before Flow, so its sign_on(DataSource) overload is defined here, after
    // DataSource is registered; defined in Corpus.cc, its signature would name the C++ type Speech::DataSource.
    py::reinterpret_borrow<py::class_<Speech::CorpusVisitor>>(py::type::of<Speech::CorpusVisitor>())
            .def(
                    "sign_on",
                    [](Speech::CorpusVisitor& self, Speech::DataSource& dataSource) {
                        // the visitor holds a shared_ptr; keep_alive ties the Python-owned DataSource to the visitor
                        std::shared_ptr<Speech::DataSource> shared(&dataSource, [](Speech::DataSource*) {});
                        if (self.isSignedOn(shared)) {
                            throw py::value_error("sign_on: the data source is already signed on to this visitor");
                        }
                        self.signOn(shared);
                    },
                    py::arg("data_source"), py::keep_alive<1, 2>(), "Raises ValueError if the data source is already signed on.");
}
