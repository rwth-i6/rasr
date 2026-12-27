/** Copyright 2026 RWTH Aachen University. All rights reserved.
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

#ifndef _CORE_PROTOBUF_HH
#define _CORE_PROTOBUF_HH

#include <string_view>

#include "Expected.hh"
#include "Status.hh"
#include "Types.hh"

/*
 * Minimal reader for serialized protobuf messages, to get a few fields out of a message without depending on the
 * protobuf library and generated code. Values are not copied, `bytes` points into the message.
 * See https://protobuf.dev/programming-guides/encoding
 */
namespace Core {

struct ProtobufField {
    u32              number;
    u32              wireType;
    u64              varint;  // Value of varint fields (wire type 0)
    std::string_view bytes;   // Value of length-delimited fields (wire type 2), e.g. strings and nested messages
};

// Reads the varint at `position` and advances `position` behind it, returns false if it is malformed
inline bool readProtobufVarint(std::string_view data, size_t& position, u64& value) {
    value = 0u;
    for (u32 shift = 0u; shift < 64u and position < data.size(); shift += 7u) {
        u8 byte = static_cast<u8>(data[position++]);
        value |= static_cast<u64>(byte & 0x7fu) << shift;
        if ((byte & 0x80u) == 0u) {
            return true;
        }
    }
    return false;
}

/*
 * Calls `visit(ProtobufField const&)`, which returns a Status, for each field of the message.
 * Stops at the first error and returns it. Malformed messages are an error with code InvalidFileFormat.
 */
template<typename Visit>
Status forEachProtobufField(std::string_view message, Visit visit) {
    auto malformed = [] { return Status(StatusCode::InvalidFileFormat, "malformed protobuf message"); };

    size_t position = 0ul;
    while (position < message.size()) {
        u64 key;
        if (not readProtobufVarint(message, position, key)) {
            return malformed();
        }
        ProtobufField field{static_cast<u32>(key >> 3u), static_cast<u32>(key & 7u), 0u, {}};
        u64           length = 0u;
        switch (field.wireType) {
            case 0u:
                if (not readProtobufVarint(message, position, field.varint)) {
                    return malformed();
                }
                break;
            case 1u: length = 8u; break;
            case 2u:
                if (not readProtobufVarint(message, position, length)) {
                    return malformed();
                }
                break;
            case 5u: length = 4u; break;
            default: return malformed();
        }
        if (length > message.size() - position) {
            return malformed();
        }
        if (field.wireType == 2u) {
            field.bytes = message.substr(position, length);
        }
        position += length;
        TRY(visit(field));
    }
    return Status();
}

}  // namespace Core

#endif  // _CORE_PROTOBUF_HH
