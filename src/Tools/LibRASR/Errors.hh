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

#ifndef _LIBRASR_ERRORS_HH
#define _LIBRASR_ERRORS_HH

#include <stdexcept>
#include <utility>

#include <Core/Expected.hh>

// Raise errors in python as `RuntimeError`

inline void throwOnError(Core::Status const& status) {
    if (not status.ok()) {
        throw std::runtime_error(status.message());
    }
}

template<typename T>
T valueOrThrow(Core::Expected<T> result) {
    if (not result) {
        throw std::runtime_error(result.error().message());
    }
    return std::move(*result);
}

#endif  // _LIBRASR_ERRORS_HH
