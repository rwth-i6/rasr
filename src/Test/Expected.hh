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
#ifndef _TEST_EXPECTED_HH
#define _TEST_EXPECTED_HH

#include <string>
#include <utility>

#include <cppunit/extensions/HelperMacros.h>

#include <Core/Expected.hh>

namespace Test {

// `Ok` if `result` holds a value
template<typename T>
Core::StatusCode errorCode(Core::Expected<T> const& result) {
    return result ? Core::StatusCode::Ok : result.error().code();
}

// Returns the value of `result`, fails the test with the error message if it has none
template<typename T>
T expectValue(Core::Expected<T> result) {
    CPPUNIT_ASSERT_MESSAGE(result ? std::string() : result.error().message(), result.has_value());
    return std::move(*result);
}

}  // namespace Test

#endif  // _TEST_EXPECTED_HH
