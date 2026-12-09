/** Copyright 2020 RWTH Aachen University. All rights reserved.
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
#ifndef _SEARCH_TYPES_HH
#define _SEARCH_TYPES_HH

#include <Core/Types.hh>
#include <Math/Utilities.hh>

namespace Search {

typedef f32                     Score;
typedef u32                     TimeframeIndex;
static constexpr TimeframeIndex InvalidTimeframeIndex = Core::Type<u32>::max;

typedef u32                Index;
typedef std::vector<Index> IndexVector;
static const Index         noIndex = Core::Type<Index>::max;

/*
 * Whether a score is non-finite, i.e. infinite or at least the maximum representable score
 */
inline bool isInfinite(Score score) {
    return Math::isinf(score) or score >= Core::Type<Score>::max;
}

}  // namespace Search

#endif  // _SEARCH_TYPES_HH
