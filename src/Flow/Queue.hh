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
#ifndef _FLOW_QUEUE_HH
#define _FLOW_QUEUE_HH

#include <condition_variable>
#include <mutex>
#include <queue>

#include "Data.hh"

namespace Flow {

/**
 * Queue of data packets between two nodes.
 *
 * The plain methods (put, get, isEmpty, ...) are not synchronized and are used by fast links,
 * whose nodes run in the same thread. The *Atomar and *Blocking methods are synchronized.
 */
class Queue {
public:
    inline void clear() {
        while (l_.size())
            l_.pop();
    }
    inline size_t size() const {
        return l_.size();
    }
    inline bool isEmpty() const {
        return (l_.size() == 0);
    }
    inline bool isEmptyAtomar() const {
        std::lock_guard<std::mutex> lock(m_);
        return isEmpty();
    }

    inline void put(Data* d) {
        l_.push(DataPtr<Data>(d));
    }
    inline void putAtomar(Data* d) {
        {
            std::lock_guard<std::mutex> lock(m_);
            l_.push(DataPtr<Data>(d));
        }
        c_.notify_all();
    }
    template<class T>
    inline void get(DataPtr<T>& d) {
        d = l_.front();
        l_.pop();
    }
    template<class T>
    inline void getBlocking(DataPtr<T>& d) {
        std::unique_lock<std::mutex> lock(m_);
        c_.wait(lock, [this] { return !isEmpty(); });
        get(d);
    }

private:
    mutable std::mutex        m_;
    std::queue<DataPtr<Data>> l_;
    std::condition_variable   c_;
};

}  // namespace Flow

#endif  // _FLOW_QUEUE_HH
