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
#ifndef _CORE_THREAD_POOL_HH
#define _CORE_THREAD_POOL_HH

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <Core/Assertions.hh>
#include <Core/Types.hh>

namespace Core {

/**
 * A basic thread pool implementation offering a very simple shared memory
 * Map-Reduce framework.
 *
 * The threads are created once and live as long as the pool lives.
 *
 * The idea is that a list of task gets processed by a number of Mapper
 * objects and the results of the Mappers are afterwards combined with a
 * Reducer object. The mapper should store the intermediate results.
 * Each mapper runs in a separate thread. Only one reducer will be used.
 *
 * See ThreadPool.
 */

template<class M>
class NullReducer {
public:
    void reduce(M*) {}
};

template<class T>
class NullMapper {
public:
    NullMapper* clone() const {
        return new NullMapper();
    }
    void map(const T& t) {}
    void reset() {}
};

// Mapper that just runs the submitted function
class FunctionMapper {
public:
    FunctionMapper* clone() const {
        return new FunctionMapper();
    }
    void map(std::function<void()> const& f) {
        f();
    }
    void reset() {}
};

/**
 * Thread pool implementation used by ThreadPool.
 * Implementation is inspired and partly adapted from
 * thread_pool in the Boost library.
 */
template<class T, class M, class R>
class ThreadPoolImpl {
public:
    typedef T                       Task;
    typedef M                       Mapper;
    typedef R                       Reducer;
    typedef ThreadPoolImpl<T, M, R> Self;

    ThreadPoolImpl()
            : activeThreads_(0),
              terminate_(false) {}
    ThreadPoolImpl(const ThreadPoolImpl&)            = delete;
    ThreadPoolImpl& operator=(const ThreadPoolImpl&) = delete;
    ~ThreadPoolImpl() {
        shutdown();
    }

    void init(u32 numThreads, const Mapper& mapper) {
        std::lock_guard<std::mutex> lock(mutex_);
        verify_eq(threads_.size(), 0);
        // All mappers exist before the first thread starts, so mappers_ does not reallocate under a running thread.
        for (u32 t = 0; t < numThreads; ++t) {
            mappers_.emplace_back(mapper.clone());
            mappers_.back()->reset();
        }
        // A new thread counts as active until it finds no task to run.
        activeThreads_ = numThreads;
        for (u32 t = 0; t < numThreads; ++t) {
            threads_.emplace_back(&Self::workerLoop, this, mappers_[t].get());
        }
    }

    void reset() {
        wait();
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& mapper : mappers_) {
            mapper->reset();
        }
    }

    void submit(const Task& task) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            tasks_.push_back(task);
        }
        newTask_.notify_one();
    }

    void wait() const {
        std::unique_lock<std::mutex> lock(mutex_);
        threadIdle_.wait(lock, [this] { return activeThreads_ == 0 && tasks_.empty(); });
    }

    /**
     * Waits for all tasks to be finished, then stops and joins all threads.
     * Calling it again does nothing.
     */
    void shutdown() {
        wait();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            terminate_ = true;
        }
        newTask_.notify_all();
        // Destroying a std::jthread joins it.
        threads_.clear();
    }

    void combine(Reducer* reducer) {
        wait();
        for (auto& mapper : mappers_) {
            reducer->reduce(mapper.get());
        }
    }

    u32 numRunningThreads() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return activeThreads_;
    }

    u32 numWaitingTasks() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return tasks_.size();
    }

    bool empty() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return tasks_.empty();
    }

private:
    // Declared before threads_, so that the threads are joined before their mappers are destroyed.
    std::vector<std::unique_ptr<Mapper>> mappers_;
    std::deque<Task>                     tasks_;
    // Number of threads that are not waiting for a new task. Guarded by mutex_, like all other members except threads_.
    u32                             activeThreads_;
    bool                            terminate_;
    mutable std::mutex              mutex_;
    mutable std::condition_variable threadIdle_;
    std::condition_variable         newTask_;
    // Only touched by the thread that owns the pool (init and shutdown).
    std::vector<std::jthread> threads_;

    /**
     * Main loop of a worker thread: runs tasks until the pool is shut down.
     */
    void workerLoop(Mapper* mapper) {
        std::unique_lock<std::mutex> lock(mutex_);
        while (true) {
            while (tasks_.empty() && !terminate_) {
                --activeThreads_;
                threadIdle_.notify_all();
                newTask_.wait(lock);
                ++activeThreads_;
            }
            if (terminate_) {
                --activeThreads_;
                threadIdle_.notify_all();
                return;
            }
            Task task = std::move(tasks_.front());
            tasks_.pop_front();
            lock.unlock();
            mapper->map(task);
            lock.lock();
        }
    }
};

/**
 * The class Task (T) should carry the input data. It has no required members.
 * Task can either be a type or a pointer to the task type. In the latter case
 * the Mapper or the Reducer has to delete the Task.
 * Pointers should be chosen if copying a Task object is expensive, if the
 * Task is modified by the Mapper, or if the Tasks are used in the Reducer.
 *
 * The class Mapper (M) must have the following methods:
 * class Mapper {
 *   // create a new Mapper object
 *   Mapper* Clone() const;
 *   // process task data
 *   void Map(Task &t);
 *   // clear all intermediate results.
 *   // called with ThreadPool::Reset()
 *   void Reset()
 *  };
 *
 *  The class Reducer (R) must have the following method:
 *  class Reducer {
 *    // accumulate the results of a Mapper
 *    void Reduce(Mapper *mapper);
 *  };
 */
template<class T, class M = NullMapper<T>, class R = NullReducer<M>>
class ThreadPool {
public:
    typedef ThreadPoolImpl<T, M, R> Impl;
    typedef typename Impl::Task     Task;
    typedef typename Impl::Mapper   Mapper;
    typedef typename Impl::Reducer  Reducer;

    ThreadPool()
            : impl_(new Impl()) {}
    virtual ~ThreadPool() {
        impl_->shutdown();
        delete impl_;
    }

    /**
     * initialize the pool with the given number of threads and copies of
     * of the given prototype Mapper.
     */
    void init(u32 num_threads, const Mapper& mapper = Mapper()) {
        impl_->init(num_threads, mapper);
    }
    /**
     * reset all mappers.
     * waits for all tasks to be finished before resetting the mappers.
     */
    void reset() {
        impl_->reset();
    }
    /**
     * submit a new task to be processed by a mapper.
     */
    void submit(const Task& task) {
        impl_->submit(task);
    }
    /**
     * wait for all tasks to be completed.
     */
    void wait() {
        impl_->wait();
    }
    /**
     * combine the results of the mappers using the given reducer.
     * waits for all tasks to be finished before applying the reducer.
     */
    void combine(Reducer* reducer) {
        impl_->combine(reducer);
    }

protected:
    Impl* impl_;

private:
    ThreadPool(const ThreadPool&);
    void operator=(const ThreadPool&);
};

}  // namespace Core

#endif  // _CORE_THREAD_POOL_HH
