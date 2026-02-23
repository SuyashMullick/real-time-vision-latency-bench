#define CATCH_CONFIG_MAIN
#include <catch.hpp>

#include "pipeline/pipeline.h"
#include "pipeline/messaging/spsc_ring.h"
#include "pipeline/stages/tracker_sort.h"
#include <thread>
#include <vector>

TEST_CASE("SPSC Ring Buffer works correctly under concurrent load", "[spsc]") {
    SPSCRingBuffer<int> ring(10);
    REQUIRE(ring.size() == 0);
    REQUIRE(ring.capacity() == 10);
    
    // Single thread basic
    REQUIRE(ring.push(42));
    REQUIRE(ring.size() == 1);
    
    int val = 0;
    REQUIRE(ring.pop(val));
    REQUIRE(val == 42);
    REQUIRE(ring.size() == 0);
    
    // Concurrency
    std::atomic<int> sum_pushed{0};
    std::atomic<int> sum_popped{0};
    const int num_items = 10000;
    
    std::thread producer([&]() {
        for (int i = 1; i <= num_items; ++i) {
            while (!ring.push(i)) { std::this_thread::yield(); }
            sum_pushed += i;
        }
    });
    
    std::thread consumer([&]() {
        for (int i = 1; i <= num_items; ++i) {
            int v = 0;
            while (!ring.pop(v)) { std::this_thread::yield(); }
            sum_popped += v;
        }
    });
    
    producer.join();
    consumer.join();
    
    REQUIRE(sum_pushed.load() == sum_popped.load());
    REQUIRE(ring.size() == 0);
}

TEST_CASE("Timestamp ordering invariants", "[timing]") {
    timing::FrameTrace t;
    t.t_capture_start = timing::now(); std::this_thread::sleep_for(std::chrono::milliseconds(1));
    t.t_capture_end = timing::now(); std::this_thread::sleep_for(std::chrono::milliseconds(1));
    t.t_preprocess_start = timing::now(); std::this_thread::sleep_for(std::chrono::milliseconds(1));
    t.t_preprocess_end = timing::now();
    
    REQUIRE(timing::diff_us(t.t_capture_start, t.t_capture_end) > 0);
    REQUIRE(timing::diff_us(t.t_capture_end, t.t_preprocess_start) > 0);
    REQUIRE(timing::diff_us(t.t_preprocess_start, t.t_preprocess_end) > 0);
}

TEST_CASE("SORT tracker basic sanity with synthetic detections", "[tracker]") {
    PipelineConfig cfg;
    TrackerStage tracker(cfg);
    
    FrameData f1;
    f1.frame_id = 1;
    f1.detections = {{100, 100, 150, 150, 0.9f, 0, -1}};
    tracker.process(&f1);
    
    REQUIRE(f1.tracks.size() == 1);
    REQUIRE(f1.tracks[0].track_id == 1);
    
    FrameData f2;
    f2.frame_id = 2;
    // slightly moved detection
    f2.detections = {{105, 105, 155, 155, 0.95f, 0, -1}};
    tracker.process(&f2);
    
    REQUIRE(f2.tracks.size() == 1);
    REQUIRE(f2.tracks[0].track_id == 1); // should map to same track (Kalman Tracker matched)
    
    // Jump away (new track)
    FrameData f3;
    f3.frame_id = 3;
    f3.detections = {{400, 400, 450, 450, 0.9f, 0, -1}};
    tracker.process(&f3);
    
    REQUIRE(f3.tracks.size() == 2);
    
    bool id2_found = false;
    for (const auto& trk : f3.tracks) {
        if (trk.track_id == 2) id2_found = true;
    }
    REQUIRE(id2_found);
}
