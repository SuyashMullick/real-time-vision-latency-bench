#pragma once
#include "../pipeline.h"
#include <opencv2/opencv.hpp>
#include <vector>

class KalmanTracker {
public:
    KalmanTracker(const BoundingBox& bbox, int id);
    
    void predict();
    void update(const BoundingBox& bbox);
    BoundingBox get_state() const;

    int id;
    int time_since_update = 0;
    int hits = 0;
    int hit_streak = 0;
    int age = 0;

private:
    cv::KalmanFilter kf_;
};

class TrackerStage {
public:
    explicit TrackerStage(const PipelineConfig& config);
    
    void process(FrameData* frame);

private:
    double iou(const BoundingBox& a, const BoundingBox& b);
    void solve_hungarian(const std::vector<std::vector<double>>& cost_matrix, std::vector<int>& assignment);

    PipelineConfig config_;
    std::vector<KalmanTracker> trackers_;
    int next_id_ = 1;
};
