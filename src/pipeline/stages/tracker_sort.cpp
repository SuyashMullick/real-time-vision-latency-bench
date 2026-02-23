#include "tracker_sort.h"
#include <fstream>
#include <algorithm>
#include <limits>
#include <cmath>

// --- Kalman Tracker ---
KalmanTracker::KalmanTracker(const BoundingBox& bbox, int id) : id(id) {
    kf_.init(7, 4, 0);
    
    kf_.transitionMatrix = (cv::Mat_<float>(7, 7) << 
        1, 0, 0, 0, 1, 0, 0,
        0, 1, 0, 0, 0, 1, 0,
        0, 0, 1, 0, 0, 0, 1,
        0, 0, 0, 1, 0, 0, 0,  
        0, 0, 0, 0, 1, 0, 0,
        0, 0, 0, 0, 0, 1, 0,
        0, 0, 0, 0, 0, 0, 1);
        
    kf_.measurementMatrix = (cv::Mat_<float>(4, 7) << 
        1, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0);
        
    float w = bbox.x2 - bbox.x1;
    float h = bbox.y2 - bbox.y1;
    float cx = bbox.x1 + w / 2.0f;
    float cy = bbox.y1 + h / 2.0f;
    float area = w * h;
    float ratio = w / h;
    
    kf_.statePre.at<float>(0) = cx;
    kf_.statePre.at<float>(1) = cy;
    kf_.statePre.at<float>(2) = area;
    kf_.statePre.at<float>(3) = ratio;
    kf_.statePre.at<float>(4) = 0;
    kf_.statePre.at<float>(5) = 0;
    kf_.statePre.at<float>(6) = 0;
    
    kf_.statePost = kf_.statePre.clone();
    
    cv::setIdentity(kf_.errorCovPre, cv::Scalar::all(1));
    cv::setIdentity(kf_.errorCovPost, cv::Scalar::all(1));
    cv::setIdentity(kf_.processNoiseCov, cv::Scalar::all(1e-2));
    cv::setIdentity(kf_.measurementNoiseCov, cv::Scalar::all(1e-1));
}

void KalmanTracker::predict() {
    kf_.predict();
    age += 1;
    if (time_since_update > 0)
        hit_streak = 0;
    time_since_update += 1;
}

void KalmanTracker::update(const BoundingBox& bbox) {
    time_since_update = 0;
    hits += 1;
    hit_streak += 1;
    
    float w = bbox.x2 - bbox.x1;
    float h = bbox.y2 - bbox.y1;
    float cx = bbox.x1 + w / 2.0f;
    float cy = bbox.y1 + h / 2.0f;
    float area = w * h;
    float ratio = w / h;
    
    cv::Mat measurement = (cv::Mat_<float>(4, 1) << cx, cy, area, ratio);
    kf_.correct(measurement);
}

BoundingBox KalmanTracker::get_state() const {
    float cx = kf_.statePost.at<float>(0);
    float cy = kf_.statePost.at<float>(1);
    float area = std::max(0.0f, kf_.statePost.at<float>(2));
    float ratio = std::max(0.0f, kf_.statePost.at<float>(3));
    
    float w = std::sqrt(area * ratio);
    float h = (w > 1e-4f) ? area / w : 0.0f;
    
    BoundingBox bbox;
    bbox.x1 = cx - w / 2.0f;
    bbox.y1 = cy - h / 2.0f;
    bbox.x2 = cx + w / 2.0f;
    bbox.y2 = cy + h / 2.0f;
    bbox.conf = 1.0f;
    bbox.track_id = id;
    return bbox;
}


// --- Tracker Stage ---
TrackerStage::TrackerStage(const PipelineConfig& config) : config_(config) {}

double TrackerStage::iou(const BoundingBox& a, const BoundingBox& b) {
    float xx1 = std::max(a.x1, b.x1);
    float yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2);
    float yy2 = std::min(a.y2, b.y2);
    float w = std::max(0.0f, xx2 - xx1);
    float h = std::max(0.0f, yy2 - yy1);
    float inter = w * h;
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return (double)(inter / (area_a + area_b - inter + 1e-6));
}

// Simple greedy matching which behaves similarly to Hungarian when costs are binary thresholded
void TrackerStage::solve_hungarian(const std::vector<std::vector<double>>& cost_matrix, std::vector<int>& assignment) {
    int rows = cost_matrix.size();
    if (rows == 0) return;
    int cols = cost_matrix[0].size();
    
    assignment.assign(rows, -1);
    
    struct Match { int r, c; double cost; };
    std::vector<Match> matches;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            matches.push_back({r, c, cost_matrix[r][c]});
        }
    }
    
    std::sort(matches.begin(), matches.end(), [](const Match& a, const Match& b) {
        return a.cost < b.cost;
    });
    
    std::vector<bool> row_covered(rows, false);
    std::vector<bool> col_covered(cols, false);
    
    for (const auto& m : matches) {
        if (!row_covered[m.r] && !col_covered[m.c]) {
            assignment[m.r] = m.c;
            row_covered[m.r] = true;
            col_covered[m.c] = true;
        }
    }
}

void TrackerStage::process(FrameData* frame) {
    frame->trace.t_track_start = timing::now();

    for (auto& trk : trackers_) {
        trk.predict();
    }
    
    std::vector<BoundingBox> predicted_boxes;
    std::vector<int> active_tracks_idx;
    for (size_t i = 0; i < trackers_.size(); ++i) {
        if (trackers_[i].time_since_update > 0) { // Still predicting
            predicted_boxes.push_back(trackers_[i].get_state());
            active_tracks_idx.push_back(i);
        }
    }

    int trk_num = predicted_boxes.size();
    int det_num = frame->detections.size();
    
    std::vector<std::vector<double>> cost_matrix(trk_num, std::vector<double>(det_num, 0.0));
    for (int t = 0; t < trk_num; ++t) {
        for (int d = 0; d < det_num; ++d) {
            // Sort uses 1 - IOU as cost
            cost_matrix[t][d] = 1.0 - iou(predicted_boxes[t], frame->detections[d]);
        }
    }
    
    std::vector<int> assignment;
    solve_hungarian(cost_matrix, assignment);
    
    std::vector<bool> det_assigned(det_num, false);
    for (int t = 0; t < trk_num; ++t) {
        int d = assignment[t];
        if (d >= 0 && cost_matrix[t][d] <= (1.0 - config_.iou)) {
            trackers_[active_tracks_idx[t]].update(frame->detections[d]);
            det_assigned[d] = true;
        }
    }
    
    for (int d = 0; d < det_num; ++d) {
        if (!det_assigned[d]) {
            trackers_.emplace_back(frame->detections[d], next_id_++);
        }
    }
    
    auto it = trackers_.begin();
    while (it != trackers_.end()) {
        if (it->time_since_update > 15) { // max_age
            it = trackers_.erase(it);
        } else {
            ++it;
        }
    }

    frame->tracks.clear();
    for (const auto& trk : trackers_) {
        // min_hits = 3
        if (trk.hit_streak >= 3 || frame->frame_id <= 3) {
            frame->tracks.push_back(trk.get_state());
        }
    }
    
    std::string tracks_filename = "results/raw/" + config_.out_name + "_tracks.csv";
    std::ofstream trk_file(tracks_filename, std::ios::app);
    
    static bool headers_written = false;
    if (!headers_written && trk_file.is_open()) {
        trk_file << "frame_id,track_id,x1,y1,x2,y2\n";
        headers_written = true;
    }
    
    if (trk_file.is_open()) {
        for (const auto& tb : frame->tracks) {
            trk_file << frame->frame_id << "," << tb.track_id << "," 
                     << tb.x1 << "," << tb.y1 << "," << tb.x2 << "," << tb.y2 << "\n";
        }
    }

    frame->trace.num_tracks = frame->tracks.size();
    frame->trace.t_track_end = timing::now();
}
