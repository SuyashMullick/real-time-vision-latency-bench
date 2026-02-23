#include "inference_openvino.h"
#include <iostream>

InferenceStage::InferenceStage(const PipelineConfig& config) : config_(config) {}

bool InferenceStage::init() {
    try {
        compiled_model_ = core_.compile_model(config_.model_path, "CPU");
        infer_request_ = compiled_model_.create_infer_request();
        std::cout << "OpenVINO model loaded: " << config_.model_path << "\n";
    } catch (const std::exception& e) {
        std::cerr << "OpenVINO init failed: " << e.what() << "\n";
        return false;
    }
    return true;
}

void InferenceStage::process(FrameData* frame) {
    frame->trace.t_infer_start = timing::now();

    auto input_port = compiled_model_.input();
    ov::Tensor input_tensor(input_port.get_element_type(), input_port.get_shape(), frame->preprocessed_image.data);
    
    infer_request_.set_input_tensor(input_tensor);
    infer_request_.infer();
    
    auto output_tensor = infer_request_.get_output_tensor(0);
    const float* output_data = output_tensor.data<float>();
    
    postprocess(frame, output_data, output_tensor.get_shape());

    frame->trace.t_infer_end = timing::now();
}

void InferenceStage::postprocess(FrameData* frame, const float* output, const ov::Shape& shape) {
    // YOLOv8 expected output shape: [1, 84, 8400]
    int dimensions = shape[1];
    int rows = shape[2];

    frame->detections.clear();

    float orig_w = static_cast<float>(frame->image.cols);
    float orig_h = static_cast<float>(frame->image.rows);
    float x_factor = orig_w / 640.0f;
    float y_factor = orig_h / 640.0f;

    std::vector<int> class_ids;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;

    for (int i = 0; i < rows; ++i) {
        float max_conf = 0.0f;
        int max_class_id = -1;
        
        // Find highest class confidence
        for (int c = 0; c < dimensions - 4; ++c) {
            float conf = output[(c + 4) * rows + i];
            if (conf > max_conf) {
                max_conf = conf;
                max_class_id = c;
            }
        }

        if (max_conf >= config_.conf) {
            float cx = output[0 * rows + i];
            float cy = output[1 * rows + i];
            float w = output[2 * rows + i];
            float h = output[3 * rows + i];

            int left = static_cast<int>((cx - 0.5f * w) * x_factor);
            int top = static_cast<int>((cy - 0.5f * h) * y_factor);
            int width = static_cast<int>(w * x_factor);
            int height = static_cast<int>(h * y_factor);

            boxes.emplace_back(left, top, width, height);
            confidences.push_back(max_conf);
            class_ids.push_back(max_class_id);
        }
    }

    // NMS
    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, config_.conf, config_.iou, indices);

    for (int idx : indices) {
        BoundingBox bbox;
        const auto& rect = boxes[idx];
        bbox.x1 = rect.x;
        bbox.y1 = rect.y;
        bbox.x2 = rect.x + rect.width;
        bbox.y2 = rect.y + rect.height;
        bbox.conf = confidences[idx];
        bbox.class_id = class_ids[idx];
        bbox.track_id = -1;
        
        frame->detections.push_back(bbox);
    }
    
    frame->trace.num_detections = frame->detections.size();
}
