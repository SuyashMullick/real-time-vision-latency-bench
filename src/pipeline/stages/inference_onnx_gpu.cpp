#include "inference_onnx_gpu.h"
#include <iostream>
#include <vector>
#include <onnxruntime_cxx_api.h>

struct InferenceStage::Impl {
    Ort::Env env;
    Ort::Session session{nullptr};
    Ort::AllocatorWithDefaultOptions allocator;
    
    std::vector<const char*> input_names;
    std::vector<const char*> output_names;
    
    std::vector<int64_t> input_shape;
    size_t input_tensor_size;
    
    Impl() : env(ORT_LOGGING_LEVEL_WARNING, "LatencyBench") {}
};

InferenceStage::InferenceStage(const PipelineConfig& config)
    : config_(config), impl_(std::make_unique<Impl>()) {}

InferenceStage::~InferenceStage() = default;

bool InferenceStage::init() {
    std::string model_path = "models/yolov8n.onnx";
    
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    // Append CUDA execution provider
    OrtCUDAProviderOptions cuda_options;
    cuda_options.device_id = 0;
    session_options.AppendExecutionProvider_CUDA(cuda_options);

    try {
        impl_->session = Ort::Session(impl_->env, model_path.c_str(), session_options);
        
        // Setup IO info
        impl_->input_names.push_back("images");
        impl_->output_names.push_back("output0");
        
        auto type_info = impl_->session.GetInputTypeInfo(0);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        impl_->input_shape = tensor_info.GetShape();
        if (impl_->input_shape[0] == -1) impl_->input_shape[0] = 1; // batch=1
        
        impl_->input_tensor_size = 1;
        for (auto dim : impl_->input_shape) {
            impl_->input_tensor_size *= dim;
        }
        
        std::cout << "ONNX Runtime CUDA model loaded: " << model_path << "\n";
        return true;
    } catch (const Ort::Exception& e) {
        std::cerr << "Failed to load ONNX model: " << e.what() << "\n";
        return false;
    }
}

void InferenceStage::process(FrameData* frame) {
    frame->trace.t_infer_start = timing::now();

    // Create input tensor
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        frame->preprocessed_image.ptr<float>(),
        impl_->input_tensor_size,
        impl_->input_shape.data(),
        impl_->input_shape.size()
    );

    // Run inference
    auto output_tensors = impl_->session.Run(
        Ort::RunOptions{nullptr},
        impl_->input_names.data(),
        &input_tensor,
        1,
        impl_->output_names.data(),
        1
    );

    // Copy to flat output buffer
    float* output_data = output_tensors[0].GetTensorMutableData<float>();
    auto type_info = output_tensors[0].GetTensorTypeAndShapeInfo();
    auto shape = type_info.GetShape();
    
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
        
        for (int c = 0; c < dimensions - 4; ++c) {
            float conf = output_data[(c + 4) * rows + i];
            if (conf > max_conf) {
                max_conf = conf;
                max_class_id = c;
            }
        }

        if (max_conf >= config_.conf) {
            float cx = output_data[0 * rows + i];
            float cy = output_data[1 * rows + i];
            float w = output_data[2 * rows + i];
            float h = output_data[3 * rows + i];

            int left = static_cast<int>((cx - 0.5f * w) * x_factor);
            int top = static_cast<int>((cy - 0.5f * h) * y_factor);
            int width = static_cast<int>(w * x_factor);
            int height = static_cast<int>(h * y_factor);

            boxes.emplace_back(left, top, width, height);
            confidences.push_back(max_conf);
            class_ids.push_back(max_class_id);
        }
    }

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
    frame->trace.t_infer_end = timing::now();
}
