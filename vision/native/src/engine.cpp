#include "engine.hpp"
#include "mediapipe_face.hpp"
#include "tracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

#if defined(VISION_CORE_HAS_OPENCV)
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/face.hpp>
#endif

namespace vision {
namespace {

std::uint32_t channel_count(const vision_pixel_format format) {
    switch (format) {
        case VISION_PIXEL_FORMAT_GRAY8:
            return 1;
        case VISION_PIXEL_FORMAT_BGR24:
        case VISION_PIXEL_FORMAT_RGB24:
            return 3;
        case VISION_PIXEL_FORMAT_BGRA32:
        case VISION_PIXEL_FORMAT_RGBA32:
            return 4;
        default:
            return 0;
    }
}

double gray_value(const std::uint8_t* pixel, const vision_pixel_format format) {
    if (format == VISION_PIXEL_FORMAT_GRAY8) {
        return static_cast<double>(pixel[0]);
    }

    const bool rgb_order =
        format == VISION_PIXEL_FORMAT_RGB24 || format == VISION_PIXEL_FORMAT_RGBA32;
    const double red = static_cast<double>(pixel[rgb_order ? 0 : 2]);
    const double green = static_cast<double>(pixel[1]);
    const double blue = static_cast<double>(pixel[rgb_order ? 2 : 0]);
    return 0.299 * red + 0.587 * green + 0.114 * blue;
}

#if defined(VISION_CORE_HAS_OPENCV)
cv::Mat frame_as_bgr(const vision_frame& frame) {
    const int source_type = frame.pixel_format == VISION_PIXEL_FORMAT_GRAY8
        ? CV_8UC1
        : (frame.pixel_format == VISION_PIXEL_FORMAT_BGR24 ||
           frame.pixel_format == VISION_PIXEL_FORMAT_RGB24)
            ? CV_8UC3
            : CV_8UC4;
    cv::Mat source(
        static_cast<int>(frame.height),
        static_cast<int>(frame.width),
        source_type,
        const_cast<std::uint8_t*>(frame.data),
        static_cast<std::size_t>(frame.stride_bytes)
    );
    cv::Mat bgr;
    switch (frame.pixel_format) {
        case VISION_PIXEL_FORMAT_GRAY8:
            cv::cvtColor(source, bgr, cv::COLOR_GRAY2BGR);
            break;
        case VISION_PIXEL_FORMAT_RGB24:
            cv::cvtColor(source, bgr, cv::COLOR_RGB2BGR);
            break;
        case VISION_PIXEL_FORMAT_BGRA32:
            cv::cvtColor(source, bgr, cv::COLOR_BGRA2BGR);
            break;
        case VISION_PIXEL_FORMAT_RGBA32:
            cv::cvtColor(source, bgr, cv::COLOR_RGBA2BGR);
            break;
        case VISION_PIXEL_FORMAT_BGR24:
            bgr = source;
            break;
        default:
            throw std::runtime_error("Unsupported pixel format for OpenCV inference");
    }
    return bgr;
}
#endif

}  // namespace

class Engine::FaceDetector final {
public:
    explicit FaceDetector(const vision_config& config) {
#if defined(VISION_CORE_HAS_OPENCV)
        detector_ = cv::FaceDetectorYN::create(
            config.face_detector_model_path,
            "",
            cv::Size(320, 320),
            config.face_score_threshold,
            config.face_nms_threshold,
            5000
        );
        if (detector_.empty()) {
            throw std::runtime_error("OpenCV could not create the YuNet face detector");
        }
#else
        (void)config;
        throw std::runtime_error("vision_core was built without OpenCV model support");
#endif
    }

    void detect(
        const vision_frame& frame,
        const std::uint32_t max_faces,
        vision_result& result
    ) {
#if defined(VISION_CORE_HAS_OPENCV)
        cv::Mat bgr = frame_as_bgr(frame);

        detector_->setInputSize(bgr.size());
        cv::Mat detections;
        detector_->detect(bgr, detections);
        const std::uint32_t detected_count = detections.empty()
            ? 0U
            : static_cast<std::uint32_t>(detections.rows);
        result.face_count = std::min(max_faces, detected_count);
        for (std::uint32_t index = 0; index < result.face_count; ++index) {
            const float* row = detections.ptr<float>(static_cast<int>(index));
            vision_face_detection& output = result.faces[index];
            output.x = row[0];
            output.y = row[1];
            output.width = row[2];
            output.height = row[3];
            for (std::uint32_t point = 0; point < VISION_FACE_KEYPOINT_COUNT; ++point) {
                output.keypoints[point].x = row[4U + point * 2U];
                output.keypoints[point].y = row[5U + point * 2U];
            }
            output.confidence = row[14];
        }
#else
        (void)frame;
        (void)max_faces;
        (void)result;
#endif
    }

private:
#if defined(VISION_CORE_HAS_OPENCV)
    cv::Ptr<cv::FaceDetectorYN> detector_;
#endif
};

class Engine::ExpressionRecognizer final {
public:
    explicit ExpressionRecognizer(const vision_config& config)
        : smoothing_alpha_(config.expression_ema_alpha) {
#if defined(VISION_CORE_HAS_OPENCV)
        model_ = cv::dnn::readNet(config.expression_model_path);
        if (model_.empty()) {
            throw std::runtime_error("OpenCV could not load the expression model");
        }
#else
        (void)config;
        throw std::runtime_error("vision_core was built without OpenCV model support");
#endif
    }

    void infer(const vision_frame& frame, vision_result& result) {
#if defined(VISION_CORE_HAS_OPENCV)
        static constexpr float standard_points[VISION_FACE_KEYPOINT_COUNT][2] = {
            {38.2946F, 51.6963F},
            {73.5318F, 51.5014F},
            {56.0252F, 71.7366F},
            {41.5493F, 92.3655F},
            {70.7299F, 92.2041F}
        };
        static constexpr std::uint32_t output_mapping[7] = {
            VISION_LABEL_ANGRY,
            VISION_LABEL_DISGUST,
            VISION_LABEL_FEAR,
            VISION_LABEL_HAPPY,
            VISION_LABEL_NEUTRAL,
            VISION_LABEL_SAD,
            VISION_LABEL_SURPRISE
        };

        cv::Mat bgr = frame_as_bgr(frame);
        float best_face_confidence = -1.0F;
        for (std::uint32_t face_index = 0; face_index < result.face_count; ++face_index) {
            vision_face_detection& face = result.faces[face_index];
            cv::Mat points(
                static_cast<int>(VISION_FACE_KEYPOINT_COUNT),
                2,
                CV_32F
            );
            for (std::uint32_t point_index = 0;
                 point_index < VISION_FACE_KEYPOINT_COUNT;
                 ++point_index) {
                points.at<float>(static_cast<int>(point_index), 0) =
                    face.keypoints[point_index].x;
                points.at<float>(static_cast<int>(point_index), 1) =
                    face.keypoints[point_index].y;
            }
            cv::Mat target_points(
                static_cast<int>(VISION_FACE_KEYPOINT_COUNT),
                2,
                CV_32F,
                const_cast<float*>(&standard_points[0][0])
            );
            cv::Mat transformation = cv::estimateAffine2D(points, target_points);
            if (transformation.empty()) {
                continue;
            }
            cv::Mat aligned;
            cv::warpAffine(bgr, aligned, transformation, cv::Size(112, 112));
            aligned.convertTo(aligned, CV_32F, 1.0 / 255.0);
            aligned = (aligned - cv::Scalar(0.5, 0.5, 0.5)) * 2.0;
            cv::Mat blob = cv::dnn::blobFromImage(aligned);
            model_.setInput(blob, "data");
            cv::Mat output = model_.forward("label").reshape(1, 1);
            if (output.total() < 7U) {
                throw std::runtime_error("Expression model returned fewer than 7 scores");
            }

            const float* logits = output.ptr<float>();
            float maximum_logit = logits[0];
            for (std::uint32_t index = 1; index < 7U; ++index) {
                maximum_logit = std::max(maximum_logit, logits[index]);
            }
            float exponential_sum = 0.0F;
            float probabilities[7]{};
            for (std::uint32_t index = 0; index < 7U; ++index) {
                probabilities[index] = std::exp(logits[index] - maximum_logit);
                exponential_sum += probabilities[index];
            }

            std::array<float, VISION_LABEL_COUNT> current_values{};
            for (std::uint32_t index = 0; index < 7U; ++index) {
                const float probability = probabilities[index] / exponential_sum;
                current_values[output_mapping[index]] = probability;
            }

            PredictionState& state = prediction_states_[face.track_id];
            if (!state.initialized) {
                state.values = current_values;
                state.initialized = true;
            } else {
                for (std::uint32_t index = 0; index < VISION_LABEL_COUNT; ++index) {
                    state.values[index] =
                        smoothing_alpha_ * current_values[index] +
                        (1.0F - smoothing_alpha_) * state.values[index];
                }
            }
            state.last_seen_inference = inference_index_;

            float entropy = 0.0F;
            for (std::uint32_t index = 0; index < 7U; ++index) {
                const std::uint32_t output_index = output_mapping[index];
                const float probability = state.values[output_index];
                face.predictions.values[output_index] = probability;
                face.predictions.available_mask |= 1U << output_mapping[index];
                if (probability > 0.0F) {
                    entropy -= probability * std::log(probability);
                }
            }
            face.predictions.uncertainty = entropy / std::log(7.0F);
            face.predictions.valid_for_employment_decision = 0U;
            if (face.confidence > best_face_confidence) {
                best_face_confidence = face.confidence;
                result.predictions = face.predictions;
            }
        }
        ++inference_index_;
        std::erase_if(prediction_states_, [this](const auto& item) {
            return inference_index_ - item.second.last_seen_inference > 300U;
        });
#else
        (void)frame;
        (void)result;
#endif
    }

private:
    struct PredictionState {
        std::array<float, VISION_LABEL_COUNT> values{};
        std::uint64_t last_seen_inference{0};
        bool initialized{false};
    };

    float smoothing_alpha_{0.35F};
    std::uint64_t inference_index_{0};
    std::unordered_map<std::uint64_t, PredictionState> prediction_states_;
#if defined(VISION_CORE_HAS_OPENCV)
    cv::dnn::Net model_;
#endif
};

Engine::Engine(const vision_config& config) : config_(config) {
    if (config_.enable_face != 0U && config_.face_detector_model_path[0] != '\0') {
        face_detector_ = std::make_unique<FaceDetector>(config_);
    }
    if (config_.enable_tracking != 0U) {
        face_tracker_ = std::make_unique<FaceTracker>(
            config_.track_iou_threshold,
            config_.track_max_missing_frames
        );
    }
    if (config_.enable_dense_face != 0U &&
        config_.mediapipe_library_path[0] != '\0' &&
        config_.face_landmarker_model_path[0] != '\0') {
        dense_face_landmarker_ = std::make_unique<MediaPipeFaceLandmarker>(config_);
    }
    if (config_.enable_expression != 0U && config_.expression_model_path[0] != '\0') {
        expression_recognizer_ = std::make_unique<ExpressionRecognizer>(config_);
    }
}

Engine::~Engine() = default;

vision_status Engine::fail(const vision_status status, std::string message) {
    last_error_ = std::move(message);
    return status;
}

vision_status Engine::validate_frame(const vision_frame& frame) {
    if (frame.struct_size < sizeof(vision_frame)) {
        return fail(VISION_STATUS_INVALID_FRAME, "vision_frame.struct_size is invalid");
    }
    if (frame.data == nullptr || frame.width == 0 || frame.height == 0) {
        return fail(VISION_STATUS_INVALID_FRAME, "Frame data and dimensions are required");
    }
    const std::uint32_t channels = channel_count(frame.pixel_format);
    if (channels == 0) {
        return fail(VISION_STATUS_INVALID_FRAME, "Unsupported pixel format");
    }
    const std::uint64_t minimum_stride =
        static_cast<std::uint64_t>(frame.width) * static_cast<std::uint64_t>(channels);
    if (frame.stride_bytes < minimum_stride) {
        return fail(VISION_STATUS_INVALID_FRAME, "Frame stride is smaller than the row size");
    }
    if (frame.timestamp_ms < 0) {
        return fail(VISION_STATUS_INVALID_FRAME, "Frame timestamp cannot be negative");
    }
    if (previous_timestamp_ms_ >= 0 && frame.timestamp_ms <= previous_timestamp_ms_) {
        return fail(
            VISION_STATUS_TIMESTAMP_NOT_MONOTONIC,
            "Frame timestamps must be strictly increasing"
        );
    }
    return VISION_STATUS_OK;
}

vision_status Engine::process(const vision_frame& frame, vision_result& result) {
    const vision_status validation = validate_frame(frame);
    if (validation != VISION_STATUS_OK) {
        return validation;
    }
    if (result.struct_size < sizeof(vision_result)) {
        return fail(VISION_STATUS_INVALID_ARGUMENT, "vision_result.struct_size is invalid");
    }

    const std::uint32_t channels = channel_count(frame.pixel_format);
    const std::uint64_t pixel_count =
        static_cast<std::uint64_t>(frame.width) * static_cast<std::uint64_t>(frame.height);
    double sum = 0.0;
    double sum_squared = 0.0;
    double laplacian_sum = 0.0;
    double laplacian_squared_sum = 0.0;
    std::uint64_t laplacian_count = 0;

    for (std::uint32_t y = 0; y < frame.height; ++y) {
        const std::uint8_t* row = frame.data + static_cast<std::size_t>(y) * frame.stride_bytes;
        for (std::uint32_t x = 0; x < frame.width; ++x) {
            const std::uint8_t* pixel = row + static_cast<std::size_t>(x) * channels;
            const double gray = gray_value(pixel, frame.pixel_format);
            sum += gray;
            sum_squared += gray * gray;
        }
    }

    if (frame.width >= 3 && frame.height >= 3) {
        for (std::uint32_t y = 1; y + 1 < frame.height; ++y) {
            const std::uint8_t* previous_row =
                frame.data + static_cast<std::size_t>(y - 1) * frame.stride_bytes;
            const std::uint8_t* row =
                frame.data + static_cast<std::size_t>(y) * frame.stride_bytes;
            const std::uint8_t* next_row =
                frame.data + static_cast<std::size_t>(y + 1) * frame.stride_bytes;
            for (std::uint32_t x = 1; x + 1 < frame.width; ++x) {
                const std::size_t offset = static_cast<std::size_t>(x) * channels;
                const double center = gray_value(row + offset, frame.pixel_format);
                const double left = gray_value(row + offset - channels, frame.pixel_format);
                const double right = gray_value(row + offset + channels, frame.pixel_format);
                const double up = gray_value(previous_row + offset, frame.pixel_format);
                const double down = gray_value(next_row + offset, frame.pixel_format);
                const double laplacian = left + right + up + down - 4.0 * center;
                laplacian_sum += laplacian;
                laplacian_squared_sum += laplacian * laplacian;
                ++laplacian_count;
            }
        }
    }

    const double count = static_cast<double>(pixel_count);
    const double mean = sum / count;
    const double variance = std::max(0.0, sum_squared / count - mean * mean);
    double laplacian_variance = 0.0;
    if (laplacian_count > 0) {
        const double laplacian_samples = static_cast<double>(laplacian_count);
        const double laplacian_mean = laplacian_sum / laplacian_samples;
        laplacian_variance = std::max(
            0.0,
            laplacian_squared_sum / laplacian_samples - laplacian_mean * laplacian_mean
        );
    }

    const std::uint32_t result_size = result.struct_size;
    result = {};
    result.struct_size = result_size;
    result.abi_version = VISION_ABI_VERSION;
    result.timestamp_ms = frame.timestamp_ms;
    result.frame_index = frame_index_++;
    result.quality.brightness_mean = static_cast<float>(mean);
    result.quality.contrast_std = static_cast<float>(std::sqrt(variance));
    result.quality.blur_variance = static_cast<float>(laplacian_variance);
    std::uint32_t warning_mask = 0U;
    if (mean < 35.0) {
        warning_mask |= 1U << 0U;
    }
    if (mean > 225.0) {
        warning_mask |= 1U << 1U;
    }
    if (variance < 400.0) {
        warning_mask |= 1U << 2U;
    }
    if (laplacian_variance < 70.0) {
        warning_mask |= 1U << 3U;
    }
    result.quality.valid = warning_mask == 0U ? 1U : 0U;
    result.quality.warning_mask = warning_mask;
    if (face_detector_ != nullptr) {
        try {
            face_detector_->detect(frame, config_.max_faces, result);
        } catch (const std::exception& error) {
            return fail(
                VISION_STATUS_MODEL_NOT_READY,
                std::string("Face detector inference failed: ") + error.what()
            );
        }
    }
    if (dense_face_landmarker_ != nullptr) {
        try {
            dense_face_landmarker_->process(frame, result, config_.max_faces);
        } catch (const std::exception& error) {
            return fail(
                VISION_STATUS_MODEL_NOT_READY,
                std::string("MediaPipe face landmarker failed: ") + error.what()
            );
        }
    }
    if (face_tracker_ != nullptr) {
        face_tracker_->update(result.faces, result.face_count, frame.timestamp_ms);
    }
    if (expression_recognizer_ != nullptr) {
        try {
            expression_recognizer_->infer(frame, result);
        } catch (const std::exception& error) {
            return fail(
                VISION_STATUS_MODEL_NOT_READY,
                std::string("Expression inference failed: ") + error.what()
            );
        }
    }
    if (result.predictions.available_mask == 0U) {
        result.predictions.uncertainty = std::numeric_limits<float>::quiet_NaN();
    }
    result.predictions.valid_for_employment_decision = 0U;

    previous_timestamp_ms_ = frame.timestamp_ms;
    last_error_.clear();
    return VISION_STATUS_OK;
}

const std::string& Engine::last_error() const noexcept {
    return last_error_;
}

}  // namespace vision
