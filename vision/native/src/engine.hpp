#pragma once

#include "vision_core.h"

#include <cstdint>
#include <memory>
#include <string>

namespace vision {

class FaceTracker;
class MediaPipeFaceLandmarker;

class Engine final {
public:
    explicit Engine(const vision_config& config);
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    vision_status process(const vision_frame& frame, vision_result& result);
    [[nodiscard]] const std::string& last_error() const noexcept;

private:
    class FaceDetector;
    class ExpressionRecognizer;

    vision_status fail(vision_status status, std::string message);
    [[nodiscard]] vision_status validate_frame(const vision_frame& frame);

    vision_config config_{};
    std::string last_error_;
    std::int64_t previous_timestamp_ms_{-1};
    std::uint64_t frame_index_{0};
    std::unique_ptr<FaceDetector> face_detector_;
    std::unique_ptr<FaceTracker> face_tracker_;
    std::unique_ptr<ExpressionRecognizer> expression_recognizer_;
    std::unique_ptr<MediaPipeFaceLandmarker> dense_face_landmarker_;
};

}  // namespace vision
