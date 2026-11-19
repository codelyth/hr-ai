#pragma once

#include "vision_core.h"

#include <cstdint>
#include <memory>

namespace vision {

class MediaPipeFaceLandmarker final {
public:
    explicit MediaPipeFaceLandmarker(const vision_config& config);
    ~MediaPipeFaceLandmarker();

    MediaPipeFaceLandmarker(const MediaPipeFaceLandmarker&) = delete;
    MediaPipeFaceLandmarker& operator=(const MediaPipeFaceLandmarker&) = delete;

    void process(const vision_frame& frame, vision_result& result, std::uint32_t max_faces);

private:
    class Impl;
    std::unique_ptr<Impl> implementation_;
};

}  // namespace vision
