#pragma once

#include "vision_core.h"

#include <cstdint>
#include <vector>

namespace vision {

class FaceTracker final {
public:
    FaceTracker(float iou_threshold, std::uint32_t max_missing_frames);

    void update(
        vision_face_detection* faces,
        std::uint32_t face_count,
        std::int64_t timestamp_ms
    );

private:
    struct Track {
        std::uint64_t id{0};
        vision_face_detection face{};
        std::int64_t last_seen_ms{0};
        std::uint32_t age_frames{0};
        std::uint32_t missing_frames{0};
    };

    float iou_threshold_{0.20F};
    std::uint32_t max_missing_frames_{8};
    std::uint64_t next_track_id_{1};
    std::vector<Track> tracks_;
};

}  // namespace vision
