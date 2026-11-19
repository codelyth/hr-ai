#include "tracker.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>

namespace {

vision_face_detection make_face(const float x, const float y) {
    vision_face_detection face{};
    face.x = x;
    face.y = y;
    face.width = 100.0F;
    face.height = 120.0F;
    face.confidence = 0.95F;
    for (std::uint32_t index = 0; index < VISION_FACE_KEYPOINT_COUNT; ++index) {
        face.keypoints[index].x = x + 20.0F + static_cast<float>(index) * 12.0F;
        face.keypoints[index].y = y + 35.0F + static_cast<float>(index) * 8.0F;
    }
    return face;
}

bool nearly_zero(const float value) {
    return std::abs(value) < 0.0001F;
}

}  // namespace

int main() {
    vision::FaceTracker tracker(0.20F, 2U);
    vision_face_detection first[2] = {make_face(0.0F, 0.0F), make_face(200.0F, 0.0F)};
    tracker.update(first, 2U, 0);
    const std::uint64_t left_id = first[0].track_id;
    const std::uint64_t right_id = first[1].track_id;
    if (left_id == 0U || right_id == 0U || left_id == right_id) {
        std::cerr << "Initial track IDs are invalid\n";
        return 1;
    }

    vision_face_detection swapped[2] = {make_face(204.0F, 0.0F), make_face(4.0F, 0.0F)};
    tracker.update(swapped, 2U, 40);
    if (swapped[0].track_id != right_id || swapped[1].track_id != left_id) {
        std::cerr << "Track identity changed when detection order changed\n";
        return 1;
    }
    if (swapped[1].track_age_frames != 2U ||
        swapped[1].head_motion_per_second <= 0.0F ||
        !nearly_zero(swapped[1].nonrigid_motion_per_second)) {
        std::cerr << "Rigid translation motion metrics are incorrect\n";
        return 1;
    }

    vision_face_detection expression = make_face(8.0F, 0.0F);
    expression.keypoints[3].y += 4.0F;
    tracker.update(&expression, 1U, 80);
    if (expression.track_id != left_id || expression.nonrigid_motion_per_second <= 0.0F) {
        std::cerr << "Non-rigid landmark motion was not measured\n";
        return 1;
    }

    tracker.update(nullptr, 0U, 120);
    tracker.update(nullptr, 0U, 160);
    tracker.update(nullptr, 0U, 200);
    vision_face_detection returned = make_face(8.0F, 0.0F);
    tracker.update(&returned, 1U, 240);
    if (returned.track_id == left_id) {
        std::cerr << "Expired track was incorrectly reused\n";
        return 1;
    }

    std::cout << "tracking_ids=" << left_id << ',' << right_id
              << " replacement_id=" << returned.track_id << '\n';
    return 0;
}
