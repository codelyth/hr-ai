#include "tracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace vision {
namespace {

float intersection_over_union(
    const vision_face_detection& left,
    const vision_face_detection& right
) {
    const float x1 = std::max(left.x, right.x);
    const float y1 = std::max(left.y, right.y);
    const float x2 = std::min(left.x + left.width, right.x + right.width);
    const float y2 = std::min(left.y + left.height, right.y + right.height);
    const float intersection_width = std::max(0.0F, x2 - x1);
    const float intersection_height = std::max(0.0F, y2 - y1);
    const float intersection = intersection_width * intersection_height;
    const float union_area = left.width * left.height + right.width * right.height - intersection;
    return union_area > 0.0F ? intersection / union_area : 0.0F;
}

float center_distance_score(
    const vision_face_detection& left,
    const vision_face_detection& right
) {
    const float left_x = left.x + left.width * 0.5F;
    const float left_y = left.y + left.height * 0.5F;
    const float right_x = right.x + right.width * 0.5F;
    const float right_y = right.y + right.height * 0.5F;
    const float distance = std::hypot(left_x - right_x, left_y - right_y);
    const float scale = std::max(
        1.0F,
        0.5F * (std::hypot(left.width, left.height) +
                std::hypot(right.width, right.height))
    );
    return std::max(0.0F, 1.0F - distance / scale);
}

void calculate_motion(
    const vision_face_detection& previous,
    vision_face_detection& current,
    const std::int64_t elapsed_ms
) {
    if (elapsed_ms <= 0) {
        return;
    }
    const float elapsed_seconds = static_cast<float>(elapsed_ms) / 1000.0F;
    const float face_scale = std::max(
        1.0F,
        std::hypot(previous.width, previous.height)
    );
    const float previous_center_x = previous.x + previous.width * 0.5F;
    const float previous_center_y = previous.y + previous.height * 0.5F;
    const float current_center_x = current.x + current.width * 0.5F;
    const float current_center_y = current.y + current.height * 0.5F;
    const float translation_x = current_center_x - previous_center_x;
    const float translation_y = current_center_y - previous_center_y;
    current.head_motion_per_second =
        std::hypot(translation_x, translation_y) / face_scale / elapsed_seconds;

    float nonrigid_sum = 0.0F;
    for (std::uint32_t index = 0; index < VISION_FACE_KEYPOINT_COUNT; ++index) {
        const float delta_x =
            current.keypoints[index].x - previous.keypoints[index].x - translation_x;
        const float delta_y =
            current.keypoints[index].y - previous.keypoints[index].y - translation_y;
        nonrigid_sum += std::hypot(delta_x, delta_y);
    }
    current.nonrigid_motion_per_second =
        nonrigid_sum /
        static_cast<float>(VISION_FACE_KEYPOINT_COUNT) /
        face_scale /
        elapsed_seconds;
}

struct CandidateMatch {
    std::size_t track_index{0};
    std::uint32_t face_index{0};
    float score{0.0F};
};

}  // namespace

FaceTracker::FaceTracker(
    const float iou_threshold,
    const std::uint32_t max_missing_frames
) : iou_threshold_(iou_threshold), max_missing_frames_(max_missing_frames) {}

void FaceTracker::update(
    vision_face_detection* faces,
    const std::uint32_t face_count,
    const std::int64_t timestamp_ms
) {
    std::vector<CandidateMatch> candidates;
    for (std::size_t track_index = 0; track_index < tracks_.size(); ++track_index) {
        for (std::uint32_t face_index = 0; face_index < face_count; ++face_index) {
            const float iou = intersection_over_union(tracks_[track_index].face, faces[face_index]);
            const float center_score =
                center_distance_score(tracks_[track_index].face, faces[face_index]);
            if (iou >= iou_threshold_ || center_score >= 0.55F) {
                candidates.push_back({
                    track_index,
                    face_index,
                    0.75F * iou + 0.25F * center_score
                });
            }
        }
    }
    std::sort(
        candidates.begin(),
        candidates.end(),
        [](const CandidateMatch& left, const CandidateMatch& right) {
            return left.score > right.score;
        }
    );

    std::vector<bool> track_used(tracks_.size(), false);
    std::vector<bool> face_used(face_count, false);
    for (const CandidateMatch& candidate : candidates) {
        if (track_used[candidate.track_index] || face_used[candidate.face_index]) {
            continue;
        }
        Track& track = tracks_[candidate.track_index];
        vision_face_detection& face = faces[candidate.face_index];
        calculate_motion(track.face, face, timestamp_ms - track.last_seen_ms);
        ++track.age_frames;
        face.track_id = track.id;
        face.track_age_frames = track.age_frames;
        track.face = face;
        track.last_seen_ms = timestamp_ms;
        track.missing_frames = 0;
        track_used[candidate.track_index] = true;
        face_used[candidate.face_index] = true;
    }

    for (std::uint32_t face_index = 0; face_index < face_count; ++face_index) {
        if (face_used[face_index]) {
            continue;
        }
        vision_face_detection& face = faces[face_index];
        face.track_id = next_track_id_++;
        face.track_age_frames = 1;
        Track track;
        track.id = face.track_id;
        track.face = face;
        track.last_seen_ms = timestamp_ms;
        track.age_frames = 1;
        tracks_.push_back(track);
    }

    for (std::size_t track_index = 0; track_index < track_used.size(); ++track_index) {
        if (!track_used[track_index]) {
            ++tracks_[track_index].missing_frames;
        }
    }
    std::erase_if(tracks_, [this](const Track& track) {
        return track.missing_frames > max_missing_frames_;
    });
}

}  // namespace vision
