#include "vision_core.h"

#include <opencv2/imgcodecs.hpp>

#include <bit>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void copy_path(char* destination, const std::size_t capacity, const std::string& source) {
    const int written = std::snprintf(destination, capacity, "%s", source.c_str());
    if (written < 0 || static_cast<std::size_t>(written) >= capacity) {
        throw std::runtime_error("MediaPipe path is too long");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Expected image, MediaPipe DLL and Face Landmarker model paths\n";
        return 1;
    }
    const cv::Mat image = cv::imread(argv[1], cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Could not read test image\n";
        return 1;
    }

    vision_config config;
    vision_config_init(&config);
    config.enable_face = 0U;
    config.enable_expression = 0U;
    copy_path(
        config.mediapipe_library_path,
        sizeof(config.mediapipe_library_path),
        argv[2]
    );
    copy_path(
        config.face_landmarker_model_path,
        sizeof(config.face_landmarker_model_path),
        argv[3]
    );

    vision_engine* engine = nullptr;
    if (vision_create(&config, &engine) != VISION_STATUS_OK || engine == nullptr) {
        std::cerr << "Could not create MediaPipe vision engine\n";
        return 1;
    }

    vision_frame frame{};
    frame.struct_size = sizeof(frame);
    frame.data = image.data;
    frame.width = static_cast<std::uint32_t>(image.cols);
    frame.height = static_cast<std::uint32_t>(image.rows);
    frame.stride_bytes = static_cast<std::uint32_t>(image.step);
    frame.pixel_format = VISION_PIXEL_FORMAT_BGR24;
    frame.timestamp_ms = 0;

    vision_result result;
    vision_result_init(&result);
    const vision_status status = vision_process_frame(engine, &frame, &result);
    if (status != VISION_STATUS_OK) {
        std::cerr << vision_last_error(engine) << '\n';
        vision_destroy(engine);
        return 1;
    }
    if (result.face_count == 0U) {
        std::cerr << "MediaPipe found no face in the integration image\n";
        vision_destroy(engine);
        return 1;
    }

    const vision_face_detection& face = result.faces[0];
    if (face.dense_landmark_count != VISION_DENSE_FACE_LANDMARK_COUNT) {
        std::cerr << "Unexpected dense landmark count: "
                  << face.dense_landmark_count << '\n';
        vision_destroy(engine);
        return 1;
    }
    const int available_blendshapes = std::popcount(face.blendshape_available_mask);
    if (available_blendshapes != static_cast<int>(VISION_BLENDSHAPE_COUNT)) {
        std::cerr << "Unexpected blendshape count: " << available_blendshapes << '\n';
        vision_destroy(engine);
        return 1;
    }
    if (face.track_id == 0U) {
        std::cerr << "MediaPipe-only face did not receive a track ID\n";
        vision_destroy(engine);
        return 1;
    }

    std::cout << "faces=" << result.face_count
              << " landmarks=" << face.dense_landmark_count
              << " blendshapes=" << available_blendshapes
              << " track_id=" << face.track_id << '\n';
    vision_destroy(engine);
    return 0;
}
