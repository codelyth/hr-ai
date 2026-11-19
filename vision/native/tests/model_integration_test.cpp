#include "vision_core.h"

#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void copy_path(char* destination, const std::size_t capacity, const std::string& source) {
    const int written = std::snprintf(destination, capacity, "%s", source.c_str());
    if (written < 0 || static_cast<std::size_t>(written) >= capacity) {
        throw std::runtime_error("Model path is too long");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Expected image, face model and expression model paths\n";
        return 1;
    }
    const cv::Mat image = cv::imread(argv[1], cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Could not read test image\n";
        return 1;
    }

    vision_config config;
    vision_config_init(&config);
    copy_path(
        config.face_detector_model_path,
        sizeof(config.face_detector_model_path),
        argv[2]
    );
    copy_path(
        config.expression_model_path,
        sizeof(config.expression_model_path),
        argv[3]
    );

    vision_engine* engine = nullptr;
    if (vision_create(&config, &engine) != VISION_STATUS_OK || engine == nullptr) {
        std::cerr << "Could not create vision engine\n";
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
        std::cerr << "YuNet found no face in the integration image\n";
        vision_destroy(engine);
        return 1;
    }

    const std::uint32_t expected_mask =
        (1U << VISION_LABEL_NEUTRAL) |
        (1U << VISION_LABEL_HAPPY) |
        (1U << VISION_LABEL_SAD) |
        (1U << VISION_LABEL_ANGRY) |
        (1U << VISION_LABEL_FEAR) |
        (1U << VISION_LABEL_DISGUST) |
        (1U << VISION_LABEL_SURPRISE);
    if (result.predictions.available_mask != expected_mask) {
        std::cerr << "Expression availability mask is incorrect\n";
        vision_destroy(engine);
        return 1;
    }
    if ((result.predictions.available_mask &
         ((1U << VISION_LABEL_LIE) | (1U << VISION_LABEL_TRUTH))) != 0U) {
        std::cerr << "Untrained lie/truth outputs were exposed\n";
        vision_destroy(engine);
        return 1;
    }

    float probability_sum = 0.0F;
    for (std::uint32_t index = 0; index < VISION_LABEL_COUNT; ++index) {
        probability_sum += result.predictions.values[index];
    }
    if (std::abs(probability_sum - 1.0F) > 0.001F ||
        result.predictions.valid_for_employment_decision != 0U) {
        std::cerr << "Expression probabilities or safety flag are invalid\n";
        vision_destroy(engine);
        return 1;
    }

    std::cout << "faces=" << result.face_count
              << " track_id=" << result.faces[0].track_id
              << " uncertainty=" << result.predictions.uncertainty
              << " probability_sum=" << probability_sum << '\n';
    vision_destroy(engine);
    return 0;
}
