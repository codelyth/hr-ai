#include "vision_core.h"

#include <stdint.h>
#include <stdio.h>

#define CHECK(condition, message)                     \
    do {                                              \
        if (!(condition)) {                           \
            fprintf(stderr, "FAILED: %s\n", message); \
            return 1;                                 \
        }                                             \
    } while (0)

int main(void) {
    vision_config config;
    vision_result result;
    vision_engine* engine = NULL;
    uint8_t image[8 * 8 * 3];
    uint32_t index;

    for (index = 0; index < (uint32_t)sizeof(image); ++index) {
        image[index] = (uint8_t)((index * 37U) % 256U);
    }

    vision_config_init(&config);
    CHECK(config.abi_version == VISION_ABI_VERSION, "ABI version initialization");
    CHECK(config.face_score_threshold > 0.0F, "Face threshold initialization");
    CHECK(vision_create(&config, &engine) == VISION_STATUS_OK, "vision_create");
    CHECK(engine != NULL, "engine handle");

    vision_frame frame = {
        sizeof(vision_frame),
        image,
        8,
        8,
        8 * 3,
        VISION_PIXEL_FORMAT_BGR24,
        0,
        {0}
    };
    vision_result_init(&result);
    CHECK(
        vision_process_frame(engine, &frame, &result) == VISION_STATUS_OK,
        vision_last_error(engine)
    );
    CHECK(result.abi_version == VISION_ABI_VERSION, "Result ABI version");
    CHECK(result.frame_index == 0, "First frame index");
    CHECK(
        result.predictions.valid_for_employment_decision == 0,
        "Employment decision flag"
    );
    CHECK(result.quality.brightness_mean > 0.0F, "First frame brightness");

    frame.timestamp_ms = 40;
    vision_result_init(&result);
    CHECK(
        vision_process_frame(engine, &frame, &result) == VISION_STATUS_OK,
        vision_last_error(engine)
    );
    CHECK(result.frame_index == 1, "Second frame index");

    printf(
        "vision_core=%s brightness=%.2f contrast=%.2f frame=%llu\n",
        vision_version(),
        result.quality.brightness_mean,
        result.quality.contrast_std,
        (unsigned long long)result.frame_index
    );

    vision_destroy(engine);
    return 0;
}
