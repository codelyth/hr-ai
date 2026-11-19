#include "vision_core.h"

#include "engine.hpp"

#include <cstring>
#include <exception>
#include <new>

struct vision_engine {
    explicit vision_engine(const vision_config& config) : implementation(config) {}
    vision::Engine implementation;
};

extern "C" {

const char* VISION_CALL vision_version(void) {
    return "0.5.0";
}

void VISION_CALL vision_config_init(vision_config* config) {
    if (config == nullptr) {
        return;
    }
    std::memset(config, 0, sizeof(*config));
    config->struct_size = sizeof(*config);
    config->abi_version = VISION_ABI_VERSION;
    config->max_faces = 2;
    config->enable_face = 1;
    config->enable_pose = 1;
    config->enable_hands = 1;
    config->enable_optical_flow = 1;
    config->face_score_threshold = 0.75F;
    config->face_nms_threshold = 0.30F;
    config->enable_tracking = 1U;
    config->track_max_missing_frames = 8U;
    config->track_iou_threshold = 0.20F;
    config->enable_expression = 1U;
    config->expression_ema_alpha = 0.35F;
    config->enable_dense_face = 1U;
}

void VISION_CALL vision_result_init(vision_result* result) {
    if (result == nullptr) {
        return;
    }
    std::memset(result, 0, sizeof(*result));
    result->struct_size = sizeof(*result);
    result->abi_version = VISION_ABI_VERSION;
}

vision_status VISION_CALL vision_create(
    const vision_config* config,
    vision_engine** output_engine
) {
    if (config == nullptr || output_engine == nullptr) {
        return VISION_STATUS_INVALID_ARGUMENT;
    }
    *output_engine = nullptr;
    if (config->struct_size < sizeof(vision_config) ||
        config->abi_version != VISION_ABI_VERSION ||
        config->max_faces == 0 ||
        config->max_faces > VISION_MAX_RESULT_FACES ||
        config->face_detector_model_path[VISION_MODEL_PATH_CAPACITY - 1U] != '\0' ||
        config->expression_model_path[VISION_MODEL_PATH_CAPACITY - 1U] != '\0' ||
        config->mediapipe_library_path[VISION_MODEL_PATH_CAPACITY - 1U] != '\0' ||
        config->face_landmarker_model_path[VISION_MODEL_PATH_CAPACITY - 1U] != '\0' ||
        config->face_score_threshold < 0.0F || config->face_score_threshold > 1.0F ||
        config->face_nms_threshold < 0.0F || config->face_nms_threshold > 1.0F ||
        config->track_iou_threshold < 0.0F || config->track_iou_threshold > 1.0F ||
        config->expression_ema_alpha <= 0.0F || config->expression_ema_alpha > 1.0F) {
        return VISION_STATUS_INVALID_CONFIG;
    }

    try {
        *output_engine = new vision_engine(*config);
        return VISION_STATUS_OK;
    } catch (const std::bad_alloc&) {
        return VISION_STATUS_INTERNAL_ERROR;
    } catch (...) {
        return VISION_STATUS_INTERNAL_ERROR;
    }
}

vision_status VISION_CALL vision_process_frame(
    vision_engine* engine,
    const vision_frame* frame,
    vision_result* output_result
) {
    if (engine == nullptr || frame == nullptr || output_result == nullptr) {
        return VISION_STATUS_INVALID_ARGUMENT;
    }
    try {
        return engine->implementation.process(*frame, *output_result);
    } catch (...) {
        return VISION_STATUS_INTERNAL_ERROR;
    }
}

const char* VISION_CALL vision_last_error(const vision_engine* engine) {
    if (engine == nullptr) {
        return "vision_engine is null";
    }
    return engine->implementation.last_error().c_str();
}

void VISION_CALL vision_destroy(vision_engine* engine) {
    delete engine;
}

}  // extern "C"
