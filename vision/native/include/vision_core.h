#ifndef VISION_CORE_H
#define VISION_CORE_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
  #if defined(VISION_CORE_BUILD)
    #define VISION_API __declspec(dllexport)
  #else
    #define VISION_API __declspec(dllimport)
  #endif
  #define VISION_CALL __cdecl
#else
  #define VISION_API __attribute__((visibility("default")))
  #define VISION_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define VISION_ABI_VERSION 5u
#define VISION_LABEL_COUNT 12u
#define VISION_MAX_RESULT_FACES 8u
#define VISION_FACE_KEYPOINT_COUNT 5u
#define VISION_DENSE_FACE_LANDMARK_COUNT 478u
#define VISION_BLENDSHAPE_COUNT 52u
#define VISION_MODEL_PATH_CAPACITY 512u

typedef struct vision_engine vision_engine;

typedef enum vision_status {
    VISION_STATUS_OK = 0,
    VISION_STATUS_INVALID_ARGUMENT = 1,
    VISION_STATUS_INVALID_CONFIG = 2,
    VISION_STATUS_INVALID_FRAME = 3,
    VISION_STATUS_TIMESTAMP_NOT_MONOTONIC = 4,
    VISION_STATUS_MODEL_NOT_READY = 5,
    VISION_STATUS_INTERNAL_ERROR = 100
} vision_status;

typedef enum vision_pixel_format {
    VISION_PIXEL_FORMAT_GRAY8 = 1,
    VISION_PIXEL_FORMAT_BGR24 = 2,
    VISION_PIXEL_FORMAT_RGB24 = 3,
    VISION_PIXEL_FORMAT_BGRA32 = 4,
    VISION_PIXEL_FORMAT_RGBA32 = 5
} vision_pixel_format;

typedef enum vision_label_index {
    VISION_LABEL_NEUTRAL = 0,
    VISION_LABEL_HAPPY = 1,
    VISION_LABEL_SAD = 2,
    VISION_LABEL_ANGRY = 3,
    VISION_LABEL_FEAR = 4,
    VISION_LABEL_DISGUST = 5,
    VISION_LABEL_SURPRISE = 6,
    VISION_LABEL_CONTEMPT = 7,
    VISION_LABEL_STRESS = 8,
    VISION_LABEL_LIE = 9,
    VISION_LABEL_TRUTH = 10,
    VISION_LABEL_OTHER = 11
} vision_label_index;

typedef struct vision_config {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_faces;
    uint32_t enable_face;
    uint32_t enable_pose;
    uint32_t enable_hands;
    uint32_t enable_optical_flow;
    float face_score_threshold;
    float face_nms_threshold;
    char face_detector_model_path[VISION_MODEL_PATH_CAPACITY];
    uint32_t enable_tracking;
    uint32_t track_max_missing_frames;
    float track_iou_threshold;
    uint32_t enable_expression;
    char expression_model_path[VISION_MODEL_PATH_CAPACITY];
    float expression_ema_alpha;
    uint32_t enable_dense_face;
    char mediapipe_library_path[VISION_MODEL_PATH_CAPACITY];
    char face_landmarker_model_path[VISION_MODEL_PATH_CAPACITY];
    uint32_t reserved[1];
} vision_config;

typedef struct vision_frame {
    uint32_t struct_size;
    const uint8_t* data;
    uint32_t width;
    uint32_t height;
    uint32_t stride_bytes;
    vision_pixel_format pixel_format;
    int64_t timestamp_ms;
    uint32_t reserved[8];
} vision_frame;

typedef struct vision_quality {
    float brightness_mean;
    float contrast_std;
    float blur_variance;
    uint32_t valid;
    uint32_t warning_mask;
} vision_quality;

typedef struct vision_predictions {
    float values[VISION_LABEL_COUNT];
    uint32_t available_mask;
    float uncertainty;
    uint32_t valid_for_employment_decision;
} vision_predictions;

typedef struct vision_point2f {
    float x;
    float y;
} vision_point2f;

typedef struct vision_point3f {
    float x;
    float y;
    float z;
} vision_point3f;

typedef struct vision_face_detection {
    uint64_t track_id;
    float x;
    float y;
    float width;
    float height;
    float confidence;
    vision_point2f keypoints[VISION_FACE_KEYPOINT_COUNT];
    float head_motion_per_second;
    float nonrigid_motion_per_second;
    uint32_t track_age_frames;
    uint32_t dense_landmark_count;
    vision_point3f dense_landmarks[VISION_DENSE_FACE_LANDMARK_COUNT];
    float blendshapes[VISION_BLENDSHAPE_COUNT];
    uint64_t blendshape_available_mask;
    vision_predictions predictions;
} vision_face_detection;

typedef struct vision_result {
    uint32_t struct_size;
    uint32_t abi_version;
    int64_t timestamp_ms;
    uint64_t frame_index;
    uint32_t face_count;
    uint32_t pose_count;
    uint32_t hand_count;
    vision_quality quality;
    vision_face_detection faces[VISION_MAX_RESULT_FACES];
    vision_predictions predictions;
    uint32_t reserved[16];
} vision_result;

VISION_API const char* VISION_CALL vision_version(void);
VISION_API void VISION_CALL vision_config_init(vision_config* config);
VISION_API void VISION_CALL vision_result_init(vision_result* result);

VISION_API vision_status VISION_CALL vision_create(
    const vision_config* config,
    vision_engine** output_engine
);

VISION_API vision_status VISION_CALL vision_process_frame(
    vision_engine* engine,
    const vision_frame* frame,
    vision_result* output_result
);

VISION_API const char* VISION_CALL vision_last_error(const vision_engine* engine);
VISION_API void VISION_CALL vision_destroy(vision_engine* engine);

#ifdef __cplusplus
}
#endif

#endif
