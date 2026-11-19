#include "mediapipe_face.hpp"

#if !defined(_WIN32)
#error "The packaged MediaPipe dynamic adapter currently supports Windows only"
#endif

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace vision {
namespace {

struct MpBaseOptions {
    const char* model_asset_buffer;
    std::uint32_t model_asset_buffer_count;
    const char* model_asset_path;
    int delegate;
    int host_environment;
    int host_system;
    const char* host_version;
    const char* ca_bundle_path;
};

struct MpFaceLandmarkerOptions {
    MpBaseOptions base_options;
    int running_mode;
    int num_faces;
    float min_face_detection_confidence;
    float min_face_presence_confidence;
    float min_tracking_confidence;
    bool output_face_blendshapes;
    bool output_facial_transformation_matrixes;
    void* result_callback;
};

struct MpNormalizedLandmark {
    float x;
    float y;
    float z;
    bool has_visibility;
    float visibility;
    bool has_presence;
    float presence;
    const char* name;
};

struct MpNormalizedLandmarks {
    MpNormalizedLandmark* landmarks;
    std::uint32_t landmarks_count;
};

struct MpCategory {
    int index;
    float score;
    const char* category_name;
    const char* display_name;
};

struct MpCategories {
    MpCategory* categories;
    std::uint32_t categories_count;
};

struct MpMatrix {
    std::uint32_t rows;
    std::uint32_t cols;
    float* data;
};

struct MpFaceLandmarkerResult {
    MpNormalizedLandmarks* face_landmarks;
    std::uint32_t face_landmarks_count;
    MpCategories* face_blendshapes;
    std::uint32_t face_blendshapes_count;
    MpMatrix* facial_transformation_matrixes;
    std::uint32_t facial_transformation_matrixes_count;
};

static_assert(sizeof(MpBaseOptions) == 56U);
static_assert(sizeof(MpFaceLandmarkerOptions) == 88U);
static_assert(sizeof(MpNormalizedLandmark) == 40U);
static_assert(sizeof(MpNormalizedLandmarks) == 16U);
static_assert(sizeof(MpCategory) == 24U);
static_assert(sizeof(MpCategories) == 16U);
static_assert(sizeof(MpFaceLandmarkerResult) == 48U);

float intersection_over_union(
    const vision_face_detection& face,
    const float x,
    const float y,
    const float width,
    const float height
) {
    const float x1 = std::max(face.x, x);
    const float y1 = std::max(face.y, y);
    const float x2 = std::min(face.x + face.width, x + width);
    const float y2 = std::min(face.y + face.height, y + height);
    const float intersection =
        std::max(0.0F, x2 - x1) * std::max(0.0F, y2 - y1);
    const float union_area = face.width * face.height + width * height - intersection;
    return union_area > 0.0F ? intersection / union_area : 0.0F;
}

cv::Mat frame_as_rgb(const vision_frame& frame) {
    const int source_type = frame.pixel_format == VISION_PIXEL_FORMAT_GRAY8
        ? CV_8UC1
        : (frame.pixel_format == VISION_PIXEL_FORMAT_BGR24 ||
           frame.pixel_format == VISION_PIXEL_FORMAT_RGB24)
            ? CV_8UC3
            : CV_8UC4;
    cv::Mat source(
        static_cast<int>(frame.height),
        static_cast<int>(frame.width),
        source_type,
        const_cast<std::uint8_t*>(frame.data),
        static_cast<std::size_t>(frame.stride_bytes)
    );
    cv::Mat rgb;
    switch (frame.pixel_format) {
        case VISION_PIXEL_FORMAT_GRAY8:
            cv::cvtColor(source, rgb, cv::COLOR_GRAY2RGB);
            break;
        case VISION_PIXEL_FORMAT_BGR24:
            cv::cvtColor(source, rgb, cv::COLOR_BGR2RGB);
            break;
        case VISION_PIXEL_FORMAT_RGB24:
            rgb = source.clone();
            break;
        case VISION_PIXEL_FORMAT_BGRA32:
            cv::cvtColor(source, rgb, cv::COLOR_BGRA2RGB);
            break;
        case VISION_PIXEL_FORMAT_RGBA32:
            cv::cvtColor(source, rgb, cv::COLOR_RGBA2RGB);
            break;
        default:
            throw std::runtime_error("Unsupported pixel format for MediaPipe");
    }
    if (!rgb.isContinuous()) {
        rgb = rgb.clone();
    }
    return rgb;
}

}  // namespace

class MediaPipeFaceLandmarker::Impl final {
public:
    using ErrorFreeFunction = void(__cdecl*)(void*);
    using ImageFreeFunction = void(__cdecl*)(void*);
    using ImageCreateFunction = int(__cdecl*)(
        int, int, int, const std::uint8_t*, int, void**, char**
    );
    using CreateFunction = int(__cdecl*)(const MpFaceLandmarkerOptions*, void**, char**);
    using DetectVideoFunction = int(__cdecl*)(
        void*, void*, const void*, std::int64_t, MpFaceLandmarkerResult*, char**
    );
    using CloseResultFunction = void(__cdecl*)(MpFaceLandmarkerResult*);
    using CloseFunction = int(__cdecl*)(void*, char**);

    explicit Impl(const vision_config& config) {
        library_ = LoadLibraryA(config.mediapipe_library_path);
        if (library_ == nullptr) {
            throw std::runtime_error(
                "Could not load MediaPipe library: " +
                std::string(config.mediapipe_library_path)
            );
        }
        try {
            error_free_ = load_function<ErrorFreeFunction>("MpErrorFree");
            image_free_ = load_function<ImageFreeFunction>("MpImageFree");
            image_create_ = load_function<ImageCreateFunction>("MpImageCreateFromUint8Data");
            create_ = load_function<CreateFunction>("MpFaceLandmarkerCreate");
            detect_video_ =
                load_function<DetectVideoFunction>("MpFaceLandmarkerDetectForVideo");
            close_result_ =
                load_function<CloseResultFunction>("MpFaceLandmarkerCloseResult");
            close_ = load_function<CloseFunction>("MpFaceLandmarkerClose");

            MpFaceLandmarkerOptions options{};
            options.base_options.model_asset_path = config.face_landmarker_model_path;
            options.base_options.delegate = 0;
            options.base_options.host_system = 3;
            options.running_mode = 2;
            options.num_faces = static_cast<int>(config.max_faces);
            options.min_face_detection_confidence = 0.5F;
            options.min_face_presence_confidence = 0.5F;
            options.min_tracking_confidence = 0.5F;
            options.output_face_blendshapes = true;
            options.output_facial_transformation_matrixes = false;
            char* error = nullptr;
            const int status = create_(&options, &landmarker_, &error);
            check_status(status, error, "MpFaceLandmarkerCreate");
        } catch (...) {
            FreeLibrary(library_);
            library_ = nullptr;
            throw;
        }
    }

    ~Impl() {
        if (landmarker_ != nullptr && close_ != nullptr) {
            char* error = nullptr;
            close_(landmarker_, &error);
            if (error != nullptr && error_free_ != nullptr) {
                error_free_(error);
            }
        }
        if (library_ != nullptr) {
            FreeLibrary(library_);
        }
    }

    void process(
        const vision_frame& frame,
        vision_result& output,
        const std::uint32_t max_faces
    ) {
        cv::Mat rgb = frame_as_rgb(frame);
        const std::size_t element_count = rgb.total() * rgb.elemSize();
        if (element_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("MediaPipe input image is too large");
        }

        void* image = nullptr;
        char* error = nullptr;
        int status = image_create_(
            1,
            rgb.cols,
            rgb.rows,
            rgb.ptr<std::uint8_t>(),
            static_cast<int>(element_count),
            &image,
            &error
        );
        check_status(status, error, "MpImageCreateFromUint8Data");

        MpFaceLandmarkerResult result{};
        error = nullptr;
        status = detect_video_(
            landmarker_,
            image,
            nullptr,
            frame.timestamp_ms,
            &result,
            &error
        );
        if (status != 0) {
            image_free_(image);
            check_status(status, error, "MpFaceLandmarkerDetectForVideo");
        }

        try {
            attach_results(result, frame, output, max_faces);
        } catch (...) {
            close_result_(&result);
            image_free_(image);
            throw;
        }
        close_result_(&result);
        image_free_(image);
    }

private:
    template <typename Function>
    Function load_function(const char* name) {
        const FARPROC address = GetProcAddress(library_, name);
        if (address == nullptr) {
            throw std::runtime_error(std::string("Missing MediaPipe symbol: ") + name);
        }
        Function function = nullptr;
        static_assert(sizeof(function) == sizeof(address));
        std::memcpy(&function, &address, sizeof(function));
        return function;
    }

    void check_status(const int status, char* error, const char* context) {
        std::string message;
        if (error != nullptr) {
            message = error;
            error_free_(error);
        }
        if (status != 0) {
            throw std::runtime_error(
                std::string(context) + " failed with status " +
                std::to_string(status) + (message.empty() ? "" : ": " + message)
            );
        }
    }

    static void set_five_keypoints(
        vision_face_detection& face,
        const MpNormalizedLandmarks& landmarks,
        const vision_frame& frame
    ) {
        static constexpr std::uint32_t indices[VISION_FACE_KEYPOINT_COUNT] = {
            33U, 263U, 1U, 61U, 291U
        };
        for (std::uint32_t point = 0; point < VISION_FACE_KEYPOINT_COUNT; ++point) {
            if (indices[point] >= landmarks.landmarks_count) {
                continue;
            }
            face.keypoints[point].x =
                landmarks.landmarks[indices[point]].x * static_cast<float>(frame.width);
            face.keypoints[point].y =
                landmarks.landmarks[indices[point]].y * static_cast<float>(frame.height);
        }
    }

    static void attach_results(
        const MpFaceLandmarkerResult& result,
        const vision_frame& frame,
        vision_result& output,
        const std::uint32_t max_faces
    ) {
        std::vector<bool> used(output.face_count, false);
        const std::uint32_t media_face_count =
            std::min(result.face_landmarks_count, max_faces);
        for (std::uint32_t media_index = 0;
             media_index < media_face_count;
             ++media_index) {
            const MpNormalizedLandmarks& landmarks = result.face_landmarks[media_index];
            if (landmarks.landmarks == nullptr || landmarks.landmarks_count == 0U) {
                continue;
            }
            float min_x = 1.0F;
            float min_y = 1.0F;
            float max_x = 0.0F;
            float max_y = 0.0F;
            for (std::uint32_t index = 0; index < landmarks.landmarks_count; ++index) {
                min_x = std::min(min_x, landmarks.landmarks[index].x);
                min_y = std::min(min_y, landmarks.landmarks[index].y);
                max_x = std::max(max_x, landmarks.landmarks[index].x);
                max_y = std::max(max_y, landmarks.landmarks[index].y);
            }
            const float x = min_x * static_cast<float>(frame.width);
            const float y = min_y * static_cast<float>(frame.height);
            const float width = (max_x - min_x) * static_cast<float>(frame.width);
            const float height = (max_y - min_y) * static_cast<float>(frame.height);

            std::uint32_t destination = output.face_count;
            float best_iou = 0.0F;
            for (std::uint32_t index = 0; index < output.face_count; ++index) {
                if (used[index]) {
                    continue;
                }
                const float iou = intersection_over_union(
                    output.faces[index], x, y, width, height
                );
                if (iou > best_iou) {
                    best_iou = iou;
                    destination = index;
                }
            }
            if (destination == output.face_count) {
                if (output.face_count >= max_faces) {
                    continue;
                }
                ++output.face_count;
                used.push_back(false);
                vision_face_detection& face = output.faces[destination];
                face.x = x;
                face.y = y;
                face.width = width;
                face.height = height;
                face.confidence = 1.0F;
                set_five_keypoints(face, landmarks, frame);
            }
            used[destination] = true;
            vision_face_detection& face = output.faces[destination];
            face.dense_landmark_count = std::min(
                landmarks.landmarks_count,
                static_cast<std::uint32_t>(VISION_DENSE_FACE_LANDMARK_COUNT)
            );
            for (std::uint32_t index = 0; index < face.dense_landmark_count; ++index) {
                face.dense_landmarks[index].x = landmarks.landmarks[index].x;
                face.dense_landmarks[index].y = landmarks.landmarks[index].y;
                face.dense_landmarks[index].z = landmarks.landmarks[index].z;
            }

            if (result.face_blendshapes != nullptr &&
                media_index < result.face_blendshapes_count) {
                const MpCategories& categories = result.face_blendshapes[media_index];
                for (std::uint32_t index = 0; index < categories.categories_count; ++index) {
                    const MpCategory& category = categories.categories[index];
                    if (category.index >= 0 &&
                        category.index < static_cast<int>(VISION_BLENDSHAPE_COUNT)) {
                        const auto blendshape_index =
                            static_cast<std::uint32_t>(category.index);
                        face.blendshapes[blendshape_index] = category.score;
                        face.blendshape_available_mask |= 1ULL << blendshape_index;
                    }
                }
            }
        }
    }

    HMODULE library_{nullptr};
    void* landmarker_{nullptr};
    ErrorFreeFunction error_free_{nullptr};
    ImageFreeFunction image_free_{nullptr};
    ImageCreateFunction image_create_{nullptr};
    CreateFunction create_{nullptr};
    DetectVideoFunction detect_video_{nullptr};
    CloseResultFunction close_result_{nullptr};
    CloseFunction close_{nullptr};
};

MediaPipeFaceLandmarker::MediaPipeFaceLandmarker(const vision_config& config)
    : implementation_(std::make_unique<Impl>(config)) {}

MediaPipeFaceLandmarker::~MediaPipeFaceLandmarker() = default;

void MediaPipeFaceLandmarker::process(
    const vision_frame& frame,
    vision_result& result,
    const std::uint32_t max_faces
) {
    implementation_->process(frame, result, max_faces);
}

}  // namespace vision
