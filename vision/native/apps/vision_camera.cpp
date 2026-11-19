#include "vision_core.h"

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

struct Arguments {
    std::optional<std::string> input_path;
    int camera_index{0};
    bool headless{false};
    bool disable_face{false};
    bool disable_expression{false};
    bool disable_dense_face{false};
    std::uint64_t max_frames{0};
    std::string face_model{"assets/face_detection_yunet_2026may.onnx"};
    std::string expression_model{
        "assets/facial_expression_recognition_mobilefacenet_2022july.onnx"
    };
    std::string mediapipe_library{
        ".venv/Lib/site-packages/mediapipe/tasks/c/libmediapipe.dll"
    };
    std::string face_landmarker_model{"assets/face_landmarker.task"};
    std::optional<std::string> output_jsonl;
};

void print_usage() {
    std::cout
        << "vision_camera [--camera INDEX | --input VIDEO] [--headless] [--max-frames N]\n"
        << "              [--face-model MODEL.onnx | --no-face] [--output-jsonl FILE]\n"
        << "              [--expression-model MODEL.onnx | --no-expression]\n"
        << "              [--mediapipe-library DLL] [--face-landmarker-model TASK]\n"
        << "              [--no-dense-face]\n"
        << "Q or ESC closes the preview.\n";
}

Arguments parse_arguments(const int argc, char** argv) {
    Arguments arguments;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--camera" && index + 1 < argc) {
            arguments.camera_index = std::stoi(argv[++index]);
        } else if (argument == "--input" && index + 1 < argc) {
            arguments.input_path = argv[++index];
        } else if (argument == "--headless") {
            arguments.headless = true;
        } else if (argument == "--face-model" && index + 1 < argc) {
            arguments.face_model = argv[++index];
        } else if (argument == "--no-face") {
            arguments.disable_face = true;
        } else if (argument == "--expression-model" && index + 1 < argc) {
            arguments.expression_model = argv[++index];
        } else if (argument == "--no-expression") {
            arguments.disable_expression = true;
        } else if (argument == "--mediapipe-library" && index + 1 < argc) {
            arguments.mediapipe_library = argv[++index];
        } else if (argument == "--face-landmarker-model" && index + 1 < argc) {
            arguments.face_landmarker_model = argv[++index];
        } else if (argument == "--no-dense-face") {
            arguments.disable_dense_face = true;
        } else if (argument == "--output-jsonl" && index + 1 < argc) {
            arguments.output_jsonl = argv[++index];
        } else if (argument == "--max-frames" && index + 1 < argc) {
            arguments.max_frames = std::stoull(argv[++index]);
        } else if (argument == "--help" || argument == "-h") {
            print_usage();
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown or incomplete argument: " + argument);
        }
    }
    return arguments;
}

std::string quality_text(const vision_quality& quality) {
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(1)
           << "brightness=" << quality.brightness_mean
           << " contrast=" << quality.contrast_std
           << " blur=" << quality.blur_variance
           << " quality=" << (quality.valid ? "OK" : "WARN");
    return stream.str();
}

const char* label_name(const std::uint32_t index) {
    static constexpr const char* names[VISION_LABEL_COUNT] = {
        "neutral", "happy", "sad", "angry", "fear", "disgust",
        "surprise", "contempt", "stress", "lie", "truth", "other"
    };
    return index < VISION_LABEL_COUNT ? names[index] : "unknown";
}

const char* blendshape_name(const std::uint32_t index) {
    static constexpr const char* names[VISION_BLENDSHAPE_COUNT] = {
        "neutral", "browDownLeft", "browDownRight", "browInnerUp",
        "browOuterUpLeft", "browOuterUpRight", "cheekPuff",
        "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft",
        "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
        "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
        "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
        "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
        "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose",
        "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
        "mouthFrownRight", "mouthFunnel", "mouthLeft",
        "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
        "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
        "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
        "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
        "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
        "noseSneerLeft", "noseSneerRight"
    };
    return index < VISION_BLENDSHAPE_COUNT ? names[index] : "unknown";
}

std::pair<std::string, float> dominant_prediction(const vision_predictions& predictions) {
    std::uint32_t best_index = 0U;
    float best_value = -1.0F;
    for (std::uint32_t index = 0; index < VISION_LABEL_COUNT; ++index) {
        if ((predictions.available_mask & (1U << index)) != 0U &&
            predictions.values[index] > best_value) {
            best_index = index;
            best_value = predictions.values[index];
        }
    }
    return best_value >= 0.0F
        ? std::pair<std::string, float>{label_name(best_index), best_value}
        : std::pair<std::string, float>{"unavailable", 0.0F};
}

void write_predictions(std::ostream& output, const vision_predictions& predictions) {
    const bool available = predictions.available_mask != 0U;
    output << "{\"available\":" << (available ? "true" : "false")
           << ",\"valid_for_employment_decision\":false";
    if (available) {
        output << ",\"uncertainty\":" << predictions.uncertainty
               << ",\"values\":{";
        bool first = true;
        for (std::uint32_t index = 0; index < VISION_LABEL_COUNT; ++index) {
            if ((predictions.available_mask & (1U << index)) == 0U) {
                continue;
            }
            if (!first) {
                output << ',';
            }
            first = false;
            output << '\"' << label_name(index) << "\":" << predictions.values[index];
        }
        output << '}';
    }
    output << '}';
}

void write_jsonl(std::ostream& output, const vision_result& result) {
    output << std::fixed << std::setprecision(4)
           << "{\"schema_version\":2"
           << ",\"timestamp_ms\":" << result.timestamp_ms
           << ",\"frame_index\":" << result.frame_index
           << ",\"quality\":{"
           << "\"brightness_mean\":" << result.quality.brightness_mean
           << ",\"contrast_std\":" << result.quality.contrast_std
           << ",\"blur_variance\":" << result.quality.blur_variance
           << ",\"valid\":" << (result.quality.valid ? "true" : "false")
           << ",\"warning_mask\":" << result.quality.warning_mask
           << "},\"faces\":[";
    for (std::uint32_t face_index = 0; face_index < result.face_count; ++face_index) {
        if (face_index != 0U) {
            output << ',';
        }
        const vision_face_detection& face = result.faces[face_index];
        output << "{\"track_id\":" << face.track_id
               << ",\"track_age_frames\":" << face.track_age_frames
               << ",\"bbox\":[" << face.x << ',' << face.y << ','
               << face.width << ',' << face.height << ']'
               << ",\"confidence\":" << face.confidence
               << ",\"head_motion_per_second\":" << face.head_motion_per_second
               << ",\"nonrigid_motion_per_second\":" << face.nonrigid_motion_per_second
               << ",\"keypoints\":[";
        for (std::uint32_t point_index = 0;
             point_index < VISION_FACE_KEYPOINT_COUNT;
             ++point_index) {
            if (point_index != 0U) {
                output << ',';
            }
            output << '[' << face.keypoints[point_index].x << ','
                   << face.keypoints[point_index].y << ']';
        }
        output << "],\"dense_landmarks\":[";
        for (std::uint32_t landmark_index = 0;
             landmark_index < face.dense_landmark_count;
             ++landmark_index) {
            if (landmark_index != 0U) {
                output << ',';
            }
            const vision_point3f& point = face.dense_landmarks[landmark_index];
            output << '[' << point.x << ',' << point.y << ',' << point.z << ']';
        }
        output << "],\"blendshapes\":{";
        bool first_blendshape = true;
        for (std::uint32_t blendshape_index = 0;
             blendshape_index < VISION_BLENDSHAPE_COUNT;
             ++blendshape_index) {
            if ((face.blendshape_available_mask & (1ULL << blendshape_index)) == 0ULL) {
                continue;
            }
            if (!first_blendshape) {
                output << ',';
            }
            first_blendshape = false;
            output << '\"' << blendshape_name(blendshape_index) << "\":"
                   << face.blendshapes[blendshape_index];
        }
        output << "},\"predictions\":";
        write_predictions(output, face.predictions);
        output << '}';
    }
    output << "],\"predictions\":";
    write_predictions(output, result.predictions);
    output << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Arguments arguments = parse_arguments(argc, argv);
        cv::VideoCapture capture;
        const bool is_file = arguments.input_path.has_value();
        if (is_file) {
            capture.open(*arguments.input_path);
        } else {
            capture.open(arguments.camera_index, cv::CAP_ANY);
            capture.set(cv::CAP_PROP_FRAME_WIDTH, 1280.0);
            capture.set(cv::CAP_PROP_FRAME_HEIGHT, 720.0);
        }
        if (!capture.isOpened()) {
            std::cerr << "Could not open "
                      << (is_file ? *arguments.input_path : "camera " + std::to_string(arguments.camera_index))
                      << "\n";
            return 2;
        }

        std::ofstream jsonl_output;
        if (arguments.output_jsonl.has_value()) {
            const std::filesystem::path output_path(*arguments.output_jsonl);
            if (output_path.has_parent_path()) {
                std::filesystem::create_directories(output_path.parent_path());
            }
            jsonl_output.open(output_path, std::ios::out | std::ios::trunc);
            if (!jsonl_output.is_open()) {
                throw std::runtime_error("Could not open JSONL output: " + output_path.string());
            }
        }

        vision_config config;
        vision_config_init(&config);
        if (arguments.disable_face) {
            config.enable_face = 0U;
        } else if (std::filesystem::exists(arguments.face_model)) {
            const int written = std::snprintf(
                config.face_detector_model_path,
                sizeof(config.face_detector_model_path),
                "%s",
                arguments.face_model.c_str()
            );
            if (written < 0 || static_cast<std::size_t>(written) >=
                    sizeof(config.face_detector_model_path)) {
                throw std::invalid_argument("Face model path is too long");
            }
        } else {
            std::cerr << "Face model not found; face detection disabled: "
                      << arguments.face_model << "\n";
            config.enable_face = 0U;
        }
        if (arguments.disable_expression || config.enable_face == 0U) {
            config.enable_expression = 0U;
        } else if (std::filesystem::exists(arguments.expression_model)) {
            const int written = std::snprintf(
                config.expression_model_path,
                sizeof(config.expression_model_path),
                "%s",
                arguments.expression_model.c_str()
            );
            if (written < 0 || static_cast<std::size_t>(written) >=
                    sizeof(config.expression_model_path)) {
                throw std::invalid_argument("Expression model path is too long");
            }
        } else {
            std::cerr << "Expression model not found; expression inference disabled: "
                      << arguments.expression_model << "\n";
            config.enable_expression = 0U;
        }
        if (arguments.disable_dense_face) {
            config.enable_dense_face = 0U;
        } else if (std::filesystem::exists(arguments.mediapipe_library) &&
                   std::filesystem::exists(arguments.face_landmarker_model)) {
            const int library_written = std::snprintf(
                config.mediapipe_library_path,
                sizeof(config.mediapipe_library_path),
                "%s",
                arguments.mediapipe_library.c_str()
            );
            const int model_written = std::snprintf(
                config.face_landmarker_model_path,
                sizeof(config.face_landmarker_model_path),
                "%s",
                arguments.face_landmarker_model.c_str()
            );
            if (library_written < 0 ||
                static_cast<std::size_t>(library_written) >=
                    sizeof(config.mediapipe_library_path) ||
                model_written < 0 ||
                static_cast<std::size_t>(model_written) >=
                    sizeof(config.face_landmarker_model_path)) {
                throw std::invalid_argument("MediaPipe path is too long");
            }
        } else {
            std::cerr << "MediaPipe DLL or Face Landmarker model not found; dense face disabled\n";
            config.enable_dense_face = 0U;
        }
        vision_engine* engine = nullptr;
        const vision_status create_status = vision_create(&config, &engine);
        if (create_status != VISION_STATUS_OK || engine == nullptr) {
            std::cerr << "vision_create failed: " << static_cast<int>(create_status) << "\n";
            return 3;
        }

        const auto started_at = std::chrono::steady_clock::now();
        auto previous_frame_at = started_at;
        double smoothed_fps = 0.0;
        std::uint64_t processed_frames = 0;
        std::uint32_t maximum_face_count = 0;
        std::int64_t previous_timestamp_ms = -1;
        int exit_code = 0;

        while (arguments.max_frames == 0 || processed_frames < arguments.max_frames) {
            cv::Mat frame;
            if (!capture.read(frame) || frame.empty()) {
                break;
            }
            if (!frame.isContinuous()) {
                frame = frame.clone();
            }

            const auto now = std::chrono::steady_clock::now();
            std::int64_t timestamp_ms = 0;
            if (is_file) {
                timestamp_ms = static_cast<std::int64_t>(capture.get(cv::CAP_PROP_POS_MSEC));
            } else {
                timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - started_at).count();
            }
            if (timestamp_ms <= previous_timestamp_ms) {
                timestamp_ms = previous_timestamp_ms + 1;
            }
            previous_timestamp_ms = timestamp_ms;

            vision_frame native_frame{};
            native_frame.struct_size = sizeof(native_frame);
            native_frame.data = frame.data;
            native_frame.width = static_cast<std::uint32_t>(frame.cols);
            native_frame.height = static_cast<std::uint32_t>(frame.rows);
            native_frame.stride_bytes = static_cast<std::uint32_t>(frame.step);
            native_frame.pixel_format = VISION_PIXEL_FORMAT_BGR24;
            native_frame.timestamp_ms = timestamp_ms;

            vision_result result;
            vision_result_init(&result);
            const vision_status status = vision_process_frame(engine, &native_frame, &result);
            if (status != VISION_STATUS_OK) {
                std::cerr << "vision_process_frame failed: " << vision_last_error(engine) << "\n";
                exit_code = 4;
                break;
            }

            const double elapsed_seconds =
                std::chrono::duration<double>(now - previous_frame_at).count();
            if (elapsed_seconds > 0.0) {
                const double instant_fps = 1.0 / elapsed_seconds;
                smoothed_fps = smoothed_fps == 0.0
                    ? instant_fps
                    : 0.9 * smoothed_fps + 0.1 * instant_fps;
            }
            previous_frame_at = now;
            ++processed_frames;
            maximum_face_count = std::max(maximum_face_count, result.face_count);
            if (jsonl_output.is_open()) {
                write_jsonl(jsonl_output, result);
            }

            if (!arguments.headless) {
                const std::string line_one =
                    "native C/C++ | frame=" + std::to_string(result.frame_index) +
                    " fps=" + std::to_string(static_cast<int>(smoothed_fps)) +
                    " faces=" + std::to_string(result.face_count);
                for (std::uint32_t face_index = 0;
                     face_index < result.face_count;
                     ++face_index) {
                    const vision_face_detection& face = result.faces[face_index];
                    const cv::Rect box(
                        cv::Point(
                            static_cast<int>(face.x),
                            static_cast<int>(face.y)
                        ),
                        cv::Size(
                            std::max(1, static_cast<int>(face.width)),
                            std::max(1, static_cast<int>(face.height))
                        )
                    );
                    cv::rectangle(frame, box, cv::Scalar(40, 255, 40), 2, cv::LINE_AA);
                    cv::putText(
                        frame,
                        "ID " + std::to_string(face.track_id),
                        cv::Point(box.x, std::max(18, box.y - 6)),
                        cv::FONT_HERSHEY_SIMPLEX,
                        0.55,
                        cv::Scalar(40, 255, 40),
                        2,
                        cv::LINE_AA
                    );
                    const auto [expression_name, expression_probability] =
                        dominant_prediction(face.predictions);
                    std::ostringstream expression_text;
                    expression_text << expression_name << ' ' << std::fixed
                                    << std::setprecision(2) << expression_probability;
                    cv::putText(
                        frame,
                        expression_text.str(),
                        cv::Point(box.x, std::min(frame.rows - 8, box.y + box.height + 20)),
                        cv::FONT_HERSHEY_SIMPLEX,
                        0.55,
                        cv::Scalar(0, 220, 255),
                        2,
                        cv::LINE_AA
                    );
                    for (const vision_point2f& point : face.keypoints) {
                        cv::circle(
                            frame,
                            cv::Point(
                                static_cast<int>(point.x),
                                static_cast<int>(point.y)
                            ),
                            2,
                            cv::Scalar(0, 220, 255),
                            cv::FILLED,
                            cv::LINE_AA
                        );
                    }
                    for (std::uint32_t landmark_index = 0;
                         landmark_index < face.dense_landmark_count;
                         landmark_index += 6U) {
                        const vision_point3f& point = face.dense_landmarks[landmark_index];
                        cv::circle(
                            frame,
                            cv::Point(
                                static_cast<int>(point.x * static_cast<float>(frame.cols)),
                                static_cast<int>(point.y * static_cast<float>(frame.rows))
                            ),
                            1,
                            cv::Scalar(255, 120, 20),
                            cv::FILLED,
                            cv::LINE_AA
                        );
                    }
                }
                cv::putText(
                    frame, line_one, cv::Point(16, 30), cv::FONT_HERSHEY_SIMPLEX,
                    0.65, cv::Scalar(40, 255, 40), 2, cv::LINE_AA
                );
                cv::putText(
                    frame, quality_text(result.quality), cv::Point(16, 60),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    result.quality.valid ? cv::Scalar(40, 255, 40) : cv::Scalar(40, 80, 255),
                    2, cv::LINE_AA
                );
                cv::putText(
                    frame, "Q/ESC: close", cv::Point(16, frame.rows - 18),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA
                );
                cv::imshow("Vision Core Native Camera", frame);
                const int key = cv::waitKey(1) & 0xFF;
                if (key == 'q' || key == 'Q' || key == 27) {
                    break;
                }
            }
        }

        std::cout << "processed_frames=" << processed_frames
                  << " source=" << (is_file ? "video" : "camera")
                  << " max_faces=" << maximum_face_count
                  << " vision_core=" << vision_version() << "\n";
        vision_destroy(engine);
        return exit_code;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        print_usage();
        return 1;
    }
}
