cmake_minimum_required(VERSION 3.25)

project(vision_core VERSION 0.1.0 LANGUAGES C CXX)

option(VISION_CORE_BUILD_TESTS "Build native smoke tests" ON)
option(VISION_CORE_BUILD_OPENCV_APP "Build the native OpenCV camera/video app" ON)
option(VISION_CORE_WITH_OPENCV "Enable native OpenCV model inference" ON)

if(VISION_CORE_WITH_OPENCV OR VISION_CORE_BUILD_OPENCV_APP)
    find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs objdetect dnn calib highgui videoio video)
endif()

add_library(vision_core SHARED
    src/engine.cpp
    src/mediapipe_face.cpp
    src/tracker.cpp
    src/vision_core.cpp
)

target_compile_features(vision_core PRIVATE cxx_std_20)
target_compile_definitions(vision_core PRIVATE VISION_CORE_BUILD)
target_include_directories(vision_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(VISION_CORE_WITH_OPENCV AND OpenCV_FOUND)
    target_compile_definitions(vision_core PRIVATE VISION_CORE_HAS_OPENCV=1)
    target_include_directories(vision_core PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(vision_core PRIVATE ${OpenCV_LIBS})
elseif(VISION_CORE_WITH_OPENCV)
    message(WARNING "OpenCV was not found; native model inference is disabled")
endif()

set_target_properties(vision_core PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    OUTPUT_NAME "vision_core"
)

if(MSVC)
    target_compile_options(vision_core PRIVATE /W4 /permissive- /EHsc)
else()
    target_compile_options(vision_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
    if(MINGW)
        target_link_options(vision_core PRIVATE -static-libgcc -static-libstdc++)
    endif()
endif()

if(VISION_CORE_BUILD_TESTS)
    enable_testing()
    add_executable(vision_core_smoke tests/vision_core_smoke.c)
    target_link_libraries(vision_core_smoke PRIVATE vision_core)
    add_test(NAME vision_core_smoke COMMAND vision_core_smoke)

    add_executable(vision_tracker_test
        tests/tracker_test.cpp
        src/tracker.cpp
    )
    target_compile_features(vision_tracker_test PRIVATE cxx_std_20)
    target_include_directories(vision_tracker_test PRIVATE include src)
    if(MSVC)
        target_compile_options(vision_tracker_test PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(vision_tracker_test PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
    endif()
    add_test(NAME vision_tracker_test COMMAND vision_tracker_test)

    set(VISION_TEST_IMAGE "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/lena.jpg")
    set(VISION_TEST_FACE_MODEL
        "${CMAKE_CURRENT_SOURCE_DIR}/../assets/face_detection_yunet_2026may.onnx"
    )
    set(VISION_TEST_EXPRESSION_MODEL
        "${CMAKE_CURRENT_SOURCE_DIR}/../assets/facial_expression_recognition_mobilefacenet_2022july.onnx"
    )
    set(VISION_TEST_MEDIAPIPE_LIBRARY
        "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/Lib/site-packages/mediapipe/tasks/c/libmediapipe.dll"
    )
    set(VISION_TEST_FACE_LANDMARKER_MODEL
        "${CMAKE_CURRENT_SOURCE_DIR}/../assets/face_landmarker.task"
    )
    if(OpenCV_FOUND AND
       EXISTS "${VISION_TEST_IMAGE}" AND
       EXISTS "${VISION_TEST_FACE_MODEL}" AND
       EXISTS "${VISION_TEST_EXPRESSION_MODEL}")
        add_executable(vision_model_integration_test tests/model_integration_test.cpp)
        target_compile_features(vision_model_integration_test PRIVATE cxx_std_20)
        target_include_directories(
            vision_model_integration_test PRIVATE include ${OpenCV_INCLUDE_DIRS}
        )
        target_link_libraries(
            vision_model_integration_test PRIVATE vision_core ${OpenCV_LIBS}
        )
        if(MSVC)
            target_compile_options(
                vision_model_integration_test PRIVATE /W4 /permissive- /EHsc
            )
        else()
            target_compile_options(
                vision_model_integration_test PRIVATE -Wall -Wextra -Wpedantic -Wconversion
            )
        endif()
        add_test(
            NAME vision_model_integration_test
            COMMAND vision_model_integration_test
                "${VISION_TEST_IMAGE}"
                "${VISION_TEST_FACE_MODEL}"
                "${VISION_TEST_EXPRESSION_MODEL}"
        )
    endif()

    if(OpenCV_FOUND AND
       EXISTS "${VISION_TEST_IMAGE}" AND
       EXISTS "${VISION_TEST_MEDIAPIPE_LIBRARY}" AND
       EXISTS "${VISION_TEST_FACE_LANDMARKER_MODEL}")
        add_executable(
            vision_mediapipe_integration_test tests/mediapipe_integration_test.cpp
        )
        target_compile_features(vision_mediapipe_integration_test PRIVATE cxx_std_20)
        target_include_directories(
            vision_mediapipe_integration_test PRIVATE include ${OpenCV_INCLUDE_DIRS}
        )
        target_link_libraries(
            vision_mediapipe_integration_test PRIVATE vision_core ${OpenCV_LIBS}
        )
        if(MSVC)
            target_compile_options(
                vision_mediapipe_integration_test PRIVATE /W4 /permissive- /EHsc
            )
        else()
            target_compile_options(
                vision_mediapipe_integration_test
                PRIVATE -Wall -Wextra -Wpedantic -Wconversion
            )
        endif()
        add_test(
            NAME vision_mediapipe_integration_test
            COMMAND vision_mediapipe_integration_test
                "${VISION_TEST_IMAGE}"
                "${VISION_TEST_MEDIAPIPE_LIBRARY}"
                "${VISION_TEST_FACE_LANDMARKER_MODEL}"
        )
    endif()
endif()

if(VISION_CORE_BUILD_OPENCV_APP)
    if(OpenCV_FOUND)
        add_executable(vision_camera apps/vision_camera.cpp)
        target_compile_features(vision_camera PRIVATE cxx_std_20)
        target_include_directories(vision_camera PRIVATE ${OpenCV_INCLUDE_DIRS})
        target_link_libraries(vision_camera PRIVATE vision_core ${OpenCV_LIBS})
        if(MSVC)
            target_compile_options(vision_camera PRIVATE /W4 /permissive- /EHsc)
        else()
            target_compile_options(vision_camera PRIVATE -Wall -Wextra -Wpedantic)
        endif()
    else()
        message(WARNING "OpenCV was not found; vision_camera will not be built")
    endif()
endif()

install(TARGETS vision_core
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
install(FILES include/vision_core.h DESTINATION include)
