cmake_minimum_required(VERSION 3.20)
project(ProvidentiaDX12 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Dear ImGui (uses local third_party/imgui if present, otherwise fetches v1.90.8 automatically)
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui/imgui.cpp")
    set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui")
else()
    include(FetchContent)
    FetchContent_Declare(
        imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG v1.90.8
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(imgui)
    set(IMGUI_DIR "${imgui_SOURCE_DIR}")
endif()

add_library(imgui_dx12 STATIC
    "${IMGUI_DIR}/imgui.cpp"
    "${IMGUI_DIR}/imgui_draw.cpp"
    "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_win32.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_dx12.cpp"
)
target_include_directories(imgui_dx12 PUBLIC
    "${IMGUI_DIR}"
    "${IMGUI_DIR}/backends"
)
target_compile_definitions(imgui_dx12 PUBLIC
    UNICODE
    _UNICODE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
)

add_executable(ProvidentiaDX12 WIN32
    src/main.cpp
    src/camera.cpp
    src/lights.cpp
    src/skinning.cpp
    src/bvh.cpp
    src/obj_loader.cpp
    src/gltf_loader.cpp
    src/wic_io.cpp
    src/scene_meshes.cpp
    src/house_builder.cpp
    src/pbr_textures.cpp
    src/dx12_device.cpp
    src/renderer.cpp
)

target_include_directories(ProvidentiaDX12 PRIVATE src)

target_compile_definitions(ProvidentiaDX12 PRIVATE
    UNICODE
    _UNICODE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
)

if (MSVC)
    target_compile_options(ProvidentiaDX12 PRIVATE /W3 /permissive-)
endif()

target_link_libraries(ProvidentiaDX12 PRIVATE
    imgui_dx12
    d3d12
    dxgi
    d3dcompiler
    comdlg32
    shell32
    ole32
    windowscodecs
    user32
    gdi32
)

add_custom_command(TARGET ProvidentiaDX12 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        "$<TARGET_FILE_DIR:ProvidentiaDX12>/shaders"
)
