cmake_minimum_required(VERSION 3.21)
project(ocvdf_paillou LANGUAGES CXX)

find_package(OpenCV 5.0.0 EXACT CONFIG REQUIRED COMPONENTS core ximgproc)
add_library(ocvdf_paillou SHARED bridge.cpp)
target_compile_features(ocvdf_paillou PRIVATE cxx_std_17)
target_link_libraries(ocvdf_paillou PRIVATE ${OpenCV_LIBS})
set_target_properties(ocvdf_paillou PROPERTIES CXX_VISIBILITY_PRESET hidden)
