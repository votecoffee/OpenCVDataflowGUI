cmake_minimum_required(VERSION 3.21)
project(ocvdf_lk_pyramid LANGUAGES CXX)

find_package(OpenCV 5.0.0 EXACT CONFIG REQUIRED COMPONENTS core video)
add_library(ocvdf_lk_pyramid SHARED bridge.cpp)
target_compile_features(ocvdf_lk_pyramid PRIVATE cxx_std_17)
target_link_libraries(ocvdf_lk_pyramid PRIVATE ${OpenCV_LIBS})
set_target_properties(ocvdf_lk_pyramid PROPERTIES CXX_VISIBILITY_PRESET hidden)
