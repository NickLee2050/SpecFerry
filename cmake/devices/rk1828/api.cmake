find_path(RKNN3_INCLUDE_DIR rknn3_api.h REQUIRED)
find_library(RKNN3_LIBRARY rknn3_api REQUIRED)
add_library(rk1828_graph src/devices/rk1828/graph.cpp)
target_compile_features(rk1828_graph PUBLIC cxx_std_17)
target_include_directories(rk1828_graph PUBLIC src)
target_include_directories(rk1828_graph SYSTEM PUBLIC ${RKNN3_INCLUDE_DIR})
target_link_libraries(rk1828_graph PUBLIC ${RKNN3_LIBRARY})
target_compile_options(rk1828_graph PRIVATE -Wall -Wextra -Wpedantic)

add_library(rk1828_opt src/models/opt/rk1828/model.cpp)
target_link_libraries(rk1828_opt PUBLIC rk1828_graph)
target_compile_options(rk1828_opt PRIVATE -Wall -Wextra -Wpedantic)

add_executable(specferry_rk1828_opt_generate src/cli/rk1828_opt_generate.cpp)
target_link_libraries(specferry_rk1828_opt_generate PRIVATE rk1828_opt specferry_generation)
set_target_properties(specferry_rk1828_opt_generate PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(specferry_rk1828_qwen_generate src/cli/rk1828_qwen_generate.cpp
               src/models/qwen3_5/rk1828/generate.cpp)
target_link_libraries(specferry_rk1828_qwen_generate PRIVATE rk1828_graph specferry_generation)
target_compile_options(specferry_rk1828_qwen_generate PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(specferry_rk1828_qwen_generate PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_library(rk1828_qwen4_delta src/models/qwen4/rk1828/delta_m1.cpp)
target_compile_features(rk1828_qwen4_delta PUBLIC cxx_std_17)
target_include_directories(rk1828_qwen4_delta PUBLIC src)
target_compile_options(rk1828_qwen4_delta PRIVATE -Wall -Wextra -Wpedantic)
