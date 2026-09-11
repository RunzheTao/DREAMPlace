# density_window
#   src/     C++/CUDA operators (integral, C_j / C_j^T, residual, gradient)
#   *.py     pybind dispatch only — no window math
# Stage-1/2 correctness lives in src/density_window_selftest.cpp, not in Python.

set(OP_NAME density_window)
set(TARGET_NAME ${OP_NAME})

set(INCLUDE_DIRS
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  )

set(LINK_LIBS utility_cxx
  OpenMP::OpenMP_CXX
  )

add_pytorch_extension(${TARGET_NAME}_cpp
  src/density_window.cpp
  src/density_window_cpu.cpp
  EXTRA_INCLUDE_DIRS ${INCLUDE_DIRS}
  EXTRA_LINK_LIBRARIES ${LINK_LIBS})

install(TARGETS
  ${TARGET_NAME}_cpp
  DESTINATION dreamplace/ops/${OP_NAME})

if(TORCH_ENABLE_CUDA)
  add_pytorch_extension(${TARGET_NAME}_cuda
    src/density_window_cuda.cpp
    src/density_window_cuda_kernel.cu
    src/density_window_cpu.cpp
    EXTRA_INCLUDE_DIRS ${INCLUDE_DIRS}
    EXTRA_LINK_LIBRARIES ${LINK_LIBS})
  if(TARGET ${TARGET_NAME}_cuda)
    target_compile_definitions(${TARGET_NAME}_cuda PRIVATE DW_ENABLE_CUDA)
  endif()
  install(TARGETS
    ${TARGET_NAME}_cuda
    DESTINATION dreamplace/ops/${OP_NAME})
endif(TORCH_ENABLE_CUDA)

add_executable(density_window_selftest
  src/density_window_selftest.cpp
  src/density_window_cpu.cpp)
target_include_directories(density_window_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(density_window_selftest PRIVATE cxx_std_17)
if(TARGET OpenMP::OpenMP_CXX)
  target_link_libraries(density_window_selftest PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(density_window_eval
  src/density_window_eval.cpp
  src/density_window_io.cpp
  src/density_window_cpu.cpp)
target_include_directories(density_window_eval PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(density_window_eval PRIVATE cxx_std_17)
if(TARGET OpenMP::OpenMP_CXX)
  target_link_libraries(density_window_eval PRIVATE OpenMP::OpenMP_CXX)
endif()

file(GLOB INSTALL_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.py)
install(FILES ${INSTALL_SRCS} DESTINATION dreamplace/ops/${OP_NAME})
