set(OP_NAME stwl_moreau)
set(TARGET_NAME ${OP_NAME})

set(INCLUDE_DIRS
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${FLUTE_INCLUDE_DIRS}
  )

set(LINK_LIBS utility_cxx
  OpenMP::OpenMP_CXX
  flute
  )

# FLUTE rebuild extension (CPU-only, links flute static lib)
add_pytorch_extension(${TARGET_NAME}_flute_cpp
  src/flute_rebuild.cpp
  EXTRA_INCLUDE_DIRS ${INCLUDE_DIRS}
  EXTRA_LINK_LIBRARIES ${LINK_LIBS})

install(TARGETS ${TARGET_NAME}_flute_cpp
  DESTINATION dreamplace/ops/${OP_NAME})

# Edge Moreau CPU extension
add_pytorch_extension(${TARGET_NAME}_cpp
  src/stwl_edge_moreau_cpp.cpp
  EXTRA_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/..
  EXTRA_LINK_LIBRARIES utility_cxx OpenMP::OpenMP_CXX)

install(TARGETS ${TARGET_NAME}_cpp
  DESTINATION dreamplace/ops/${OP_NAME})

# Edge Moreau CUDA extension
if(TORCH_ENABLE_CUDA)
  add_pytorch_extension(${TARGET_NAME}_cuda
    src/stwl_edge_moreau_cuda.cpp
    src/stwl_edge_moreau_cuda_kernel.cu
    EXTRA_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/..
    EXTRA_LINK_LIBRARIES utility_cxx)

  install(TARGETS ${TARGET_NAME}_cuda
    DESTINATION dreamplace/ops/${OP_NAME})
endif()

file(GLOB INSTALL_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.py)
install(FILES ${INSTALL_SRCS} DESTINATION dreamplace/ops/${OP_NAME})
