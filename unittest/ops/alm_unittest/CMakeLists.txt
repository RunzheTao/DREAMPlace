set(OP_NAME alm_unittest)

file(GLOB INSTALL_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/*.py")
install(
    FILES ${INSTALL_SRCS} DESTINATION unittest/ops/${OP_NAME}
    )
install(
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/alm_golden.npz DESTINATION unittest/ops/${OP_NAME}
    )
