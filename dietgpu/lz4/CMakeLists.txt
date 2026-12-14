add_library(gpu_lz4 SHARED
  GpuLZ4.cu
)
add_dependencies(gpu_lz4
  dietgpu_utils
)
target_include_directories(gpu_lz4 PUBLIC
  $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
)
target_link_libraries(gpu_lz4 PUBLIC
  dietgpu_utils
)
target_link_libraries(gpu_lz4 PRIVATE
  glog::glog
)
target_compile_options(gpu_lz4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
  --generate-line-info
>)

get_property(GLOBAL_CUDA_ARCHITECTURES GLOBAL PROPERTY CUDA_ARCHITECTURES)
set_target_properties(gpu_lz4 PROPERTIES
  CUDA_ARCHITECTURES "${GLOBAL_CUDA_ARCHITECTURES}"
  LINKER_LANGUAGE CXX
)

if(DIETGPU_BUILD_TESTS)
  add_executable(lz4_test LZ4Test.cu)
  target_link_libraries(lz4_test
    gpu_lz4
    gtest_main
  )
  gtest_discover_tests(lz4_test)
  set_target_properties(lz4_test PROPERTIES
    CUDA_ARCHITECTURES "${GLOBAL_CUDA_ARCHITECTURES}"
    LINKER_LANGUAGE CXX
  )
endif()