add_library(gpu_transform SHARED
  GpuTransform.cu
)
add_dependencies(gpu_transform
  dietgpu_utils
)
target_include_directories(gpu_transform PUBLIC
  $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
)
target_link_libraries(gpu_transform PUBLIC
  dietgpu_utils
)
target_link_libraries(gpu_transform PRIVATE
  glog::glog
)
target_compile_options(gpu_transform PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
  --generate-line-info
>)

get_property(GLOBAL_CUDA_ARCHITECTURES GLOBAL PROPERTY CUDA_ARCHITECTURES)
set_target_properties(gpu_transform PROPERTIES
  CUDA_ARCHITECTURES "${GLOBAL_CUDA_ARCHITECTURES}"
  LINKER_LANGUAGE CXX
)

if(DIETGPU_BUILD_TESTS)
  add_executable(transform_test TransformTest.cu)
  target_link_libraries(transform_test
    gpu_transform
    gtest_main
  )
  gtest_discover_tests(transform_test)
  set_target_properties(transform_test PROPERTIES
    CUDA_ARCHITECTURES "${GLOBAL_CUDA_ARCHITECTURES}"
    LINKER_LANGUAGE CXX
  )
endif()