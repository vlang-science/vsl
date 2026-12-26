module vcl

fn test_opencl_build_failure_code_is_signed() {
	code := ClInt(u32(0xfffffff5))
	assert code == build_program_failure
	assert ErrVCL(code).err().msg() == err_build_program_failure
}

fn test_typed_error_returns_zero_value_on_success() {
	val := typed_error[int](success) or { panic('unexpected error: ${err}') }
	assert val == 0
	if _ := typed_error[int](build_program_failure) {
		assert false, 'expected error for non-success OpenCL code'
	}
}
