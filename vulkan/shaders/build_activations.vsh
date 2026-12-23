#!/usr/bin/env -S v run

// Compiles activation GLSL compute shaders into vulkan/spv_activations.v.

import os
import time

fn run_checked(args []string) string {
	res := os.exec(args)
	if res.exit_code != 0 {
		eprintln('command failed (${res.exit_code}): ${args.join(' ')}\n${res.output}')
		exit(res.exit_code)
	}
	return res.output
}

fn main() {
	shader_dir := os.abs_path(os.dir(@FILE))
	vulkan_dir := os.dir(shader_dir)
	tmp_dir := os.join_path(os.temp_dir(), 'vsl_spv_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(tmp_dir) or {
		eprintln('failed to create temp dir: ${err}')
		exit(1)
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	output := os.join_path(vulkan_dir, 'spv_activations.v')
	mut chunks := ['module vulkan\n\n']

	has_spirv_val := os.find_abs_path_of_executable('spirv-val') or { '' } != ''
	embed_script := os.join_path(shader_dir, 'embed_spv.vsh')
	v_exe := os.getenv_opt('VEXE') or { 'v' }

	for activation in ['softplus', 'selu', 'hardswish', 'tanh'] {
		glsl_path := os.join_path(shader_dir, '${activation}.glsl')
		spv_path := os.join_path(tmp_dir, '${activation}.spv')
		run_checked(['glslangValidator', '-S', 'comp', '-V', glsl_path, '-o', spv_path])
		if has_spirv_val {
			run_checked(['spirv-val', '--target-env', 'vulkan1.0', spv_path])
		}
		chunks << run_checked([v_exe, 'run', embed_script, spv_path])
	}

	os.write_file(output, chunks.join('')) or {
		eprintln('failed to write ${output}: ${err}')
		exit(1)
	}
	println('Generated ${output}')
}
