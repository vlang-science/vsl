#!/usr/bin/env -S v run

// Embed SPIR-V binaries as V u32 arrays. Usage: embed_spv.vsh NAME.spv > fragment.v

import arrays
import encoding.binary
import os

fn main() {
	if os.args.len != 2 {
		eprintln('usage: embed_spv.vsh file.spv')
		exit(1)
	}
	path := os.args[1]
	data := os.read_bytes(path) or {
		eprintln('error reading ${path}: ${err}')
		exit(1)
	}
	if data.len % 4 != 0 {
		eprintln('SPIR-V size must be multiple of 4')
		exit(1)
	}
	mut words := []u32{cap: data.len / 4}
	for i := 0; i < data.len; i += 4 {
		words << binary.little_endian_u32(data[i..i + 4])
	}
	name := os.base(path).replace('.spv', '')
	const_name := name.replace('-', '_') + '_spv'
	println('// ${name}.spv - ${data.len} bytes, ${words.len} u32 words')
	println('pub const ${const_name} = [')
	for chunk in arrays.chunk(words, 4) {
		println('\t' + chunk.map('u32(0x${it:08x})').join(', ') + ',')
	}
	println(']')
}
