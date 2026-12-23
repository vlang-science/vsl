#!/usr/bin/env -S v run

// Embed SPIR-V binaries as V u32 arrays. Usage: embed_spv.vsh NAME.spv > fragment.v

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
	word_count := data.len / 4
	mut words := []u32{cap: word_count}
	for i := 0; i < data.len; i += 4 {
		w := u32(data[i]) | (u32(data[i + 1]) << 8) | (u32(data[i + 2]) << 16) | (u32(data[i + 3]) << 24)
		words << w
	}
	name := os.base(path).replace('.spv', '')
	const_name := name.replace('-', '_') + '_spv'
	println('// ${name}.spv - ${data.len} bytes, ${words.len} u32 words')
	println('pub const ${const_name} = [')
	for i := 0; i < words.len; i += 4 {
		end := if i + 4 < words.len { i + 4 } else { words.len }
		mut parts := []string{cap: end - i}
		for w in words[i..end] {
			parts << 'u32(0x${w:08x})'
		}
		println('\t' + parts.join(', ') + ',')
	}
	println(']')
}
