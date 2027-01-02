module util

import arena

// ArenaWorkspace wraps V's standard library `vlib/arena` to provide bounded-memory,
// thread-local scratch scopes for iterative scientific kernels without heap/GC churn.
@[noinit]
pub struct ArenaWorkspace {
mut:
	backing arena.Arena
}

// ArenaWorkspace.new creates a reusable thread-local scratch arena backed by `vlib/arena`.
// Release resources with `free()` when finished.
pub fn ArenaWorkspace.new(chunk_size int) ArenaWorkspace {
	size := if chunk_size > 0 { chunk_size } else { 64 * 1024 }
	return ArenaWorkspace{
		backing: arena.new(chunk_size: size)
	}
}

// push activates this workspace's arena as the current thread's allocator until `pop()`.
pub fn (w &ArenaWorkspace) push() {
	w.backing.push()
}

// pop restores the previous thread allocator after a matching `push()`.
pub fn (w &ArenaWorkspace) pop() {
	w.backing.pop()
}

// run executes `work(mut ctx)` while this workspace's arena is active on the current thread.
// All temporary V allocations made inside `work` come from the arena; call `reset()`
// between iterations to reuse memory without growing the heap.
pub fn (mut w ArenaWorkspace) run[T](mut ctx T, work fn (mut T)) {
	w.backing.push()
	defer {
		w.backing.pop()
	}
	work(mut ctx)
}

// temp_run executes `work(mut ctx)` inside a nested temporary arena mark and immediately
// reclaims all scratch allocations upon return.
pub fn (mut w ArenaWorkspace) temp_run[T](mut ctx T, work fn (mut T)) {
	mark := w.backing.temp_begin()
	w.backing.push()
	defer {
		w.backing.pop()
		w.backing.temp_end(mark)
	}
	work(mut ctx)
}

// used returns the number of bytes currently allocated in the workspace arena.
pub fn (w &ArenaWorkspace) used() int {
	return w.backing.used()
}

// capacity returns the total committed capacity of the workspace arena in bytes.
pub fn (w &ArenaWorkspace) capacity() int {
	return w.backing.capacity()
}

// owns reports whether `ptr` points to memory inside this workspace arena.
pub fn (w &ArenaWorkspace) owns(ptr voidptr) bool {
	return w.backing.owns(ptr)
}

// reset reclaims all scratch allocations in bulk while retaining the backing chunk for reuse.
pub fn (mut w ArenaWorkspace) reset() {
	w.backing.reset()
}

// free releases all memory owned by the workspace arena.
pub fn (mut w ArenaWorkspace) free() {
	w.backing.free()
}

// with_arena_scratch executes `work(mut ctx)` inside a fresh one-shot `vlib/arena`
// scratch scope and frees all temporary allocations before returning.
pub fn with_arena_scratch[T](chunk_size int, mut ctx T, work fn (mut T)) {
	mut ws := ArenaWorkspace.new(chunk_size)
	defer {
		ws.free()
	}
	ws.run(mut ctx, work)
}
