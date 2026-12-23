#!/usr/bin/env -S v run

// Check GSL manual URLs while distinguishing rate limits from broken links.

import gsllinks
import os

fn main() {
	root := os.abs_path(os.dir(os.dir(os.dir(@FILE))))
	documents := os.args[1..]
	exit(gsllinks.run_check(documents, root, gsllinks.RunnerDeps{}))
}
