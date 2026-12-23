module gsllinks

import os
import time

struct MockStep {
	status int
	err    string
}

@[heap]
struct MockState {
mut:
	steps  []MockStep
	idx    int
	sleeps []int
	stdout []string
	stderr []string
}

fn new_mock_state(steps []MockStep) &MockState {
	return &MockState{
		steps: steps.clone()
	}
}

fn (mut s MockState) deps() RunnerDeps {
	return RunnerDeps{
		fetch:     fn [mut s] (url string) !int {
			if s.idx >= s.steps.len {
				return error('unexpected fetch for ${url}')
			}
			step := s.steps[s.idx]
			s.idx++
			if step.err != '' {
				return error(step.err)
			}
			return step.status
		}
		sleep_fn:  fn [mut s] (seconds int) {
			s.sleeps << seconds
		}
		stdout_fn: fn [mut s] (line string) {
			s.stdout << line
		}
		stderr_fn: fn [mut s] (line string) {
			s.stderr << line
		}
	}
}

fn test_retries_a_rate_limit_then_succeeds() {
	url := 'https://www.gnu.org/software/gsl/doc/html/a.html'
	mut state := new_mock_state([MockStep{
		status: 429
	}, MockStep{
		status: 200
	}])
	assert check_url(url, state.deps()) == 'ok'
	assert state.sleeps == [retry_delay_seconds]
}

fn test_persistent_rate_limit_is_unverified_not_success() {
	url := 'https://www.gnu.org/software/gsl/doc/html/a.html'
	mut state := new_mock_state([MockStep{
		status: 429
	}, MockStep{
		status: 429
	}])
	assert check_url(url, state.deps()) == 'rate_limited'
	assert state.stdout.join('\n').contains('not verified after rate limiting')
}

fn test_not_found_is_a_failure() {
	url := 'https://www.gnu.org/software/gsl/doc/html/missing.html'
	mut state := new_mock_state([MockStep{
		status: 404
	}])
	assert check_url(url, state.deps()) == 'broken'
	assert state.stderr.join('\n').contains('HTTP 404')
}

fn test_runner_connectivity_is_unverified_after_retry() {
	url := 'https://www.gnu.org/software/gsl/doc/html/a.html'
	mut state := new_mock_state([
		MockStep{
			err: 'Network is unreachable (ENETUNREACH)'
		},
		MockStep{
			err: 'Network is unreachable (ENETUNREACH)'
		},
	])
	assert check_url(url, state.deps()) == 'unverified_connectivity'
	assert state.stdout.join('\n').contains('not verified because the CI runner')
}

fn test_timeout_remains_a_failure() {
	url := 'https://www.gnu.org/software/gsl/doc/html/a.html'
	mut state := new_mock_state([
		MockStep{
			err: 'handshake timed out'
		},
		MockStep{
			err: 'handshake timed out'
		},
	])
	assert check_url(url, state.deps()) == 'broken'
}

fn test_main_fails_when_a_link_is_broken_even_if_one_is_unverified() {
	first := 'https://www.gnu.org/software/gsl/doc/html/a.html'
	second := 'https://www.gnu.org/software/gsl/doc/html/b.html'
	tmp_dir := os.join_path(os.temp_dir(), 'gsl_links_test_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	doc := os.join_path(tmp_dir, 'links.md')
	os.write_file(doc, '${first} ${second}') or { panic(err) }
	mut state := new_mock_state([
		MockStep{
			err: 'Connection reset by peer (ECONNRESET)'
		},
		MockStep{
			err: 'Connection reset by peer (ECONNRESET)'
		},
		MockStep{
			status: 404
		},
	])
	code := run_check([doc], tmp_dir, state.deps())
	assert code == 1
	assert state.stdout.join('\n').contains('1 unverified due to runner connectivity')
	assert state.stderr.join('\n').contains('HTTP 404')
}
