module gsllinks

import net.http
import os
import regex
import time

// max_retries is the maximum number of retry attempts after a transient error or HTTP 429.
pub const max_retries = 1
// retry_delay_seconds is the wait time before retrying a rate-limited or transient request.
pub const retry_delay_seconds = 5
// request_interval_seconds is the delay between checking distinct URLs.
pub const request_interval_seconds = 3
// request_timeout_seconds is the HTTP request timeout in seconds.
pub const request_timeout_seconds = 10

const text_extensions = [
	'.htm',
	'.html',
	'.json',
	'.json5',
	'.jsonc',
	'.markdown',
	'.md',
	'.mdx',
	'.rst',
	'.txt',
	'.yaml',
	'.yml',
]
const ignored_directories = ['.git', '.validation', 'node_modules']

// HttpFetcher performs an HTTP GET request for url and returns the status code.
pub type HttpFetcher = fn (url string) !int

// Sleeper pauses execution for the given number of seconds.
pub type Sleeper = fn (seconds int)

// OutputWriter receives diagnostic output lines.
pub type OutputWriter = fn (line string)

// RunnerDeps holds injectable I/O callbacks for link checking and unit tests.
pub struct RunnerDeps {
pub:
	fetch     HttpFetcher  = default_fetch
	sleep_fn  Sleeper      = default_sleep
	stdout_fn OutputWriter = default_stdout
	stderr_fn OutputWriter = default_stderr
}

fn default_fetch(url string) !int {
	res := http.fetch(http.FetchConfig{
		url:                      url
		method:                   .get
		user_agent:               'VSL GSL manual link checker'
		read_timeout:             15 * time.second
		write_timeout:            15 * time.second
		max_retries:              3
		disable_connection_reuse: true
	}) or { return err }
	return res.status_code
}

fn default_sleep(seconds int) {
	time.sleep(seconds * time.second)
}

fn default_stdout(line string) {
	println(line)
}

fn default_stderr(line string) {
	eprintln(line)
}

fn is_connectivity_error(msg string) bool {
	lower := msg.to_lower()
	return lower.contains('network is unreachable') || lower.contains('connection reset by peer')
		|| lower.contains('enetunreach') || lower.contains('econnreset')
		|| lower.contains('code: 101') || lower.contains('code: 104') || lower.contains('code: 51')
		|| lower.contains('code: 54') || lower.contains('code: 10051')
		|| lower.contains('code: 10054')
}

// check_url verifies a single GNU GSL manual URL and distinguishes rate limits
// and runner connectivity issues from broken links.
pub fn check_url(url string, deps RunnerDeps) string {
	for attempt := 0; attempt <= max_retries; attempt++ {
		status := deps.fetch(url) or {
			err_msg := err.msg()
			if attempt < max_retries {
				deps.stdout_fn('Transient network error for ${url}; retrying once')
				deps.sleep_fn(retry_delay_seconds)
				continue
			}
			if is_connectivity_error(err_msg) {
				deps.stdout_fn('::warning::GNU GSL manual link not verified because the CI runner could not reach ${url}: ${err_msg}')
				return 'unverified_connectivity'
			}
			deps.stderr_fn('ERROR: could not check ${url}: ${err_msg}')
			return 'broken'
		}
		if status >= 200 && status < 400 {
			deps.stdout_fn('Checked ${url}: HTTP ${status}')
			return 'ok'
		}
		if status == 429 {
			if attempt < max_retries {
				deps.stdout_fn('GNU rate limit for ${url}; retrying once')
				deps.sleep_fn(retry_delay_seconds)
				continue
			}
			deps.stdout_fn('::warning::GNU GSL manual link not verified after rate limiting: ${url}')
			return 'rate_limited'
		}
		deps.stderr_fn('ERROR: ${url} returned HTTP ${status}')
		return 'broken'
	}
	return 'broken'
}

// extract_gsl_urls returns all GNU GSL manual URLs found in content in order.
pub fn extract_gsl_urls(content string) []string {
	mut re := regex.regex_opt(r'https://www\.gnu\.org/software/gsl/doc/html/[^\s)>]*') or {
		return []string{}
	}
	return re.find_all_str(content)
}

// repository_documents walks root and returns all non-ignored text document paths.
pub fn repository_documents(root string) []string {
	mut docs := []string{}
	walk_dir(root, mut docs)
	docs.sort()
	return docs
}

fn walk_dir(dir string, mut docs []string) {
	entries := os.ls(dir) or { return }
	for entry in entries {
		full := os.join_path(dir, entry)
		if os.is_dir(full) {
			if entry in ignored_directories {
				continue
			}
			walk_dir(full, mut docs)
		} else {
			ext := os.file_ext(entry).to_lower()
			if ext in text_extensions {
				docs << full
			}
		}
	}
}

// run_check scans documents (or all repository documents under root when documents
// is empty), deduplicates GNU GSL manual URLs, checks each URL, and returns the CLI exit code.
pub fn run_check(documents []string, root string, deps RunnerDeps) int {
	docs := if documents.len > 0 { documents } else { repository_documents(root) }
	mut seen := map[string]bool{}
	mut urls := []string{}
	for doc in docs {
		content := os.read_file(doc) or {
			deps.stderr_fn('ERROR: could not read ${doc}: ${err}')
			return 1
		}
		for url in extract_gsl_urls(content) {
			if url !in seen {
				seen[url] = true
				urls << url
			}
		}
	}
	if urls.len == 0 {
		deps.stderr_fn('ERROR: no GSL manual URLs found')
		return 1
	}

	mut failures := 0
	mut rate_limited := 0
	mut unverified_connectivity := 0
	for idx, url in urls {
		if idx > 0 {
			deps.sleep_fn(request_interval_seconds)
		}
		result := check_url(url, deps)
		match result {
			'broken' { failures++ }
			'rate_limited' { rate_limited++ }
			'unverified_connectivity' { unverified_connectivity++ }
			else {}
		}
	}

	deps.stdout_fn('Checked ${urls.len} GSL manual URL(s); ${failures} broken, ${rate_limited} unverified due to rate limiting, ${unverified_connectivity} unverified due to runner connectivity.')
	return if failures > 0 { 1 } else { 0 }
}
