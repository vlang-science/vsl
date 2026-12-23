#!/usr/bin/env -S v run

// Sync GitHub org project #1 (Vlang ML Roadmap in vlang-science) with issue open/closed state.
// Requires: gh auth with scopes read:project, project

import os
import x.json2

const project_id = 'PVT_kwDOFdXITc4BvKR5'
const status_field = 'PVTSSF_lADOFdXITc4BvKR5zhtLiwA'
const done_id = '98236657'
const in_progress_id = '47fc9ee4'
const in_progress_issues = [
	'vlang-science/vtl#41',
	'vlang-science/vsl#225',
	'vlang-science/vtl#63',
]

const graphql_query = '
query(\$projectId: ID!, \$endCursor: String) {
  node(id: \$projectId) {
    ... on ProjectV2 {
      items(first: 100, after: \$endCursor) {
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          id
          content {
            ... on Issue {
              number
              state
              repository {
                nameWithOwner
              }
            }
          }
        }
      }
    }
  }
}'

fn run_checked(args []string) string {
	res := os.exec(args)
	if res.exit_code != 0 {
		eprintln('command failed (${res.exit_code}): ${args.join(' ')}\n${res.output}')
		exit(res.exit_code)
	}
	return res.output
}

fn main() {
	println('Fetching Vlang ML Roadmap (${project_id}) items with pagination...')
	raw := run_checked([
		'gh',
		'api',
		'graphql',
		'--paginate',
		'--slurp',
		'-F',
		'projectId=${project_id}',
		'-f',
		'query=${graphql_query}',
	])
	pages := json2.decode[json2.Any](raw) or {
		eprintln('failed to parse gh graphql response: ${err}')
		exit(1)
	}

	mut count_done := 0
	mut count_ip := 0
	for page in pages.as_array() {
		page_map := page.as_map()
		data_val := page_map['data'] or { continue }
		node_val := data_val.as_map()['node'] or { continue }
		items_val := node_val.as_map()['items'] or { continue }
		nodes_val := items_val.as_map()['nodes'] or { continue }
		for node in nodes_val.as_array() {
			nmap := node.as_map()
			item_id := (nmap['id'] or { json2.null }).str()
			content := (nmap['content'] or { json2.null }).as_map()
			num_val := content['number'] or { json2.null }
			if num_val is json2.Null {
				continue
			}
			num := num_val.int()
			state := (content['state'] or { json2.null }).str()
			repo_map := (content['repository'] or { json2.null }).as_map()
			repo := (repo_map['nameWithOwner'] or { json2.null }).str()
			if item_id == '' || repo == '' || num == 0 {
				continue
			}
			key := '${repo}#${num}'
			if state == 'CLOSED' {
				run_checked([
					'gh',
					'project',
					'item-edit',
					'--id',
					item_id,
					'--project-id',
					project_id,
					'--field-id',
					status_field,
					'--single-select-option-id',
					done_id,
				])
				println('Done: ${key}')
				count_done++
			} else if key in in_progress_issues {
				run_checked([
					'gh',
					'project',
					'item-edit',
					'--id',
					item_id,
					'--project-id',
					project_id,
					'--field-id',
					status_field,
					'--single-select-option-id',
					in_progress_id,
				])
				println('In Progress: ${key}')
				count_ip++
			}
		}
	}
	println('Updated: ${count_done} -> Done, ${count_ip} -> In Progress')
}
