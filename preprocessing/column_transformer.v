module preprocessing

import vsl.errors

// FeatureTable groups the numeric and categorical columns of one tabular batch.
// Numeric columns are addressed by index in `numeric`; categorical columns by
// index in `categorical`. When both parts are present they must have the same
// number of rows.
pub struct FeatureTable {
pub:
	numeric     [][]f64
	categorical [][]string
}

// FeatureTable.new validates a mixed numeric/categorical batch. An empty table
// is accepted so it can be used as an empty inference batch.
pub fn FeatureTable.new(numeric [][]f64, categorical [][]string) !FeatureTable {
	validate_table_parts(numeric, categorical)!
	return FeatureTable{
		numeric:     numeric
		categorical: categorical
	}
}

// NumericColumnSpec applies one numeric transformer to selected numeric columns.
pub struct NumericColumnSpec {
pub:
	name        string
	columns     []int
	transformer MatrixTransformer
}

// CategoricalColumnSpec applies one categorical transformer to selected
// categorical columns.
pub struct CategoricalColumnSpec {
pub:
	name        string
	columns     []int
	transformer CategoricalTransformer
}

// CategoricalTransformer is a fitted transform for string feature matrices.
// Encoders implement it so ColumnTransformer can compose them.
pub interface CategoricalTransformer {
	// transform applies the learned encoding without mutating its state.
	transform(data [][]string) ![][]f64
	// get_feature_names_out returns names for the encoded columns.
	get_feature_names_out(input_features []string) ![]string
	// fit learns encoding state from the supplied training matrix.
mut:
	fit(data [][]string) !
}

// ColumnTransformer applies distinct transformers to numeric and categorical
// column groups, concatenates their outputs in specification order (numeric
// specs first, then categorical specs), and reuses the learned state for
// inference. Columns not selected by any spec are dropped.
//
// Missing values are not handled here: NaN numeric values and empty category
// strings pass through to the branch transformer unchanged. Impute them before
// the branch that cannot accept them. Fitted state is held in memory only; this
// slice does not serialize ColumnTransformer.
@[heap]
pub struct ColumnTransformer {
mut:
	numeric_specs            []NumericColumnSpec
	categorical_specs        []CategoricalColumnSpec
	fitted                   bool
	numeric_widths           []int
	categorical_widths       []int
	numeric_features_in_     int
	categorical_features_in_ int
	feature_names_out_       []string
pub mut:
	n_features_in_  int
	n_features_out_ int
}

// ColumnTransformer.new creates a transformer from numeric and categorical
// specs. At least one spec is required; spec names must be unique across both
// lists and each spec must select at least one column.
pub fn ColumnTransformer.new(numeric_specs []NumericColumnSpec, categorical_specs []CategoricalColumnSpec) !&ColumnTransformer {
	if numeric_specs.len == 0 && categorical_specs.len == 0 {
		return errors.error('column transformer must contain at least one spec', .einval)
	}
	mut names := map[string]bool{}
	for spec in numeric_specs {
		validate_column_spec_name(spec.name, mut names)!
	}
	for spec in categorical_specs {
		validate_column_spec_name(spec.name, mut names)!
	}
	return &ColumnTransformer{
		numeric_specs:     numeric_specs.clone()
		categorical_specs: categorical_specs.clone()
	}
}

fn validate_column_spec_name(name string, mut names map[string]bool) ! {
	if name == '' {
		return errors.error('column transformer spec names must not be empty', .einval)
	}
	if name in names {
		return errors.error('duplicate column transformer spec name: ${name}', .einval)
	}
	names[name] = true
}

// fit learns every branch from training data. Feature names follow input
// column order; an empty slice generates x0.. for numeric and c0.. for
// categorical columns.
pub fn (mut ct ColumnTransformer) fit(table FeatureTable, numeric_names []string, categorical_names []string) ! {
	ct.fit_apply(table, numeric_names, categorical_names)!
}

// fit_transform fits every branch and returns the concatenated output matrix.
pub fn (mut ct ColumnTransformer) fit_transform(table FeatureTable, numeric_names []string, categorical_names []string) ![][]f64 {
	return ct.fit_apply(table, numeric_names, categorical_names)
}

fn (mut ct ColumnTransformer) fit_apply(table FeatureTable, numeric_names []string, categorical_names []string) ![][]f64 {
	ct.fitted = false
	ct.n_features_in_ = 0
	ct.n_features_out_ = 0
	ct.numeric_widths = []int{}
	ct.categorical_widths = []int{}
	ct.numeric_features_in_ = 0
	ct.categorical_features_in_ = 0
	ct.feature_names_out_ = []string{}

	validate_table_parts(table.numeric, table.categorical)!
	if table.numeric.len == 0 && table.categorical.len == 0 {
		return errors.error('column transformer cannot fit on empty data', .einval)
	}
	n_rows := table_row_count(table)
	n_numeric := table_numeric_columns(table)
	n_categorical := table_categorical_columns(table)
	num_names := resolve_column_names(numeric_names, n_numeric, 'x')!
	cat_names := resolve_column_names(categorical_names, n_categorical, 'c')!
	validate_column_selection(ct.numeric_specs.map(it.name), ct.numeric_specs.map(it.columns),
		n_numeric, 'numeric')!
	validate_column_selection(ct.categorical_specs.map(it.name), ct.categorical_specs.map(it.columns),
		n_categorical, 'categorical')!

	mut outputs := [][][]f64{}
	mut out_names := []string{}
	mut numeric_widths := []int{cap: ct.numeric_specs.len}
	for mut spec in ct.numeric_specs {
		sub := select_numeric_columns(table.numeric, spec.columns)
		spec.transformer.fit(sub) or {
			return errors.error('column transformer spec `${spec.name}` fit failed: ${err.msg()}',
				.efailed)
		}
		out := spec.transformer.transform(sub) or {
			return errors.error('column transformer spec `${spec.name}` transform failed: ${err.msg()}',
				.efailed)
		}
		width := validate_branch_output(out, n_rows, spec.name)!
		names := spec.transformer.get_feature_names_out(select_names(num_names, spec.columns)) or {
			return errors.error('column transformer spec `${spec.name}` feature names failed: ${err.msg()}',
				.efailed)
		}
		if names.len != width {
			return errors.error('column transformer spec `${spec.name}` returned ${width} columns but ${names.len} names',
				.einval)
		}
		numeric_widths << width
		out_names << names
		outputs << out
	}
	mut categorical_widths := []int{cap: ct.categorical_specs.len}
	for mut spec in ct.categorical_specs {
		sub := select_string_columns(table.categorical, spec.columns)
		spec.transformer.fit(sub) or {
			return errors.error('column transformer spec `${spec.name}` fit failed: ${err.msg()}',
				.efailed)
		}
		out := spec.transformer.transform(sub) or {
			return errors.error('column transformer spec `${spec.name}` transform failed: ${err.msg()}',
				.efailed)
		}
		width := validate_branch_output(out, n_rows, spec.name)!
		names := spec.transformer.get_feature_names_out(select_names(cat_names, spec.columns)) or {
			return errors.error('column transformer spec `${spec.name}` feature names failed: ${err.msg()}',
				.efailed)
		}
		if names.len != width {
			return errors.error('column transformer spec `${spec.name}` returned ${width} columns but ${names.len} names',
				.einval)
		}
		categorical_widths << width
		out_names << names
		outputs << out
	}

	ct.numeric_features_in_ = n_numeric
	ct.categorical_features_in_ = n_categorical
	ct.n_features_in_ = n_numeric + n_categorical
	ct.n_features_out_ = out_names.len
	ct.numeric_widths = numeric_widths
	ct.categorical_widths = categorical_widths
	ct.feature_names_out_ = out_names
	ct.fitted = true
	return concatenate_branch_outputs(outputs, n_rows)
}

// transform applies the fitted branches without changing their learned state.
pub fn (ct &ColumnTransformer) transform(table FeatureTable) ![][]f64 {
	if !ct.fitted {
		return errors.error('ColumnTransformer must be fitted before transform', .efailed)
	}
	validate_table_parts(table.numeric, table.categorical)!
	if table.numeric.len == 0 && table.categorical.len == 0 {
		return [][]f64{}
	}
	n_rows := table_row_count(table)
	n_numeric := table_numeric_columns(table)
	n_categorical := table_categorical_columns(table)
	if n_numeric != ct.numeric_features_in_ {
		return errors.error('expected ${ct.numeric_features_in_} numeric columns, got ${n_numeric}',
			.einval)
	}
	if n_categorical != ct.categorical_features_in_ {
		return errors.error('expected ${ct.categorical_features_in_} categorical columns, got ${n_categorical}',
			.einval)
	}

	mut outputs := [][][]f64{}
	for i, spec in ct.numeric_specs {
		sub := select_numeric_columns(table.numeric, spec.columns)
		out := spec.transformer.transform(sub) or {
			return errors.error('column transformer spec `${spec.name}` transform failed: ${err.msg()}',
				.efailed)
		}
		width := validate_branch_output(out, n_rows, spec.name)!
		if width != ct.numeric_widths[i] {
			return errors.error('column transformer spec `${spec.name}` returned ${width} columns; expected ${ct.numeric_widths[i]}',
				.einval)
		}
		outputs << out
	}
	for i, spec in ct.categorical_specs {
		sub := select_string_columns(table.categorical, spec.columns)
		out := spec.transformer.transform(sub) or {
			return errors.error('column transformer spec `${spec.name}` transform failed: ${err.msg()}',
				.efailed)
		}
		width := validate_branch_output(out, n_rows, spec.name)!
		if width != ct.categorical_widths[i] {
			return errors.error('column transformer spec `${spec.name}` returned ${width} columns; expected ${ct.categorical_widths[i]}',
				.einval)
		}
		outputs << out
	}
	return concatenate_branch_outputs(outputs, n_rows)
}

// get_feature_names_out returns the concatenated names learned during fit.
pub fn (ct &ColumnTransformer) get_feature_names_out() ![]string {
	if !ct.fitted {
		return errors.error('ColumnTransformer must be fitted before requesting feature names',
			.efailed)
	}
	return ct.feature_names_out_.clone()
}

fn validate_table_parts(numeric [][]f64, categorical [][]string) ! {
	if numeric.len > 0 && categorical.len > 0 && numeric.len != categorical.len {
		return errors.error('numeric and categorical parts must have the same number of rows',
			.einval)
	}
	if numeric.len > 0 {
		n_columns := numeric[0].len
		for row_index, row in numeric {
			if row.len != n_columns {
				return errors.error('numeric row ${row_index} has ${row.len} columns; expected ${n_columns}',
					.einval)
			}
		}
	}
	if categorical.len > 0 {
		n_columns := categorical[0].len
		for row_index, row in categorical {
			if row.len != n_columns {
				return errors.error('categorical row ${row_index} has ${row.len} columns; expected ${n_columns}',
					.einval)
			}
		}
	}
}

fn table_row_count(table FeatureTable) int {
	if table.numeric.len > 0 {
		return table.numeric.len
	}
	return table.categorical.len
}

fn table_numeric_columns(table FeatureTable) int {
	if table.numeric.len == 0 {
		return 0
	}
	return table.numeric[0].len
}

fn table_categorical_columns(table FeatureTable) int {
	if table.categorical.len == 0 {
		return 0
	}
	return table.categorical[0].len
}

fn resolve_column_names(names []string, n_columns int, prefix string) ![]string {
	if names.len == 0 {
		mut generated := []string{cap: n_columns}
		for column in 0 .. n_columns {
			generated << '${prefix}${column}'
		}
		return generated
	}
	if names.len != n_columns {
		return errors.error('expected ${n_columns} column names, got ${names.len}', .einval)
	}
	return names.clone()
}

fn validate_column_selection(spec_names []string, columns [][]int, n_columns int, kind string) ! {
	mut used := map[int]bool{}
	for i, selected in columns {
		for column in selected {
			if column < 0 || column >= n_columns {
				return errors.error('${kind} column ${column} of spec `${spec_names[i]}` is out of range for ${n_columns} columns',
					.einval)
			}
			if column in used {
				return errors.error('${kind} column ${column} is selected by more than one spec',
					.einval)
			}
			used[column] = true
		}
	}
}

fn validate_branch_output(data [][]f64, expected_rows int, spec_name string) !int {
	if data.len != expected_rows {
		return errors.error('column transformer spec `${spec_name}` returned ${data.len} rows; expected ${expected_rows}',
			.einval)
	}
	if data.len == 0 {
		return 0
	}
	n_columns := data[0].len
	for row_index, row in data {
		if row.len != n_columns {
			return errors.error('column transformer spec `${spec_name}` row ${row_index} has ${row.len} columns; expected ${n_columns}',
				.einval)
		}
	}
	return n_columns
}

fn select_numeric_columns(data [][]f64, columns []int) [][]f64 {
	mut result := [][]f64{cap: data.len}
	for row in data {
		mut selected := []f64{cap: columns.len}
		for column in columns {
			selected << row[column]
		}
		result << selected
	}
	return result
}

fn select_string_columns(data [][]string, columns []int) [][]string {
	mut result := [][]string{cap: data.len}
	for row in data {
		mut selected := []string{cap: columns.len}
		for column in columns {
			selected << row[column]
		}
		result << selected
	}
	return result
}

fn select_names(names []string, columns []int) []string {
	mut selected := []string{cap: columns.len}
	for column in columns {
		selected << names[column]
	}
	return selected
}

fn concatenate_branch_outputs(outputs [][][]f64, n_rows int) [][]f64 {
	mut result := [][]f64{cap: n_rows}
	for row_index in 0 .. n_rows {
		mut row := []f64{}
		for output in outputs {
			row << output[row_index]
		}
		result << row
	}
	return result
}
