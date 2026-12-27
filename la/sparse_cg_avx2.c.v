module la

#flag @VMODROOT/sparse_cg_avx2.c

fn C.vsl_la_cg_update_xr_norm2_avx2(n i32, alpha f64, p &f64, ap &f64, x &f64, r &f64, out_norm2 &f64) i32

fn C.vsl_la_cg_update_direction_avx2(n i32, beta f64, z &f64, p &f64) i32

fn C.vsl_la_cg_apply_precond_dot_avx2(n i32, r &f64, inv_diag &f64, z &f64, out_dot &f64) i32

fn C.vsl_la_cg_dot_avx2(n i32, u &f64, v &f64, out_dot &f64) i32

fn C.vsl_la_cg_csr_matvec_dot_avx2(m i32, row_ptrs voidptr, col_idx voidptr, vals &f64, p &f64, ap &f64, out_curv &f64) i32
