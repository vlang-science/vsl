module lapack64

#flag @VMODROOT/dsteqr_avx2.c

fn C.vsl_lapack_dsteqr_rot_rows(n int, mm int, lo int, forward int, work &f64, mut zt &f64)
