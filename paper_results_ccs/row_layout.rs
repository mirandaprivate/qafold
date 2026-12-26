
// The direct opening consumes a native row-major input. Use the same streaming
// SIMD encoder and leaf callback schedule as QAFold, including input release.
// Both copies form the two systematic/parity work buffers, inside Commit.
#[cfg(feature="parallel")]
pub fn encode_direct_input<C>(
    code: &ShortQaCode<F>, message: Vec<F>, cols: usize, on_rows: C,
) -> Result<Vec<F>, Error>
where C: Fn(usize, &[F]) -> Result<(), Error> + Sync,
{
    let kernel = RowKernel::best_available();
    let mut out: Vec<F> = message.par_iter().chain(message.par_iter()).copied().collect();
    validate_stream_shape(code, message.len(), cols, out.len(), kernel)?;
    let (_, encoded) = rayon::join(
        || drop(message),
        || encode_initialized_rows_with(code, cols, &mut out, kernel, &on_rows),
    );
    encoded?;
    Ok(out)
}
