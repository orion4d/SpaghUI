use std::slice;

/// Apply the lookup table to RGB channels while preserving the alpha channel.
/// The caller owns a writable RGBA buffer of length `len` and a 256-byte table.
#[no_mangle]
pub unsafe extern "C" fn apply_curve(pixels: *mut u8, len: usize, table: *const u8) {
    let pixels = slice::from_raw_parts_mut(pixels, len);
    let table = slice::from_raw_parts(table, 256);
    for pixel in pixels.chunks_exact_mut(4) {
        for channel in &mut pixel[..3] {
            *channel = table[*channel as usize];
        }
    }
}
