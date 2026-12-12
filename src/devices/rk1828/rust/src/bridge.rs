use std::ffi::{c_char, c_int, CStr};

const ERROR_CAPACITY: usize = 512;

// The native bridge writes a NUL-terminated diagnostic in the supplied buffer.
pub(crate) fn call(operation: impl FnOnce(*mut c_char) -> c_int) -> Result<(), String> {
    let mut error = [0; ERROR_CAPACITY];
    match operation(error.as_mut_ptr()) {
        0 => Ok(()),
        _ => Err(unsafe { CStr::from_ptr(error.as_ptr()) }
            .to_string_lossy()
            .into_owned()),
    }
}
