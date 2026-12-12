// Copyright (C) 2016-2026 Chris Liebert

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    #[test]
    fn c_example_and_test_binaries_built() {
        let example_bin = Path::new(env!("QUICK3D_C_EXAMPLE_BIN"));
        let test_bin = Path::new(env!("QUICK3D_C_TEST_BIN"));

        assert!(
            example_bin.is_file(),
            "Expected compiled C example binary at {}",
            example_bin.display()
        );
        assert!(
            test_bin.is_file(),
            "Expected compiled C test binary at {}",
            test_bin.display()
        );
        assert!(fs::metadata(example_bin).unwrap().len() > 0);
        assert!(fs::metadata(test_bin).unwrap().len() > 0);
    }
}
