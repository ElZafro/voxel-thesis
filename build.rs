use std::process::{Command, Stdio};

use color_eyre::{Result, eyre::eyre};

const SHADERS_SRC: &str = "src/shaders";
const SHADERS_OUT: &str = "target/shaders";

fn main() -> Result<()> {
    color_eyre::install()?;
    let shaders_out = std::path::Path::new(SHADERS_OUT);
    if !shaders_out.exists() {
        std::fs::create_dir_all(shaders_out).unwrap();
    }

    let children = std::fs::read_dir(SHADERS_SRC)
        .unwrap()
        .flatten()
        .filter_map(|x| {
            let filename = x.file_name().into_string().unwrap();
            if filename.ends_with(".spv") {
                None
            } else {
                println!("Compiling {filename}");
                Some(
                    Command::new("glslc")
                        .arg(x.path())
                        .args([
                            "-O",
                            "--target-env=vulkan1.3",
                            "-o",
                            &format!("{SHADERS_OUT}/{filename}.spv"),
                        ])
                        .stderr(Stdio::piped())
                        .spawn()
                        .unwrap(),
                )
            }
        })
        .collect::<Vec<_>>();

    for child in children {
        let output = child.wait_with_output()?;
        if !output.status.success() {
            return Err(eyre!("{}", String::from_utf8_lossy(&output.stderr))
                .wrap_err("failed to compile shaders!"));
        }
    }

    println!("cargo::rerun-if-changed={SHADERS_SRC}");
    Ok(())
}
