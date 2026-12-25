//! Optional live wasm32 browser smoke harness for the `wasm_triangle` example.
//!
//! Ignored by default because it needs the `wasm32-unknown-unknown` target, the
//! `wasm-bindgen` CLI matching Cargo.lock (0.2.x), and a Chromium browser.
//!
//! Run it explicitly:
//!
//! ```powershell
//! cargo test --test wasm_browser_smoke -- --ignored --nocapture
//! ```
//!
//! Set `QUICK3D_REQUIRE_WASM_BROWSER=1` to turn missing tooling into a failure
//! instead of a SKIP message.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn require_tooling() -> bool {
    let required = std::env::var("QUICK3D_REQUIRE_WASM_BROWSER")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let has_wasm_target = Command::new("rustup")
        .args(["target", "list", "--installed"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains("wasm32-unknown-unknown"))
        .unwrap_or(false);
    let has_wasm_bindgen = Command::new("wasm-bindgen")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !has_wasm_target || !has_wasm_bindgen {
        let msg = format!(
            "SKIP: missing wasm tooling (target={has_wasm_target}, wasm-bindgen={has_wasm_bindgen})"
        );
        if required {
            panic!("{msg}");
        }
        eprintln!("{msg}");
        return false;
    }
    true
}

fn find_chromium() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("QUICK3D_WASM_BROWSER") {
        let path = PathBuf::from(&explicit);
        if path.is_file() {
            return Some(path);
        }
    }
    let candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ];
    candidates
        .iter()
        .map(PathBuf::from)
        .find(|path| path.is_file())
}

fn run_checked(command: &mut Command, label: &str) -> String {
    let output = command
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn {label}: {e}"));
    if !output.status.success() {
        panic!(
            "{label} failed with status {:?}\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn content_type(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "application/javascript; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("ts") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn serve_dir(directory: PathBuf, stop: Arc<AtomicBool>) -> (std::net::SocketAddr, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind local HTTP server");
    let addr = listener.local_addr().expect("local addr");
    listener
        .set_nonblocking(true)
        .expect("nonblocking listener");
    let handle = thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let mut request = [0u8; 2048];
                    let n = stream.read(&mut request).unwrap_or(0);
                    let request_text = String::from_utf8_lossy(&request[..n]);
                    let target = request_text
                        .lines()
                        .next()
                        .and_then(|line| line.split_whitespace().nth(1))
                        .unwrap_or("/");
                    let relative = target.split('?').next().unwrap_or("/").trim_start_matches('/');
                    let relative = if relative.is_empty() { "index.html" } else { relative };
                    let file_path = directory.join(relative);
                    let (status, body) = if file_path.is_file() {
                        (
                            "200 OK",
                            fs::read(&file_path).unwrap_or_default(),
                        )
                    } else {
                        ("404 Not Found", b"not found".to_vec())
                    };
                    let header = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
                        content_type(&file_path),
                        body.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(&body);
                    let _ = stream.flush();
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });
    (addr, handle)
}

const DRIVER_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>quick-3d wasm smoke</title></head>
<body>
<canvas id="scene" width="640" height="480"></canvas>
<pre id="result">PENDING</pre>
<script type="module">
const result = document.getElementById("result");
const checks = [];
const check = (name, ok, detail = "") => { checks.push({ name, ok: !!ok, detail: String(detail) }); };
const record = (status) => {
  for (const c of checks) {
    const line = document.createElement("div");
    line.textContent = `${status} ${c.name} ${c.ok} ${c.detail}`;
    result.appendChild(line);
  }
};
try {
  const module = await import("./pkg/quick3d_wasm_example.js");
  const init = module.default;
  await init();
  const { describeScene, start } = module;
  check("exports_present", typeof describeScene === "function" && typeof start === "function");
  const desc = describeScene();
  check("describe_scene", desc.includes("3.742"), desc);
  const canvas = document.getElementById("scene");
  canvas.width = 640; canvas.height = 480;
  start("scene");
  const gl = canvas.getContext("webgl2");
  check("webgl2_context", gl !== null);
  check("drawing_buffer_640", gl.drawingBufferWidth === 640 && gl.drawingBufferHeight === 480, `${gl.drawingBufferWidth}x${gl.drawingBufferHeight}`);
  check("current_program", gl.getParameter(gl.CURRENT_PROGRAM) !== null);
  check("no_gl_error", gl.getError() === 0);
  const center = new Uint8Array(4);
  gl.readPixels(320, 240, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, center);
  check("center_filled", center[2] > 200 && center[0] < 120, Array.from(center).join(","));
  canvas.width = 320; canvas.height = 240;
  start("scene");
  check("resize_buffer_320", gl.drawingBufferWidth === 320 && gl.drawingBufferHeight === 240, `${gl.drawingBufferWidth}x${gl.drawingBufferHeight}`);
  let badCanvasRejected = false;
  try { start("missing-canvas"); } catch (e) { badCanvasRejected = String(e).includes("canvas element not found"); }
  check("missing_canvas_errors", badCanvasRejected);
  const pass = checks.every((c) => c.ok);
  record(pass ? "PASS" : "FAIL");
  result.setAttribute("data-status", pass ? "PASS" : "FAIL");
  result.textContent = (pass ? "PASS" : "FAIL") + "\n" + checks.map((c) => `${c.name}=${c.ok}${c.detail ? " " + c.detail : ""}`).join("\n");
} catch (e) {
  check("exception", false, e && e.stack ? e.stack : String(e));
  record("FAIL");
  result.textContent = "FAIL\n" + checks.map((c) => `${c.name}=${c.ok}${c.detail ? " " + c.detail : ""}`).join("\n");
}
</script>
</body>
</html>
"#;

#[test]
#[ignore = "requires wasm32-unknown-unknown target, wasm-bindgen CLI, and a Chromium browser"]
fn wasm_triangle_runs_in_headless_chromium() {
    if !require_tooling() {
        return;
    }
    let browser = match find_chromium() {
        Some(path) => path,
        None => {
            let required = std::env::var("QUICK3D_REQUIRE_WASM_BROWSER")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if required {
                panic!("no Chromium browser found; set QUICK3D_WASM_BROWSER");
            }
            eprintln!("SKIP: no Chromium browser found");
            return;
        }
    };

    let root = repo_root();
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    run_checked(
        Command::new(&cargo)
            .current_dir(&root)
            .args([
                "build",
                "--example",
                "wasm_triangle",
                "--release",
                "--target",
                "wasm32-unknown-unknown",
                "--no-default-features",
                "--features",
                "wasm-export",
            ]),
        "cargo build wasm_triangle",
    );

    let out_dir = root.join("target").join("wasm-smoke");
    let pkg_dir = out_dir.join("pkg");
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&pkg_dir).expect("create wasm-smoke dir");
    let wasm = root
        .join("target")
        .join("wasm32-unknown-unknown")
        .join("release")
        .join("examples")
        .join("wasm_triangle.wasm");
    run_checked(
        Command::new("wasm-bindgen")
            .args([
                wasm.to_str().expect("utf-8 wasm path"),
                "--target",
                "web",
                "--out-dir",
                pkg_dir.to_str().expect("utf-8 pkg path"),
                "--out-name",
                "quick3d_wasm_example",
            ]),
        "wasm-bindgen",
    );
    fs::write(out_dir.join("index.html"), DRIVER_HTML).expect("write driver html");

    let stop = Arc::new(AtomicBool::new(false));
    let (addr, server) = serve_dir(out_dir.clone(), Arc::clone(&stop));
    let profile = root.join("target").join("wasm-smoke-chrome-profile").to_string_lossy().into_owned();
    let url = format!("http://{addr}/index.html");
    let output = Command::new(&browser)
        .args([
            "--headless=new",
            "--disable-gpu-sandbox",
            "--enable-unsafe-swiftshader",
            "--use-angle=swiftshader",
            "--no-first-run",
            "--no-default-browser-check",
            &format!("--user-data-dir={profile}"),
            "--virtual-time-budget=20000",
            "--dump-dom",
            &url,
        ])
        .output()
        .expect("launch headless chromium");
    stop.store(true, Ordering::Relaxed);
    let _ = server.join();
    let dom = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let _ = fs::remove_dir_all(&out_dir);
    let _ = fs::remove_dir_all(&profile);
    assert!(
        dom.contains("PASS"),
        "browser smoke did not report PASS\n--- DOM ---\n{dom}\n--- stderr ---\n{stderr}"
    );
    assert!(
        !dom.contains("FAIL\n"),
        "browser smoke reported FAIL\n--- DOM ---\n{dom}"
    );
}
