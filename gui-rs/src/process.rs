//! Windows-safe environment resolution, command builders, child process management,
//! and the lock chime.

use crate::catalog::{HubModel, ModelBackend};
use crate::config::{accelerator_by_key, HuntSettings, ModelPreset};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
pub const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

const VENV_ENV_KEYS: &[&str] = &[
    "VIRTUAL_ENV",
    "PYTHONHOME",
    "PYTHONPATH",
    "__PYVENV_LAUNCHER__",
    "CONDA_PREFIX",
];

fn is_venv_dir(dir: &Path) -> bool {
    dir.parent()
        .map(|p| p.join("pyvenv.cfg").is_file())
        .unwrap_or(false)
}

pub fn scrubbed_path(path_value: &str) -> String {
    let sep = if cfg!(windows) { ';' } else { ':' };
    std::env::split_paths(path_value)
        .filter(|p| !p.as_os_str().is_empty() && !is_venv_dir(p))
        .map(|p| p.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(&sep.to_string())
}

pub fn apply_child_env(cmd: &mut Command) {
    for key in VENV_ENV_KEYS {
        cmd.env_remove(key);
    }
    if let Ok(path) = std::env::var("PATH") {
        cmd.env("PATH", scrubbed_path(&path));
    }
    cmd.env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("NO_COLOR", "1");
}

pub fn apply_window_flags(cmd: &mut Command, new_group: bool) {
    #[cfg(windows)]
    {
        let mut flags = CREATE_NO_WINDOW;
        if new_group {
            flags |= CREATE_NEW_PROCESS_GROUP;
        }
        cmd.creation_flags(flags);
    }
    #[cfg(not(windows))]
    {
        let _ = (cmd, new_group);
    }
}

/// First non-venv, non-WindowsApps `python.exe` on PATH (prevents 3.12/3.14 SRE mismatch).
pub fn resolve_system_python_from_path(path_value: &str) -> Option<PathBuf> {
    let names: &[&str] = if cfg!(windows) {
        &["python.exe"]
    } else {
        &["python3", "python"]
    };
    for dir in std::env::split_paths(path_value) {
        if dir.as_os_str().is_empty() || is_venv_dir(&dir) {
            continue;
        }
        let s = dir.to_string_lossy();
        if s.to_ascii_lowercase().contains("windowsapps") {
            continue;
        }
        for name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub fn resolve_system_python() -> String {
    if let Ok(path) = std::env::var("PATH") {
        if let Some(found) = resolve_system_python_from_path(&path) {
            return found.to_string_lossy().into_owned();
        }
    }
    // Check common Windows Python install locations as fallback.
    if cfg!(windows) {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let programs = Path::new(&local).join("Programs").join("Python");
            if let Ok(entries) = std::fs::read_dir(programs) {
                let mut dirs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                dirs.sort();
                dirs.reverse();
                for d in dirs {
                    let cand = d.join("python.exe");
                    if cand.is_file() {
                        return cand.to_string_lossy().into_owned();
                    }
                }
            }
        }
    }
    "python".to_string()
}

pub fn find_in_scrubbed_path(exe_names: &[&str]) -> Option<PathBuf> {
    let raw = std::env::var("PATH").unwrap_or_default();
    let scrubbed = scrubbed_path(&raw);
    for dir in std::env::split_paths(&scrubbed) {
        for name in exe_names {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub fn resolve_colab() -> String {
    let names: &[&str] = if cfg!(windows) {
        &["colab.exe", "colab.cmd", "colab.bat", "colab"]
    } else {
        &["colab"]
    };
    if let Some(found) = find_in_scrubbed_path(names) {
        return found.to_string_lossy().into_owned();
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        for name in ["colab.exe", "colab"] {
            let cand = Path::new(&home).join(".local").join("bin").join(name);
            if cand.is_file() {
                return cand.to_string_lossy().into_owned();
            }
        }
    }
    "colab".to_string()
}

pub fn resolve_ssh() -> String {
    if cfg!(windows) {
        let root = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".to_string());
        let win_ssh = Path::new(&root)
            .join("System32")
            .join("OpenSSH")
            .join("ssh.exe");
        if win_ssh.is_file() {
            return win_ssh.to_string_lossy().into_owned();
        }
    }
    find_in_scrubbed_path(&["ssh.exe", "ssh"])
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ssh".to_string())
}

// --------------------------------------------------------------------------------------
// Command builders
// --------------------------------------------------------------------------------------

pub fn order_targets(targets: &[String]) -> Result<Vec<String>, String> {
    let mut seen: Vec<String> = Vec::new();
    for raw in targets {
        let norm: String = raw
            .chars()
            .filter(|c| *c != '-')
            .collect::<String>()
            .to_ascii_lowercase();
        if accelerator_by_key(&norm).is_none() {
            return Err(format!("Unknown accelerator target: {raw}"));
        }
        if !seen.contains(&norm) {
            seen.push(norm);
        }
    }
    seen.sort_by_key(|k| accelerator_by_key(k).map(|a| a.rank).unwrap_or(99));
    Ok(seen)
}

pub fn build_hunt_command(
    python: &str,
    scripts_dir: &Path,
    targets: &[String],
    parallel: bool,
    settings: HuntSettings,
) -> Result<(Vec<String>, String, Vec<String>), String> {
    let mut ordered = order_targets(targets)?;
    if ordered.is_empty() {
        return Err("Select at least one accelerator".to_string());
    }
    if !parallel {
        if targets.len() == 1 {
            ordered.truncate(1);
        } else {
            let first = order_targets(&[targets[0].clone()])?;
            ordered = first;
        }
    }
    let s = settings.normalize();
    let mut common = vec![
        "--max-cycles".to_string(),
        s.max_cycles.to_string(),
        "--wait".to_string(),
        s.wait.to_string(),
        "--max-wait".to_string(),
        s.max_wait.to_string(),
        "--request-timeout".to_string(),
        s.request_timeout.to_string(),
        "--strategy".to_string(),
        s.strategy.as_str().to_string(),
        "--events".to_string(),
        "--no-ledger".to_string(),
    ];
    if s.max_units > 0 {
        common.push("--max-units".to_string());
        common.push(s.max_units.to_string());
    }
    if s.min_reserve_units > 0 {
        common.push("--min-reserve-units".to_string());
        common.push(s.min_reserve_units.to_string());
    }
    if !s.verify_hw {
        common.push("--no-verify".to_string());
    }

    if ordered.len() == 1 && ordered[0] == "v6e1" {
        let mut cmd = vec![
            python.to_string(),
            "-u".to_string(),
            scripts_dir
                .join("hunt_tpu_v6e1.py")
                .to_string_lossy()
                .into_owned(),
            "--session".to_string(),
            "tpu-v6e1".to_string(),
            "--tpu".to_string(),
            "v6e1".to_string(),
        ];
        cmd.extend(common);
        Ok((cmd, "v6e1".to_string(), ordered))
    } else {
        let mut cmd = vec![
            python.to_string(),
            "-u".to_string(),
            scripts_dir
                .join("hunt_apex.py")
                .to_string_lossy()
                .into_owned(),
            "--targets".to_string(),
            ordered.join(","),
        ];
        cmd.extend(common);
        cmd.push("--grace-seconds".to_string());
        cmd.push(s.grace_seconds.to_string());
        Ok((cmd, "apex".to_string(), ordered))
    }
}

/// Attach a session that was started elsewhere (shown as `[?]`) under a local name.
/// `--adopt-only` never allocates, so this cannot start new billing.
pub fn build_adopt_command(
    python: &str,
    scripts_dir: &Path,
    accelerator: &str,
    session: &str,
) -> Vec<String> {
    vec![
        python.to_string(),
        "-u".to_string(),
        scripts_dir
            .join("hunt_tpu_v6e1.py")
            .to_string_lossy()
            .into_owned(),
        "--adopt-only".to_string(),
        "--no-verify".to_string(),
        "--session".to_string(),
        session.to_string(),
        "--tpu".to_string(),
        accelerator.to_string(),
    ]
}

pub fn build_deploy_command(python: &str, scripts_dir: &Path, session: &str) -> Vec<String> {
    vec![
        python.to_string(),
        "-u".to_string(),
        scripts_dir
            .join("colab_deploy.py")
            .to_string_lossy()
            .into_owned(),
        "-s".to_string(),
        session.to_string(),
        "--skip-tests".to_string(),
        "--skip-bench".to_string(),
    ]
}

#[allow(dead_code)]
pub fn build_serve_command(
    python: &str,
    scripts_dir: &Path,
    session: &str,
    preset: &ModelPreset,
    port: u16,
) -> Vec<String> {
    vec![
        python.to_string(),
        "-u".to_string(),
        scripts_dir
            .join("colab_serve.py")
            .to_string_lossy()
            .into_owned(),
        "-s".to_string(),
        session.to_string(),
        "--model".to_string(),
        preset.model.to_string(),
        "--drafter-dir".to_string(),
        preset.drafter.to_string(),
        "--max-model-len".to_string(),
        preset.max_model_len.to_string(),
        "--port".to_string(),
        port.to_string(),
    ]
}

pub fn build_hub_serve_command(
    python: &str,
    scripts_dir: &Path,
    session: &str,
    hw_key: &str,
    model: &HubModel,
    backend: ModelBackend,
    max_model_len: u32,
    port: u16,
) -> Vec<String> {
    let mut cmd = vec![
        python.to_string(),
        "-u".to_string(),
        scripts_dir
            .join("colab_serve.py")
            .to_string_lossy()
            .into_owned(),
        "-s".to_string(),
        session.to_string(),
        "--backend".to_string(),
        backend.as_str().to_string(),
        "--model".to_string(),
        model.model.clone(),
        "--max-model-len".to_string(),
        max_model_len.to_string(),
        "--port".to_string(),
        port.to_string(),
    ];
    match backend {
        ModelBackend::Trill => {
            cmd.push("--drafter-dir".to_string());
            cmd.push(model.drafter.clone());
        }
        ModelBackend::Vllm => {
            if let Some(hw) = crate::catalog::hardware_profile(hw_key) {
                // T4 (SM75) lacks BF16 Tensor Cores -> force FP16.
                if !hw.supports_bf16 && !model.vllm_args.iter().any(|a| a == "--dtype") {
                    cmd.extend(["--vllm-arg".into(), "--dtype".into(), "--vllm-arg".into(), "half".into()]);
                }
                // L4/H100/G4 (SM89/90/120) have native FP8 KV cache for double context capacity.
                if hw.supports_fp8 && !model.vllm_args.iter().any(|a| a == "--kv-cache-dtype") {
                    cmd.extend(["--vllm-arg".into(), "--kv-cache-dtype".into(), "--vllm-arg".into(), "fp8".into()]);
                }
            }
            for arg in &model.vllm_args {
                cmd.push("--vllm-arg".to_string());
                cmd.push(arg.clone());
            }
        }
        ModelBackend::LlamaCpp => {
            let auto_moe = crate::catalog::hardware_profile(hw_key)
                .and_then(|hw| crate::catalog::auto_cpu_moe_layers(model, hw));
            let mut i = 0;
            let mut has_load_mode = false;
            while i < model.vllm_args.len() {
                let arg = &model.vllm_args[i];
                if arg == "--n-cpu-moe" {
                    if let Some(layers) = auto_moe {
                        if layers > 0 {
                            cmd.extend([
                                "--vllm-arg".into(),
                                "--n-cpu-moe".into(),
                                "--vllm-arg".into(),
                                layers.to_string(),
                            ]);
                        }
                        // layers == 0 -> strip `--n-cpu-moe` so H100/G4 run 100% GPU-resident!
                    } else if let Some(val) = model.vllm_args.get(i + 1) {
                        cmd.extend([
                            "--vllm-arg".into(),
                            "--n-cpu-moe".into(),
                            "--vllm-arg".into(),
                            val.clone(),
                        ]);
                    }
                    i += 2;
                    continue;
                }
                if arg == "--load-mode" {
                    has_load_mode = true;
                }
                cmd.push("--vllm-arg".to_string());
                cmd.push(arg.clone());
                i += 1;
            }
            if matches!(auto_moe, Some(n) if n > 0) && !has_load_mode {
                cmd.extend([
                    "--vllm-arg".into(),
                    "--load-mode".into(),
                    "--vllm-arg".into(),
                    "none".into(),
                ]);
            }
        }
    }
    cmd
}

pub fn build_hf_search_command(
    python: &str,
    scripts_dir: &Path,
    query: &str,
    mode: &str,
    sort: &str,
    limit: usize,
) -> Vec<String> {
    vec![
        python.to_string(),
        "-u".to_string(),
        scripts_dir
            .join("hf_search.py")
            .to_string_lossy()
            .into_owned(),
        "--query".to_string(),
        query.to_string(),
        "--mode".to_string(),
        mode.to_string(),
        "--sort".to_string(),
        sort.to_string(),
        "--limit".to_string(),
        limit.to_string(),
    ]
}

pub fn build_hf_inspect_command(
    python: &str,
    scripts_dir: &Path,
    repo_id: &str,
) -> Vec<String> {
    vec![
        python.to_string(),
        "-u".to_string(),
        scripts_dir
            .join("hf_inspect.py")
            .to_string_lossy()
            .into_owned(),
        repo_id.to_string(),
    ]
}

pub fn build_tunnel_command(
    ssh: &str,
    colab: &str,
    session: &str,
    port: u16,
    colab_on_path: bool,
    key_path: Option<&Path>,
) -> Vec<String> {
    let mut colab_cmd = if colab_on_path {
        "colab".to_string()
    } else {
        colab.replace('\\', "/")
    };
    if colab_cmd.contains(' ') {
        colab_cmd = format!("\"{colab_cmd}\"");
    }
    let known_hosts = if cfg!(windows) { "NUL" } else { "/dev/null" };
    let mut cmd = vec![
        ssh.to_string(),
        "-o".to_string(),
        format!("ProxyCommand={colab_cmd} ssh --proxy-mode -s {session}"),
        "-o".to_string(),
        "StrictHostKeyChecking=no".to_string(),
        "-o".to_string(),
        format!("UserKnownHostsFile={known_hosts}"),
        "-o".to_string(),
        "ServerAliveInterval=30".to_string(),
        "-o".to_string(),
        "ExitOnForwardFailure=yes".to_string(),
    ];
    if let Some(k) = key_path {
        if k.is_file() {
            cmd.push("-i".to_string());
            cmd.push(k.to_string_lossy().into_owned());
        }
    }
    cmd.push("-N".to_string());
    cmd.push("-L".to_string());
    cmd.push(format!("{port}:127.0.0.1:{port}"));
    cmd.push(format!("root@{session}"));
    cmd
}

pub fn default_ssh_key() -> Option<PathBuf> {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .ok()?;
    let p = Path::new(&home).join(".ssh").join("id_ed25519");
    p.is_file().then_some(p)
}

// --------------------------------------------------------------------------------------
// Process execution & safe tree kill
// --------------------------------------------------------------------------------------

fn command_from(argv: &[String]) -> std::io::Result<Command> {
    let (prog, args) = argv
        .split_first()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "empty command"))?;
    let mut cmd = Command::new(prog);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    apply_child_env(&mut cmd);
    Ok(cmd)
}

/// Spawn a long-running child that dies with this app, even if the app crashes.
pub fn spawn_managed(argv: &[String], cwd: &Path) -> std::io::Result<Child> {
    let mut cmd = command_from(argv)?;
    cmd.current_dir(cwd);
    apply_window_flags(&mut cmd, true);
    let child = cmd.spawn()?;
    tie_to_app_lifetime(&child);
    Ok(child)
}

/// Put the child in a job object whose processes Windows ends when our last handle closes.
#[cfg(windows)]
fn tie_to_app_lifetime(child: &Child) {
    use std::os::windows::io::AsRawHandle;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    static JOB: OnceLock<usize> = OnceLock::new();
    // SAFETY: plain Win32 calls with a zeroed, correctly sized limit struct. The job handle is
    // deliberately never closed: Windows closes it on exit, which is what ends the children.
    unsafe {
        let job = *JOB.get_or_init(|| {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if !job.is_null() {
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    (&raw const info).cast(),
                    std::mem::size_of_val(&info) as u32,
                );
            }
            job as usize
        });
        if job != 0 {
            AssignProcessToJobObject(job as _, child.as_raw_handle() as _);
        }
    }
}

#[cfg(not(windows))]
fn tie_to_app_lifetime(_child: &Child) {}

#[derive(Debug, Clone)]
pub struct Captured {
    pub success: bool,
    /// stdout followed by stderr.
    pub text: String,
}

/// Run a short command to completion, or end its process tree after `timeout`.
pub fn run_capture(argv: &[String], timeout: Duration) -> std::io::Result<Captured> {
    let mut cmd = command_from(argv)?;
    apply_window_flags(&mut cmd, false);
    let mut child = cmd.spawn()?;
    tie_to_app_lifetime(&child);

    fn drain<R: Read + Send + 'static>(pipe: Option<R>) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut p) = pipe {
                let _ = p.read_to_end(&mut buf);
            }
            buf
        })
    }
    let out = drain(child.stdout.take());
    let err = drain(child.stderr.take());

    let started = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if started.elapsed() >= timeout {
            kill_process_tree(child.id());
            let _ = child.kill();
            let _ = child.wait();
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("no answer after {}s", timeout.as_secs()),
            ));
        }
        std::thread::sleep(Duration::from_millis(40));
    };
    let mut text = String::from_utf8_lossy(&out.join().unwrap_or_default()).into_owned();
    text.push('\n');
    text.push_str(&String::from_utf8_lossy(&err.join().unwrap_or_default()));
    Ok(Captured {
        success: status.success(),
        text,
    })
}

/// Kill ONLY a process tree spawned by this GUI.
pub fn kill_process_tree(pid: u32) {
    if pid == 0 {
        return;
    }
    #[cfg(windows)]
    {
        let mut cmd = Command::new("taskkill");
        cmd.args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        apply_window_flags(&mut cmd, false);
        let _ = cmd.status();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("kill")
            .args(["-TERM", &format!("-{pid}")])
            .status();
    }
}

/// Read-only detection of external hunter processes (never touched or killed).
#[derive(Debug, Clone)]
pub struct ExternalHunter {
    pub pid: u32,
    pub script: String,
}

pub fn find_external_hunters(own_pids: &[u32]) -> Vec<ExternalHunter> {
    #[cfg(windows)]
    {
        let ps = "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | \
                  Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress";
        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", ps])
            .stdin(Stdio::null());
        apply_window_flags(&mut cmd, false);
        let Ok(out) = cmd.output() else {
            return Vec::new();
        };
        let text = String::from_utf8_lossy(&out.stdout);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            return Vec::new();
        };
        let items: Vec<&serde_json::Value> = match val.as_array() {
            Some(arr) => arr.iter().collect(),
            None => vec![&val],
        };
        let mut found = Vec::new();
        for item in items {
            let pid = item
                .get("ProcessId")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            if pid == 0 || own_pids.contains(&pid) {
                continue;
            }
            let cmdline = item
                .get("CommandLine")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            for script in ["hunt_tpu_v6e1.py", "hunt_apex.py"] {
                if cmdline.contains(script) {
                    found.push(ExternalHunter {
                        pid,
                        script: script.to_string(),
                    });
                    break;
                }
            }
        }
        found
    }
    #[cfg(not(windows))]
    {
        let _ = own_pids;
        Vec::new()
    }
}

pub fn open_browser(url: &str) {
    if !(url.starts_with("http://127.0.0.1") || url.starts_with("http://localhost")) {
        return;
    }
    #[cfg(windows)]
    {
        let mut cmd = Command::new("rundll32");
        cmd.args(["url.dll,FileProtocolHandler", url])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        apply_window_flags(&mut cmd, false);
        let _ = cmd.spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("xdg-open").arg(url).spawn();
    }
}

pub fn open_folder(dir: &Path) {
    let program = if cfg!(windows) { "explorer" } else { "xdg-open" };
    let _ = Command::new(program).arg(dir).spawn();
}

/// Whether a resolved tool path points at a real file (a bare name means it was not found).
pub fn tool_found(path: &str) -> bool {
    Path::new(path).is_file()
}

/// Subtle crystalline two-tone chime on accelerator lock (runs off the UI thread).
pub fn play_lock_chime() {
    #[cfg(windows)]
    {
        extern "system" {
            fn Beep(freq: u32, duration_ms: u32) -> i32;
        }
        std::thread::spawn(|| unsafe {
            let _ = Beep(587, 110); // D5
            let _ = Beep(880, 170); // A5
        });
    }
}
