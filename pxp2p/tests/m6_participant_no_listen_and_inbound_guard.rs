//! M6: legacy sidecar entry point must not listen by default, and a Parallax
//! participant process must hold no P2P listening socket.

use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }
    fn id(&self) -> u32 {
        self.0.as_ref().unwrap().id()
    }
    fn kill_and_output(mut self) -> Option<std::process::Output> {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            c.wait_with_output().ok()
        } else {
            None
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

fn wait_tcp_open(port: u16, deadline: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

fn listening_tcp_endpoints(pid: u32) -> Vec<String> {
    let out = Command::new("lsof")
        .args(["-nP", "-a", "-p", &pid.to_string(), "-iTCP", "-sTCP:LISTEN", "-Fn"])
        .output()
        .expect("run lsof");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| line.strip_prefix('n').map(|s| s.to_string()))
        .collect()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "pxp2p_m6_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn legacy_entry_point_without_role_holds_no_p2p_listening_socket() {
    let root = temp_dir("legacy_default");
    let ctl_port = free_port();
    let p2p_port = free_port();
    let bin = env!("CARGO_BIN_EXE_pxp2p");

    let mut cmd = Command::new(bin);
    cmd.arg("--root")
        .arg(&root)
        .arg("--ctl-port")
        .arg(ctl_port.to_string())
        .arg("--p2p-port")
        .arg(p2p_port.to_string())
        .env_remove("MESH_NODE_ROLE")
        .env_remove("MESH_PX_LISTEN")
        .env_remove("MESH_PX_ENABLE_QUIC")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let child = ChildGuard::new(cmd.spawn().expect("spawn legacy pxp2p"));
    let pid = child.id();

    assert!(
        wait_tcp_open(ctl_port, Duration::from_secs(5)),
        "legacy pxp2p control port {ctl_port} did not open"
    );
    // Give the swarm a brief moment to bind if it erroneously listens.
    std::thread::sleep(Duration::from_millis(200));

    let p2p_open = TcpStream::connect(("127.0.0.1", p2p_port)).is_ok();
    let listeners = listening_tcp_endpoints(pid);
    drop(child);
    let _ = std::fs::remove_dir_all(&root);

    assert!(
        !p2p_open,
        "legacy pxp2p without MESH_NODE_ROLE=syncer opened a P2P listening socket on port {p2p_port}; listeners={listeners:?}"
    );
    assert!(
        listeners.iter().all(|ep| ep == &format!("127.0.0.1:{ctl_port}")),
        "unexpected non-control listening sockets on legacy pxp2p default invocation: {listeners:?}"
    );
}

#[test]
fn parallax_participant_holds_no_p2p_listening_socket() {
    let vol = temp_dir("parallax_participant");
    std::fs::write(vol.join("capacity-class"), "spark-gb10-128\n").expect("write capacity-class");
    let api_port = free_port();
    let ready_file = vol.join("ready.json");
    let bin = env!("CARGO_BIN_EXE_pxp2p");
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("repo root")
        .to_path_buf();
    let venv_py = PathBuf::from("/opt/parallax/mesh/.venv/bin/python");
    let py = if venv_py.is_file() {
        venv_py.to_string_lossy().into_owned()
    } else {
        "python3".to_string()
    };

    // Valid 32-byte Ed25519 seed, root public key hex, and bootstrap peer id for startup.
    let seed_hex = "11".repeat(32);
    let root_pub_hex = "22".repeat(32);
    let bootstrap_peer = libp2p::identity::Keypair::generate_ed25519()
        .public()
        .to_peer_id();
    // Hold a live TCP socket on the bootstrap port so the participant stays alive while
    // negotiating outbound and we can inspect its listening sockets with lsof.
    let bootstrap_listener = TcpListener::bind("127.0.0.1:0").expect("bind dummy bootstrap");
    let bootstrap_port = bootstrap_listener.local_addr().unwrap().port();
    let bootstrap_ma = format!("/ip4/127.0.0.1/tcp/{bootstrap_port}/p2p/{bootstrap_peer}");

    // First verify --listen is refused for a participant.
    let refused = Command::new(bin)
        .args([
            "--parallax-role",
            "participant",
            "--volume",
            vol.to_str().unwrap(),
            "--api",
            &format!("127.0.0.1:{api_port}"),
            "--listen",
            "/ip4/127.0.0.1/tcp/0",
            "--bootstrap",
            &bootstrap_ma,
            "--seed-hex",
            &seed_hex,
            "--root-pub",
            &root_pub_hex,
        ])
        .env("PARALLAX_SCHEMA_PYTHON", &py)
        .env("PARALLAX_SCHEMA_PYTHONPATH", &repo_root)
        .output()
        .expect("spawn participant with --listen");
    assert!(
        !refused.status.success(),
        "participant must refuse --listen"
    );

    // Start a real participant without --listen; it must hold ONLY the loopback IPC API socket.
    let mut cmd = Command::new(bin);
    cmd.args([
        "--parallax-role",
        "participant",
        "--volume",
        vol.to_str().unwrap(),
        "--api",
        &format!("127.0.0.1:{api_port}"),
        "--bootstrap",
        &bootstrap_ma,
        "--bootstrap-deadline-ms",
        "10000",
        "--ready-file",
        ready_file.to_str().unwrap(),
        "--seed-hex",
        &seed_hex,
        "--root-pub",
        &root_pub_hex,
    ])
    .env("PARALLAX_SCHEMA_PYTHON", &py)
    .env("PARALLAX_SCHEMA_PYTHONPATH", &repo_root)
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    let child = ChildGuard::new(cmd.spawn().expect("spawn parallax participant"));
    let pid = child.id();

    let api_up = wait_tcp_open(api_port, Duration::from_secs(10));
    let listeners = if api_up {
        std::thread::sleep(Duration::from_millis(200));
        listening_tcp_endpoints(pid)
    } else {
        vec![]
    };
    let output = child.kill_and_output();
    let _ = std::fs::remove_dir_all(&vol);

    assert!(
        api_up,
        "participant loopback API did not start; stderr={}",
        output
            .as_ref()
            .map(|o| String::from_utf8_lossy(&o.stderr).into_owned())
            .unwrap_or_default()
    );
    assert!(
        listeners.iter().all(|ep| ep == &format!("127.0.0.1:{api_port}")),
        "participant opened unexpected listening socket(s): {listeners:?}"
    );
}
