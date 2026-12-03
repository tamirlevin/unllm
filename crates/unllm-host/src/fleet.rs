use std::{
    env,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use futures_util::future::join_all;
use reqwest::{Client, Response, Url};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{io::AsyncWriteExt, process::Command, sync::Semaphore, time::timeout};

const HARDWARE: [&str; 3] = [
    "2019 Intel iMac / 32 GB / KVM",
    "2020 Intel iMac / 64 GB / HVF",
    "M1 Pro / 16 GB / Omarchy M",
];
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Clone)]
pub struct Fleet {
    pub client: Client,
    nodes: [Option<Node>; 3],
}

#[derive(Clone)]
pub enum Node {
    Http(Url),
    BareMetal(Arc<BareMetal>),
}

#[derive(Clone)]
pub struct Target {
    pub slot: char,
    pub node: Node,
    pub model: String,
}

impl Target {
    pub fn id(&self) -> String {
        format!("{}/{}", self.slot, self.model)
    }
}

pub struct BareMetal {
    script: PathBuf,
    model: PathBuf,
    ram: String,
    id: &'static str,
    permit: Semaphore,
}

#[derive(Deserialize)]
pub struct LocalTurn {
    pub reply: String,
    pub prefill_tok: u64,
    pub decode_tok: u64,
}

impl Fleet {
    pub fn new(repo: Option<PathBuf>) -> Result<Self> {
        let root = if let Some(repo) = repo {
            ensure!(
                is_repo(&repo),
                "--repo is not an unllm checkout: {}",
                repo.display()
            );
            Some(repo.canonicalize()?)
        } else {
            env::current_dir()?
                .ancestors()
                .find(|path| is_repo(path))
                .map(Path::to_path_buf)
        };
        let mut nodes = [None, None, None];
        for (slot, node) in ['A', 'B', 'C'].into_iter().zip(&mut nodes) {
            let key = format!("UNLLM_NODE_{slot}_URL");
            let value = env::var(&key).unwrap_or_default();
            if !value.trim().is_empty() {
                let url = Url::parse(value.trim()).with_context(|| format!("invalid {key}"))?;
                ensure!(
                    matches!(url.scheme(), "http" | "https")
                        && url.host().is_some()
                        && url.username().is_empty()
                        && url.password().is_none()
                        && url.path().trim_end_matches('/') == "/v1"
                        && url.query().is_none()
                        && url.fragment().is_none(),
                    "{key} must look like http(s)://host:port/v1"
                );
                *node = Some(Node::Http(url));
            }
        }
        if nodes[0].is_none() {
            nodes[0] = root
                .and_then(BareMetal::discover)
                .map(|local| Node::BareMetal(Arc::new(local)));
        }
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(3))
            .timeout(REQUEST_TIMEOUT)
            .build()?;
        Ok(Self { client, nodes })
    }

    async fn inventory(&self) -> Vec<(char, Result<Vec<String>>, Duration)> {
        join_all(
            ['A', 'B', 'C']
                .into_iter()
                .zip(&self.nodes)
                .map(|(slot, node)| async move {
                    let start = Instant::now();
                    let models = match node {
                        Some(node) => timeout(Duration::from_secs(4), node.models(&self.client))
                            .await
                            .context("model discovery timed out")
                            .and_then(|result| result),
                        None => Ok(Vec::new()),
                    };
                    (slot, models, start.elapsed())
                }),
        )
        .await
    }

    pub async fn print_health(&self) {
        println!("NODE  HARDWARE                         LATENCY     MODEL / STATUS");
        for ((slot, models, elapsed), (hardware, node)) in self
            .inventory()
            .await
            .into_iter()
            .zip(HARDWARE.into_iter().zip(&self.nodes))
        {
            let (latency, detail) = match models {
                Ok(_) if node.is_none() => ("—".into(), "unconfigured".into()),
                Ok(models) if matches!(node, Some(Node::BareMetal(_))) => (
                    "—".into(),
                    format!("{} (local artifacts present)", models.join(", ")),
                ),
                Ok(models) => (
                    format!("{:.1} ms", elapsed.as_secs_f64() * 1000.0),
                    models.join(", "),
                ),
                Err(error) => ("—".into(), format!("unreachable: {error}")),
            };
            println!("{slot:<5} {hardware:<32} {latency:<11} {detail}");
        }
    }

    pub async fn targets(&self) -> Vec<Target> {
        let inventory = self.inventory().await;
        inventory
            .into_iter()
            .zip(&self.nodes)
            .flat_map(|((slot, models, _), node)| {
                models
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(move |model| {
                        node.as_ref().map(|node| Target {
                            slot,
                            node: node.clone(),
                            model,
                        })
                    })
            })
            .collect()
    }
}

fn is_repo(path: &Path) -> bool {
    path.join("02-baremetal-os/usecase/baremetal_ai.py")
        .is_file()
}

impl Node {
    async fn models(&self, client: &Client) -> Result<Vec<String>> {
        #[derive(Deserialize)]
        struct Inventory {
            data: Vec<Model>,
        }
        #[derive(Deserialize)]
        struct Model {
            id: String,
        }

        match self {
            Self::BareMetal(local) => Ok(vec![local.id.to_owned()]),
            Self::Http(url) => {
                let response = client
                    .get(endpoint(url, "models"))
                    .send()
                    .await?
                    .error_for_status()?;
                let inventory: Inventory = response.json().await?;
                let models: Vec<String> = inventory
                    .data
                    .into_iter()
                    .map(|model| model.id)
                    .filter(|id| !id.is_empty())
                    .collect();
                ensure!(!models.is_empty(), "endpoint reported no models");
                Ok(models)
            }
        }
    }

    pub async fn proxy(&self, client: &Client, body: &Value) -> Result<Response> {
        let Self::Http(url) = self else {
            bail!("node has no HTTP backend")
        };
        Ok(client
            .post(endpoint(url, "chat/completions"))
            .json(body)
            .send()
            .await?)
    }
}

fn endpoint(url: &Url, route: &str) -> String {
    format!("{}/{route}", url.as_str().trim_end_matches('/'))
}

impl Target {
    pub async fn complete(&self, client: &Client, prompt: &str, max_tokens: u64) -> Result<String> {
        match &self.node {
            Node::BareMetal(local) => Ok(local.complete(prompt, max_tokens).await?.reply),
            Node::Http(_) => {
                let response = self
                    .node
                    .proxy(
                        client,
                        &json!({
                            "model": self.model,
                            "messages": [{"role":"user", "content":prompt}],
                            "max_tokens":max_tokens,
                            "stream":false
                        }),
                    )
                    .await?
                    .error_for_status()?;
                let reply: Value = response.json().await?;
                reply
                    .pointer("/choices/0/message/content")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .context("missing chat response content")
            }
        }
    }
}

impl BareMetal {
    fn discover(root: PathBuf) -> Option<Self> {
        if !root.join("build/asm-llm-os.elf").is_file() {
            return None;
        }
        let large = root.join("models/qwen3-4b-q4_0.asmbin");
        let small = root.join("models/qwen3-0.6b-q8_0.asmbin");
        let model = env::var_os("ASM_LLM_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|| if large.is_file() { large } else { small });
        let model = model.canonicalize().ok()?;
        let (id, default_ram) = if model.metadata().ok()?.len() > 0x78000000 {
            ("baremetal-4b", "3G")
        } else {
            ("baremetal-0.6b", "2G")
        };
        Some(Self {
            script: root.join("02-baremetal-os/usecase/baremetal_ai.py"),
            model,
            ram: env::var("ASM_LLM_RAM").unwrap_or_else(|_| default_ram.into()),
            id,
            permit: Semaphore::new(1),
        })
    }

    pub async fn complete(&self, prompt: &str, max_tokens: u64) -> Result<LocalTurn> {
        ensure!(
            !prompt.trim().is_empty() && prompt.len() <= 1000,
            "local prompt must be 1–1000 UTF-8 bytes"
        );
        timeout(REQUEST_TIMEOUT, self.run(prompt, max_tokens))
            .await
            .context("local bare-metal request timed out")?
    }

    async fn run(&self, prompt: &str, max_tokens: u64) -> Result<LocalTurn> {
        let _permit = self.permit.acquire().await?;
        let mut command = Command::new("python3");
        command
            .arg(&self.script)
            .args(["ask", "--json", "--model"])
            .arg(&self.model)
            .args(["--ram", &self.ram, "--max-tokens", &max_tokens.to_string()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .process_group(0);
        let mut child = command
            .spawn()
            .context("could not start bare-metal launcher")?;
        let group = child.id().context("launcher has no PID")?;
        let mut cleanup = KillGroup(Some(group as libc::pid_t));
        let mut input = child.stdin.take().context("launcher has no stdin")?;
        input.write_all(prompt.as_bytes()).await?;
        drop(input);
        let output = child.wait_with_output().await?;
        cleanup.0 = None;
        ensure!(
            output.status.success(),
            "bare-metal launcher: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        serde_json::from_slice(&output.stdout).context("invalid response from bare-metal launcher")
    }
}

struct KillGroup(Option<libc::pid_t>);

impl Drop for KillGroup {
    fn drop(&mut self) {
        if let Some(group) = self.0 {
            // The child is the group leader; QEMU inherits the group.
            unsafe { libc::kill(-group, libc::SIGKILL) };
        }
    }
}
