use std::{
    collections::{HashMap, HashSet},
    process::Stdio,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use futures_util::{StreamExt, stream::FuturesUnordered};
use reqwest::Client;
use tokio::{
    io::{AsyncRead, AsyncReadExt},
    process::Command,
    time::timeout,
};

use crate::fleet::{Fleet, Target};

const MAX_SOURCE: usize = 8192;
const MAX_OUTPUT: usize = 4096;
const SCRIPT_PROMPT: &str = "Write a short Python 3 script that solves the problem when run. It takes no input and prints only the answer. Return only Python source.";

pub async fn run(fleet: &Fleet, problem: &str, branches: u8) -> Result<()> {
    ensure!(
        !problem.trim().is_empty(),
        "the duel prompt cannot be empty"
    );
    ensure!(
        cfg!(target_os = "linux"),
        "duel requires Linux and bubblewrap"
    );
    sandbox("print(1)")
        .await
        .context("bubblewrap preflight failed")?;

    let mut slots = HashSet::new();
    let targets: Vec<_> = fleet
        .targets()
        .await
        .into_iter()
        .filter(|target| slots.insert(target.slot))
        .collect();
    let baseline = targets
        .first()
        .context("no live inference nodes; run unllm fleet")?;
    eprintln!(
        "Duel: {} candidate streams on {} available node(s)",
        branches,
        targets.len()
    );
    let vanilla = async {
        let start = Instant::now();
        let answer = baseline.complete(&fleet.client, problem, 256).await;
        (answer, start.elapsed())
    };
    let consensus = async {
        let start = Instant::now();
        let answer = votes(&fleet.client, &targets, problem, branches).await;
        (answer, start.elapsed())
    };
    let ((vanilla, vanilla_time), (consensus, consensus_time)) = tokio::join!(vanilla, consensus);
    match vanilla {
        Ok(answer) => println!(
            "Single shot ({:.2}s):\n{}",
            vanilla_time.as_secs_f64(),
            answer
        ),
        Err(error) => eprintln!(
            "Single shot failed ({:.2}s): {error:#}",
            vanilla_time.as_secs_f64()
        ),
    }
    match consensus {
        Ok(answer) => {
            println!(
                "Execution consensus ({:.2}s):\n{answer}",
                consensus_time.as_secs_f64()
            );
            Ok(())
        }
        Err(error) => bail!(
            "execution consensus failed ({:.2}s): {error:#}",
            consensus_time.as_secs_f64()
        ),
    }
}

async fn votes(client: &Client, targets: &[Target], problem: &str, branches: u8) -> Result<String> {
    let mut pending = FuturesUnordered::new();
    for branch in 0..usize::from(branches) {
        let target = &targets[branch % targets.len()];
        pending.push(async move {
            (
                branch,
                target,
                candidate(client, target, problem, branch).await,
            )
        });
    }
    let mut votes = HashMap::<String, usize>::new();
    while let Some((branch, target, answer)) = pending.next().await {
        match answer {
            Ok(answer) => {
                eprintln!(
                    "Candidate {} ({}) ran successfully",
                    branch + 1,
                    target.id()
                );
                let count = votes.entry(answer.clone()).or_default();
                *count += 1;
                if *count == 2 {
                    return Ok(answer);
                }
            }
            Err(error) => eprintln!(
                "Candidate {} ({}) failed: {error:#}",
                branch + 1,
                target.id()
            ),
        }
    }
    bail!("fewer than two candidates agreed on an output")
}

async fn candidate(
    client: &Client,
    target: &Target,
    problem: &str,
    branch: usize,
) -> Result<String> {
    let approach = [
        "direct calculation",
        "a second method",
        "an algorithmic method",
        "an independent derivation",
    ][branch];
    let prompt = format!("{SCRIPT_PROMPT} Prefer {approach}.\n\nProblem: {problem}");
    let source = target.complete(client, &prompt, 256).await?;
    match execute_reply(&source).await {
        Ok(answer) => Ok(answer),
        Err(error) => {
            let diagnostic = error.to_string();
            let repair = format!(
                "{SCRIPT_PROMPT}\nFix the failed script.\nProblem: {}\nScript: {}\nError: {}",
                prefix(problem, 260),
                prefix(&source, 375),
                prefix(&diagnostic, 160)
            );
            let revised = target.complete(client, &repair, 256).await?;
            execute_reply(&revised)
                .await
                .context("repaired script failed")
        }
    }
}

fn prefix(text: &str, limit: usize) -> &str {
    &text[..text.floor_char_boundary(limit)]
}

async fn execute_reply(reply: &str) -> Result<String> {
    let reply = reply.trim();
    let source = match reply.split_once("```") {
        Some((_, fenced)) => fenced
            .split_once('\n')
            .and_then(|(_, code)| code.split_once("```"))
            .map(|(code, _)| code.trim())
            .context("unclosed code fence")?,
        None => reply,
    };
    sandbox(source).await
}

async fn sandbox(source: &str) -> Result<String> {
    ensure!(
        !source.is_empty() && source.len() <= MAX_SOURCE,
        "invalid Python source length"
    );
    let mut command = Command::new("bwrap");
    command
        .args([
            "--unshare-all",
            "--unshare-user",
            "--disable-userns",
            "--new-session",
            "--die-with-parent",
            "--cap-drop",
            "ALL",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind-try",
            "/lib",
            "/lib",
            "--ro-bind-try",
            "/lib64",
            "/lib64",
            "--chdir",
            "/",
            "--remount-ro",
            "/",
            "--",
            "/usr/bin/prlimit",
            "--nproc=1:1",
            "--cpu=2:2",
            "--as=134217728:134217728",
            "--fsize=0:0",
            "--nofile=32:32",
            "--",
            "/usr/bin/python3",
            "-I",
            "-S",
            "-B",
            "-c",
            source,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = command.spawn().context("start bwrap")?;
    let stdout = child.stdout.take().context("sandbox stdout missing")?;
    let stderr = child.stderr.take().context("sandbox stderr missing")?;
    let (stdout, stderr, status) = timeout(Duration::from_secs(4), async {
        tokio::try_join!(read_output(stdout), read_output(stderr), async {
            child.wait().await.context("wait for sandbox")
        })
    })
    .await
    .context("script exceeded wall-clock limit")??;
    ensure!(
        status.success(),
        "{}",
        String::from_utf8_lossy(&stderr).trim()
    );
    let answer = String::from_utf8(stdout).context("script output is not UTF-8")?;
    let answer = answer.trim();
    ensure!(!answer.is_empty(), "script printed no answer");
    Ok(answer.to_owned())
}

async fn read_output(pipe: impl AsyncRead + Unpin) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    pipe.take((MAX_OUTPUT + 1) as u64)
        .read_to_end(&mut output)
        .await?;
    ensure!(output.len() <= MAX_OUTPUT, "script output exceeded limit");
    Ok(output)
}
