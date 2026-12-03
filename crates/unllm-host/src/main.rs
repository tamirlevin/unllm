mod duel;
mod fleet;
mod gateway;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

use fleet::Fleet;

#[derive(Parser)]
#[command(about = "Use local bare-metal inference and OpenAI-compatible tailnet nodes")]
struct Cli {
    /// Path to the unllm checkout. Defaults to searching from the current directory.
    #[arg(long, global = true)]
    repo: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show configured nodes, discovered models and request latency.
    Fleet,
    /// Compare single-shot inference with execution consensus on Linux.
    Duel {
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(2..=4))]
        branches: u8,
    },
    /// Run a loopback OpenAI-compatible HTTP gateway.
    Serve {
        #[arg(long, default_value_t = 18080)]
        port: u16,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let fleet = Fleet::new(cli.repo)?;
    match cli.command {
        Command::Fleet => fleet.print_health().await,
        Command::Duel { prompt, branches } => duel::run(&fleet, &prompt, branches).await?,
        Command::Serve { port } => gateway::serve(fleet, port).await?,
    }
    Ok(())
}
