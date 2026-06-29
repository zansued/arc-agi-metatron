import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import requests


DEFAULT_COMMUNICATION_DIR = "/root/arc_agi_3/communication"
DEFAULT_REPOSITORY_DIR = "/root/arc_agi_3/ARC-AGI-3-Agents"
DEFAULT_AGENT = "langgraphrandom"
DEFAULT_GAME_LIMIT = 2
ROOT_URL = "https://three.arcprize.org"


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def fetch_anonymous_arc_key():
    response = requests.get(f"{ROOT_URL}/api/games/anonkey", timeout=20)
    response.raise_for_status()
    key = response.json().get("api_key")
    if not key:
        raise RuntimeError("ARC anon key endpoint did not return api_key")
    return key


def fetch_games(api_key):
    response = requests.get(
        f"{ROOT_URL}/api/games",
        headers={"X-API-Key": api_key, "Accept": "application/json"},
        timeout=20,
    )
    response.raise_for_status()
    return [game["game_id"] for game in response.json()]


def select_games(available_games, prefixes, limit):
    if prefixes:
        selected = [
            game_id
            for game_id in available_games
            if any(game_id.startswith(prefix) for prefix in prefixes)
        ]
    else:
        selected = list(available_games)
    return selected[:limit]


def scorecard_to_report(scorecard, version, agent, games, started_at, ended_at):
    data = scorecard.model_dump() if scorecard else {}
    metrics = {}

    for environment in data.get("environments", []):
        environment_id = environment.get("id") or "unknown"
        metrics[environment_id] = {
            "score": environment.get("score", 0.0),
            "levels_completed": environment.get("levels_completed", 0),
            "actions": environment.get("actions", 0),
            "resets": environment.get("resets", 0),
            "completed": environment.get("completed", False),
            "level_count": environment.get("level_count", 0),
        }

    return {
        "status": "WAITING_FOR_SUPERVISOR",
        "version": version,
        "timestamp": time.time(),
        "started_at": started_at,
        "ended_at": ended_at,
        "agent": agent,
        "games": games,
        "metrics": metrics,
        "summary": {
            "score": data.get("score", 0.0),
            "total_environments_completed": data.get("total_environments_completed", 0),
            "total_environments": data.get("total_environments", len(games)),
            "total_levels_completed": data.get("total_levels_completed", 0),
            "total_levels": data.get("total_levels", 0),
            "total_actions": data.get("total_actions", 0),
            "status": "SUCCESS",
        },
        "scorecard": data,
    }


def write_report(communication_dir, report):
    path = Path(communication_dir) / "last_report.json"
    tmp_path = path.with_suffix(".json.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def run_benchmark(args):
    repository_dir = Path(args.repository_dir)
    if not repository_dir.exists():
        raise RuntimeError(f"Repository not found: {repository_dir}")

    os.chdir(repository_dir)
    sys.path.insert(0, str(repository_dir))

    api_key = os.getenv("ARC_API_KEY") or fetch_anonymous_arc_key()
    os.environ["ARC_API_KEY"] = api_key
    os.environ.setdefault("SCHEME", "https")
    os.environ.setdefault("HOST", "three.arcprize.org")
    os.environ.setdefault("PORT", "443")

    available_games = fetch_games(api_key)
    games = select_games(available_games, args.games, args.limit)
    if not games:
        raise RuntimeError(f"No games selected from {len(available_games)} available games")

    from agents import Swarm
    from agents.tracing import initialize as init_agentops

    init_agentops(api_key=os.getenv("AGENTOPS_API_KEY"), log_level=20)

    started_at = utc_now_iso()
    swarm = Swarm(args.agent, ROOT_URL, games, tags=["codex-auto", args.version])
    scorecard = swarm.main()
    ended_at = utc_now_iso()

    return scorecard_to_report(scorecard, args.version, args.agent, games, started_at, ended_at)


def main():
    parser = argparse.ArgumentParser(description="Run ARC benchmark and publish last_report.json")
    parser.add_argument("--repository-dir", default=DEFAULT_REPOSITORY_DIR)
    parser.add_argument("--communication-dir", default=DEFAULT_COMMUNICATION_DIR)
    parser.add_argument("--agent", default=DEFAULT_AGENT)
    parser.add_argument("--version", default="v13_auto_runner")
    parser.add_argument("--games", default="", help="Comma-separated game id prefixes")
    parser.add_argument("--limit", type=int, default=DEFAULT_GAME_LIMIT)
    args = parser.parse_args()
    args.games = [game.strip() for game in args.games.split(",") if game.strip()]

    try:
        report = run_benchmark(args)
    except Exception as error:
        report = {
            "status": "WAITING_FOR_SUPERVISOR",
            "version": args.version,
            "timestamp": time.time(),
            "agent": args.agent,
            "games": args.games,
            "summary": {
                "status": "ERROR",
                "total_levels_completed": 0,
                "error": str(error),
            },
            "error": str(error),
            "traceback": traceback.format_exc(),
        }

    write_report(args.communication_dir, report)
    print(json.dumps({"status": report["status"], "version": report["version"], "summary": report.get("summary")}, indent=2))


if __name__ == "__main__":
    main()
