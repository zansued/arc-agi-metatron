#!/usr/bin/env python3
import os, json, csv, random, hashlib
from datetime import datetime, timezone
import numpy as np
from arc_agi import Arcade
from arcengine import GameAction

MAX_STEPS = 500
OUT_DIR = "arc_runs"

def ensure_dir(path): os.makedirs(path, exist_ok=True)

def frame_hash(obs):
    return hashlib.md5(np.asarray(obs, dtype=np.int32).tobytes()).hexdigest()

def count_changed_pixels(prev, obs):
    if prev is None or obs is None:
        return 0
    try:
        a = np.asarray(prev, dtype=np.int32)
        b = np.asarray(obs, dtype=np.int32)
        if a.shape != b.shape:
            return -1
        return int(np.sum(a != b))
    except Exception:
        return -1

def safe_get_obs(game):
    raw = getattr(game, "observation_space", None) or getattr(game, "observation", None)
    if raw is None:
        return np.zeros((64, 64), dtype=np.int32)
    if hasattr(raw, "frame"):
        # frame is a list of ndarrays, e.g. [ndarray(64,64)]
        arr = np.asarray(raw.frame, dtype=np.int32)
        if arr.ndim == 3:
            arr = arr[0]  # take first frame
        return arr
    if hasattr(raw, "grid"):
        return np.asarray(raw.grid, dtype=np.int32)
    return np.asarray(raw, dtype=np.int32).squeeze()

def safe_get_info(game):
    info = getattr(game, "info", {})
    if hasattr(info, "model_dump"):
        info = info.model_dump()
    return info or {}

def get_available_actions(game, info):
    # 1) Try info dict first
    actions = info.get("available_actions") if isinstance(info, dict) else None
    # 2) Try FrameDataRaw.available_actions directly on observation_space
    if actions is None:
        raw = getattr(game, "observation_space", None)
        if raw is not None and hasattr(raw, "available_actions"):
            acts = raw.available_actions
            if acts is not None and len(acts) > 0:
                actions = acts
    # 3) Try action_space attribute
    if actions is None:
        aspace = getattr(game, "action_space", None)
        if hasattr(aspace, "n"):
            actions = list(range(aspace.n))
        elif isinstance(aspace, (list, tuple, set)):
            actions = list(aspace)
    # 4) Final fallback
    if actions is None:
        actions = list(range(6))
    return list(actions)

def normalize_step_result(result, game):
    obs, info = safe_get_obs(game), safe_get_info(game)
    reward, terminated, truncated = None, False, False
    if isinstance(result, tuple):
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
        elif len(result) == 4:
            obs, reward, done, info = result
            terminated = bool(done)
        elif len(result) >= 1:
            obs = result[0]
    return np.asarray(obs, dtype=np.int32) if obs is not None else obs, reward, bool(terminated), bool(truncated), info or {}

class HypothesisFamily:
    name = "Base"
    def propose(self, ctx):
        raise NotImplementedError

class ProbeAction(HypothesisFamily):
    name = "ProbeAction"
    def propose(self, ctx):
        best, best_c = None, 9999
        for a in ctx["available_actions"]:
            c = ctx["action_counts"].get(a, 0)
            if c < best_c:
                best, best_c = a, c
        return best

class CycleBreaker(HypothesisFamily):
    name = "CycleBreaker"
    def propose(self, ctx):
        candidates = [a for a in ctx["available_actions"] if a != ctx.get("last_action")]
        return candidates[0] if candidates else None

class NoveltySeek(HypothesisFamily):
    name = "NoveltySeek"
    def propose(self, ctx):
        best, best_r = None, -1
        for a, stats in ctx["action_stats"].items():
            att = stats.get("attempts", 0)
            if att >= 2:
                rate = stats.get("novelty_count", 0) / att
                if rate > best_r:
                    best, best_r = a, rate
        return best

class ScoreChaser(HypothesisFamily):
    name = "ScoreChaser"
    def propose(self, ctx):
        if ctx.get("score_delta", 0) > 0:
            return ctx.get("last_action")
        return None

class RepeatAction(HypothesisFamily):
    name = "RepeatAction"
    def propose(self, ctx):
        if ctx.get("last_delta", 0) > 0 and ctx.get("score_delta", 0) >= 0:
            return ctx.get("last_action")
        return None

class LyapunovScheduler:
    def __init__(self):
        self.visited = set()
        self.hash_counts = {}
        self.last_action = None
        self.stagnation = 0
        self.last_delta = 0
        self.last_score = None
        self.score_delta = 0
        self.action_counts = {}
        self.action_stats = {}
        self.current_family = "ProbeAction"
        self.families = [ScoreChaser(), CycleBreaker(), ProbeAction(), NoveltySeek(), RepeatAction()]

    def choose_action(self, obs, info, avail):
        ch = frame_hash(obs)
        self.hash_counts[ch] = self.hash_counts.get(ch, 0) + 1
        is_new = ch not in self.visited
        self.visited.add(ch)
        self.stagnation = 0 if is_new else self.stagnation + 1
        score = info.get("score") if isinstance(info, dict) else None
        if score is not None and self.last_score is not None:
            self.score_delta = score - self.last_score
        self.last_score = score
        ctx = {
            "obs": obs,
            "info": info,
            "available_actions": list(avail),
            "action_counts": self.action_counts,
            "hash_counts": self.hash_counts,
            "last_action": str(self.last_action) if self.last_action is not None else None,
            "stagnation": self.stagnation,
            "last_delta": self.last_delta,
            "score_delta": self.score_delta,
            "action_stats": self.action_stats,
        }
        for family in self.families:
            proposed = family.propose(ctx)
            if proposed is not None:
                self.current_family = family.name
                self.last_action = proposed
                s = str(proposed)
                self.action_counts[s] = self.action_counts.get(s, 0) + 1
                return proposed
        action = random.choice(avail) if avail else 0
        self.current_family = "RandomFallback"
        self.last_action = action
        s = str(action)
        self.action_counts[s] = self.action_counts.get(s, 0) + 1
        return action

    def update(self, action, changed_pixels, obs, new_obs):
        self.last_delta = changed_pixels
        ch = frame_hash(new_obs)
        is_new = ch not in self.visited
        s = str(action)
        if s not in self.action_stats:
            self.action_stats[s] = {"attempts": 0, "novelty_count": 0, "total_delta": 0}
        self.action_stats[s]["attempts"] += 1
        if is_new:
            self.action_stats[s]["novelty_count"] += 1
        self.action_stats[s]["total_delta"] += changed_pixels

def run_game(game_id, max_steps=MAX_STEPS):
    game = Arcade().make(game_id)
    try:
        game.reset()
    except Exception:
        pass
    import time as _t
    _t.sleep(0.1)
    scheduler = LyapunovScheduler()
    obs, info = safe_get_obs(game), safe_get_info(game)
    logs = []
    start_score = info.get("score") if isinstance(info, dict) else None
    final_score = start_score
    status = "running"
    for step_idx in range(max_steps):
        avail = get_available_actions(game, info)
        action = scheduler.choose_action(obs, info, avail)
        # Convert int action to GameAction; ACTION6 needs data={'x':32,'y':32}
        if isinstance(action, int):
            step_action = GameAction.from_id(action)
            step_data = {'x': 32, 'y': 32} if action == 6 else None
        else:
            step_action = action
            step_data = None
        before_hash = frame_hash(obs)
        try:
            if step_data:
                result = game.step(step_action, data=step_data)
            else:
                result = game.step(step_action)
            new_obs, reward, terminated, truncated, new_info = normalize_step_result(result, game)
        except Exception as e:
            status = f"error: {type(e).__name__}: {e}"
            break
        changed = count_changed_pixels(obs, new_obs)
        scheduler.update(action, changed, obs, new_obs)
        after_hash = frame_hash(new_obs)
        is_new_state = after_hash not in scheduler.visited
        if isinstance(new_info, dict):
            final_score = new_info.get("score", final_score)
        log = {
            "game_id": game_id,
            "step": step_idx,
            "action": str(action),
            "family": scheduler.current_family,
            "changed_pixels": changed,
            "score_before": final_score,
            "score_after": final_score,
            "score_delta": scheduler.score_delta,
            "before_hash": before_hash,
            "after_hash": after_hash,
            "is_new_state": is_new_state,
            "unique_states": len(scheduler.visited),
            "stagnation": scheduler.stagnation,
            "available_actions": [str(a) for a in avail],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        logs.append(log)
        obs = new_obs
        info = new_info
        if terminated or truncated:
            status = "terminated" if terminated else "truncated"
            break
    return {
        "game_id": game_id,
        "steps": len(logs),
        "start_score": start_score,
        "final_score": final_score,
        "status": status,
        "unique_states": len(scheduler.visited),
        "action_stats": scheduler.action_stats,
        "logs": logs,
    }

def save_episode(result):
    ensure_dir(OUT_DIR)
    fpath = os.path.join(OUT_DIR, f"{result['game_id']}.jsonl")
    with open(fpath, "w", encoding="utf-8") as f:
        for row in result["logs"]:
            safe = {}
            for k, v in row.items():
                if isinstance(v, (int, float, bool)) or v is None:
                    safe[k] = v
                else:
                    safe[k] = str(v)
            f.write(json.dumps(safe, ensure_ascii=False) + "\n")

def save_summary(results):
    ensure_dir(OUT_DIR)
    fpath = os.path.join(OUT_DIR, "summary.csv")
    with open(fpath, "w", newline="", encoding="utf-8") as f:
        fields = ["game_id", "steps", "start_score", "final_score", "status", "unique_states", "action_stats"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({
                "game_id": r["game_id"],
                "steps": r["steps"],
                "start_score": r["start_score"],
                "final_score": r["final_score"],
                "status": r["status"],
                "unique_states": r["unique_states"],
                "action_stats": json.dumps(r["action_stats"]),
            })

def main():
    arcade = Arcade()
    game_ids = [e.game_id for e in arcade.get_environments()]
    print(f"Found {len(game_ids)} public games.")
    results = []
    for gid in game_ids:
        print(f"Running {gid[:20]}...", end=" ", flush=True)
        r = run_game(gid)
        save_episode(r)
        results.append(r)
        print(f"steps={r['steps']} score={r['final_score']} states={r['unique_states']} {r['status']}")
    p = save_summary(results)
    print(f"\nSummary: {p}")
    return results

if __name__ == "__main__":
    main()
