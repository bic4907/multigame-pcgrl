"""로컬 컨트롤 타워: jobs.json 의 job 을 원격 서버 GPU 슬롯에 배분한다.

- 각 job 은 원격 tmux 세션에서 `GPU=g bash run_docker.sh bash queue_jobs/<job>.sh` 로 실행된다.
  로컬 dispatcher 가 죽거나 네트워크가 끊겨도 원격 job 은 계속 돈다.
- 상태는 로컬 state.json 에 저장되며, 재시작하면 실행 중인 컨테이너를 다시 추적한다.
- 의존성(encoder → train → eval)이 충족된 job 만 실행하고, 우선순위는 enc > train > eval.
- SSH 비밀번호는 환경변수 SSHPASS 로만 받는다 (파일에 저장하지 않음).

usage:
    SSHPASS=... python dispatcher.py --state <state_dir>            # 실행 (foreground loop)
    python dispatcher.py --state <state_dir> --status                # 상태 요약만 출력
중지: touch <state_dir>/STOP  (새 job 배분만 멈춤, 실행 중인 원격 job 은 계속 진행)
슬롯 변경: <state_dir>/slots.json 을 수정하면 다음 poll 부터 반영 (예: [["172.27.186.225", 0], ["172.27.186.225", 1]])
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

USER = "ghkdr"
SLOTS = [  # (host, gpu)
    ("172.27.186.225", 0), ("172.27.186.223", 0),
    ("172.27.186.225", 1), ("172.27.186.223", 1),
]
REMOTE_REPO = "/home/ghkdr/multigame-pcgrl-text-only"
PRIORITY = {"enc": 0, "train": 1, "eval": 2}
MAX_ATTEMPTS = 2
POLL = 60


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def ssh(host, cmd, timeout=120, stdin=None):
    full = ["sshpass", "-e", "ssh", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=20",
            "-o", "PubkeyAuthentication=no", "-o", "ServerAliveInterval=30", f"{USER}@{host}", cmd]
    r = subprocess.run(full, capture_output=True, text=True, timeout=timeout, input=stdin)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


class State:
    def __init__(self, d: Path):
        self.path = d / "state.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def job(self, jid):
        return self.data.setdefault(jid, {"status": "pending", "attempts": 0, "history": []})

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)


def tag(jid, attempt):
    return f"mgto_{jid}_a{attempt}"


def launch(job, slot, attempt):
    """원격 tmux 세션 안에서 `GPU=g bash run_docker.sh bash queue_jobs/<tag>.sh` 실행.

    run_docker.sh 는 `docker run -it` 이므로 TTY 가 필요하다 → tmux 가 pty 를 제공한다.
    run_docker.sh 의 종료 코드는 tee 의 것이므로, 컨테이너 안 스크립트가 python 종료 코드를
    queue_logs/<tag>.exit 에 직접 기록하고 dispatcher 는 그 파일로 성공/실패를 판정한다.
    """
    host, gpu = slot
    args = list(job["args"])
    if job["stage"] == "train" and attempt > 1:
        # 재시도: 부분 저장된 RL ckpt 에서 resume 하지 않도록 run 폴더 초기화
        args = [a for a in args if not a.startswith("overwrite=")] + ["overwrite=true"]
    t = tag(job["id"], attempt)
    env = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in job.get("env", {}).items())
    py = (env + " " if env else "") + f"python {job['program']} " + " ".join(shlex.quote(a) for a in args)
    script = (
        "#!/bin/bash\n"
        "cd /workspace\n"
        f"echo \"[$(date '+%F %T')] {t} start\"\n"
        f"{py} 2>&1 | tee queue_logs/{t}.log\n"
        "rc=${PIPESTATUS[0]}\n"
        f"echo $rc > queue_logs/{t}.exit\n"
        "exit $rc\n"
    )
    rc, out, err = ssh(host, f"mkdir -p {REMOTE_REPO}/queue_jobs {REMOTE_REPO}/queue_logs && "
                             f"cat > {REMOTE_REPO}/queue_jobs/{t}.sh", stdin=script)
    if rc != 0:
        return False, t, err
    cmd = (f"rm -f {REMOTE_REPO}/queue_logs/{t}.exit; tmux kill-session -t {t} 2>/dev/null; "
           f"tmux new-session -d -s {t} "
           + shlex.quote(f"cd {REMOTE_REPO} && GPU={gpu} bash run_docker.sh bash queue_jobs/{t}.sh"))
    rc, out, err = ssh(host, cmd)
    return rc == 0, t, (out or err)


def inspect(host, t):
    """→ ('running'|'exited'|'missing', exit_code)"""
    rc, out, _ = ssh(host, f"f={REMOTE_REPO}/queue_logs/{t}.exit; "
                           f"if [ -s $f ]; then echo exited $(cat $f); "
                           f"elif tmux has-session -t {t} 2>/dev/null; then echo running; "
                           f"else echo missing; fi")
    if rc != 0 or not out:
        raise subprocess.TimeoutExpired("ssh", 0)  # 일시적 접속 오류 → 다음 poll 에서 재확인
    parts = out.split()
    if parts[0] == "exited":
        return "exited", int(parts[1])
    return parts[0], None


def load_slots(d: Path):
    """<state>/slots.json ([["host", gpu], ...]) 가 있으면 매 poll 마다 다시 읽는다 → 실행 중 슬롯 추가/제거 가능."""
    f = d / "slots.json"
    if f.exists():
        try:
            return [tuple(x) for x in json.loads(f.read_text())]
        except (json.JSONDecodeError, TypeError):
            log("slots.json 파싱 실패 — 기본 SLOTS 사용")
    return list(SLOTS)


def gpu_is_free(host, gpu, max_used_mib=2000):
    """다른 사용자 작업이 GPU 를 점유 중이면 False (공용 서버라 실행 직전에 확인)."""
    try:
        rc, out, _ = ssh(host, f"nvidia-smi -i {gpu} --query-gpu=memory.used --format=csv,noheader,nounits")
    except subprocess.TimeoutExpired:
        return False
    return rc == 0 and out.strip().isdigit() and int(out.strip()) < max_used_mib


def summarize(jobs, st):
    from collections import Counter
    c = Counter((j["stage"], st.job(j["id"])["status"]) for j in jobs)
    stages = ["enc", "train", "eval"]
    lines = []
    for s in stages:
        row = {k[1]: v for k, v in c.items() if k[0] == s}
        lines.append(f"{s:5s} " + " ".join(f"{k}={v}" for k, v in sorted(row.items())))
    running = [(jid, v["slot"]) for jid, v in st.data.items() if v["status"] == "running"]
    lines.append("running: " + ", ".join(f"{j}@{h.split('.')[-1]}:{g}" for j, (h, g) in running))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    d = Path(a.state)
    jobs = sorted(json.loads((d / "jobs.json").read_text()), key=lambda j: PRIORITY[j["stage"]])
    by_id = {j["id"]: j for j in jobs}
    st = State(d)
    if a.status:
        print(summarize(jobs, st))
        return
    assert os.environ.get("SSHPASS"), "SSHPASS 환경변수가 필요합니다"

    log(f"dispatcher start: {len(jobs)} jobs, slots={load_slots(d)}")
    skipped_busy = set()
    while True:
        changed = False
        # ── 1. 실행 중 job 확인 ──
        for jid, v in list(st.data.items()):
            if v["status"] != "running":
                continue
            host, gpu = v["slot"]
            try:
                status, code = inspect(host, v["container"])
            except subprocess.TimeoutExpired:
                continue
            if status == "running":
                continue
            mins = round((time.time() - v["start_ts"]) / 60, 1)
            ok = status == "exited" and code == 0
            v["history"].append({"attempt": v["attempts"], "slot": v["slot"], "exit": code,
                                 "minutes": mins, "end": time.strftime("%Y-%m-%d %H:%M:%S")})
            v["status"] = "done" if ok else ("failed" if v["attempts"] >= MAX_ATTEMPTS else "pending")
            if status == "exited":
                ssh(host, f"tmux kill-session -t {v['container']} 2>/dev/null; true")
            log(f"{'DONE' if ok else 'FAIL'} {jid} exit={code} {mins}min @{host}:{gpu} → {v['status']}")
            changed = True

        # ── 2. 빈 슬롯에 job 배분 ──
        busy = {tuple(v["slot"]) for v in st.data.values() if v["status"] == "running"}
        free = [s for s in load_slots(d) if s not in busy]
        stop = (d / "STOP").exists()
        for slot in ([] if stop else free):
            nxt = None
            for j in jobs:
                v = st.job(j["id"])
                if v["status"] != "pending":
                    continue
                if all(st.job(dep)["status"] == "done" for dep in j["deps"]):
                    nxt = j
                    break
            if nxt is None:
                break
            if not gpu_is_free(*slot):
                busy_note = f"{slot[0]}:{slot[1]}"
                if busy_note not in skipped_busy:
                    log(f"SKIP slot {busy_note}: GPU 를 다른 작업이 사용 중")
                    skipped_busy.add(busy_note)
                continue
            skipped_busy.discard(f"{slot[0]}:{slot[1]}")
            v = st.job(nxt["id"])
            attempt = v["attempts"] + 1
            ok, name, msg = launch(nxt, slot, attempt)
            if not ok:
                log(f"LAUNCH ERROR {nxt['id']} @{slot}: {msg[:300]}")
                continue
            v.update(status="running", attempts=attempt, slot=list(slot), container=name,
                     start_ts=time.time(), start=time.strftime("%Y-%m-%d %H:%M:%S"))
            log(f"RUN  {nxt['id']} a{attempt} @{slot[0]}:{slot[1]} ({name})")
            changed = True

        if changed:
            st.save()
            log("status\n" + summarize(jobs, st))

        n_running = sum(v["status"] == "running" for v in st.data.values())
        n_runnable = sum(
            1 for j in jobs if st.job(j["id"])["status"] == "pending"
            and all(st.job(dep)["status"] == "done" for dep in j["deps"])
        )
        if n_running == 0 and (n_runnable == 0 or stop):
            log("nothing running and nothing runnable — exit")
            st.save()
            return
        time.sleep(POLL)


if __name__ == "__main__":
    sys.exit(main())
