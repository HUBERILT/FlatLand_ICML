import os
import time

import numpy as np
import pandas as pd
import torch.multiprocessing as mp


def summary_rounds(total_rounds):
    rounds = list(range(50, total_rounds + 1, 50))
    if total_rounds not in rounds:
        rounds.append(total_rounds)
    return rounds


class ParentProcess:
    def __init__(self, args, server_class, client_class):
        self.args = args
        self.client_class = client_class
        self.gpus = [int(gpu) for gpu in args.gpu.split(",")]
        self.gpu_server = self.gpus[0]

        mp.set_start_method("spawn", force=True)
        self.manager = mp.Manager()
        self.sd = self.manager.dict()
        self.sd["csv_lock"] = self.manager.Lock()
        self.queues = {}
        self.processes = []
        self.create_workers()
        self.server = server_class(args, self.sd, self.gpu_server)

    def create_workers(self):
        for worker_id in range(self.args.n_workers):
            gpu_id = self.gpus[worker_id % len(self.gpus)]
            queue = mp.Queue()
            process = mp.Process(
                target=WorkerProcess,
                args=(
                    self.args,
                    worker_id,
                    gpu_id,
                    queue,
                    self.sd,
                    self.client_class,
                ),
            )
            process.start()
            self.queues[worker_id] = queue
            self.processes.append(process)
            print(f"worker={worker_id} gpu={gpu_id} pid={process.pid}")

    def start(self):
        os.makedirs(self.args.checkpt_path, exist_ok=True)
        os.makedirs(self.args.log_path, exist_ok=True)
        connected = round(self.args.n_clients * self.args.frac)
        try:
            for current_round in range(self.args.n_rnds):
                started = time.time()
                updated = set()
                np.random.seed(self.args.seed + current_round)
                selected = np.random.choice(
                    self.args.n_clients, connected, replace=False
                ).tolist()
                self.server.on_round_begin(current_round)
                while selected:
                    dispatched = []
                    for worker_id, queue in self.queues.items():
                        if not selected:
                            break
                        client_id = selected.pop(0)
                        dispatched.append(client_id)
                        queue.put((client_id, current_round))
                    self.wait(dispatched, updated)
                self.server.on_round_complete(updated)
                print(f"[main] round {current_round + 1} done ({time.time() - started:.2f}s)")
        finally:
            self.shutdown_workers()

        if self.args.summary and self.args.csv:
            self.write_summary()

    def wait(self, dispatched, updated):
        while True:
            waiting = False
            for client_id in dispatched:
                if client_id not in self.sd:
                    waiting = True
                else:
                    updated.add(client_id)
            if not waiting:
                return
            failed = [process for process in self.processes if process.exitcode not in (None, 0)]
            if failed:
                codes = [(process.pid, process.exitcode) for process in failed]
                raise RuntimeError(f"worker process failed: {codes}")
            time.sleep(0.1)

    def shutdown_workers(self):
        for queue in self.queues.values():
            queue.put(None)
        for process in self.processes:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
                process.join()

    def write_summary(self):
        data = pd.read_csv(self.args.csv_path)
        rows = []
        for current_round in summary_rounds(self.args.n_rnds):
            selected = data[
                (data["rnd"] == current_round) & (data["ep"] == self.args.n_eps)
            ]
            if selected.empty:
                continue
            row = {
                "model": self.args.model,
                "dataset": self.args.dataset,
                "mode": self.args.mode,
                "nclients": self.args.n_clients,
                "nrnds": current_round,
                "neps": self.args.n_eps,
                "ep": self.args.n_eps,
                "seed": self.args.seed,
                "dims": self.args.n_dims,
                "nfeat": self.args.n_feat,
                "nclss": self.args.n_clss,
                "overall_acc": selected["test_acc"].mean(),
                "csv_file_path": self.args.csv_path,
                "notes": selected.iloc[0]["notes"],
            }
            for client_id in range(self.args.n_clients):
                values = selected.loc[selected["cid"] == client_id, "test_acc"]
                row[f"c_{client_id}"] = values.iloc[-1] if not values.empty else np.nan
            rows.append(row)
            print(
                f"[summary] round={current_round} ep={self.args.n_eps} "
                f"accuracy={row['overall_acc']:.6f}"
            )
        if not rows:
            return
        exists = os.path.exists(self.args.summary_path)
        pd.DataFrame(rows).to_csv(
            self.args.summary_path,
            mode="a" if exists else "w",
            header=not exists,
            index=False,
        )


class WorkerProcess:
    def __init__(self, args, worker_id, gpu_id, queue, shared, client_class):
        self.queue = queue
        self.client = client_class(args, worker_id, gpu_id, shared)
        self.listen()

    def listen(self):
        while True:
            message = self.queue.get()
            if message is None:
                return
            client_id, current_round = message
            self.client.switch_state(client_id)
            self.client.on_receive_message(current_round)
            self.client.on_round_begin()
            self.client.save_state()
