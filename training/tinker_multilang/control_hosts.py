"""Episode-scoped native simulators for real instrument definitions and MJCF models."""

from pathlib import Path


class ScpiHost:
    def __init__(self, spec, directory, resources):
        import pyvisa

        path = Path(directory) / "instrument.yaml"
        path.write_text(spec["definition"])
        self.manager = pyvisa.ResourceManager(str(path) + "@sim")
        resources.callback(self.manager.close)
        self.instrument = self.manager.open_resource(spec["resource"])
        resources.callback(self.instrument.close)
        self.instrument.timeout = 250
        self.instrument.read_termination = spec["readTermination"]
        self.instrument.write_termination = spec["writeTermination"]
        self.probes = spec["probes"]

    def call(self, operation, spec):
        if operation == "scpi.query":
            return self.instrument.query(spec["command"])
        if operation == "scpi.write":
            self.instrument.write(spec["command"])
            return
        raise ValueError(operation)

    def snapshot(self):
        return {q: self.instrument.query(q) for q in self.probes}


class MujocoHost:
    def __init__(self, spec):
        import mujoco

        self.engine = mujoco
        self.model = mujoco.MjModel.from_xml_string(
            spec["xml"],
            assets={
                name: contents.encode()
                for name, contents in spec.get("assets", {}).items()
            },
        )
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def snapshot(self):
        d = self.data
        return {
            "time": round(d.time, 8),
            "qpos": d.qpos.round(8).tolist(),
            "qvel": d.qvel.round(8).tolist(),
            "sensors": d.sensordata.round(8).tolist(),
            "contacts": d.ncon,
        }

    def call(self, operation, spec):
        if operation == "mujoco.observe":
            return self.snapshot()
        if (
            operation != "mujoco.step"
            or len(spec["ctrl"]) != self.model.nu
            or not 1 <= spec["steps"] <= 100
        ):
            raise ValueError("invalid MuJoCo action")
        self.data.ctrl[:] = spec["ctrl"]
        self.engine.mj_step(self.model, self.data, nstep=spec["steps"])
        return self.snapshot()


class EpicsHost:
    """A private native soft IOC with a real loopback Channel Access client."""

    def __init__(self, spec, directory, resources):
        import json
        import os
        import socket
        import subprocess
        import sys

        db = Path(directory) / "instrument.db"
        db.write_text(spec["definition"])
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
        env = {
            **os.environ,
            "EPICS_CA_ADDR_LIST": "127.0.0.1:" + port,
            "EPICS_CA_AUTO_ADDR_LIST": "NO",
            "EPICS_CAS_INTF_ADDR_LIST": "127.0.0.1",
            "EPICS_CA_SERVER_PORT": port,
            "EPICS_CAS_AUTO_BEACON_ADDR_LIST": "NO",
            "EPICS_CAS_BEACON_ADDR_LIST": "127.0.0.1",
            "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        }
        self.worker = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tinker_multilang.control_hosts",
                db,
                spec["macros"],
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            text=True,
            start_new_session=True,
        )
        resources.callback(self.close)
        self.probes = spec["probes"]
        self.read()

    def read(self):
        import json
        import select

        if not select.select([self.worker.stdout], [], [], 8)[0]:
            raise TimeoutError("soft IOC timed out")
        item = json.loads(self.worker.stdout.readline())
        if "error" in item:
            raise ValueError(item["error"])
        return item.get("value")

    def call(self, op, p):
        import json

        if op not in ("epics.get", "epics.put") or p["pv"] not in self.probes:
            raise ValueError("unknown process variable or operation")
        self.worker.stdin.write(json.dumps([op, p]) + "\n")
        self.worker.stdin.flush()
        return self.read()

    def snapshot(self):
        return {pv: self.call("epics.get", {"pv": pv}) for pv in self.probes}

    def close(self):
        import os
        import signal

        if self.worker.poll() is None:
            os.killpg(self.worker.pid, signal.SIGKILL)
        self.worker.wait()
        self.worker.stdin.close()
        self.worker.stdout.close()


def _soft_ioc():
    import json
    import os
    import sys

    stream = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    from caproto.sync.client import read, write
    from epicscorelibs.ioc import start_ioc

    start_ioc(sys.argv[1], sys.argv[2])
    print("{}", file=stream, flush=True)
    for line in sys.stdin:
        try:
            op, p = json.loads(line)
            if op == "epics.put":
                write(p["pv"], p["value"], notify=True, timeout=2, repeater=False)
                result = None
            else:
                result = read(
                    p["pv"], timeout=2, repeater=False, force_int_enums=True
                ).data.tolist()
            entry = {"value": result}
        except Exception as exc:
            entry = {"error": str(exc)}
        print(json.dumps(entry), file=stream, flush=True)


if __name__ == "__main__":
    _soft_ioc()
