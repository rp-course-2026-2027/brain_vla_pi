"""Run a sequence of measured TidyBot observations and bounded-age responses."""
import json
import time

import numpy as np

from execution.chunk_executor import ChunkExecutor
from execution.execution_log import PacketTrace
from kinematics.droid_actions import DT, ACTION_HORIZON
from vla.contracts import JOINTS


class _Expired(Exception):
    """The first target was not ready within the dispatch budget."""


def run_loop(policy, adapter, controller, observe, directory, *, packets, max_age_ms,
             probe_late=False, record=None):
    """Reject expired replies before dispatch. Simulation pauses during inference."""
    if packets < 1 or not np.isfinite(max_age_ms) or max_age_ms <= 0:
        raise ValueError("Expected positive packets and max_age_ms")
    if probe_late and packets < 3:
        raise ValueError("Use at least three packets to test recovery")
    executor = ChunkExecutor(adapter)
    seed = adapter.panda.q_home
    directory.mkdir(parents=True, exist_ok=False)
    dispatched = 0
    recovered = False
    completed = 0
    dt = controller.timestep
    with (directory / "packets.jsonl").open("w", encoding="utf-8") as log:
        for index in range(packets):
            obs = observe(seed)
            seed = obs[JOINTS]
            before = controller.data.ctrl.copy()
            probe = probe_late and index == 1
            event = dict(packet_index=index, sim_time=controller.data.time,
                         policy=type(policy).__name__, max_age_ms=max_age_ms,
                         delay_probe=probe, dispatched=0, status="error")
            start = time.monotonic_ns()
            try:
                reply = policy.infer(obs)
                received = time.monotonic_ns()
                event["latency_ms"] = (received - start) / 1e6
                # Artificial queueing is measured separately from model latency.
                if probe:
                    time.sleep(max_age_ms / 1000 + .01)

                def check_age():
                    event["age_ms"] = (time.monotonic_ns() - start) / 1e6
                    if event["age_ms"] >= max_age_ms:
                        raise _Expired

                check_age()

                def dispatch(command):
                    # Include validation and first IK in the final freshness check.
                    # Once started, the chunk has its own 15 Hz trajectory clock.
                    if command.index == 0:
                        check_age()
                    controller.apply_command(command)
                    event["dispatched"] += 1
                    # Avoid cumulative drift when 1/15 s isn't an integer number of steps.
                    i = command.index
                    controller.step(round((i + 1) * DT / dt) - round(i * DT / dt))
                    if record:
                        record()

                result = executor.execute(
                    reply["actions"], seed, controller.get_arm_targets(), dispatch,
                    trace=PacketTrace(directory / "actions.jsonl", index, "feedback",
                                      adapter.robot, controller),
                )
                seed = result.final_q_panda
                dispatched += event["dispatched"]
                if index > 1 and event["dispatched"]:
                    recovered = True
                event.update(status="completed" if result.success else "rejected",
                             reason=result.reason, rejected_index=result.rejected_index,
                             dropped=result.dropped_count)
                if not result.success:
                    break
                completed += 1
            except _Expired:
                event.update(status="expired", dropped=ACTION_HORIZON)
                if event["dispatched"] or not np.array_equal(before, controller.data.ctrl):
                    raise RuntimeError("Controls changed while discarding stale response")
                event["ctrl_unchanged"] = True
                controller.simulate(DT)
                if record:
                    record()
            except Exception as error:
                event.setdefault("latency_ms", (time.monotonic_ns() - start) / 1e6)
                event.update(status="timeout" if isinstance(error, TimeoutError) else "error",
                             reason=str(error))
                raise
            finally:
                event["sim_time_end"] = controller.data.time
                line = json.dumps(event, allow_nan=False)
                print(line, file=log, flush=True)
                print(line, flush=True)

    if event["status"] == "rejected" or completed < min(2, packets) or (probe_late and not recovered):
        raise RuntimeError(f"Loop incomplete, see {directory}/packets.jsonl")
    return dispatched
