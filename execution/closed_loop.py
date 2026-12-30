"""Run a sequence of measured TidyBot observations and bounded-age responses."""
import json
import time

import numpy as np

from execution.chunk_executor import ChunkExecutor
from execution.execution_log import PacketTrace
from kinematics.droid_actions import DT, ACTION_HORIZON
from vla.contracts import JOINTS, validate_response


# At 15 Hz, request a new observation after at most 200 ms on a partial plan.
_PARTIAL_STEPS = 3
_ARM_SCALES = (1.0, .5, .25, .125, .0625)


class _Expired(Exception):
    """The first target was not ready within the dispatch budget."""


def _plan_packet(executor, reply, seed, targets, check_age, event):
    """Prefer complete trajectories. Only shorten the most conservative candidate."""
    raw = validate_response(reply)["actions"]
    event["attempts"] = []
    for scale in _ARM_SCALES:
        candidate = raw.copy()
        candidate[:, :7] *= scale
        plan = executor.execute(candidate, seed, targets, on_command=lambda _: check_age())
        event["attempts"].append(dict(scale=scale, reason=plan.reason,
                                      rejected_index=plan.rejected_index))
        check_age()
        if plan.success:
            event["arm_scale"] = scale
            return candidate, ACTION_HORIZON
        # Never repair malformed policy output by shrinking it.
        if not (plan.reason.startswith("ik_failed:") or
                plan.reason == "invalid_action: Action exceeds joint limits"):
            raise ValueError(plan.reason)
        # Keep only steps before the first failure at the smallest scale.
        if scale == _ARM_SCALES[-1] and plan.accepted_count:
            event["arm_scale"] = scale
            return candidate, min(_PARTIAL_STEPS, plan.accepted_count)
    return None, 0


def run_loop(policy, adapter, controller, observe, directory, *, packets, max_age_ms,
             probe_late=False, record=None, adaptive=False):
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
    needs_replan = False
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

                targets = controller.get_arm_targets()
                actions = reply["actions"]
                trace = PacketTrace(directory / "actions.jsonl", index, "feedback",
                                    adapter.robot, controller,
                                    original_actions=actions if adaptive else None)
                max_steps = ACTION_HORIZON
                if adaptive:
                    actions, max_steps = _plan_packet(executor, reply, seed, targets, check_age, event)
                    if actions is None:
                        # Discard the whole prediction. Allow one new measurement and retry.
                        retry = not needs_replan and index + 1 < packets
                        event.update(status="replan" if retry else "rejected",
                                     reason=event["attempts"][-1]["reason"], dropped=ACTION_HORIZON)
                        trace.drop_packet(event["reason"])
                        if not np.array_equal(before, controller.data.ctrl):
                            raise RuntimeError("Controls changed during preflight")
                        if not retry:
                            break
                        needs_replan = True
                        controller.simulate(DT)
                        if record:
                            record()
                        continue
                    trace.meta["arm_scale"] = event["arm_scale"]
                result = executor.execute(actions, seed, targets, dispatch, trace=trace,
                                          max_steps=max_steps)
                seed = result.final_q_panda
                dispatched += event["dispatched"]
                if index > 1 and event["dispatched"]:
                    recovered = True
                event.update(reason=result.reason, rejected_index=result.rejected_index,
                             dropped=result.dropped_count)
                if not result.success:
                    event["status"] = "rejected"
                    break
                needs_replan = False
                if max_steps < ACTION_HORIZON:
                    event["status"] = "partial"
                else:
                    event["status"] = "completed"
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

    if (event["status"] == "rejected" or needs_replan or completed < min(2, packets)
            or (probe_late and not recovered)):
        raise RuntimeError(f"Loop incomplete, see {directory}/packets.jsonl")
    return dispatched
