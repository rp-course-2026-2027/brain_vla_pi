"""Run a sequence of measured TidyBot observations and bounded-age responses."""
import json
import time

import numpy as np

from execution.chunk_executor import ChunkExecutor
from execution.execution_log import PacketTrace
from execution.preflight import Preview, UnsafeStep, substeps
from kinematics.droid_actions import ACTION_HORIZON
from vla.contracts import JOINTS, validate_response


DEFAULT_HORIZON = 8
# At 15 Hz, request a new observation after at most 200 ms on a partial plan.
_PARTIAL_STEPS = 3
_ARM_SCALES = (1.0, .5, .25, .125, .0625)


class _Expired(Exception):
    """The first target was not ready within the dispatch budget."""


def _plan_packet(executor, controller, reply, seed, check_age, event, *, adaptive, tick):
    """Validate all 15 rows, preview exactly the prefix intended for dispatch."""
    raw = validate_response(reply)["actions"]
    event["attempts"] = []
    horizon = event["horizon"]
    for scale in (_ARM_SCALES if adaptive else (1.,)):
        candidate = raw.copy()
        candidate[:, :7] *= scale
        trial = Preview(controller, executor.retargeter)
        safe = []

        def preview(command):
            check_age()
            trial.ctrl.apply_command(command)
            trial.advance(tick + command.index, command.q_panda)
            safe.append(command)

        try:
            plan = executor.execute(candidate, seed, controller.get_arm_targets(), preview,
                                    max_steps=horizon)
            reason = "completed" if plan.success else plan.reason
        except UnsafeStep as error:
            reason = str(error)
        check_age()
        event["attempts"].append(dict(scale=scale, reason=reason,
                                      rejected_index=None if len(safe) == horizon else len(safe)))
        if len(safe) == horizon:
            event["arm_scale"] = scale
            return candidate, safe
        if not (reason.startswith(("ik_failed:", "collision:", "reverse_ik:")) or
                reason == "invalid_action: Action exceeds joint limits"):
            raise ValueError(reason)
        if adaptive and scale == _ARM_SCALES[-1] and safe:
            event["arm_scale"] = scale
            return candidate, safe[:_PARTIAL_STEPS]
    return None, []


def run_loop(policy, adapter, controller, observe, directory, *, packets, max_age_ms,
             probe_late=False, record=None, adaptive=False, horizon=DEFAULT_HORIZON):
    """Reject expired replies before dispatch. Simulation pauses during inference."""
    if type(horizon) is not int or not 1 <= horizon <= ACTION_HORIZON:
        raise ValueError("horizon must be an integer from 1 to 15")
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
    tick = 0

    def advance():
        nonlocal tick
        controller.step(substeps(tick, controller.timestep))
        tick += 1
        if record:
            record()

    def hold(seed, event):
        # Even with fixed controls the hand can move due to inertia.
        try:
            Preview(controller, adapter).advance(tick, seed)
        except UnsafeStep as error:
            event.update(status="rejected", reason=str(error))
            return False
        advance()
        return True

    with (directory / "packets.jsonl").open("w", encoding="utf-8") as log:
        for index in range(packets):
            before = controller.data.ctrl.copy()
            probe = probe_late and index == 1
            event = dict(packet_index=index, sim_time=controller.data.time,
                         policy=type(policy).__name__, max_age_ms=max_age_ms, horizon=horizon,
                         delay_probe=probe, dispatched=0, status="error")
            start = None
            try:
                obs = observe(seed)
                seed = obs[JOINTS]
                start = time.monotonic_ns()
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

                actions, commands = _plan_packet(executor, controller, reply, seed, check_age,
                                                 event, adaptive=adaptive, tick=tick)
                trace = PacketTrace(directory / "actions.jsonl", index, "feedback",
                                    adapter.robot, controller, original_actions=reply["actions"])
                if actions is None:
                    retry = adaptive and not needs_replan and index + 1 < packets
                    event.update(status="replan" if retry else "rejected",
                                 reason=event["attempts"][-1]["reason"], dropped=ACTION_HORIZON)
                    trace.drop_packet(event["reason"])
                    if not np.array_equal(before, controller.data.ctrl):
                        raise RuntimeError("Controls changed during preflight")
                    if not retry:
                        break
                    needs_replan = True
                    if not hold(seed, event):
                        break
                    continue
                trace.meta["arm_scale"] = event["arm_scale"]
                trace.start(actions)
                # Send the exact commands that passed the preview, without solving IK again.
                check_age()
                for command in commands:
                    controller.apply_command(command)
                    event["dispatched"] += 1
                    advance()
                    trace.accept(command, command.ik, True)
                seed = commands[-1].q_panda
                dispatched += len(commands)
                if index > 1:
                    recovered = True
                partial = len(commands) < horizon
                for i in range(len(commands), ACTION_HORIZON):
                    trace.write(i, "dropped", "short_horizon" if partial else "refresh_observation")
                event.update(dropped=ACTION_HORIZON - len(commands), rejected_index=None)
                needs_replan = False
                if partial:
                    event.update(status="partial", reason="short_horizon")
                else:
                    event.update(status="completed", reason="completed")
                    completed += 1
            except _Expired:
                event.update(status="expired", dropped=ACTION_HORIZON)
                if event["dispatched"] or not np.array_equal(before, controller.data.ctrl):
                    raise RuntimeError("Controls changed while discarding stale response")
                event["ctrl_unchanged"] = True
                if not hold(seed, event):
                    break
            except Exception as error:
                if start is not None:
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
