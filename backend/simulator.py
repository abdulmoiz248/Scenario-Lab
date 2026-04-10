from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from groq_runtime import GroqKeyPool, GroqRuntimeRouter
from models import AgentSpec, AgentStep, FinalReport, SimulationPlan, SimulationState, WatcherCheckpoint
from watcher import Watcher


@dataclass
class AgentRuntimeBinding:
    agent: AgentSpec
    router: GroqRuntimeRouter
    preferred_key_slot: int


ProgressCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


class AgentSimulator:
    def __init__(self, model: str) -> None:
        key_pool = GroqKeyPool.from_environment()
        if not key_pool.has_keys():
            raise RuntimeError(
                "No Groq API keys found. Set GROQ_API_KEY, GROQ_API_KEY_1/2/3, or GROQ_API_KEYS in .env."
            )

        self.model = model
        self.key_pool = key_pool
        self.planner_router = GroqRuntimeRouter(model=model, key_pool=key_pool, temperature=0.2)
        self.watcher_router = GroqRuntimeRouter(model=model, key_pool=key_pool, temperature=0.1)

    @staticmethod
    async def _emit_progress(
        progress_callback: ProgressCallback | None,
        event: dict[str, Any],
    ) -> None:
        if progress_callback is None:
            return
        maybe_awaitable = progress_callback(event)
        if asyncio.iscoroutine(maybe_awaitable):
            await maybe_awaitable

    async def _build_plan(self, user_prompt: str, tick_override: int | None) -> SimulationPlan:
        prompt = (
            "User scenario:\n"
            f"{user_prompt}\n\n"
            "Build a generic simulation plan for this scenario. Requirements:\n"
            "1) Handle any domain (ecology, social, business, health, economics, etc.).\n"
            "2) Create 2-6 subagents with distinct roles and responsibilities.\n"
            "3) Define numeric initial_state metrics suitable for tracking outcomes.\n"
            "4) Set ticks and tick_unit inferred from user prompt.\n"
            "5) Include environment_factors as numeric intensities if relevant.\n"
            "6) Keep ticks between 3 and 120.\n"
            "7) Keep values realistic and avoid extreme numbers."
        )
        plan = await self.planner_router.structured_invoke(prompt, SimulationPlan, label="planner")
        if tick_override is not None:
            plan.ticks = max(1, min(240, tick_override))
        else:
            plan.ticks = max(3, min(120, plan.ticks))
        if not plan.agents:
            plan.agents = [
                AgentSpec(
                    name="generalist",
                    role="General scenario actor",
                    responsibilities=["Apply scenario forces to state metrics"],
                )
            ]
        return plan

    def _bind_agent_runtimes(self, agents: list[AgentSpec]) -> list[AgentRuntimeBinding]:
        bindings: list[AgentRuntimeBinding] = []
        for index, agent in enumerate(agents):
            key_slot = (index % len(self.key_pool.keys)) + 1
            preferred_key = self.key_pool.keys[index % len(self.key_pool.keys)]
            router = GroqRuntimeRouter(
                model=self.model,
                key_pool=self.key_pool,
                temperature=0.2,
                preferred_key=preferred_key,
            )
            bindings.append(
                AgentRuntimeBinding(agent=agent, router=router, preferred_key_slot=key_slot)
            )
            print(
                f"[bind] agent={agent.name} role={agent.role} key_slot={key_slot}",
                flush=True,
            )
        return bindings

    async def _agent_step(
        self,
        binding: AgentRuntimeBinding,
        plan: SimulationPlan,
        state: SimulationState,
        watcher: Watcher,
    ) -> AgentStep:
        agent = binding.agent
        prompt = (
            f"Scenario: {plan.scenario_name}\n"
            f"Summary: {plan.summary}\n"
            f"Tick {state.tick} of {plan.ticks} ({plan.tick_unit})\n"
            f"Agent name: {agent.name}\n"
            f"Agent role: {agent.role}\n"
            f"Agent responsibilities: {json.dumps(agent.responsibilities)}\n"
            f"Current state metrics: {json.dumps(state.metrics)}\n"
            f"Environment factors: {json.dumps(plan.environment_factors)}\n"
            f"Recent watcher events: {json.dumps(watcher.recent_event_lines(10))}\n\n"
            "Generate this agent's contribution for this tick. Return only:\n"
            "- state_delta: additive numeric changes to global metrics\n"
            "- events: concise event strings\n"
            "- risk_signals: concise risk strings\n"
            "- reasoning: short justification\n"
            "Do not output absolute state, only deltas."
        )
        print(f"[tick {state.tick}] agent={agent.name} start", flush=True)
        result = await binding.router.structured_invoke(prompt, AgentStep, label=f"agent:{agent.name}")
        print(f"[tick {state.tick}] agent={agent.name} done", flush=True)
        return result

    async def _watcher_checkpoint(
        self,
        plan: SimulationPlan,
        state: SimulationState,
        watcher: Watcher,
    ) -> WatcherCheckpoint:
        prompt = (
            f"Scenario: {plan.scenario_name}\n"
            f"Tick {state.tick}/{plan.ticks}\n"
            f"Current metrics: {json.dumps(state.metrics)}\n"
            f"Recent events: {json.dumps(watcher.recent_event_lines(20))}\n\n"
            "As the watcher, provide checkpoint analysis."
        )
        print(f"[tick {state.tick}] watcher checkpoint start", flush=True)
        result = await self.watcher_router.structured_invoke(prompt, WatcherCheckpoint, label="watcher")
        print(f"[tick {state.tick}] watcher checkpoint done", flush=True)
        return result

    async def _final_report(self, plan: SimulationPlan, state: SimulationState, watcher: Watcher) -> FinalReport:
        prompt = (
            f"User scenario summary: {plan.summary}\n"
            f"Ticks simulated: {plan.ticks} {plan.tick_unit}(s)\n"
            f"Final metrics: {json.dumps(state.metrics)}\n"
            f"Snapshots count: {len(watcher.snapshots)}\n"
            f"All watcher events (latest 80): {json.dumps(watcher.recent_event_lines(80))}\n\n"
            "Produce an in-depth but concise scenario report for the user."
        )
        print("[report] final report start", flush=True)
        result = await self.watcher_router.structured_invoke(prompt, FinalReport, label="final-report")
        print("[report] final report done", flush=True)
        return result

    @staticmethod
    def _apply_delta(state: SimulationState, delta: dict[str, float]) -> None:
        for metric, change in delta.items():
            if isinstance(change, (int, float)):
                current = float(state.metrics.get(metric, 0.0))
                next_value = current + float(change)
                if next_value < 0:
                    next_value = 0.0
                state.metrics[metric] = round(next_value, 4)

    async def run(
        self,
        user_prompt: str,
        tick_override: int | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> str:
        print("[supervisor] building plan", flush=True)
        plan = await self._build_plan(user_prompt, tick_override)
        state = SimulationState(metrics={k: float(v) for k, v in plan.initial_state.items()})
        watcher = Watcher()
        bindings = self._bind_agent_runtimes(plan.agents)

        await self._emit_progress(
            progress_callback,
            {
                "type": "plan_ready",
                "scenario_name": plan.scenario_name,
                "summary": plan.summary,
                "tick_unit": plan.tick_unit,
                "total_ticks": plan.ticks,
                "agents": [agent.name for agent in plan.agents],
            },
        )

        watcher.record(0, "supervisor", f"planned scenario '{plan.scenario_name}'")
        watcher.record(0, "supervisor", f"spawned subagents: {[a.name for a in plan.agents]}")

        checkpoint_interval = max(1, plan.ticks // 6)
        print(
            f"[supervisor] scenario={plan.scenario_name} ticks={plan.ticks} agents={len(plan.agents)}",
            flush=True,
        )

        for tick in range(1, plan.ticks + 1):
            state.tick = tick
            print(f"[tick {tick}] starting", flush=True)
            await self._emit_progress(
                progress_callback,
                {
                    "type": "tick_started",
                    "tick": tick,
                    "total_ticks": plan.ticks,
                },
            )
            step_outputs = await asyncio.gather(
                *(self._agent_step(binding, plan, state, watcher) for binding in bindings)
            )

            for binding, output in zip(bindings, step_outputs):
                self._apply_delta(state, output.state_delta)
                watcher.record(tick, binding.agent.name, "; ".join(output.events[:2]) or output.reasoning)
                for risk in output.risk_signals[:2]:
                    watcher.record(tick, "risk", f"{binding.agent.name}: {risk}")

            watcher.snapshot(state.metrics)
            print(f"[tick {tick}] metrics={state.metrics}", flush=True)
            await self._emit_progress(
                progress_callback,
                {
                    "type": "tick_completed",
                    "tick": tick,
                    "total_ticks": plan.ticks,
                    "metrics": dict(state.metrics),
                    "recent_events": watcher.recent_event_lines(6),
                },
            )

            if tick % checkpoint_interval == 0 or tick == plan.ticks:
                checkpoint = await self._watcher_checkpoint(plan, state, watcher)
                watcher.record(tick, "watcher", checkpoint.checkpoint_summary)
                for shift in checkpoint.key_shifts[:2]:
                    watcher.record(tick, "watcher-shift", shift)
                for risk in checkpoint.emerging_risks[:2]:
                    watcher.record(tick, "watcher-risk", risk)
                await self._emit_progress(
                    progress_callback,
                    {
                        "type": "checkpoint",
                        "tick": tick,
                        "total_ticks": plan.ticks,
                        "summary": checkpoint.checkpoint_summary,
                        "key_shifts": checkpoint.key_shifts,
                        "emerging_risks": checkpoint.emerging_risks,
                    },
                )

        report = await self._final_report(plan, state, watcher)
        rendered = self._render_output(plan, state, watcher, report)
        await self._emit_progress(
            progress_callback,
            {
                "type": "simulation_completed",
                "total_ticks": plan.ticks,
                "final_metrics": dict(state.metrics),
                "result": rendered,
            },
        )
        return rendered

    @staticmethod
    def _render_output(
        plan: SimulationPlan,
        state: SimulationState,
        watcher: Watcher,
        report: FinalReport,
    ) -> str:
        lines: list[str] = []
        lines.append("=== LLM Agent Simulator Report ===")
        lines.append(f"Scenario: {plan.scenario_name}")
        lines.append(f"Summary: {plan.summary}")
        lines.append(f"Duration: {plan.ticks} {plan.tick_unit}(s)")
        lines.append(f"Subagents: {', '.join(a.name for a in plan.agents)}")
        lines.append("")

        lines.append("Final Metrics:")
        for metric, value in sorted(state.metrics.items()):
            lines.append(f"- {metric}: {value:.4f}")

        lines.append("")
        lines.append("Executive Summary:")
        lines.append(report.executive_summary)

        if report.trajectory:
            lines.append("")
            lines.append("Trajectory:")
            for item in report.trajectory:
                lines.append(f"- {item}")

        if report.major_drivers:
            lines.append("")
            lines.append("Major Drivers:")
            for item in report.major_drivers:
                lines.append(f"- {item}")

        if report.risks_and_failure_modes:
            lines.append("")
            lines.append("Risks & Failure Modes:")
            for item in report.risks_and_failure_modes:
                lines.append(f"- {item}")

        if report.interventions:
            lines.append("")
            lines.append("Interventions:")
            for item in report.interventions:
                lines.append(f"- {item}")

        lines.append("")
        lines.append("Closing Outlook:")
        lines.append(report.closing_outlook)

        lines.append("")
        lines.append("Watcher Timeline (latest 20):")
        for event in watcher.events[-20:]:
            lines.append(f"- [t={event.tick}] {event.actor}: {event.message}")

        return "\n".join(lines)
