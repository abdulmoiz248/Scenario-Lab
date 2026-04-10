from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field


class AgentSpec(BaseModel):
    name: str = Field(description="Unique short agent name")
    role: str = Field(description="Role this agent plays in the simulation")
    responsibilities: list[str] = Field(default_factory=list)


class SimulationPlan(BaseModel):
    scenario_name: str
    summary: str
    tick_unit: str = Field(description="e.g., day/week/month")
    ticks: int = Field(description="Total number of simulation ticks")
    initial_state: dict[str, float]
    environment_factors: dict[str, float] = Field(default_factory=dict)
    agents: list[AgentSpec]


class AgentStep(BaseModel):
    reasoning: str = Field(description="Short reasoning for this step")
    state_delta: dict[str, float] = Field(
        default_factory=dict,
        description="Numeric changes to global state metrics. These are deltas, not absolutes.",
    )
    events: list[str] = Field(default_factory=list)
    risk_signals: list[str] = Field(default_factory=list)


class WatcherCheckpoint(BaseModel):
    checkpoint_summary: str
    key_shifts: list[str] = Field(default_factory=list)
    emerging_risks: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    executive_summary: str
    trajectory: list[str] = Field(default_factory=list)
    major_drivers: list[str] = Field(default_factory=list)
    risks_and_failure_modes: list[str] = Field(default_factory=list)
    interventions: list[str] = Field(default_factory=list)
    closing_outlook: str


@dataclass
class Event:
    timestamp: str
    tick: int
    actor: str
    message: str


@dataclass
class SimulationState:
    tick: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
