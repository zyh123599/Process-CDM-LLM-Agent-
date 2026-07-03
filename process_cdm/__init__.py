"""Process-CDM: process-level cognitive diagnosis of LLM agents.

Package layout mirrors the research plan (docs/research_plan.md):

- ``process_cdm.schemas``     core data contracts (AgentSpec / Step / Trajectory)
- ``process_cdm.population``  M1: combinatorial agent population construction
- ``process_cdm.scenarios``   M2: scenario adapters, step segmentation, verifiable signals
- ``process_cdm.skills``      M3: process-skill taxonomy and Q-matrix utilities
- ``process_cdm.diagnosis``   M4: hierarchical Bayesian diagnostic model + baselines + V1-V3 eval
- ``process_cdm.routing``     M5: profile-driven router (phase-2 skeleton)
- ``process_cdm.simulation``  synthetic generative world for parameter-recovery studies
"""

__version__ = "0.1.0"
