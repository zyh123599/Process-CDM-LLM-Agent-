"""P1-2/P1-3 tests: tau-bench adapter (on synthetic fixtures, no repo
needed) + embedding pipeline idempotence/caching."""

import numpy as np
import pytest

from process_cdm.embedding import EmbeddingPipeline, TfidfSvdEmbedder
from process_cdm.scenarios.taubench import (
    check_args_schema, convert_entry, matches_gt_action, skills_for,
    task_type_of, tool_kind)

SCHEMA = {
    "name": "get_order_details",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
    },
}
WRITE_SCHEMA = {
    "name": "cancel_pending_order",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "string"},
                       "reason": {"type": "string"}},
        "required": ["order_id", "reason"],
    },
}


def test_check_args_schema():
    ok = '{"order_id": "#W1"}'
    assert check_args_schema(ok, SCHEMA)
    assert not check_args_schema('{"order_id": 5}', SCHEMA)        # type
    assert not check_args_schema('{}', SCHEMA)                     # required
    assert not check_args_schema('{"order_id": "#W1", "x": 1}', SCHEMA)  # unknown
    assert not check_args_schema('not json', SCHEMA)
    assert not check_args_schema(ok, None)                         # unknown tool


def test_matches_gt_action_normalizes():
    gt = [{"name": "cancel_pending_order",
           "kwargs": {"order_id": "#W1", "reason": "no longer needed"}}]
    assert matches_gt_action(
        "cancel_pending_order",
        '{"reason": "no longer needed", "order_id": "#W1"}', gt)
    assert not matches_gt_action(
        "cancel_pending_order", '{"order_id": "#W2", "reason": "no longer needed"}', gt)
    assert not matches_gt_action("modify_user_address", '{}', gt)


def test_skills_and_kinds():
    assert tool_kind("get_user_details") == "read"
    assert tool_kind("exchange_delivered_order_items") == "write"
    assert "env_observation" in skills_for("find_user_id_by_email", False)
    assert "state_tracking" in skills_for("update_reservation_flights", False)
    assert skills_for("think", False) == ["planning"]
    assert "error_recovery" in skills_for("get_user_details", True)
    assert task_type_of("retail", [{"name": "get_order_details"},
                                   {"name": "exchange_delivered_order_items"}]) \
        == "retail_exchange"
    assert task_type_of("airline", []) == "airline_info_only"


def _entry():
    """Minimal synthetic tau-bench result entry: one good read, one failed
    read, one recovered write matching GT."""
    return {
        "task_id": 7, "reward": 1.0, "trial": 0,
        "info": {"task": {"actions": [
            {"name": "cancel_pending_order",
             "kwargs": {"order_id": "#W1", "reason": "no longer needed"}}]}},
        "traj": [
            {"role": "system", "content": "policy"},
            {"role": "user", "content": "please cancel order W1"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "function": {"name": "get_order_details",
                                          "arguments": '{"order_id": "#W1"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"status": "pending"}'},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c2", "function": {"name": "cancel_pending_order",
                                          "arguments": '{"order_id": "#W1"}'}}]},
            {"role": "tool", "tool_call_id": "c2",
             "content": "Error: reason is required"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c3", "function": {
                    "name": "cancel_pending_order",
                    "arguments": '{"order_id": "#W1", "reason": "no longer needed"}'}}]},
            {"role": "tool", "tool_call_id": "c3", "content": '{"status": "cancelled"}'},
        ],
    }


def test_convert_entry_labels_and_cascade():
    schemas = {"get_order_details": SCHEMA,
               "cancel_pending_order": WRITE_SCHEMA}
    t = convert_entry(_entry(), "retail", "agent-x", schemas)
    assert t.task_type == "retail_cancel" and t.success
    assert [s.y for s in t.steps] == [1.0, 0.0, 1.0]
    s_fail = t.steps[1]
    assert not s_fail.signals["args_schema_valid"]      # missing required
    assert not s_fail.signals["response_field_hit"]     # env error string
    assert not s_fail.signals["args_semantics_correct"]
    s_retry = t.steps[2]
    assert s_retry.prev_failed
    assert "error_recovery" in s_retry.q_skills          # retry same tool
    assert s_retry.signals["args_semantics_correct"]
    assert 0.0 < t.steps[0].z["context_len_frac"] <= 1.0


def test_embedding_pipeline_idempotent_and_cached(tmp_path):
    texts = [f"[retail] tool_{i % 7}(arg={i})" for i in range(40)]
    pipe = EmbeddingPipeline(TfidfSvdEmbedder(dim=8), cache_dir=tmp_path)
    assert not pipe.cache_hit(texts)
    z1 = pipe.embed_texts(texts)
    assert pipe.cache_hit(texts)             # cached now
    z2 = pipe.embed_texts(texts)             # served from cache
    assert np.allclose(z1, z2)
    assert z1.shape == (40, 8)
    # identical texts share identical vectors
    za = pipe.embed_texts(["same text", "same text"])
    assert np.allclose(za[0], za[1])
