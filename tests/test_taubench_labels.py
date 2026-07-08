"""Death-certificate L1/L2 label logic (oracle consumption, redundancy)."""

from process_cdm.scenarios.taubench_labels import label_entry

SCHEMAS = {
    "get_order_details": {"name": "get_order_details", "parameters": {
        "type": "object", "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"]}},
    "cancel_pending_order": {"name": "cancel_pending_order", "parameters": {
        "type": "object", "properties": {
            "order_id": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["order_id", "reason"]}},
}


def _entry():
    return {"task_id": 1, "reward": 1.0, "info": {"task": {"actions": [
        {"name": "get_order_details", "kwargs": {"order_id": "#W1"}},
        {"name": "cancel_pending_order",
         "kwargs": {"order_id": "#W1", "reason": "no longer needed"}}]}},
        "traj": [
            {"role": "assistant", "tool_calls": [{"id": "a", "function": {
                "name": "get_order_details", "arguments": '{"order_id":"#W1"}'}}]},
            {"role": "tool", "tool_call_id": "a", "content": '{"status":"pending"}'},
            {"role": "assistant", "tool_calls": [{"id": "b", "function": {
                "name": "get_order_details", "arguments": '{"order_id":"#W1"}'}}]},
            {"role": "tool", "tool_call_id": "b", "content": '{"status":"pending"}'},
            {"role": "assistant", "tool_calls": [{"id": "c", "function": {
                "name": "cancel_pending_order", "arguments": '{"order_id":"#W1"}'}}]},
            {"role": "tool", "tool_call_id": "c", "content": "Error: reason required"},
            {"role": "assistant", "tool_calls": [{"id": "d", "function": {
                "name": "cancel_pending_order",
                "arguments": '{"order_id":"#W1","reason":"no longer needed"}'}}]},
            {"role": "tool", "tool_call_id": "d", "content": '{"status":"cancelled"}'}]}


def test_full_hit_consumption_and_redundancy():
    labs = label_entry(_entry(), SCHEMAS)
    assert [(l["L1"], l["L2"]) for l in labs] == [(1.0, 3), (0.0, 1), (0.0, 0), (1.0, 3)]


def test_name_only_match_is_partial_not_consumed():
    """A right-tool wrong-kwargs call scores L2=2 and does NOT consume the
    oracle action, so a later correct call still hits."""
    e = _entry()
    # schema-valid cancel that EXECUTES ok but with non-oracle kwargs:
    # right tool, wrong reason -> partial (L2=2), oracle not consumed
    e["traj"][4]["tool_calls"][0]["function"]["arguments"] = \
        '{"order_id":"#W1","reason":"wrong"}'
    e["traj"][5]["content"] = '{"status":"cancelled"}'
    labs = label_entry(e, SCHEMAS)
    assert labs[2]["L2"] == 2 and labs[2]["L1"] == 0.0   # partial, not consumed
    assert labs[3]["L1"] == 1.0 and labs[3]["L2"] == 3   # later correct still hits


def test_think_never_advances():
    think_schema = {"name": "think", "parameters": {
        "type": "object", "properties": {"thought": {"type": "string"}},
        "required": ["thought"]}}
    e = {"task_id": 2, "reward": 0.0, "info": {"task": {"actions": []}},
         "traj": [{"role": "assistant", "tool_calls": [{"id": "t", "function": {
             "name": "think", "arguments": '{"thought":"plan"}'}}]}]}
    labs = label_entry(e, {"think": think_schema})
    assert labs[0]["L1"] == 0.0 and labs[0]["L2"] == 1     # executed, no advance
