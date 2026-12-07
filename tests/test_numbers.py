"""The check that names numbers no tool gave (clintab/numbers.py, agent.check_reply)."""
from clintab import agent, agent_tools, numbers
from test_agent import FakeClient, Resp, _session, call, home, text   # noqa: F401 (home is a fixture)


def test_numbers_no_tool_gave_are_named_under_the_reply(home):
    # agent study: qwen3:32b gave sensitivity and specificity intervals no tool returned
    sid = _session()
    overview = Resp([call("get_data_overview", {}, "t1")], "tool_use")
    client = FakeClient([overview, Resp([text("There are 1500 rows. Sensitivity was 75% "
                                              "(CI 54.6 to 89.7%).")], "end_turn")])
    events = []
    agent.run_turn(sid, events.append, text="Describe the data", client=client)
    checks = [e for e in events if e["event"] == "check"]
    assert len(checks) == 1 and checks[0]["numbers"] == ["54.6", "89.7"]
    assert "Check these numbers in the reply: 54.6, 89.7" in checks[0]["text"]
    assert any(e["event"] == "check" for e in agent.load_display(sid))     # kept for a reload
    # a number the tools gave, rounded, raises nothing
    rows = agent_tools.data_overview(sid)["for_assistant"]["columns"]
    mean_age = next(c for c in rows if c["name"] == "age")["summary"]["mean"]
    events.clear()
    client2 = FakeClient([Resp([text(f"Mean age is {mean_age:.1f} years.")], "end_turn")])
    agent.run_turn(sid, events.append, text="And age?", client=client2)
    assert not any(e["event"] == "check" for e in events)


def test_ranges_and_minus_signs_are_read():
    src = [{"a": -0.033, "b": 0.48, "c": 0.68}]
    assert numbers.unsupported(["slope –0.033 (CI 0.48–0.68)"], src) == []
    assert numbers.unsupported(["slope 0.033, 12.3%"], [{"p": 0.1234}]) == ["0.033"]
